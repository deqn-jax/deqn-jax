"""Main training loop for DEQN-JAX.

Key design: each cycle is a Python-level loop composing two separately-JIT'd
pieces — one rollout call plus a minibatch sweep of grad_step calls (see
training/cycle.py). Five grad-step variants dispatched at construction time
(before JIT), each owned by its optimizer family under ``optimizers/``. The
optimizer's ``OptimizerKind`` picks the variant (``deqn-jax optimizers``
lists each registered name with its kind); PCGRAD is selected by
``gradient_surgery='pcgrad'`` on a STANDARD optimizer:

- STANDARD: jax.grad -> opt.update
- PCGRAD: per-equation grads with conflict projection -> opt.update
- MAO: jax.jacrev(per_eq_loss_vector) -> per-equation Jacobian -> mao.update
- LBFGS: optax.lbfgs (GradientTransformationExtraArgs) -- needs value +
  value_fn for line search
- GN: Gauss-Newton / Levenberg-Marquardt on the residual Jacobian
"""

import functools
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp

from deqn_jax.optimizers.registry import OptimizerKind
from deqn_jax.runtime import resolve_runtime
from deqn_jax.training.checkpointing import (
    best_checkpoint_path as _best_checkpoint_path,
)
from deqn_jax.training.checkpointing import (
    final_save_best_fallback as _final_save_best_fallback,
)
from deqn_jax.training.checkpointing import (
    maybe_checkpoint as _maybe_checkpoint,
)
from deqn_jax.training.checkpointing import (
    maybe_save_best as _maybe_save_best,
)

# _build_custom_loss_fn (builds the composite / barrier / huber / moment loss
# object) now lives in training/composite_loss.py, beside make_composite_loss.
from deqn_jax.training.composite_loss import (  # noqa: E402  (re-export)
    _build_custom_loss_fn,
)
from deqn_jax.training.history import get_history_len

# ---------------------------------------------------------------------------
# Per-episode phase helpers for _run_training_loop
# ---------------------------------------------------------------------------
# Per-episode runtime controllers now live in training/loop_control.py.
# Re-imported under the same names so _run_training_loop reads unchanged.
from deqn_jax.training.loop_control import (  # noqa: E402  (re-export)
    _check_early_stop,
    _episode_lr_scale,
    _episode_shock_scale,
    _handle_nan,
    _maybe_switch_optimizer,
    _maybe_update_target,
    _NanRollback,
    _OptimizerRuntime,
    _SaveBestTracker,
)
from deqn_jax.training.loss import (
    QUADRATURE_EXPECTATION_TYPES,
    build_quadrature,
    check_expectation_matches_model,
)
from deqn_jax.training.metrics import create_logger
from deqn_jax.training.reporting import (
    count_params as _count_params,
)
from deqn_jax.training.reporting import (
    log_episode as _log_episode,
)
from deqn_jax.training.reporting import (
    print_episode_progress as _print_episode_progress,
)
from deqn_jax.training.reporting import (
    print_final as _print_final,
)
from deqn_jax.training.reporting import (
    print_header as _print_header,
)

# Console banners and residual formatting now live in
# training/reporting.py; periodic / best-snapshot checkpointing lives
# in training/checkpointing.py. Both are imported above under their
# previous private names so call sites read unchanged.
# ---------------------------------------------------------------------------
# State + optimizer construction
# ---------------------------------------------------------------------------
# create_train_state / make_train_step / _validate_train_config /
# _resolve_model_for_training / _build_initial_state now live in
# training/state_init.py (pre-loop construction). Re-imported here under
# the same names so call sites + external imports read unchanged.
from deqn_jax.training.state_init import (  # noqa: E402  (re-export)
    _build_initial_state,
    _resolve_model_for_training,
    _validate_train_config,
    make_config_train_step,
)
from deqn_jax.training.state_init import (
    create_train_state as create_train_state,  # re-export (not used internally)
)
from deqn_jax.training.state_init import (
    make_train_step as make_train_step,  # re-export (not used internally)
)
from deqn_jax.types import ModelSpec, TrainState

# _log_episode / _print_episode_progress now live in training/reporting.py
# (pure logging + console output); imported above under their previous
# private names so the call sites in _run_training_loop read unchanged.


# Checkpoint orchestration helpers (_maybe_checkpoint / _maybe_save_best /
# _final_save_best_fallback) moved to training/checkpointing.py and imported
# above. trainer.py keeps only the loop; checkpointing.py owns save policy.


def _run_training_loop(
    config,
    model: ModelSpec,
    state: TrainState,
    opt: Any,
    kind: OptimizerKind,
    train_step: Callable,
    build_step: Callable[[Any, OptimizerKind], Callable],
    lr_schedule_fn: Optional[Callable],
    history_len: int,
    use_target: bool,
    n_equations: int,
    start_episode: int,
    logger,
) -> Tuple[Any, Dict[str, list]]:
    """Run the per-episode train loop.

    Orchestrates the per-episode phase helpers (mid-training switch,
    LR/curriculum scaling, train_step, target-net update, NaN rollback,
    early stop, logging, periodic + best-checkpoint writes). Each
    concern lives in its own helper (``training/loop_control.py``,
    ``training/checkpointing.py``, ``training/reporting.py``); this body
    is the algorithm in order.
    """
    if config.switch_optimizer and config.switch_episode is None:
        raise ValueError("--switch-optimizer requires --switch-episode")

    total_episodes = config.episodes

    runtime = _OptimizerRuntime(
        opt=opt,
        kind=kind,
        train_step=train_step,
        lr_schedule_fn=lr_schedule_fn,
        switched=bool(
            config.switch_optimizer and start_episode >= config.switch_episode
        ),
    )
    nan = _NanRollback(
        enabled=(
            config.checkpoint_dir is not None and config.checkpoint_every is not None
        ),
        last_good_episode=start_episode,
    )
    save_best = _SaveBestTracker(
        # Don't save as "best" during curriculum ramp (shocks are reduced
        # → loss is artificially low). The grace is never shorter than
        # log_every.
        grace=max(config.curriculum_episodes, config.log_every),
        best_episode=start_episode,
    )
    # Early-stop state is reset by mid-training switch, so kept as locals
    # rather than a third dataclass.
    es_best = float("inf")
    es_patience = 0

    history: Dict[str, list] = {"loss": [], "grad_norm": []}
    t_start = time.perf_counter()
    last_metrics = None
    # Episodes whose train step ran this session (incl. rolled-back ones),
    # for the final speed: an early stop or a resume runs fewer than
    # config.episodes.
    episodes_run = 0
    ep_width = len(str(total_episodes))
    current_lr = config.optimizer.learning_rate

    for ep_num in range(start_episode + 1, total_episodes + 1):
        state, did_switch = _maybe_switch_optimizer(
            config, n_equations, build_step, state, runtime, ep_num
        )
        if did_switch:
            es_best, es_patience = float("inf"), 0

        lr_scale, current_lr = _episode_lr_scale(
            config, runtime.lr_schedule_fn, history, nan, ep_num
        )
        shock_scale = _episode_shock_scale(config, ep_num)

        state, metrics = runtime.train_step(state, lr_scale, shock_scale)
        episodes_run += 1
        last_metrics = metrics
        state = _maybe_update_target(config, state, ep_num, use_target)

        loss_val = float(metrics.loss)
        grad_val = float(metrics.grad_norm)

        state, nan_action = _handle_nan(config, state, nan, ep_num, loss_val)
        if nan_action == "rollback":
            continue
        if nan_action == "stop":
            break

        es_best, es_patience, stop = _check_early_stop(
            config, runtime.switched, es_best, es_patience, loss_val, ep_num
        )
        if stop:
            break

        history["loss"].append(loss_val)
        history["grad_norm"].append(grad_val)

        if ep_num % config.log_every == 0 or ep_num == total_episodes:
            _log_episode(
                config,
                model,
                state,
                metrics,
                ep_num,
                total_episodes,
                start_episode,
                t_start,
                current_lr,
                history_len,
                logger,
            )
        if config.verbose and ep_num % config.log_every == 0:
            _print_episode_progress(
                metrics, ep_num, total_episodes, ep_width, start_episode, t_start
            )

        _maybe_checkpoint(config, state, nan, ep_num, model=model)
        _maybe_save_best(config, state, save_best, loss_val, ep_num, model=model)

    _final_save_best_fallback(config, state, nan, save_best, history, model=model)

    if config.verbose and last_metrics is not None:
        elapsed = time.perf_counter() - t_start
        _print_final(
            elapsed=elapsed,
            episodes=episodes_run,
            final_loss=float(last_metrics.loss),
            final_residuals=last_metrics.residuals,
        )
        if save_best.best_loss < float("inf"):
            print(
                f"Best checkpoint: {save_best.best_loss:.2e} at episode "
                f"{save_best.best_episode} → {_best_checkpoint_path(config.checkpoint_dir)}"
            )

    logger.close()
    return state.params, history


# ---------------------------------------------------------------------------
# Training entry points
# ---------------------------------------------------------------------------


def train_from_config(config) -> Tuple[Any, Dict[str, list]]:
    """Train from a TrainConfig object.

    This is the primary entry point for config-driven training.
    Supports checkpoint resume, mid-training optimizer switching,
    and grouped TensorBoard logging.

    Args:
        config (TrainConfig): the training configuration.

    Returns:
        Tuple of (policy_network, history_dict): the trained network itself
        (an Equinox module, callable on a batch of states) and a dict of
        per-episode series. When a resumed checkpoint is already at or past
        ``config.episodes`` nothing is trained: the loaded network comes
        back with an empty history.
    """
    runtime = resolve_runtime(config)
    _validate_train_config(config)
    model, n_equations = _resolve_model_for_training(config)

    fp64 = runtime.fp64
    hidden_sizes = config.network.hidden_sizes
    key = jax.random.PRNGKey(config.seed)

    # ---- Build LR schedule helper for logging ----
    from deqn_jax.optimizers.registry import _build_lr_schedule

    # When a schedule is active, the optimizer is created with lr=1.0.
    # The actual LR is passed as a dynamic scalar to train_step each episode.
    has_schedule = config.optimizer.lr_schedule != "constant"
    if has_schedule:
        effective_opt_cfg = config.optimizer.model_copy(
            update={"learning_rate": 1.0, "lr_schedule": "constant"}
        )
    else:
        effective_opt_cfg = config.optimizer

    state, opt, kind, start_episode, total_for_schedule = _build_initial_state(
        config,
        model,
        key,
        n_equations,
        effective_opt_cfg,
    )

    if start_episode >= config.episodes:
        print(
            f"WARNING: checkpoint episode {start_episode} >= config.episodes "
            f"{config.episodes}. Nothing to do."
        )
        return state.params, {"loss": [], "grad_norm": []}

    # ---- Metric logger ----
    wandb_config = config.to_dict() if config.wandb_project else None
    logger = create_logger(
        tensorboard_dir=config.tensorboard_dir,
        wandb_project=config.wandb_project,
        wandb_config=wandb_config,
    )

    # ---- Print header ----
    if config.verbose:
        _print_header(
            model_spec=model,
            optimizer=config.optimizer.name,
            learning_rate=config.optimizer.learning_rate,
            hidden_sizes=hidden_sizes,
            n_params=_count_params(state.params),
            batch_size=config.batch_size,
            mc_samples=config.mc_samples,
            warm_start=config.warm_start,
            grad_clip=config.optimizer.grad_clip,
            loss_reweight=config.loss_reweight,
            fp64=fp64,
            lr_schedule=config.optimizer.lr_schedule,
            lr_warmup=config.optimizer.lr_warmup,
            lr_min_factor=config.optimizer.lr_min_factor,
            net_type=getattr(config.network, "type", "mlp")
            if config.network
            else "mlp",
            history_len=get_history_len(state.params),
        )

    # Build LR schedule function for computing per-episode LR (None if constant)
    lr_schedule_fn = None
    if has_schedule and not (
        config.switch_optimizer and start_episode >= config.switch_episode
    ):
        lr_schedule_fn = _build_lr_schedule(config.optimizer, total_for_schedule)

    # ---- Pre-compute deterministic quadrature nodes ----
    quad_nodes_jax = None
    quad_weights_jax = None
    exp_type = check_expectation_matches_model(config.expectation_type, model)
    if config.verbose and exp_type != config.expectation_type:
        print(f"  Expectation: {exp_type} (model carries a discrete shock chain)")
    n_qp = config.n_quadrature_points
    quad = build_quadrature(exp_type, model.n_shocks, n_qp)
    if quad is not None:
        quad_nodes_jax = jnp.array(quad[0])
        quad_weights_jax = jnp.array(quad[1])
        if config.verbose:
            if exp_type == "monomial":
                print(f"  Quadrature: {quad[0].shape[0]} nodes (degree-3 monomial)")
            else:
                print(
                    f"  Quadrature: {n_qp}^{model.n_shocks} = {quad[0].shape[0]} nodes (Gauss-Hermite)"
                )
    elif exp_type in QUADRATURE_EXPECTATION_TYPES and config.verbose:
        if exp_type == "monomial":
            print("  Quadrature: monomial rule unavailable, falling back to MC")
        else:
            n_total = n_qp**model.n_shocks
            print(f"  Quadrature: {n_total} nodes exceeds limit, falling back to MC")

    # ---- Determine history length from network (Python-level, before JIT) ----
    history_len = get_history_len(state.params)

    # ---- Shock mask ----
    if config.shock_mask is not None and config.verbose:
        shock_names = (
            model.shock_names
            if model.shock_names
            else tuple(f"shock_{i}" for i in range(model.n_shocks))
        )
        active = [n for n, m in zip(shock_names, config.shock_mask) if m > 0]
        zeroed = [n for n, m in zip(shock_names, config.shock_mask) if m == 0]
        print(f"  Shock mask: active={active}, zeroed={zeroed}")

    custom_loss_fn = _build_custom_loss_fn(config, model, history_len)

    # ---- Target network setup ----
    use_target = config.target_update_every > 0
    if use_target:
        if state.target_params is None:
            state = state._replace(target_params=state.params)
        if config.verbose:
            print(
                f"  Target network: update every {config.target_update_every} episodes"
                f" (tau={config.target_tau})"
            )

    # ---- Create JIT-compiled train step ----
    # One constructor for the initial step and the step after a mid-run
    # optimizer switch: only the optimizer and its kind differ.
    build_step = functools.partial(
        make_config_train_step,
        config,
        model,
        history_len=history_len,
        quad_nodes=quad_nodes_jax,
        quad_weights=quad_weights_jax,
        compute_loss_fn=custom_loss_fn,
        use_target_network=use_target,
    )
    train_step = build_step(opt, kind)

    if (
        config.verbose
        and kind == OptimizerKind.STANDARD
        and config.gradient_surgery != "pcgrad"
    ):
        # Compute and report the effective schedule so users can see what
        # the trainer is actually doing per outer iteration.
        n_paths = (
            config.sim_batch if config.sim_batch is not None else config.batch_size
        )
        ep_samples = config.episode_length * n_paths
        mbs_avail = max(1, ep_samples // config.batch_size)
        mbs_this_epoch = (
            min(config.n_minibatches_per_epoch, mbs_avail)
            if config.n_minibatches_per_epoch is not None
            else mbs_avail
        )
        updates_per_cycle = config.n_epochs_per_rollout * mbs_this_epoch
        print(
            f"  Schedule: 1 rollout ({config.episode_length}×{n_paths}="
            f"{ep_samples} states) → {config.n_epochs_per_rollout} epoch(s) × "
            f"{mbs_this_epoch} minibatch(es) of {config.batch_size} "
            f"= {updates_per_cycle} grad updates/cycle "
            f"({updates_per_cycle * config.episodes} total over "
            f"{config.episodes} cycles)"
        )

    return _run_training_loop(
        config=config,
        model=model,
        state=state,
        opt=opt,
        kind=kind,
        train_step=train_step,
        build_step=build_step,
        lr_schedule_fn=lr_schedule_fn,
        history_len=history_len,
        use_target=use_target,
        n_equations=n_equations,
        start_episode=start_episode,
        logger=logger,
    )


def train(
    model_name: str,
    episodes: int = 1000,
    hidden_sizes: Tuple[int, ...] = (64, 64),
    learning_rate: float = 1e-3,
    batch_size: int = 64,
    episode_length: int = 100,
    mc_samples: int = 5,
    optimizer: str = "adam",
    warm_start: bool = False,
    seed: int = 42,
    log_every: int = 100,
    verbose: bool = True,
    grad_clip: Optional[float] = None,
    loss_weights: Optional[List[float]] = None,
    loss_reweight: str = "none",
    reweight_alpha: float = 0.9,
    tensorboard_dir: Optional[str] = None,
    wandb_project: Optional[str] = None,
    checkpoint_dir: Optional[str] = None,
    checkpoint_every: Optional[int] = None,
) -> Tuple[Any, Dict[str, list]]:
    """Train DEQN model (backward-compatible wrapper).

    Builds a TrainConfig and delegates to train_from_config().

    Preserves the pre-sweep per-cycle training budget (one gradient step
    per cycle) to avoid surprising legacy callers. New code should prefer
    ``train_from_config(TrainConfig(...))`` which defaults to the full
    rollout+minibatch-sweep schedule matching reference DEQN.
    """
    from deqn_jax.config import NetworkConfig, OptimizerConfig, TrainConfig

    config = TrainConfig(
        model=model_name,
        episodes=episodes,
        batch_size=batch_size,
        episode_length=episode_length,
        mc_samples=mc_samples,
        seed=seed,
        network=NetworkConfig(hidden_sizes=hidden_sizes),
        optimizer=OptimizerConfig(
            name=optimizer,
            learning_rate=learning_rate,
            grad_clip=grad_clip,
        ),
        warm_start=warm_start,
        loss_weights=list(loss_weights) if loss_weights is not None else None,
        loss_reweight=loss_reweight,
        reweight_alpha=reweight_alpha,
        log_every=log_every,
        verbose=verbose,
        tensorboard_dir=tensorboard_dir,
        wandb_project=wandb_project,
        checkpoint_dir=checkpoint_dir,
        checkpoint_every=checkpoint_every,
        n_minibatches_per_epoch=1,
    )

    return train_from_config(config)
