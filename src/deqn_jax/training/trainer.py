"""Python loop around JIT rollout/gradient steps, dispatched before tracing.

OptimizerKind/gradient_surgery choose updates; `deqn-jax optimizers` lists kinds.
"""

import functools
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp

from deqn_jax.optimizers.registry import OptimizerKind
from deqn_jax.runtime import resolve_runtime
from deqn_jax.training.assemble import (
    _build_custom_loss_fn,
    _build_initial_state,
    make_config_train_step,
)
from deqn_jax.training.checkpointing import (
    best_checkpoint_path,
    final_save_best_fallback,
    maybe_checkpoint,
    maybe_save_best,
)
from deqn_jax.training.history import get_history_len
from deqn_jax.training.loop_control import (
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
    count_params,
    format_expectations_label,
    format_warm_start_label,
    log_episode,
    print_episode_progress,
    print_final,
    print_header,
    runaway_warning,
)
from deqn_jax.training.validate import (
    _resolve_model_for_training,
    _validate_train_config,
)
from deqn_jax.types import ModelSpec, TrainState


def _empty_history(config) -> Dict[str, list]:
    history: Dict[str, list] = {"loss": [], "grad_norm": []}
    if config.rollout_max_sigma is not None:
        history["rollout_replacements"] = []
    return history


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
    """Run scheduled cycles, target updates, recovery, early stopping, logging and snapshots."""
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
        # Reduced curriculum shocks make losses artificially low; defer best snapshots.
        grace=max(config.curriculum_episodes, config.log_every),
        best_episode=start_episode,
    )
    es_best = float("inf")
    es_patience = 0

    history = _empty_history(config)
    t_start = time.perf_counter()
    last_metrics = None
    # Include rolled-back cycles in throughput, but not resumed/pre-session episodes.
    episodes_run = 0
    ep_width = len(str(total_episodes))
    current_lr = config.optimizer.learning_rate

    for ep_num in range(start_episode + 1, total_episodes + 1):
        state, did_switch = _maybe_switch_optimizer(
            config, n_equations, build_step, state, runtime, ep_num, nan=nan
        )
        if did_switch:
            es_best, es_patience = float("inf"), 0

        lr_scale, current_lr = _episode_lr_scale(
            config, runtime.lr_schedule_fn, history, nan, ep_num, runtime.switched
        )
        shock_scale = _episode_shock_scale(config, ep_num)

        state, metrics = runtime.train_step(state, lr_scale, shock_scale)
        # Recovery restores optimizer/parameters, not the outer schedule's clock.
        state = state._replace(episode=ep_num)
        episodes_run += 1
        last_metrics = metrics
        state = _maybe_update_target(config, state, ep_num, use_target)

        loss_val = float(metrics.loss)
        grad_val = float(metrics.grad_norm)
        replacements = metrics.rollout_replacements
        if replacements is not None:
            replacements = int(replacements)
            logger.log_scalars(
                {"train/rollout_replacements": replacements}, step=ep_num
            )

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
        if replacements is not None:
            history["rollout_replacements"].append(replacements)

        if ep_num % config.log_every == 0 or ep_num == total_episodes:
            log_episode(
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
        if config.verbose and (
            ep_num % config.log_every == 0
            or (replacements is not None and ep_num == total_episodes)
        ):
            print_episode_progress(
                metrics, ep_num, total_episodes, ep_width, start_episode, t_start
            )

        maybe_checkpoint(config, state, nan, ep_num, loss_val=loss_val, model=model)
        maybe_save_best(config, state, save_best, loss_val, ep_num, model=model)

    final_save_best_fallback(config, state, nan, save_best, history, model=model)

    if config.verbose and last_metrics is not None:
        elapsed = time.perf_counter() - t_start
        print_final(
            elapsed=elapsed,
            episodes=episodes_run,
            final_loss=float(last_metrics.loss),
            final_residuals=last_metrics.residuals,
        )
        if save_best.best_loss < float("inf"):
            print(
                f"Best checkpoint: {save_best.best_loss:.2e} at episode "
                f"{save_best.best_episode} → {best_checkpoint_path(config.checkpoint_dir)}"
            )

    warning = runaway_warning(
        history.get("rollout_replacements", []),
        state.episode_state.shape[0],
        config.episode_length,
    )
    if warning:
        print(warning)

    logger.close()
    return state.params, history


def train_from_config(config) -> Tuple[Any, Dict[str, list]]:
    """Train from TrainConfig; return the Equinox policy and per-episode history.

    History contains loss, grad_norm, and rollout_replacements if the bound is on.
    Sequence policies take history windows. History includes retained episodes,
    not rolled-back or early-stop-triggering cycles. Resume at/past the configured
    episode limit returns the loaded policy and empty series.
    """
    runtime = resolve_runtime(config)
    _validate_train_config(config)
    model, n_equations = _resolve_model_for_training(config)

    fp64 = runtime.fp64
    hidden_sizes = config.network.hidden_sizes
    key = jax.random.PRNGKey(config.seed)

    from deqn_jax.optimizers.registry import _build_lr_schedule

    # Scheduled LR is a dynamic multiplier on an optimizer constructed with LR 1.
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
        return state.params, _empty_history(config)

    wandb_config = config.to_dict() if config.wandb_project else None
    logger = create_logger(
        tensorboard_dir=config.tensorboard_dir,
        wandb_project=config.wandb_project,
        wandb_config=wandb_config,
    )

    quad_nodes_jax = None
    quad_weights_jax = None
    exp_type = check_expectation_matches_model(config.expectation_type, model)
    n_qp = config.n_quadrature_points
    quad = build_quadrature(exp_type, model.n_shocks, n_qp)
    if quad is not None:
        quad_nodes_jax = jnp.array(quad[0])
        quad_weights_jax = jnp.array(quad[1])

    if config.verbose:
        print_header(
            model_spec=model,
            optimizer=config.optimizer.name,
            learning_rate=config.optimizer.learning_rate,
            hidden_sizes=hidden_sizes,
            n_params=count_params(state.params),
            batch_size=config.batch_size,
            mc_samples=config.mc_samples,
            warm_start=format_warm_start_label(config, model, state.params),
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
            expectations=format_expectations_label(
                exp_type, model, config.mc_samples, n_qp, quad
            ),
        )
        if quad is None and exp_type in QUADRATURE_EXPECTATION_TYPES:
            if exp_type == "monomial":
                print("  Quadrature: monomial rule unavailable, falling back to MC")
            else:
                n_total = n_qp**model.n_shocks
                print(
                    f"  Quadrature: {n_total} nodes exceeds limit, falling back to MC"
                )

    lr_schedule_fn = None
    if has_schedule and not (
        config.switch_optimizer and start_episode >= config.switch_episode
    ):
        lr_schedule_fn = _build_lr_schedule(config.optimizer, total_for_schedule)

    history_len = get_history_len(state.params)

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

    use_target = config.target_update_every > 0
    if use_target:
        if state.target_params is None:
            state = state._replace(target_params=state.params)
        if config.verbose:
            print(
                f"  Target network: update every {config.target_update_every} episodes"
                f" (tau={config.target_tau})"
            )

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
    """Legacy wrapper: build TrainConfig with one gradient minibatch per rollout.

    train_from_config defaults to full-trajectory sweeps instead.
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
