"""Pre-loop run assembly for DEQN-JAX training.

Construction helpers (validation lives in ``validate.py``):

- ``build_optimizer`` / ``checkpoint_optimizer_config`` : optimizer creation
- ``create_train_state`` / ``build_state_from_config`` : policy net +
  optimizer + initial ``TrainState``
- ``make_train_step`` / ``make_config_train_step`` : Python-level cycle step
  (one JIT'd rollout + JIT'd minibatch grad step)
- ``_build_initial_state`` : resume-or-build-fresh + optional warm start
- ``_build_custom_loss_fn`` : optional loss wrappers with lazy addon imports
"""

from typing import Any, Callable, List, Optional, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from deqn_jax.networks.factory import build_policy_net
from deqn_jax.optimizers._step_common import StepConfig, step_variant
from deqn_jax.optimizers.registry import OptimizerKind, create_optimizer
from deqn_jax.training.cycle import make_cycle_step as _make_cycle_step
from deqn_jax.training.cycle import make_rollout_fn as _make_rollout_fn
from deqn_jax.training.episode import sample_initial_states
from deqn_jax.training.history import get_history_len, make_constant_history
from deqn_jax.training.validate import (
    _check_resume_config,
    calibrate_model,
    switch_optimizer_config,
)
from deqn_jax.types import ModelSpec, TrainState, make_reweight_state


def build_optimizer(optimizer_config, n_equations: int) -> Tuple[Any, OptimizerKind]:
    """Create the optimizer for ``optimizer_config`` and size it to the model.

    The one place an optimizer is built for training (fresh state, resume,
    mid-run switch): MAO needs the equation count before ``init``.
    """
    opt, kind = create_optimizer(optimizer_config)
    if kind == OptimizerKind.MAO and hasattr(opt, "with_num_tasks"):
        opt = opt.with_num_tasks(n_equations)
    return opt, kind


def create_train_state(
    model: ModelSpec,
    key: Array,
    hidden_sizes: Tuple[int, ...] = (64, 64),
    learning_rate: float = 1e-3,
    batch_size: int = 64,
    optimizer: str = "adam",
    grad_clip: Optional[float] = None,
    loss_weights: Optional[List[float]] = None,
    n_equations: int = 1,
    optimizer_config=None,
    network_config=None,
    sim_batch: Optional[int] = None,
    replay_config=None,
    ss_reset_mode: str = "relative",
) -> Tuple[TrainState, Any, OptimizerKind]:
    """Initialize training state and optimizer.

    Args:
        model: Model specification
        key: PRNG key
        hidden_sizes: MLP hidden layer sizes
        learning_rate: Optimizer learning rate
        batch_size: Batch size for states
        optimizer: Optimizer name (used if optimizer_config is None)
        grad_clip: Global gradient clipping norm
        loss_weights: Manual per-equation weights
        n_equations: Number of equations
        optimizer_config: OptimizerConfig (if provided, overrides optimizer/learning_rate/grad_clip)
        network_config: NetworkConfig (if provided, overrides hidden_sizes and adds activations/init)

    Returns:
        Tuple of (TrainState, optimizer, OptimizerKind)
    """
    key, net_key, state_key = jax.random.split(key, 3)

    policy_net = build_policy_net(model, net_key, hidden_sizes, network_config)

    if optimizer_config is None:
        # Legacy path: build OptimizerConfig from individual args
        from deqn_jax.config import OptimizerConfig

        optimizer_config = OptimizerConfig(
            name=optimizer,
            learning_rate=learning_rate,
            grad_clip=grad_clip,
        )
    opt, kind = build_optimizer(optimizer_config, n_equations)
    opt_state = opt.init(eqx.filter(policy_net, eqx.is_array))

    # Sample initial states. When sim_batch is set, the rollout carries
    # sim_batch parallel trajectories; otherwise fall back to batch_size
    # (so trajectory count == minibatch size).
    n_sim = sim_batch if sim_batch is not None else batch_size
    if ss_reset_mode == "ergodic_std":
        from deqn_jax.training.linearize import ergodic_state_std

        erg_std = ergodic_state_std(model)
        ss_state, _ = model.steady_state_fn(model.constants)
        noise = jax.random.uniform(
            state_key, (n_sim, model.n_states), minval=-1.0, maxval=1.0
        )
        init_states = ss_state + noise * erg_std
    elif ss_reset_mode == "relative":
        init_states = sample_initial_states(model, state_key, n_sim)
    else:
        raise ValueError(
            f"Unknown ss_reset_mode '{ss_reset_mode}'. "
            "Valid: ['ergodic_std', 'relative']"
        )

    # Loss weights
    if loss_weights is not None:
        weights = jnp.array(loss_weights)
    else:
        weights = jnp.ones(n_equations)

    # Seed the history window for sequence policies (LSTM/Transformer).
    # For MLP (history_len=1) keep history_state=None -- the rollout
    # path never touches it in that case. make_constant_history tiles
    # init_states across the time axis so the first rollout sees a
    # well-defined but uninformative prefix; subsequent rollouts persist
    # the actual final window via TrainState.history_state.
    hist_len = get_history_len(policy_net)
    if hist_len > 1:
        init_history = make_constant_history(init_states, hist_len)
    else:
        init_history = None

    if replay_config is not None and getattr(replay_config, "enabled", False):
        from deqn_jax.types import make_replay_state

        replay_state = make_replay_state(replay_config.capacity, model.n_states)
    else:
        replay_state = None

    state = TrainState(
        params=policy_net,
        opt_state=opt_state,
        episode_state=init_states,
        key=key,
        step=0,
        episode=0,
        loss_weights=weights,
        reweight_state=make_reweight_state(n_equations),
        history_state=init_history,
        replay_state=replay_state,
    )

    return state, opt, kind


def make_train_step(
    model: ModelSpec,
    opt: Any,
    episode_length: int,
    mc_samples: int,
    batch_size: int,
    loss_reweight: str = "none",
    reweight_alpha: float = 0.9,
    kind: OptimizerKind = OptimizerKind.STANDARD,
    gradient_surgery: str = "none",
    grad_clip: Optional[float] = None,
    quad_nodes: Optional[Array] = None,
    quad_weights: Optional[Array] = None,
    history_len: int = 1,
    compute_loss_fn: Optional[Callable] = None,
    ss_reset_frac: float = 0.0,
    use_target_network: bool = False,
    n_epochs_per_rollout: int = 1,
    n_minibatches_per_epoch: Optional[int] = None,
    initialize_each_episode: bool = False,
    sorted_within_batch: bool = False,
    replay_cfg: Any = None,
    reset_std: Optional[Array] = None,
):
    """Build the per-episode cycle step: one JIT'd rollout + a sweep of
    JIT'd minibatch grad steps (the cycle itself is Python-level).

    Dispatches to the correct grad-step variant based on OptimizerKind.

    Args:
        model: Model specification
        opt: Selected optimizer or custom state initializer
        episode_length: Steps per episode
        mc_samples: MC samples for loss
        batch_size: Batch size
        loss_reweight: Adaptive strategy
        reweight_alpha: EMA decay
        kind: OptimizerKind determining step variant
        gradient_surgery: "none" or "pcgrad"
        grad_clip: NGD clips the scalar-loss gradient; MAO clips its update.
            STANDARD handles clipping via optax.chain.
        quad_nodes: Quadrature nodes [n_nodes, shock_dim] (None -> use MC)
        quad_weights: Quadrature weights [n_nodes] (None -> use MC)
        history_len: History window size (1=MLP, >1=LSTM/Transformer)
        compute_loss_fn: Optional custom loss function (e.g. composite loss)

    Returns:
        cycle_step ``(state, lr_scale, shock_scale) -> (state, Metrics)``
    """
    # All kinds now use the DEQN-style rollout + minibatch-sweep cycle.
    # Per outer iteration: 1 rollout (fills state_episode) + n_epochs ×
    # n_minibatches gradient updates over the full trajectory. The kind
    # determines only the per-batch grad step (standard / pcgrad / mao /
    # lbfgs / gn / ngd); the rollout + sweep wrapper is shared.
    rollout_fn = _make_rollout_fn(
        model,
        episode_length,
        history_len,
        ss_reset_frac,
        initialize_each_episode=initialize_each_episode,
        reset_std=reset_std,
    )

    factory, _ = step_variant(kind, gradient_surgery)
    grad_step = factory(
        model,
        opt,
        StepConfig(
            mc_samples=mc_samples,
            batch_size=batch_size,
            quad_nodes=quad_nodes,
            quad_weights=quad_weights,
            loss_reweight=loss_reweight,
            reweight_alpha=reweight_alpha,
            use_target_network=use_target_network,
            compute_loss_fn=compute_loss_fn,
            grad_clip=grad_clip,
        ),
    )

    replay_hook = None
    if replay_cfg is not None and getattr(replay_cfg, "enabled", False):
        from deqn_jax.training.replay import make_replay_hook

        replay_hook = make_replay_hook(model, replay_cfg)

    return _make_cycle_step(
        rollout_fn=rollout_fn,
        grad_step=grad_step,
        model=model,
        batch_size=batch_size,
        n_epochs_per_rollout=n_epochs_per_rollout,
        n_minibatches_per_epoch=n_minibatches_per_epoch,
        history_len=history_len,
        sorted_within_batch=sorted_within_batch,
        replay_hook=replay_hook,
    )


def make_config_train_step(
    config,
    model: ModelSpec,
    opt: Any,
    kind: OptimizerKind,
    *,
    history_len: int,
    quad_nodes: Optional[Array],
    quad_weights: Optional[Array],
    compute_loss_fn: Optional[Callable],
    use_target_network: bool,
):
    """``make_train_step`` with every per-run setting read from ``config``.

    The one constructor for the train step of a run: the initial step and
    the step after a mid-run optimizer switch differ only in ``opt`` and
    ``kind``.
    """
    if (
        getattr(config, "ss_reset_mode", "relative") == "ergodic_std"
        and config.ss_reset_frac > 0.0
    ):
        from deqn_jax.training.linearize import ergodic_state_std

        reset_std = ergodic_state_std(model)
    else:
        reset_std = None
    return make_train_step(
        model,
        opt,
        config.episode_length,
        config.mc_samples,
        config.batch_size,
        loss_reweight=config.loss_reweight,
        reweight_alpha=config.reweight_alpha,
        kind=kind,
        gradient_surgery=config.gradient_surgery,
        grad_clip=config.optimizer.grad_clip,
        quad_nodes=quad_nodes,
        quad_weights=quad_weights,
        history_len=history_len,
        compute_loss_fn=compute_loss_fn,
        ss_reset_frac=config.ss_reset_frac,
        use_target_network=use_target_network,
        n_epochs_per_rollout=config.n_epochs_per_rollout,
        n_minibatches_per_epoch=config.n_minibatches_per_epoch,
        initialize_each_episode=config.initialize_each_episode,
        sorted_within_batch=config.sorted_within_batch,
        replay_cfg=config.replay_buffer,
        reset_std=reset_std,
    )


def checkpoint_optimizer_config(config, episode=0):
    """Optimizer configuration active at the snapshot's episode."""
    if config.switch_optimizer and episode >= config.switch_episode:
        return switch_optimizer_config(config)
    opt_cfg = config.optimizer
    if opt_cfg.lr_schedule != "constant":
        opt_cfg = opt_cfg.model_copy(
            update={"learning_rate": 1.0, "lr_schedule": "constant"}
        )
    return opt_cfg


def build_state_from_config(
    config, *, checkpoint_episode=0, model=None, key=None, optimizer_config=None
):
    """The single config-to-template path for fresh training, resume and loading.

    Rebuild *all* static policy fields and TrainState subtrees. The checkpoint's
    episode selects the post-switch optimizer layout, including best snapshots.
    Returns ``(state, optimizer, kind, calibrated_model)``.
    """
    from deqn_jax.config import TrainConfig
    from deqn_jax.models import load_model

    if isinstance(config, dict):
        config = TrainConfig.from_dict(config)
    if model is None:
        model = calibrate_model(load_model(config.model), config)
    if key is None:
        key = jax.random.PRNGKey(config.seed)
    if optimizer_config is None:
        optimizer_config = checkpoint_optimizer_config(config, checkpoint_episode)
    state, opt, kind = create_train_state(
        model,
        key,
        hidden_sizes=config.network.hidden_sizes,
        batch_size=config.batch_size,
        loss_weights=config.loss_weights,
        n_equations=len(model.equation_names) if model.equation_names else 1,
        optimizer_config=optimizer_config,
        network_config=config.network,
        sim_batch=config.sim_batch,
        replay_config=config.replay_buffer,
        ss_reset_mode=config.ss_reset_mode,
    )
    if config.target_update_every > 0:
        state = state._replace(target_params=state.params)
    return state, opt, kind, model


def _build_initial_state(
    config,
    model: ModelSpec,
    key,
    n_equations: int,
    effective_opt_cfg,
):
    """Resume from checkpoint or build fresh state, then optionally warm-start.

    Returns ``(state, opt, kind, start_episode, total_for_schedule)``.
    ``total_for_schedule`` is the episode count to feed an LR schedule
    (config.episodes for both fresh and resume; kept here so the caller
    doesn't need to recompute it).
    """
    from deqn_jax.config import TrainConfig
    from deqn_jax.training.checkpoint_record import (
        check_resume_training_state,
        read_checkpoint_config,
    )
    from deqn_jax.training.checkpointing import load_checkpoint_state

    start_episode = 0
    total_for_schedule = config.episodes

    if config.resume:
        saved, record = read_checkpoint_config(config.resume, fallback=config)
        orig_config = TrainConfig.from_dict(saved)
        _check_resume_config(orig_config, config)
        check_resume_training_state(orig_config, record, config.resume)
        state, _, saved_opt_cfg = load_checkpoint_state(config.resume, saved, record)
        if record is not None:
            dtype = "float64" if jax.config.x64_enabled else "float32"
            if record["dtype"] != dtype:
                raise ValueError(
                    f"Cannot resume with changed precision: checkpoint dtype "
                    f"{record['dtype']}, current dtype {dtype}"
                )
        start_episode = int(state.episode)
        effective_opt_cfg = checkpoint_optimizer_config(config, start_episode)
        optimizer_changed = (
            saved_opt_cfg != effective_opt_cfg
            or orig_config.optimizer != config.optimizer
        )
        opt, kind = build_optimizer(effective_opt_cfg, n_equations)
        if optimizer_changed:
            state = state._replace(
                opt_state=opt.init(eqx.filter(state.params, eqx.is_array))
            )
        if config.verbose:
            print(f"  Resumed from {config.resume} (episode {start_episode})")
            if optimizer_changed:
                print("  Optimizer settings changed; optimizer state re-initialized")
        return state, opt, kind, start_episode, total_for_schedule

    state, opt, kind, _ = build_state_from_config(
        config, model=model, key=key, optimizer_config=effective_opt_cfg
    )

    # BK-anchored nets (linear_plus_mlp, disaster_policy_net)
    # start AT the linearized policy by construction; fitting them to a
    # CONSTANT SS policy teaches the MLP delta to cancel the linear slope.
    # Measured 2026-09-02 on the shipped disaster recipe: the warm start moved
    # rho(SS) from the 0.98699 exogenous floor to 1.14 before episode 1, and
    # every 2026-07 certification arm ran through it (the skip below used to
    # test for linear_plus_mlp only). Detect the anchor structurally.
    is_bk_anchored = hasattr(state.params, "P")
    if config.warm_start and is_bk_anchored:
        if config.verbose:
            print(
                f"  Warm start skipped: {config.network.type} starts at the "
                "linear policy by construction."
            )
    elif config.warm_start:
        _hl = get_history_len(state.params)
        if _hl > 1:
            # Sequence nets have only the constant-SS fit below; a requested
            # linearized or Dynare target would be replaced by it silently.
            requested = [
                name
                for name, value in (
                    ("warm_start_dynare", config.warm_start_dynare),
                    ("warm_start_linearize", config.warm_start_linearize),
                )
                if value
            ]
            if requested:
                raise ValueError(
                    f"{' and '.join(requested)} cannot be fitted by the "
                    f"sequence network '{config.network.type}' (history_len="
                    f"{_hl}): its warm start fits only the constant "
                    "steady-state policy. Remove the option, or use a "
                    "non-sequence network."
                )
            if model.steady_state_fn is None:
                # Same notice as warm_start_network on non-sequence nets.
                if config.verbose:
                    print("No steady_state_fn, skipping warm start")
            else:
                ss_state, ss_policy = model.steady_state_fn(model.constants)
                ws_key = jax.random.PRNGKey(0)
                noise = jax.random.uniform(
                    ws_key, (256, model.n_states), minval=-0.2, maxval=0.2
                )
                sample_states = ss_state * (1 + noise)
                sample_history = make_constant_history(sample_states, _hl)
                targets = jnp.tile(ss_policy, (256, 1))

                def _ws_loss(params):
                    pred = jax.vmap(params)(sample_history)
                    return jnp.mean((pred - targets) ** 2)

                from deqn_jax.training.warm_start import _lbfgs_minimize

                final_params, n_iters, final_loss = _lbfgs_minimize(
                    _ws_loss,
                    state.params,
                    max_iter=100,
                    tol=1e-6,
                )
                if config.verbose:
                    print(
                        f"  Warm start (sequence net, constant-SS): loss={final_loss:.2e}, iters={n_iters}"
                    )
                state = state._replace(params=final_params)
        elif config.warm_start_dynare:
            from deqn_jax.training.warm_start import warm_start_from_dynare

            state = state._replace(
                params=warm_start_from_dynare(
                    state.params,
                    model,
                    dynare_dir=config.warm_start_dynare,
                    verbose=config.verbose,
                )
            )
        else:
            from deqn_jax.training.warm_start import warm_start_network

            state = state._replace(
                params=warm_start_network(
                    state.params,
                    model,
                    verbose=config.verbose,
                    linearize=config.warm_start_linearize,
                )
            )

    if config.target_update_every > 0:
        state = state._replace(target_params=state.params)
    return state, opt, kind, start_episode, total_for_schedule


def _build_custom_loss_fn(config, model: ModelSpec, history_len: int):
    """Assemble optional loss wrappers (coverage, composite, barrier, moment).

    Lives in ``assemble.py`` (the single run-assembly module) with lazy
    imports per addon so neither core training nor ``composite_loss.py``
    imports addons when disabled.
    """
    from functools import partial

    from deqn_jax.training.loss import compute_loss

    cov_enabled = (
        getattr(config, "coverage", None) is not None and config.coverage.enabled
    )
    if cov_enabled and config.loss_type != "composite":
        from deqn_jax.training.coverage import make_coverage_loss

        if config.verbose:
            print("  Coverage sampling: base + stress + local pools")
        return make_coverage_loss(compute_loss, model, config.coverage)

    custom_loss_fn = None
    if config.loss_type == "composite":
        from deqn_jax.training.composite_loss import (
            make_composite_loss,
            prepare_composite_data,
        )
        from deqn_jax.training.linearize import linearize_model

        gate_fn = None
        if config.composite_loss.anchor_gate:
            gate_fn = getattr(model, "anchor_gate_fn", None)
            if gate_fn is None:
                raise ValueError(
                    f"composite_loss.anchor_gate=true but model "
                    f"'{model.name}' declares no anchor_gate_fn. Only models "
                    "with a known linearization-invalid region define one "
                    "(e.g. disaster's interest-rate floor)."
                )

        if config.verbose:
            print("  Building composite loss (linearize + ergodic cov)...")
        P, Q = linearize_model(model, verbose=config.verbose)

        cov_base_loss_fn = None
        if cov_enabled:
            from deqn_jax.training.coverage import make_coverage_loss

            if config.verbose:
                print(
                    "  Coverage sampling (composite base): base + stress + local pools"
                )
            cov_base_loss_fn = make_coverage_loss(compute_loss, model, config.coverage)

        comp_cfg = config.composite_loss
        comp_data = prepare_composite_data(
            model,
            P,
            Q,
            n_anchor_points=comp_cfg.n_anchor_points,
            anchor_sigma=comp_cfg.anchor_sigma,
            seed=config.seed,
            verbose=config.verbose,
            anchor_gate_fn=gate_fn,
        )
        custom_loss_fn = make_composite_loss(
            model,
            comp_data,
            anchor_weight=comp_cfg.anchor_weight,
            jac_weight=comp_cfg.jac_weight,
            jac_anchor_weight=comp_cfg.jac_anchor_weight,
            barrier_weight=comp_cfg.barrier_weight,
            newton_weight=comp_cfg.newton_weight,
            leverage_mult=comp_cfg.leverage_mult,
            aux_decay_floor=comp_cfg.aux_decay_floor,
            history_len=history_len,
            loss_choice=config.loss_choice,
            huber_delta=config.huber_delta,
            base_loss_fn=cov_base_loss_fn,
            drift_weight=comp_cfg.drift_weight,
            drift_horizon=comp_cfg.drift_horizon,
            drift_eps=comp_cfg.drift_eps,
            drift_n_probes=comp_cfg.drift_n_probes,
            drift_target=comp_cfg.drift_target,
            res_sobolev_weight=comp_cfg.res_sobolev_weight,
            res_sobolev_n_states=comp_cfg.res_sobolev_n_states,
            res_sobolev_n_dirs=comp_cfg.res_sobolev_n_dirs,
        )
        if config.verbose:
            extras = []
            if config.loss_choice != "mse":
                extras.append(
                    f"loss_choice={config.loss_choice} (δ={config.huber_delta})"
                )
            if comp_cfg.jac_anchor_weight > 0:
                extras.append(f"sobolev-anchor w={comp_cfg.jac_anchor_weight}")
            extras_str = " · ".join(extras)
            print(
                f"  Composite loss ready.{(' · ' + extras_str) if extras_str else ''}"
            )

    barrier_weight = config.barrier_weight
    if (
        barrier_weight > 0
        and custom_loss_fn is None
        and model.state_barrier_fn is not None
    ):
        custom_loss_fn = partial(
            compute_loss,
            barrier_weight=barrier_weight,
            loss_choice=config.loss_choice,
            huber_delta=config.huber_delta,
        )
        if config.verbose:
            print(f"  State barrier: weight={barrier_weight}")

    if custom_loss_fn is None and config.loss_choice != "mse":
        custom_loss_fn = partial(
            compute_loss,
            loss_choice=config.loss_choice,
            huber_delta=config.huber_delta,
        )
        if config.verbose:
            print(f"  Loss choice: {config.loss_choice} (δ={config.huber_delta})")

    if (
        getattr(config, "moment_matching", None) is not None
        and config.moment_matching.enabled
    ):
        from deqn_jax.evaluate.dynare_io import (
            deqn_policy_to_dynare,
            load_dynare_moments,
        )
        from deqn_jax.training.moment_loss import (
            _resolve_target_indices,
            make_moment_matching_wrapper,
        )

        mom_cfg = config.moment_matching
        target_moments = load_dynare_moments(mom_cfg.dynare_dir)
        aliases = {p: deqn_policy_to_dynare(p) for p in model.policy_names}
        target_idx = _resolve_target_indices(
            policy_names=list(model.policy_names),
            target_moments=target_moments,
            name_aliases=aliases,
        )
        if config.verbose:
            print(
                f"  Moment-matching aux loss: weight={mom_cfg.weight}, "
                f"matching {len(target_idx)} policies against {mom_cfg.dynare_dir}"
            )
        custom_loss_fn = make_moment_matching_wrapper(
            custom_loss_fn,
            target_idx_to_moments=target_idx,
            weight=mom_cfg.weight,
            mean_weight=mom_cfg.mean_weight,
            std_weight=mom_cfg.std_weight,
            scale_eps=mom_cfg.scale_eps,
        )

    return custom_loss_fn
