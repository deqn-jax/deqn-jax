"""Build policy/state templates, optimizers, loss wrappers and Python train cycles."""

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
from deqn_jax.training.episode import RolloutBound, sample_initial_states
from deqn_jax.training.history import get_history_len, make_constant_history
from deqn_jax.training.validate import (
    _check_resume_config,
    calibrate_model,
    switch_optimizer_config,
)
from deqn_jax.types import ModelSpec, TrainState, make_reweight_state


def build_optimizer(optimizer_config, n_equations: int) -> Tuple[Any, OptimizerKind]:
    """Build the optimizer, sizing MAO to n_equations before initializing its state."""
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
    """Build a policy, optimizer and TrainState; return (state, optimizer, kind).

    optimizer_config overrides the individual optimizer settings; network_config
    overrides hidden_sizes. sim_batch (else batch_size) sets the rollout count.
    Relative seeding uses the model sampler/fallback; ergodic_std uses
    SS + U[-1, 1] * linearized_std. Enabled replay gets a fixed-shape buffer.
    """
    key, net_key, state_key = jax.random.split(key, 3)

    policy_net = build_policy_net(model, net_key, hidden_sizes, network_config)

    if optimizer_config is None:
        from deqn_jax.config import OptimizerConfig

        optimizer_config = OptimizerConfig(
            name=optimizer,
            learning_rate=learning_rate,
            grad_clip=grad_clip,
        )
    opt, kind = build_optimizer(optimizer_config, n_equations)
    opt_state = opt.init(eqx.filter(policy_net, eqx.is_array))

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

    if loss_weights is not None:
        weights = jnp.array(loss_weights)
    else:
        weights = jnp.ones(n_equations)

    # Seed a constant history only initially; later rollouts carry final_history.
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
    rollout_bound: Optional[RolloutBound] = None,
):
    """Compose one JIT rollout with JIT minibatch updates in a Python cycle.

    Dispatch by OptimizerKind and gradient_surgery. STANDARD clipping belongs
    to the supplied optimizer; MAO clips per-equation gradients before moments,
    NGD the scalar gradient before its metric solve. Quadrature arrays have
    shapes [nodes, shock_dim] and [nodes]; None selects MC on chain-free models.
    Returns (state, lr_scale, shock_scale) -> (state, Metrics).
    """
    rollout_fn = _make_rollout_fn(
        model,
        episode_length,
        history_len,
        ss_reset_frac,
        initialize_each_episode=initialize_each_episode,
        reset_std=reset_std,
        rollout_bound=rollout_bound,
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
        rollout_bound=rollout_bound,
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
    """Build the initial or post-switch cycle from the same run settings."""
    ergodic_reset = (
        getattr(config, "ss_reset_mode", "relative") == "ergodic_std"
        and config.ss_reset_frac > 0.0
    )
    max_sigma = getattr(config, "rollout_max_sigma", None)
    reset_std = rollout_bound = None
    if ergodic_reset or max_sigma is not None:
        from deqn_jax.training.linearize import ergodic_state_std

        std = ergodic_state_std(model)
        if ergodic_reset:
            reset_std = std
        if max_sigma is not None:
            assert model.steady_state_fn is not None  # Checked by ergodic_state_std.
            center, _ = model.steady_state_fn(model.constants)
            if not bool(jnp.all(jnp.isfinite(center))):
                raise ValueError("rollout_max_sigma requires a finite steady state")
            rollout_bound = RolloutBound(max_sigma, center, std)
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
        rollout_bound=rollout_bound,
    )


def checkpoint_optimizer_config(config, episode=0):
    """Select the snapshot episode's optimizer; scheduled training uses base LR 1."""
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
    """Rebuild static policy fields and all state subtrees for training or loading.

    The checkpoint episode selects the post-switch optimizer layout. Returns
    (state, optimizer, kind, calibrated_model). An explicit model is used as-is.
    """
    from deqn_jax.config import TrainConfig
    from deqn_jax.models import load_model

    if isinstance(config, dict):
        config = TrainConfig.from_dict(config)
    if config.switch_optimizer and config.switch_episode == 0:
        raise ValueError("switch_episode must be at least 1 (the first episode)")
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
    """Resume a verified snapshot or initialize and optionally warm-start.

    Returns (state, optimizer, kind, start_episode, config.episodes).
    Changed optimizer settings reinitialize optimizer state; resume skips warm start.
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

    # A constant-SS fit would teach the residual MLP to cancel the BK slope.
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
            # Reject targets that the sequence warm start cannot fit.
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
    """Build enabled wrappers lazily; composite adds auxiliaries once over coverage.

    Standalone coverage returns immediately; validation rejects combinations
    whose barrier, moment or loss-choice settings would otherwise be dropped.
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
            return_weight=comp_cfg.return_weight,
            return_horizon=comp_cfg.return_horizon,
            return_n_probes=comp_cfg.return_n_probes,
            return_sigma=comp_cfg.return_sigma,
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
