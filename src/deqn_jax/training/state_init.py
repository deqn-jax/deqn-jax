"""Pre-loop construction for DEQN-JAX training.

Everything built BEFORE the per-episode loop runs, extracted from trainer.py so
the orchestrator stays readable:

- ``create_train_state`` : policy net + optimizer + initial TrainState
- ``make_train_step``    : builds the Python-level cycle step (one JIT'd
  rollout + a JIT'd per-minibatch grad step; 5 variants, chosen by
  OptimizerKind and ``gradient_surgery``)
- ``_validate_train_config`` / ``_resolve_model_for_training`` : config + model
  validation that doesn't / does depend on the loaded model
- ``_build_initial_state`` : resume-or-build-fresh + optional warm start

trainer.py re-imports these under the same names, so
``from deqn_jax.training.trainer import create_train_state`` etc. work.
"""

from typing import Any, Callable, List, Optional, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from deqn_jax.networks.factory import build_policy_net
from deqn_jax.optimizers.gauss_newton import make_grad_step_gn as _make_grad_step_gn
from deqn_jax.optimizers.lbfgs import make_grad_step_lbfgs as _make_grad_step_lbfgs
from deqn_jax.optimizers.mao import make_grad_step_mao as _make_grad_step_mao
from deqn_jax.optimizers.pcgrad import make_grad_step_pcgrad as _make_grad_step_pcgrad
from deqn_jax.optimizers.registry import OptimizerKind, create_optimizer
from deqn_jax.optimizers.standard import (
    make_grad_step_standard as _make_grad_step_standard,
)
from deqn_jax.training.cycle import make_cycle_step as _make_cycle_step
from deqn_jax.training.cycle import make_rollout_fn as _make_rollout_fn
from deqn_jax.training.episode import sample_initial_states
from deqn_jax.training.history import get_history_len, make_constant_history
from deqn_jax.training.loss import QUADRATURE_EXPECTATION_TYPES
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


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------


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
        opt: Optimizer (optax or MAOTransform)
        episode_length: Steps per episode
        mc_samples: MC samples for loss
        batch_size: Batch size
        loss_reweight: Adaptive strategy
        reweight_alpha: EMA decay
        kind: OptimizerKind determining step variant
        gradient_surgery: "none" or "pcgrad"
        grad_clip: Global norm clipping for MAO (STANDARD handles via optax.chain)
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
    # lbfgs / gn); the rollout + sweep wrapper is shared.
    rollout_fn = _make_rollout_fn(
        model,
        episode_length,
        history_len,
        ss_reset_frac,
        initialize_each_episode=initialize_each_episode,
        reset_std=reset_std,
    )

    if gradient_surgery == "pcgrad" and kind == OptimizerKind.STANDARD:
        grad_step = _make_grad_step_pcgrad(
            model,
            opt,
            mc_samples,
            quad_nodes,
            quad_weights,
            loss_reweight,
            reweight_alpha,
            use_target_network,
            compute_loss_fn,
        )
    elif kind == OptimizerKind.MAO:
        grad_step = _make_grad_step_mao(
            model,
            opt,
            mc_samples,
            quad_nodes,
            quad_weights,
            loss_reweight,
            reweight_alpha,
            use_target_network,
            compute_loss_fn,
            grad_clip,
        )
    elif kind == OptimizerKind.LBFGS:
        grad_step = _make_grad_step_lbfgs(
            model,
            opt,
            mc_samples,
            quad_nodes,
            quad_weights,
            loss_reweight,
            reweight_alpha,
            use_target_network,
            compute_loss_fn,
        )
    elif kind == OptimizerKind.GN:
        grad_step = _make_grad_step_gn(
            model,
            opt,
            mc_samples,
            batch_size,
            quad_nodes,
            quad_weights,
            loss_reweight,
            reweight_alpha,
            use_target_network,
            compute_loss_fn,
        )
    else:
        grad_step = _make_grad_step_standard(
            model,
            opt,
            mc_samples,
            quad_nodes,
            quad_weights,
            loss_reweight,
            reweight_alpha,
            use_target_network,
            compute_loss_fn,
        )

    return _make_cycle_step(
        rollout_fn=rollout_fn,
        grad_step=grad_step,
        model=model,
        batch_size=batch_size,
        n_epochs_per_rollout=n_epochs_per_rollout,
        n_minibatches_per_epoch=n_minibatches_per_epoch,
        history_len=history_len,
        sorted_within_batch=sorted_within_batch,
        replay_cfg=replay_cfg,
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


def switch_optimizer_config(config):
    """The ``OptimizerConfig`` a run switches to at ``switch_episode``.

    The configured ``optimizer`` block with ``name`` set to
    ``switch_optimizer`` and ``learning_rate`` to ``switch_lr`` (else the
    configured rate). Every other optimizer field carries over -- as the
    checkpoint loader assumes when it rebuilds a post-switch checkpoint --
    except the LR schedule, which is not applied after the switch.
    """
    from deqn_jax.config import OptimizerConfig

    return OptimizerConfig.model_validate(
        {
            **config.optimizer.model_dump(),
            "name": config.switch_optimizer,
            "learning_rate": config.switch_lr or config.optimizer.learning_rate,
            "lr_schedule": "constant",
        }
    )


def _optimizer_configs(config):
    """``(config field, OptimizerConfig)`` for every optimizer a run uses."""
    configs = [("optimizer", config.optimizer)]
    if config.switch_optimizer is not None:
        configs.append(("switch_optimizer", switch_optimizer_config(config)))
    return configs


# ---------------------------------------------------------------------------
# train_from_config setup helpers
# ---------------------------------------------------------------------------

# Step variants that update from the per-equation residual vector (MAO's
# per-equation Jacobian, the GN family's residual Jacobian) instead of the
# gradient of the configured scalar loss: anything folded only into that
# scalar -- loss weights, reweighting, ``aux_`` terms -- never reaches their
# parameter update. PCGrad surgery on a STANDARD optimizer shares this for
# everything but the composite aux stack (see ``optimizers/pcgrad.py``).
_RESIDUAL_VECTOR_KINDS = frozenset({OptimizerKind.MAO, OptimizerKind.GN})


def _drops_scalar_only_terms(kind: OptimizerKind, gradient_surgery: str) -> bool:
    """True when the step variant's update never sees ``aux_`` loss terms."""
    return kind in _RESIDUAL_VECTOR_KINDS or gradient_surgery == "pcgrad"


def _validate_optimizer_options(config, opt_cfg, field: str) -> None:
    """Reject configured options that ``opt_cfg``'s step variant would drop.

    The variant is the ``OptimizerKind`` the registry returns for the
    optimizer (``deqn-jax optimizers`` lists each name with its kind),
    together with ``config.gradient_surgery``. ``field`` names the config
    field that chose the optimizer, for the error message.
    """
    _, kind = create_optimizer(opt_cfg)
    who = f"{field} '{opt_cfg.name}' ({kind.value} step)"
    pcgrad = config.gradient_surgery == "pcgrad"
    hint = "`deqn-jax optimizers` lists each optimizer with its kind"

    # Ordered first because this is the more specific / silent-correctness
    # class of mistake. LBFGS differentiates the configured loss (the
    # `make_loss_call` closure built in optimizers/_step_common.py), so a
    # composite/custom loss genuinely reaches its gradient and line search.
    # PCGrad × composite is supported since 2026-07-07: the PCGrad step
    # projects only the per-equation core gradients and adds the exact
    # auxiliary gradient grad(total) − grad(base) unprojected.
    if config.loss_type == "composite" and kind in _RESIDUAL_VECTOR_KINDS:
        raise ValueError(
            f"loss_type='composite' is not supported with {who}. Composite "
            "auxiliary losses (anchor, Jacobian, barriers, Newton) would "
            "appear in logs but not affect parameter updates on this path. "
            "Use a STANDARD optimizer (with or without "
            f"gradient_surgery='pcgrad') or an LBFGS one ({hint}), or switch "
            "to loss_type='mse'."
        )

    # PCGrad is only wired for the STANDARD grad-step variant (the dispatch
    # in make_train_step requires kind == STANDARD); with any other optimizer
    # the setting silently does nothing. Reject unconditionally rather than
    # only when some other ignored feature happens to be configured too.
    if pcgrad and kind != OptimizerKind.STANDARD:
        raise ValueError(
            f"gradient_surgery='pcgrad' has no effect with {who}: PCGrad is "
            "only wired for the STANDARD grad-step variant, so the setting "
            f"would be silently ignored. Use a STANDARD optimizer ({hint}) or "
            "set gradient_surgery='none'."
        )

    # grad_clip is chained into the optax pipeline for STANDARD kinds and
    # forwarded to MAO; the other update paths never apply it. Reject an
    # explicitly-set value rather than silently dropping it.
    if opt_cfg.grad_clip is not None and kind not in (
        OptimizerKind.STANDARD,
        OptimizerKind.MAO,
    ):
        raise ValueError(
            f"optimizer.grad_clip is not applied on the {who} update path "
            "(clipping is chained only for STANDARD optimizers and MAO). "
            "Remove grad_clip or use a STANDARD optimizer."
        )

    # Weighting / custom-loss features on a variant whose update only sees
    # base, UNWEIGHTED MSE residuals (PCGrad differentiates the raw
    # per-equation vector; MAO passes weights=None; GN builds a raw residual
    # vector) would appear in logs/config but never affect parameter updates
    # (audit JAX-SILENT-02/03). LBFGS consumes weights=state.loss_weights,
    # runs update_reweighting, and differentiates any custom loss fn.
    if _drops_scalar_only_terms(kind, config.gradient_surgery):
        ignored = []
        if config.loss_weights is not None and len(set(config.loss_weights)) > 1:
            ignored.append("loss_weights (non-uniform)")
        if config.loss_reweight != "none":
            ignored.append(f"loss_reweight='{config.loss_reweight}'")
        if config.loss_choice != "mse":
            ignored.append(f"loss_choice='{config.loss_choice}'")
        if config.barrier_weight > 0:
            ignored.append("barrier_weight>0")
        if config.moment_matching.enabled:
            ignored.append("moment_matching.enabled")
        if ignored:
            surgery = " + gradient_surgery='pcgrad'" if pcgrad else ""
            raise ValueError(
                f"{who}{surgery} ignores these configured options on its "
                f"update path: {', '.join(ignored)}. They appear in "
                "logs/config but do NOT affect parameter updates (PCGrad, MAO "
                "and the GN family update from base, unweighted MSE "
                "residuals). Use a STANDARD optimizer with "
                f"gradient_surgery='none' or an LBFGS one ({hint}) to use "
                "these options, or remove them."
            )

    # The coverage stress/local pools are folded into the scalar total, which
    # only the plain STANDARD step differentiates.
    if config.coverage.enabled and (kind != OptimizerKind.STANDARD or pcgrad):
        raise ValueError(
            f"coverage.enabled requires a STANDARD optimizer; {who}"
            + (" + gradient_surgery='pcgrad'" if pcgrad else "")
            + " differentiates the per-equation/residual vector, so the "
            "stress/local pools (folded into the scalar total) would be "
            f"silently dropped from the gradient ({hint})."
        )


def _validate_train_config(config) -> None:
    """Validate config invariants that don't depend on the loaded model.

    Rejects
    combinations whose settings would be silently dropped from the
    gradient (optimizer, gradient surgery, composite loss, coverage,
    replay and grad_clip combinations) -- for the configured optimizer and
    for ``switch_optimizer`` alike, so a switch that would drop a setting
    fails here rather than at the switch episode -- the residual-Sobolev
    term without quadrature, and ``episode_length=1`` without
    ``initialize_each_episode``.
    """
    for field, opt_cfg in _optimizer_configs(config):
        _validate_optimizer_options(config, opt_cfg, field)

    # PCGrad×composite reconstructs the projected core from UNWEIGHTED
    # per-equation gradients at mean scale; a common non-unit weight
    # would scale the base inside grad(total)-grad(base) but not the
    # projected core, silently breaking the no-conflict equivalence
    # with the standard composite step (2026-07-10 referee finding).
    if (
        config.loss_type == "composite"
        and config.gradient_surgery == "pcgrad"
        and config.loss_weights is not None
        and any(w != 1.0 for w in config.loss_weights)
    ):
        raise ValueError(
            "gradient_surgery='pcgrad' with loss_type='composite' "
            "requires unit loss_weights (or none): the surgery path "
            "reconstructs the core gradient unweighted, so non-unit "
            "weights would be silently inconsistent between the core "
            "and auxiliary terms."
        )

    # Top-level barrier_weight is consumed by the bare-MSE loss builder only;
    # under loss_type='composite' the composite loss is built first and the
    # top-level knob is never forwarded (composite has its own, DIFFERENT
    # composite_loss.barrier_weight knob for the model aux hook). Reject
    # instead of silently dropping it.
    if config.loss_type == "composite" and config.barrier_weight > 0:
        raise ValueError(
            "barrier_weight>0 is silently ignored under loss_type='composite' "
            "(the composite loss never forwards the top-level knob). Use "
            "composite_loss.barrier_weight for the composite aux hook, or "
            "loss_type='mse' for the state-barrier penalty."
        )

    if config.coverage.enabled:
        # coverage × composite COMPOSES since 2026-07-06: the composite
        # loss's base residual term becomes the coverage mixture
        # (composite ∘ coverage in _build_custom_loss_fn); anchor/jac
        # terms are added once on top. The v1 mutual exclusion is gone.
        if config.loss_type != "composite" and (
            config.barrier_weight > 0 or config.loss_choice != "mse"
        ):
            # Under loss_type='mse' the coverage wrapper replaces the
            # partial() that would thread these through; under composite
            # they thread through make_composite_loss (barrier_weight>0 is
            # separately rejected for composite above).
            raise ValueError(
                "coverage.enabled wraps plain MSE compute_loss when "
                "loss_type='mse'; disable barrier_weight / loss_choice!='mse' "
                "(they would be silently dropped on the coverage path)."
            )
        if config.moment_matching.enabled:
            raise ValueError(
                "coverage.enabled with moment_matching.enabled is untested; "
                "disable one."
            )
        if config.network.history_len > 1:
            raise NotImplementedError(
                "coverage.enabled is v1-only-MLP. Sequence networks "
                "(network.history_len > 1) train on [batch, H, n_states] "
                "history windows, but the stress/local pools are flat "
                "[n, n_states] states -- pool construction for windows is a "
                "follow-up. Disable coverage or use an MLP."
            )
        if config.replay_buffer.enabled:
            raise ValueError(
                "coverage.enabled is incompatible with replay_buffer.enabled "
                "in v1: the buffer concatenates old-policy states into the "
                "batch, muddying the base-pool semantics of the coverage "
                "mixture. Disable one."
            )

    if (
        config.loss_type == "composite"
        and config.composite_loss.res_sobolev_weight > 0
        and config.expectation_type not in QUADRATURE_EXPECTATION_TYPES
    ):
        raise ValueError(
            "composite_loss.res_sobolev_weight > 0 requires quadrature "
            "expectations in v1 (the residual-Sobolev term rebuilds the "
            "per-state expected residual from quadrature nodes). Set "
            "expectation_type: gauss_hermite or monomial."
        )

    if config.episode_length == 1 and not config.initialize_each_episode:
        raise ValueError(
            "episode_length=1 requires initialize_each_episode=True. "
            "With T=1 and no re-initialization the cycle re-seeds from "
            "trajectory[-1] = s_0 and the state never advances between "
            "cycles; training collapses to a single-state regression. "
            "If you want fresh uniform-from-init draws each cycle, set "
            "initialize_each_episode: true. If you want rollout-based "
            "training, use episode_length > 1."
        )

    if config.replay_buffer.enabled:
        # Sequence networks deferred to v2 (see replay.py module docstring).
        if config.network.history_len > 1:
            raise NotImplementedError(
                "replay_buffer.enabled=true is v1-only-MLP. Sequence networks "
                "(network.history_len > 1) need a [capacity, H, n_states] "
                "buffer shape — follow-up. Disable replay or use an MLP."
            )
        if config.sorted_within_batch:
            raise ValueError(
                "replay_buffer.enabled=true is incompatible with "
                "sorted_within_batch=true: buffer rows break the trajectory-"
                "contiguous-chunk semantics that sorted_within_batch relies "
                "on. Disable one."
            )

    if config.ss_reset_mode == "ergodic_std":
        if config.initialize_each_episode:
            raise ValueError(
                "ss_reset_mode='ergodic_std' is incompatible with "
                "initialize_each_episode=true: every rollout redraws the whole "
                "batch from init_state_fn, so ergodic_std resets are discarded. "
                "Disable initialize_each_episode or use ss_reset_mode='relative'."
            )
        if config.network.history_len > 1:
            raise ValueError(
                "ss_reset_mode='ergodic_std' is incompatible with "
                "network.history_len > 1: steady-state resets jump the current "
                "state without resetting the sequence history window. Use a "
                "history_len=1 network or ss_reset_mode='relative'."
            )


def calibrate_model(model: ModelSpec, config) -> ModelSpec:
    """Apply a run's calibration to the registered model.

    ``config.constants`` overrides the model's constants, then the model's
    ``setup_fn`` adapts it to the run (the disaster model swaps in the risky
    steady state). Shared by training and ``load_policy_from_checkpoint``:
    whatever is built from the model at construction time and kept outside
    the parameter tree (the disaster network's anchors) comes from this
    model, so a loader that skipped it would rebuild another policy.
    ``config`` is a TrainConfig or any object with the saved run's fields.
    """
    constants = getattr(config, "constants", None)
    if constants:
        from deqn_jax.config.io import _check_unknown_keys

        _check_unknown_keys(
            set(constants), set(model.constants), f"{model.name}.constants"
        )
        # Surface exactly which calibration constants change (old -> new). A
        # silent override here shifts the analytical SS / warm-start anchor and
        # was a source of the historical Brock-Mirman "SS mismatch" confusion
        # (audit bm-ss-02).
        prev = {k: model.constants.get(k) for k in constants}
        model = model._replace(constants={**model.constants, **constants})
        if getattr(config, "verbose", False):
            changes = ", ".join(
                f"{k}: {prev[k]} -> {v}" for k, v in dict(constants).items()
            )
            print(f"  Constants override ({model.name}): {changes}")

    if model.setup_fn is not None:
        model = model.setup_fn(model, config)
    return model


def _resolve_model_for_training(config) -> Tuple[ModelSpec, int]:
    """Load the model, validate sizes, apply constants override and setup_fn.

    Returns ``(model, n_equations)``. Done as one helper because the
    validation steps depend on the loaded model and we want to apply
    all model-side adaptations (constants override, setup_fn) before
    computing ``n_equations``. Also rejects the optimizer combinations
    (configured and ``switch_optimizer``) that the loaded model makes lossy:
    a GN-family step on a two-stage model, and a step that updates from the
    per-equation residual vector on a model with ``definition_bounds``.
    """
    from deqn_jax.models import load_model

    model = load_model(config.model)

    sim_batch_eff = (
        config.sim_batch if config.sim_batch is not None else config.batch_size
    )
    trajectory_pool = config.episode_length * sim_batch_eff
    if trajectory_pool < config.batch_size:
        raise ValueError(
            f"Trajectory pool (episode_length * sim_batch = "
            f"{config.episode_length} * {sim_batch_eff} = {trajectory_pool}) "
            f"is smaller than batch_size ({config.batch_size}). The minibatch "
            f"sweep would either draw partial batches or reuse samples. "
            f"Increase episode_length or sim_batch, or decrease batch_size."
        )

    if config.shock_mask is not None and len(config.shock_mask) != model.n_shocks:
        raise ValueError(
            f"shock_mask length ({len(config.shock_mask)}) must equal the "
            f"model's n_shocks ({model.n_shocks}). model={model.name} has "
            f"shock_names={model.shock_names!r}."
        )

    if config.coverage.enabled:
        unknown = (
            set(config.coverage.stress_ranges) | set(config.coverage.repair_ranges)
        ) - set(model.state_names)
        if unknown:
            raise ValueError(
                f"coverage.stress_ranges/repair_ranges names {sorted(unknown)} are "
                f"not in model.state_names {model.state_names!r} (model={model.name})."
            )

    if config.loss_type == "composite" and config.composite_loss.res_sobolev_weight > 0:
        if model.combine_fn is not None:
            raise ValueError(
                "composite_loss.res_sobolev_weight > 0 is v1-single-stage: "
                f"model '{model.name}' declares inside_fn/combine_fn (two-stage "
                "E[fb] vs fb(E) path), which the residual-Sobolev term bypasses."
            )
        if getattr(model, "transition_matrix", None) is not None:
            raise ValueError(
                "composite_loss.res_sobolev_weight > 0 does not support "
                "discrete-chain shock models in v1 (Gaussian quadrature only)."
            )

    # GN-family optimizers build their residual vector from equations_fn
    # averaged over shocks, ignoring a model's two-stage inside_fn/combine_fn
    # hooks — on a two-stage model they would minimize the biased E[f(r)]
    # objective (the exact bias the two-stage path exists to remove) while
    # LOGGING the correct f(E[r]) loss. Reject rather than silently training
    # the wrong objective. MAO/LBFGS differentiate compute_loss (which takes
    # the two-stage path) and are fine.
    for field, opt_cfg in _optimizer_configs(config):
        if (
            create_optimizer(opt_cfg)[1] == OptimizerKind.GN
            and model.combine_fn is not None
        ):
            raise ValueError(
                f"{field} '{opt_cfg.name}' (gn step) is not supported on "
                f"two-stage model '{model.name}' (combine_fn set): the GN "
                "residual vector uses equations_fn averaged over shocks, which "
                "optimizes the biased E[f(r)] objective while the logged loss "
                "is the correct f(E[r]). Use a STANDARD optimizer, MAO, or LBFGS."
            )

    model = calibrate_model(model, config)

    # Declarative definition_bounds add their soft penalty to the scalar loss
    # as the ``aux_definition_bounds`` term (training/loss.py). Variants that
    # update from the per-equation residual vector never see it: the penalty
    # would be logged but would not move the policy. (state_bounds penalize
    # the sampled states, which carry no parameter gradient on any variant.)
    if model.definition_bounds:
        for field, opt_cfg in _optimizer_configs(config):
            kind = create_optimizer(opt_cfg)[1]
            if _drops_scalar_only_terms(kind, config.gradient_surgery):
                surgery = (
                    " + gradient_surgery='pcgrad'"
                    if config.gradient_surgery == "pcgrad"
                    else ""
                )
                raise ValueError(
                    f"model '{model.name}' declares definition_bounds, whose "
                    "penalty enters the scalar loss as an aux_ term; "
                    f"{field} '{opt_cfg.name}' ({kind.value} step){surgery} "
                    "updates from the per-equation residual vector, so the "
                    "penalty would be logged but never reach the update. Use a "
                    "STANDARD optimizer with gradient_surgery='none' or an "
                    "LBFGS one (`deqn-jax optimizers` lists each optimizer with "
                    "its kind)."
                )

    n_equations = len(model.equation_names) if model.equation_names else 1

    if config.loss_weights is not None and len(config.loss_weights) != n_equations:
        raise ValueError(
            f"loss_weights has {len(config.loss_weights)} entries but model "
            f"has {n_equations} equations"
        )

    return model, n_equations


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


def _check_resume_config(saved, requested):
    """Reject changes that would be silently discarded by deserializing state."""
    allowed = {
        "episodes",
        "optimizer",
        "switch_optimizer",
        "switch_episode",
        "switch_lr",
        "resume",
        "checkpoint_dir",
        "checkpoint_every",
        "max_checkpoints",
        "save_best_checkpoint",
        "tensorboard_dir",
        "wandb_project",
        "log_every",
        "verbose",
    }

    def changed(a, b, prefix=""):
        result = []
        for name in a.keys() | b.keys():
            field = f"{prefix}.{name}" if prefix else name
            if not prefix and name in allowed:
                continue
            if isinstance(a.get(name), dict) and isinstance(b.get(name), dict):
                result.extend(changed(a[name], b[name], field))
            elif a.get(name) != b.get(name):
                result.append(field)
        return result

    differences = changed(
        saved.model_dump(mode="json"), requested.model_dump(mode="json")
    )
    if differences:
        raise ValueError(
            "Cannot resume with changed settings that would be ignored or change "
            "the saved policy/state: " + ", ".join(sorted(differences))
        )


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
    from deqn_jax.training.checkpoint_record import read_checkpoint_config
    from deqn_jax.training.checkpointing import load_checkpoint_state

    start_episode = 0
    total_for_schedule = config.episodes

    if config.resume:
        saved, record = read_checkpoint_config(config.resume, fallback=config)
        orig_config = TrainConfig.from_dict(saved)
        _check_resume_config(orig_config, config)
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
