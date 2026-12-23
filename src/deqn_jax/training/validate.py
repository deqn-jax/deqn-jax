"""Pre-loop config, model, and resume validation for DEQN-JAX training.

Pure validation and calibration helpers:

- ``switch_optimizer_config`` / ``_optimizer_configs`` : optimizer config lookup
- ``_validate_optimizer_options`` / ``_validate_train_config`` : config-only
  invariants before loading the model
- ``calibrate_model`` / ``_resolve_model_for_training`` : model loading,
  calibration, and model-dependent invariants
- ``_check_resume_config`` : resume compatibility check
"""

from math import isfinite
from typing import Tuple

from deqn_jax.optimizers._step_common import step_variant
from deqn_jax.optimizers.registry import OptimizerKind, create_optimizer
from deqn_jax.training.loss import QUADRATURE_EXPECTATION_TYPES
from deqn_jax.types import ModelSpec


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


def _validate_optimizer_options(config, opt_cfg, field: str) -> None:
    """Reject options that ``opt_cfg``'s step variant declares unsupported."""
    if config.loss_weights is not None and any(
        not isfinite(w) for w in config.loss_weights
    ):
        raise ValueError("loss_weights must be finite")
    _, kind = create_optimizer(opt_cfg)
    pcgrad = config.gradient_surgery == "pcgrad"
    who = f"{field} '{opt_cfg.name}' ({kind.value} step)"
    surgery = " + gradient_surgery='pcgrad'" if pcgrad else ""
    hint = "`deqn-jax optimizers` lists each optimizer with its kind"

    if pcgrad and kind != OptimizerKind.STANDARD:
        raise ValueError(
            f"gradient_surgery='pcgrad' has no effect with {who}: PCGrad is "
            "only wired for the STANDARD grad-step variant. "
            f"Use a STANDARD optimizer ({hint}) or set gradient_surgery='none'."
        )

    _, caps = step_variant(kind, config.gradient_surgery)

    if config.loss_type == "composite" and not caps.composite:
        raise ValueError(
            f"loss_type='composite' is not supported with {who}. "
            f"Use a STANDARD optimizer or LBFGS ({hint}), or switch to loss_type='mse'."
        )

    if opt_cfg.grad_clip is not None and not caps.grad_clip:
        raise ValueError(
            f"optimizer.grad_clip is not applied on the {who} update path. "
            "Remove grad_clip or use a STANDARD optimizer (or MAO)."
        )

    ignored = []
    if (
        not caps.weights
        and config.loss_weights is not None
        and any(w != 1.0 for w in config.loss_weights)
    ):
        ignored.append("non-unit loss_weights")
    if not caps.reweighting and config.loss_reweight != "none":
        ignored.append(f"loss_reweight='{config.loss_reweight}'")
    if not caps.loss_choice and config.loss_choice != "mse":
        ignored.append(f"loss_choice='{config.loss_choice}'")
    if not caps.aux_terms and config.barrier_weight > 0:
        ignored.append("barrier_weight>0")
    if not caps.aux_terms and config.moment_matching.enabled:
        ignored.append("moment_matching.enabled")
    if ignored:
        raise ValueError(
            f"{who}{surgery} ignores these configured options on its update path: "
            f"{', '.join(ignored)}. Use a STANDARD optimizer with "
            f"gradient_surgery='none' or LBFGS ({hint}), or remove them."
        )

    if config.loss_reweight == "lr_annealing" and not caps.lr_annealing:
        raise ValueError(
            f"loss_reweight='lr_annealing' is not supported with {who}{surgery}: "
            "gradient-based balancing requires per-equation gradients. Use a "
            f"STANDARD optimizer with gradient_surgery='none' ({hint}), or "
            "switch to loss_reweight='relobralo'."
        )

    if config.coverage.enabled and not caps.coverage:
        raise ValueError(
            f"coverage.enabled requires a STANDARD optimizer; {who}{surgery} "
            f"does not backprop through coverage pools ({hint})."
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

    if config.loss_choice == "aio" and config.loss_reweight == "relobralo":
        raise ValueError(
            "loss_reweight='relobralo' is incompatible with loss_choice='aio': "
            "AiO per-equation losses can be transiently negative, breaking "
            "ReLoBRaLo's nonnegative loss-ratio balancing. Use "
            "loss_reweight='none' or loss_choice='mse'."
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
    a step without two-stage support, and a step that updates from the
    per-equation residual vector on a model with ``definition_bounds``.
    AiO also refuses two-stage models without a declaration of linearity.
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

    model = calibrate_model(model, config)

    if config.loss_choice == "aio" and model.n_shocks > 0 and config.mc_samples < 2:
        raise ValueError(
            "loss_choice='aio' needs mc_samples >= 2 for Gaussian shock groups; "
            f"got {config.mc_samples}."
        )
    if config.loss_choice == "aio" and model.combine_fn is not None:
        raise ValueError(
            "loss_choice='aio' does not support two-stage models (combine_fn set): "
            "linearity in the expectation is not declared. Use loss_choice='mse'."
        )

    for field, opt_cfg in _optimizer_configs(config):
        kind = create_optimizer(opt_cfg)[1]
        _, caps = step_variant(kind, config.gradient_surgery)
        surgery = (
            " + gradient_surgery='pcgrad'"
            if config.gradient_surgery == "pcgrad"
            else ""
        )
        if model.combine_fn is not None and not caps.two_stage:
            raise ValueError(
                f"{field} '{opt_cfg.name}' ({kind.value} step) is not supported on "
                f"two-stage model '{model.name}' (combine_fn set). "
                "Use a STANDARD optimizer, MAO, or LBFGS."
            )
        if model.definition_bounds and not caps.def_bounds:
            raise ValueError(
                f"model '{model.name}' declares definition_bounds; "
                f"{field} '{opt_cfg.name}' ({kind.value} step){surgery} does not "
                "apply definition_bounds penalties on its update path. Use a "
                "STANDARD optimizer with gradient_surgery='none' or LBFGS."
            )

    n_equations = len(model.equation_names) if model.equation_names else 1

    if config.loss_weights is not None and len(config.loss_weights) != n_equations:
        raise ValueError(
            f"loss_weights has {len(config.loss_weights)} entries but model "
            f"has {n_equations} equations"
        )

    return model, n_equations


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
