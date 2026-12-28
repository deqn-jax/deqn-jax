"""CMR-style NK-DSGE with financial frictions (13 states, 11 policies, 11 equations).

3 of 14 unknowns are eliminated inside ``definitions()``: marginal cost ``s``
and leverage ``L`` in closed form, default threshold ``omega_bar`` by
projected Newton.
"""

import warnings

from deqn_jax.models.disaster.composite_aux import (
    composite_aux,
    composite_aux_constants,
)
from deqn_jax.models.disaster.diagnostics import scalar_diagnostics
from deqn_jax.models.disaster.dynamics import clip_state, compute_state_barrier, step
from deqn_jax.models.disaster.equations import (
    EQUATION_NAMES,
    anchor_gate,
    definitions,
    equations,
)
from deqn_jax.models.disaster.steady_state import (
    TARGET_NAMES,
    consistent_targets,
    init_state,
    steady_state,
)
from deqn_jax.models.disaster.variables import (
    CONSTANTS,
    N_SHOCKS,
    POLICY_LOWER,
    POLICY_UPPER,
    SPEC,
)
from deqn_jax.types import ModelSpec


def _setup(model: ModelSpec, config) -> ModelSpec:
    """Calibration hook: re-derive Taylor targets ``(R_ss, y_ss)`` when constants change without explicit targets, and anchor the model at ``risky_anchor`` when ``p_disaster > 0`` and ``use_risky_steady_state`` is True."""
    overrides = getattr(config, "constants", None) or {}
    set_targets = [name for name in TARGET_NAMES if name in overrides]
    if len(set_targets) == 1:
        other = [name for name in TARGET_NAMES if name not in overrides][0]
        warnings.warn(
            f"Run overrides {set_targets[0]} without setting {other}; "
            f"{other} stays at the shipped value ({model.constants[other]}).",
            UserWarning,
            stacklevel=2,
        )
    if overrides and not set_targets:
        targets = consistent_targets(model.constants)
        model = model._replace(constants={**model.constants, **targets})
        if getattr(config, "verbose", False):
            print(
                f"  Taylor targets from the steady state: "
                f"R_ss={targets['R_ss']:.7f}, y_ss={targets['y_ss']:.6f}"
            )

    # A model calibrated before may still carry another run's risky anchor.
    if model.anchor_slope_fn is not None:
        model = model._replace(steady_state_fn=steady_state, anchor_slope_fn=None)

    p = float(model.constants.get("p_disaster", 0.0))
    if p <= 0.0:
        return model

    use_risky = getattr(config, "use_risky_steady_state", True)
    if use_risky:
        from deqn_jax.models.disaster.risky_anchor import risky_anchor

        mask = tuple(getattr(config, "shock_mask", None) or ())
        if getattr(config, "verbose", False):
            print(f"  Anchor: risky steady state (p_disaster={p:.4f})")
        return model._replace(
            steady_state_fn=lambda c: risky_anchor(c, mask)[:2],
            anchor_slope_fn=lambda c: risky_anchor(c, mask)[2],
        )
    if getattr(config, "verbose", False):
        print(
            f"  Anchor: DETERMINISTIC SS forced "
            f"(use_risky_steady_state=False, p_disaster={p:.4f})"
        )
    return model


MODEL = ModelSpec(
    name="disaster",
    n_states=SPEC.n_states,
    n_policies=SPEC.n_policies,
    n_shocks=N_SHOCKS,
    state_names=SPEC.state_names,
    policy_names=SPEC.policy_names,
    equation_names=EQUATION_NAMES,
    constants=CONSTANTS,
    equations_fn=equations,
    step_fn=step,
    steady_state_fn=steady_state,
    init_state_fn=init_state,
    definitions_fn=definitions,
    policy_lower=POLICY_LOWER,
    policy_upper=POLICY_UPPER,
    default_output_links=None,
    clip_state_fn=clip_state,
    state_barrier_fn=compute_state_barrier,
    shock_names=("eps", "mu_ups", "mu_z", "g", "m_p"),
    setup_fn=_setup,
    scalar_diagnostics_fn=scalar_diagnostics,
    composite_aux_fn=composite_aux,
    composite_aux_constants_fn=composite_aux_constants,
    anchor_gate_fn=anchor_gate,
)
