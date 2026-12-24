"""Variables for ``bm_labor_autodiff`` (re-exported from ``bm_labor``)."""

from deqn_jax.models.bm_labor.variables import (  # noqa: F401
    CONSTANTS,
    N_SHOCKS,
    POLICY_LOWER,
    POLICY_UPPER,
    SPEC,
)

DESCRIPTION = (
    "Brock-Mirman with labor, both FOCs from Pi via jax.grad (multi-policy autodiff)"
)
