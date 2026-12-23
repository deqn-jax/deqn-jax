"""Variables for ``brock_mirman_autodiff`` (re-exported from ``brock_mirman``)."""

from deqn_jax.models.brock_mirman.variables import (  # noqa: F401
    CONSTANTS,
    N_SHOCKS,
    POLICY_LOWER,
    POLICY_UPPER,
    SPEC,
)

DESCRIPTION = "Brock-Mirman with Euler synthesized from Pi via jax.grad (autodiff POC)"
