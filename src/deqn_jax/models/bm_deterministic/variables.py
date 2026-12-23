"""Variables and calibration for deterministic Brock-Mirman (``alpha=0.36, beta=0.99, delta=1, gamma=1``)."""

import numpy as np

from deqn_jax.models.variable_spec import VariableSpec

SPEC = VariableSpec(
    state_names=("k",),
    policy_names=("sav_rate",),
)

CONSTANTS = {
    "alpha": 0.36,
    "beta": 0.99,
    "gamma": 1.0,
    "delta": 1.0,
}

POLICY_LOWER = np.array([1e-6], dtype=np.float64)
POLICY_UPPER = np.array([1.0 - 1e-6], dtype=np.float64)

N_SHOCKS = 0
K_LB = 0.10
K_UB = 1.00

DESCRIPTION = "Deterministic Brock-Mirman (s* = alpha*beta closed form)"
