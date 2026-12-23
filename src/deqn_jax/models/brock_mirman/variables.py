"""Variable specification and constants for Brock-Mirman model."""

import numpy as np

from deqn_jax.models.variable_spec import VariableSpec

SPEC = VariableSpec(
    state_names=("k", "z"),
    policy_names=("sav_rate",),
)

CONSTANTS = {
    "alpha": 0.36,  # Capital share
    "beta": 0.99,  # Discount factor
    "gamma": 1.0,  # Risk aversion (CRRA; gamma=1 is log utility)
    "delta": 0.1,  # Depreciation rate
    "rho_z": 0.9,  # TFP persistence (AR(1) on log TFP)
    "sigma_z": 0.04,  # TFP shock std
}

POLICY_LOWER = np.array([1e-6], dtype=np.float64)
POLICY_UPPER = np.array([1 - 1e-6], dtype=np.float64)

N_SHOCKS = 1

DESCRIPTION = "Brock-Mirman (1972) optimal growth model"
