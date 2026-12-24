"""Variables for 6-generation life-cycle OLG (10-year periods): state ``(Z, k0..k5)``, policy ``(s0..s4)``, ``k >= 0``."""

import numpy as np

from deqn_jax.models.variable_spec import VariableSpec

# Number of age groups (one period ≈ 10 years -> ages 20..80).
H = 6

# Named layout. State = (Z, k0..k5); policy = saving rates (s0..s4) for the
# H-1 = 5 cohorts that still choose how much to save.
SPEC = VariableSpec(
    state_names=("Z", "k0", "k1", "k2", "k3", "k4", "k5"),
    policy_names=("s0", "s1", "s2", "s3", "s4"),
)

# Age-dependent efficient labor supply (exogenous). The last two cohorts supply
# less, standing in for retirement without modeling a government. Matches the
# notebook's ``l_cycle``.
L_CYCLE = (1.0, 1.8, 2.3, 2.5, 1.6, 1.25)

# One model period ≈ 10 years, so beta/delta/rho are the per-decade values from
# the notebook ("we adjust the parameters a bit because one period is 10 years").
CONSTANTS = {
    "alpha": 0.36,
    "beta": 0.99**10,
    "delta": 0.8,
    "rho_z": 0.9**10,
    "sigma_z": 0.10,
    "l_cycle": L_CYCLE,
}

# Sigmoid bounds on saving rates enforce c > 0 and k' >= 0; FB handles complementary slackness.
POLICY_LOWER = np.array([1e-6] * (H - 1), dtype=np.float64)
POLICY_UPPER = np.array([1.0 - 1e-6] * (H - 1), dtype=np.float64)

N_SHOCKS = 1

DESCRIPTION = (
    "6-generation life-cycle OLG with borrowing constraints "
    "(Fischer-Burmeister, two-stage loss)"
)
