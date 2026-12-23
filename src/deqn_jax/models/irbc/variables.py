"""Variables and calibration for 2-country IRBC (heterogeneous CRRA ``gamma_0=0.25, gamma_1=1.0``).

States ``(k_0, k_1, z_0, z_1)``; policies ``(k_0_next, k_1_next, lam, mu_0, mu_1)``
(all positive via softplus); 3 Gaussian shocks ``(eps_0, eps_1, eps_agg)``.
"""

import numpy as np

from deqn_jax.models.variable_spec import VariableSpec

N_COUNTRIES = 2


SPEC = VariableSpec(
    state_names=("k_0", "k_1", "z_0", "z_1"),
    policy_names=("k_0_next", "k_1_next", "lam", "mu_0", "mu_1"),
)

CONSTANTS = {
    # Preferences / technology (symmetric).
    "beta": 0.99,
    "delta": 0.01,  # intentionally low; Simon's IRBC uses 0.01 for simplicity
    "zeta": 0.36,  # capital share in Cobb-Douglas
    "kappa": 0.5,  # quadratic capital-adjustment-cost coefficient
    "rho_z": 0.95,  # TFP autocorrelation
    "sigma_eps": 0.01,  # std of both country-specific and aggregate innovations
    "A_tfp": 0.055836,  # TFP scale: 1 - delta + mpk = 1/beta at k=1
    "gamma_0": 0.25,
    "gamma_1": 1.0,
    "tau_0": 0.5,
    "tau_1": 0.5,
    "fb_eps": 1.0e-8,  # FB sqrt smoothing (zero at mu * i = fb_eps / 2)
}

# All policy outputs strictly positive via softplus (upper=inf).
POLICY_LOWER = np.full(5, 1e-6, dtype=np.float64)
POLICY_UPPER = np.full(5, np.inf, dtype=np.float64)

N_SHOCKS = 3  # eps_0, eps_1, eps_agg

DESCRIPTION = "2-country International RBC with irreversibility (Fischer-Burmeister)"
