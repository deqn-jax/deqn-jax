"""Steady state and init sampler for 2-country IRBC.

``A_tfp`` sets ``1 - delta + mpk = 1/beta`` at ``k_j = 1, z_j = 0``; ``mu_j = 0``
(slack since ``i_ss = delta > 0``); ``lam_ss`` solves
``sum_j (lam / tau_j)^(-1/gamma_j) = N * (A_tfp - delta)``.
"""

from typing import Dict, Tuple

import jax.numpy as jnp
from jax import Array

from deqn_jax.models.irbc.variables import N_COUNTRIES
from deqn_jax.models.variable_spec import make_init_state_fn

K_LB = 0.9
K_UB = 1.1
Z_LB = -0.05
Z_UB = 0.05


def _solve_lambda_ss(constants: Dict) -> float:
    """Solve ``sum_j (lam / tau_j)^(-1/gamma_j) = N * (A_tfp - delta)`` by damped fixed-point iteration."""
    A_tfp = constants["A_tfp"]
    delta = constants["delta"]
    gamma = [constants["gamma_0"], constants["gamma_1"]]
    tau = [constants["tau_0"], constants["tau_1"]]

    target = N_COUNTRIES * (A_tfp - delta)

    def agg_c(lam):
        return sum((lam / tau[j]) ** (-1.0 / gamma[j]) for j in range(N_COUNTRIES))

    lam = 1.0
    for _ in range(500):
        cur = agg_c(lam)
        # Scale lam to close the gap; damped update on log-lambda.
        # agg_c is strictly decreasing in lambda (marginal utility falls
        # as lambda rises), so the update is stable.
        ratio = cur / target
        lam_new = lam * (ratio**0.5)  # damped scaling
        if abs(lam_new - lam) < 1e-14:
            lam = lam_new
            break
        lam = lam_new
    return float(lam)


def steady_state(constants: Dict) -> Tuple[Array, Array]:
    """Zero-shock symmetric SS: k_j=1, z_j=0, mu_j=0.

    k_ss=1 is built into the A_tfp calibration (1 - delta + mpk = 1/beta
    at k=1).
    Returns (ss_state [4], ss_policy [5]).
    """
    lam_ss = _solve_lambda_ss(constants)

    ss_state = jnp.array([1.0, 1.0, 0.0, 0.0])  # k_0, k_1, z_0, z_1
    ss_policy = jnp.array([1.0, 1.0, lam_ss, 0.0, 0.0])  # k_0', k_1', lam, mu_0, mu_1
    return ss_state, ss_policy


INIT_SPECS = {
    "k_0": {"distribution": "uniform", "kwargs": {"minval": K_LB, "maxval": K_UB}},
    "k_1": {"distribution": "uniform", "kwargs": {"minval": K_LB, "maxval": K_UB}},
    "z_0": {"distribution": "uniform", "kwargs": {"minval": Z_LB, "maxval": Z_UB}},
    "z_1": {"distribution": "uniform", "kwargs": {"minval": Z_LB, "maxval": Z_UB}},
}

init_state = make_init_state_fn(("k_0", "k_1", "z_0", "z_1"), INIT_SPECS)
