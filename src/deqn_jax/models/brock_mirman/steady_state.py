"""Steady state and uniform init sampler for stochastic Brock-Mirman.

Deterministic SS (``z = 0``): ``k_ss = ((1/beta - 1 + delta) / alpha) ** (1/(alpha - 1))``,
``sav_ss = delta * k_ss / y_ss`` (``k_ss = 6.36684``, ``sav_ss = 0.32697`` at default constants).
Init draws ``k ~ U[K_LB, K_UB]`` and ``z ~ U[ln(Z_LEVEL_LB), ln(Z_LEVEL_UB)]``.
"""

import math
from typing import Dict, Tuple

import jax.numpy as jnp
from jax import Array

from deqn_jax.models.variable_spec import make_init_state_fn

K_LB = 0.9
K_UB = 12.0
Z_LEVEL_LB = 0.7
Z_LEVEL_UB = 1.3
Z_LB = math.log(Z_LEVEL_LB)
Z_UB = math.log(Z_LEVEL_UB)


def steady_state(constants: Dict) -> Tuple[Array, Array]:
    alpha = constants["alpha"]
    beta = constants["beta"]
    delta = constants["delta"]

    k_ss = ((1.0 / beta - 1.0 + delta) / alpha) ** (1.0 / (alpha - 1.0))
    z_ss = 0.0

    y_ss = k_ss**alpha
    s_ss = delta * k_ss
    sav_rate_ss = s_ss / y_ss

    return jnp.array([k_ss, z_ss]), jnp.array([sav_rate_ss])


INIT_SPECS = {
    "k": {"distribution": "uniform", "kwargs": {"minval": K_LB, "maxval": K_UB}},
    "z": {"distribution": "uniform", "kwargs": {"minval": Z_LB, "maxval": Z_UB}},
}

init_state = make_init_state_fn(("k", "z"), INIT_SPECS)
