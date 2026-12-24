"""Steady state ``K_ss = ((1/beta - 1 + delta) / alpha) ** (1/(alpha - 1))`` and ``U[K_LB, K_UB]`` sampler."""

from typing import Dict, Tuple

import jax.numpy as jnp
from jax import Array

from deqn_jax.models.bm_deterministic.variables import K_LB, K_UB
from deqn_jax.models.variable_spec import make_init_state_fn


def steady_state(constants: Dict) -> Tuple[Array, Array]:
    alpha = constants["alpha"]
    beta = constants["beta"]
    delta = constants["delta"]

    k_ss = ((1.0 / beta - 1.0 + delta) / alpha) ** (1.0 / (alpha - 1.0))

    y_ss = k_ss**alpha
    sav_rate_ss = delta * k_ss / y_ss  # equal to alpha*beta when delta=1

    return jnp.array([k_ss]), jnp.array([sav_rate_ss])


INIT_SPECS = {
    "k": {"distribution": "uniform", "kwargs": {"minval": K_LB, "maxval": K_UB}},
}

init_state = make_init_state_fn(("k",), INIT_SPECS)
