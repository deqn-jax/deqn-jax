"""Steady state computation for Aiyagari model."""

from typing import Dict, Tuple

import jax
import jax.numpy as jnp
from jax import Array


def steady_state(constants: Dict) -> Tuple[Array, Array]:
    """Reference point ``(K_agg, a=0)`` with capital-stabilizing ``c_share = (r*K + w) / ((1+r)*K + w)`` (not a solved SS, since ``beta*(1+r) < 1``)."""
    r = constants["r_ss"]
    w = constants["w_ss"]
    K = constants["K_agg"]

    k_ss = K
    a_ss = 0.0

    coh_ss = (1 + r) * K + w
    c_share_ss = (r * K + w) / coh_ss

    return jnp.array([k_ss, a_ss]), jnp.array([c_share_ss])


def init_state(key: Array, batch_size: int, constants: Dict) -> Array:
    """Sample initial states around the aggregate capital level.

    k sampled log-normally around K_agg, a from unconditional AR(1).
    """
    K = constants["K_agg"]
    sigma_a = constants["sigma_a"]
    k_min = constants["k_min"]
    k_max = constants["k_max"]

    k_key, a_key = jax.random.split(key)

    # Log-normal around K with moderate spread
    k_init = K * jnp.exp(0.5 * jax.random.normal(k_key, (batch_size,)))
    k_init = jnp.clip(k_init, k_min + 0.01, k_max)

    # Unconditional distribution of a
    a_init = jax.random.normal(a_key, (batch_size,)) * sigma_a

    return jnp.stack([k_init, a_init], axis=1)
