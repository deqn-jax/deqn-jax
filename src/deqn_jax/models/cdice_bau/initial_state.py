"""2015 initial state (``tau = 0``) and constant-start batch sampler for non-stationary CDICE."""

from typing import Dict

import jax.numpy as jnp
from jax import Array

from deqn_jax.models.cdice_bau.variables import SPEC

_INITIAL_KEYS = ("k0", "MAT0", "MUO0", "MLO0", "TAT0", "TOC0")


def initial_state(constants: Dict) -> Array:
    """The 2015 state vector [n_states] (tau = 0)."""
    return jnp.array([constants[k] for k in _INITIAL_KEYS] + [0.0])


def init_state(key: Array, batch_size: int, constants: Dict) -> Array:
    """``init_state_fn``: ``batch_size`` copies of the 2015 state."""
    del key  # deterministic start
    s0 = initial_state(constants)
    return jnp.broadcast_to(s0, (batch_size, SPEC.n_states))
