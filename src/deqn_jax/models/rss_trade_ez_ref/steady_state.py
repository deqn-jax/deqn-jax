"""Init sampler for RSS trade DSGE (``steady_state_fn=None``): jittered ``K_SS_REFERENCE``, ``A = tau = 0``, ``sigma_tau = bar_sigma_tau``, converged scaffolding."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from deqn_jax.models.rss_trade_ez_ref.variables import K_SS_REFERENCE, Layout


def make_init_state(layout: Layout, k_center=K_SS_REFERENCE, jitter: float = 0.1):
    n = layout.n
    k_center = jnp.asarray(k_center[:n], dtype=jnp.float32)

    def init_state(key: Array, batch_size: int, constants) -> Array:
        bar_sigma = jnp.asarray(constants["bar_sigma_tau"]).reshape(-1)
        s = jnp.zeros((batch_size, layout.n_states))
        u = jax.random.uniform(key, (batch_size, n), minval=-jitter, maxval=jitter)
        s = s.at[:, layout.K].set(k_center[None, :] * jnp.exp(u))
        s = s.at[:, layout.sigma_tau.reshape(-1)].set(bar_sigma[None, :])
        s = s.at[:, layout.homo].set(1.0)
        s = s.at[:, layout.homo_1].set(1.0)
        s = s.at[:, layout.A_min].set(1.0)
        s = s.at[:, layout.U_store].set(1.0)
        s = s.at[:, layout.a_mask].set(0.0)
        return s

    return init_state
