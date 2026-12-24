"""State transitions for Disaster (NK-DSGE) model."""

from typing import Dict

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from deqn_jax.models.disaster.equations import definitions
from deqn_jax.models.disaster.variables import SPEC


def step(
    state: Array, policy: Array, shock: Array, constants: Dict, d_disaster: float = 0.0
) -> Array:
    """State transition ``[batch, 13]``; ``d_disaster=1`` scales next capital by ``exp(-theta_disaster)``."""
    st = SPEC.unpack_state(state)
    p = SPEC.unpack_policy(policy)
    defs = definitions(state, policy, constants)
    c = constants

    eps_shock, mu_ups_shock, mu_z_shock, g_shock, mp_shock = (
        shock[:, 0],
        shock[:, 1],
        shock[:, 2],
        shock[:, 3],
        shock[:, 4],
    )

    safe_log = lambda x: jnp.log(jnp.maximum(x, 1e-8))

    eps_next = jnp.exp(c["rho_eps"] * safe_log(st.eps) + c["sigma_eps"] * eps_shock)
    mu_ups_next = jnp.exp(
        c["rho_mu_ups"] * safe_log(st.mu_ups) + c["sigma_mu_ups"] * mu_ups_shock
    )
    mu_z_next = jnp.exp(
        c["rho_mu_z"] * safe_log(st.mu_z)
        + (1 - c["rho_mu_z"]) * safe_log(c["mu_z_ss"])
        + c["sigma_mu_z"] * mu_z_shock
    )
    g_next = jnp.exp(
        c["rho_g"] * safe_log(st.g)
        + (1 - c["rho_g"]) * safe_log(c["g_ss"])
        + c["sigma_g"] * g_shock
    )
    m_p_next = c["sigma_mp"] * mp_shock

    theta = c.get("theta_disaster", 0.0)
    k_factor = jnp.exp(-theta * d_disaster)
    k_next = defs["k"] * k_factor

    next_state = jnp.stack(
        [
            p.pi,
            k_next,
            defs["c"],
            p.q,
            p.i,
            defs["R"],
            p.w_tilda,
            defs["L"],
            eps_next,
            mu_ups_next,
            g_next,
            mu_z_next,
            m_p_next,
        ],
        axis=1,
    )

    return soft_clip_state(next_state)


# Eval/IRF hard-clip box and training barrier box (NumPy float64).
# Order: pi, k, c, q, i, R, w_tilda, L, eps, mu_ups, g, mu_z, m_p.
_SIM_LOWER = np.array(
    [0.8, 5.0, 0.1, 0.3, 0.1, 0.99, 0.5, 0.5, 0.7, 0.8, 0.3, 0.97, -3.0]
)
_SIM_UPPER = np.array(
    [1.3, 80.0, 5.0, 3.0, 3.0, 1.15, 5.0, 8.0, 1.4, 1.3, 1.2, 1.04, 3.0]
)

# Wide softplus bounds applied to all 13 states (margin >= 2 from SS).
_SOFT_LOWER = np.array(
    [-1.0, 1.0, -1.0, -1.5, -1.5, -1.0, -0.5, -0.5, -1.5, -1.5, -2.0, -1.5, -5.0]
)
_SOFT_UPPER = np.array(
    [3.5, 100.0, 8.0, 5.0, 5.0, 3.5, 6.0, 10.0, 3.5, 3.5, 3.0, 3.5, 5.0]
)


def clip_state(state: Array) -> Array:
    """Hard clip to ``[_SIM_LOWER, _SIM_UPPER]`` (eval/IRF only)."""
    return jnp.clip(state, _SIM_LOWER, _SIM_UPPER)


def soft_clip_state(state: Array) -> Array:
    """Smooth chained-softplus clip (k=5) to ``[_SOFT_LOWER, _SOFT_UPPER]``."""
    k = 5.0
    x = _SOFT_LOWER + jax.nn.softplus(k * (state - _SOFT_LOWER)) / k
    x = _SOFT_UPPER - jax.nn.softplus(k * (_SOFT_UPPER - x)) / k
    return x


def compute_state_barrier(state: Array) -> Array:
    """Per-sample quadratic box penalty ``[batch]`` outside ``[_SIM_LOWER, _SIM_UPPER]``."""
    over = jnp.maximum(state - _SIM_UPPER, 0.0)
    under = jnp.maximum(_SIM_LOWER - state, 0.0)
    return jnp.mean(over**2 + under**2, axis=-1)
