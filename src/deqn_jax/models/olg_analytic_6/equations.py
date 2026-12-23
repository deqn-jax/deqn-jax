"""Five LHS-normalized Euler equations for 6-agent OLG (``h = 1..5``): ``1 - beta * r' * u'(c'^{h+1}) / u'(c^h) = 0``.

Dividing by current-period ``u'(c^h)`` is MC-safe and equalizes the ~40x scale gap across cohorts.
"""

from typing import Dict

import jax.numpy as jnp
from jax import Array

from deqn_jax.models.olg_analytic_6.variables import SPEC, A

EQUATION_NAMES = tuple(f"euler_h{h + 1}" for h in range(A - 1))


def definitions(state: Array, policy: Array, constants: Dict) -> Dict[str, Array]:
    """Derived aggregates ``K, L, r, w, Y`` and per-cohort ``inc_h, c_h, u_c_h`` (1-D or 2-D batch)."""
    s = SPEC.unpack_state(state)
    p = SPEC.unpack_policy(policy)
    alpha = constants["alpha"]
    gamma = constants["gamma"]
    labor_1 = constants["labor_1"]

    eta = s.eta
    delta = s.delta
    zero = jnp.zeros_like(s.k2)  # same shape as leaf fields

    # Per-agent arrays, stacked on the LAST axis. axis=-1 works for
    # both 0-D fields (gives shape [A]) and 1-D fields (gives [batch, A]).
    k = jnp.stack([zero, s.k2, s.k3, s.k4, s.k5, s.k6], axis=-1)

    K = jnp.sum(k, axis=-1)
    L = jnp.full_like(K, labor_1)

    r = alpha * eta * jnp.power(K, alpha - 1.0) * jnp.power(L, 1.0 - alpha) + (
        1.0 - delta
    )
    w = (1.0 - alpha) * eta * jnp.power(K, alpha) * jnp.power(L, -alpha)
    Y = eta * jnp.power(K, alpha) * jnp.power(L, 1.0 - alpha) + (1.0 - delta) * K

    # Per-agent income. Broadcasting: r has shape matching the leading
    # dims of k; k has one extra trailing axis.
    fin = k * r[..., None]
    lab = jnp.zeros_like(k).at[..., 0].set(labor_1 * w)
    inc = fin + lab

    s_full = jnp.stack([p.s1, p.s2, p.s3, p.s4, p.s5, zero], axis=-1)
    c = inc - s_full
    # Clamp c at 1e-3 for u'(c) only; raw c enters definition_bounds penalties.
    u_c = jnp.power(jnp.maximum(c, 1e-3), -gamma)

    # Omit k2..k6 from defs to avoid colliding with state_names in IRF dicts.
    defs = {"K": K, "L": L, "r": r, "w": w, "Y": Y}
    for h in range(A):
        defs[f"inc{h + 1}"] = inc[..., h]
        defs[f"c{h + 1}"] = c[..., h]
        defs[f"u_c{h + 1}"] = u_c[..., h]

    return defs


def equations(
    state: Array,
    policy: Array,
    next_state: Array,
    next_policy: Array,
    constants: Dict,
) -> Dict[str, Array]:
    """Compute ``euler_h1..euler_h5``: ``1 - beta * r_{t+1} * u'(c_{t+1}^{h+1}) / u'(c_t^h)``."""
    beta = constants["beta"]

    defs = definitions(state, policy, constants)
    next_defs = definitions(next_state, next_policy, constants)

    r_next = next_defs["r"]

    residuals = {}
    for h in range(A - 1):
        u_c_now = defs[f"u_c{h + 1}"]
        u_c_next = next_defs[f"u_c{h + 2}"]
        residuals[f"euler_h{h + 1}"] = 1.0 - beta * r_next * u_c_next / u_c_now

    return residuals
