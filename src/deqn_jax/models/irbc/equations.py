"""Equilibrium residuals for 2-country IRBC (raw MC-safe forms; Fischer & Burmeister 1997).

    euler_j = mu_j + beta * E[lam' * M_j' - (1 - delta) * mu_j'] - lam * (1 + d_adj/dk'_j)
    M_j'    = 1 - delta + mpk_j' - d_adj/dk_j'  (evaluated at k'_j, k''_j)
    arc     = sum_j (y_j + (1 - delta) k_j - k'_j - adj_cost_j - c_j)
    fb_j    = mu_j + i_j - sqrt(mu_j^2 + i_j^2 + fb_eps),   i_j = k'_j - (1 - delta) k_j

Consumption is pinned by complete-markets risk sharing ``c_j = (lam / tau_j)^(-1/gamma_j)``.
"""

from typing import Dict

import jax.numpy as jnp
from jax import Array

from deqn_jax.models.irbc.dynamics import step as irbc_step
from deqn_jax.models.irbc.variables import N_COUNTRIES, N_SHOCKS, SPEC

EQUATION_NAMES = tuple(["euler_0", "euler_1", "arc", "fb_0", "fb_1"])


def _adj_cost(k: Array, k_next: Array, kappa: float) -> Array:
    """Quadratic adjustment cost: kappa/2 * (k'/k - 1)^2 * k."""
    ratio = k_next / k - 1.0
    return 0.5 * kappa * ratio * ratio * k


def _d_adj_cost_dk_next(k: Array, k_next: Array, kappa: float) -> Array:
    """d adj_cost / d k_next = kappa * (k'/k - 1)."""
    return kappa * (k_next / k - 1.0)


def _d_adj_cost_dk(k: Array, k_next: Array, kappa: float) -> Array:
    """d adj_cost / d k = -(kappa/2) * ((k'/k)^2 - 1)."""
    # adj = (kappa/2)(k'/k-1)^2 * k. Compute the partial w.r.t. k directly.
    ratio = k_next / k
    return -0.5 * kappa * (ratio * ratio - 1.0)


def definitions(state: Array, policy: Array, constants: Dict) -> Dict[str, Array]:
    """Derived per-country and aggregate quantities.

    Returns a dict with per-country entries (suffixed by index) plus the
    shared resource shadow price ``lam``. Shape-agnostic: works for
    unbatched [n_states] and batched [batch, n_states] inputs.
    """
    s = SPEC.unpack_state(state)
    p = SPEC.unpack_policy(policy)

    beta = constants["beta"]  # noqa: F841 (kept for readability)
    delta = constants["delta"]
    zeta = constants["zeta"]
    kappa = constants["kappa"]
    A_tfp = constants["A_tfp"]
    gamma = [constants["gamma_0"], constants["gamma_1"]]
    tau = [constants["tau_0"], constants["tau_1"]]

    lam = p.lam
    mus = [p.mu_0, p.mu_1]
    ks = [s.k_0, s.k_1]
    zs = [s.z_0, s.z_1]
    ks_next = [p.k_0_next, p.k_1_next]

    # Consumption pinned by marginal-utility equalization under Pareto
    # weights: u'(c_j) = lambda / tau_j, with CRRA(gamma_j).
    c = [jnp.power(lam / tau[j], -1.0 / gamma[j]) for j in range(N_COUNTRIES)]

    # Output, marginal product of capital, adjustment cost, investment.
    Z = [jnp.exp(zs[j]) for j in range(N_COUNTRIES)]
    y = [A_tfp * Z[j] * jnp.power(ks[j], zeta) for j in range(N_COUNTRIES)]
    mpk = [
        zeta * A_tfp * Z[j] * jnp.power(ks[j], zeta - 1.0) for j in range(N_COUNTRIES)
    ]
    adj_cost = [_adj_cost(ks[j], ks_next[j], kappa) for j in range(N_COUNTRIES)]
    # Plain gross investment (excludes adj_cost) so d(i)/dk' = 1 and d(i)/dk = -(1-delta) match Euler mu terms.
    i = [ks_next[j] - (1.0 - delta) * ks[j] for j in range(N_COUNTRIES)]

    defs = {"lam": lam}
    for j in range(N_COUNTRIES):
        defs[f"Z_{j}"] = Z[j]
        defs[f"y_{j}"] = y[j]
        defs[f"mpk_{j}"] = mpk[j]
        defs[f"c_{j}"] = c[j]
        defs[f"i_{j}"] = i[j]
        defs[f"adj_cost_{j}"] = adj_cost[j]
        defs[f"mu_{j}"] = mus[j]
    return defs


def equations(
    state: Array,
    policy: Array,
    next_state: Array,
    next_policy: Array,
    constants: Dict,
) -> Dict[str, Array]:
    """Compute ``euler_0, euler_1, arc, fb_0, fb_1``."""
    beta = constants["beta"]
    delta = constants["delta"]
    kappa = constants["kappa"]
    fb_eps = constants["fb_eps"]

    s = SPEC.unpack_state(state)
    p = SPEC.unpack_policy(policy)
    p_next = SPEC.unpack_policy(next_policy)

    defs = definitions(state, policy, constants)
    defs_next = definitions(next_state, next_policy, constants)

    ks = [s.k_0, s.k_1]
    ks_next = [p.k_0_next, p.k_1_next]
    mus = [p.mu_0, p.mu_1]
    lam = p.lam
    lam_next = p_next.lam
    mus_next = [p_next.mu_0, p_next.mu_1]
    mpk_next = [defs_next[f"mpk_{j}"] for j in range(N_COUNTRIES)]

    # Reconstruct k_{t+2} via zero-shock step for next-period d(adj_cost)/dk_{t+1}.
    zero_shock = jnp.zeros((state.shape[0], N_SHOCKS))
    next_next_state = irbc_step(next_state, next_policy, zero_shock, constants)
    ks_nextnext = [next_next_state[:, 0], next_next_state[:, 1]]

    out: Dict[str, Array] = {}

    for j in range(N_COUNTRIES):
        d_adj_today = _d_adj_cost_dk_next(ks[j], ks_next[j], kappa)
        d_adj_next = _d_adj_cost_dk(ks_next[j], ks_nextnext[j], kappa)
        M_next_j = (1.0 - delta) + mpk_next[j] - d_adj_next
        rhs_continuation = lam_next * M_next_j - (1.0 - delta) * mus_next[j]
        out[f"euler_{j}"] = mus[j] + beta * rhs_continuation - lam * (1.0 + d_adj_today)

    # Aggregate resource constraint: sum_j (y_j + (1-delta) k_j - k_j' - adj_j - c_j) = 0.
    arc = jnp.zeros_like(ks[0])
    for j in range(N_COUNTRIES):
        arc = arc + (
            defs[f"y_{j}"]
            + (1.0 - delta) * ks[j]
            - ks_next[j]
            - defs[f"adj_cost_{j}"]
            - defs[f"c_{j}"]
        )
    out["arc"] = arc

    for j in range(N_COUNTRIES):
        i_j = defs[f"i_{j}"]
        out[f"fb_{j}"] = mus[j] + i_j - jnp.sqrt(mus[j] * mus[j] + i_j * i_j + fb_eps)

    return out
