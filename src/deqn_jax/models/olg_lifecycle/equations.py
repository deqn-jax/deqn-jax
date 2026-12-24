"""Two-stage Fischer-Burmeister Euler equations for life-cycle OLG (shared by any ``H = len(l_cycle)``).

For ``h = 0..H-2`` (``s^{H-1} = 0``), ``1/c^h >= beta * E[(1-delta+r')/c'^{h+1}]``
complementary with ``k'^{h+1} = sav^h >= 0``. Because ``E[fb] != fb(E)``:
  - ``inside_fn`` computes ``(1 - delta + r') / c'_j``
  - ``combine_fn`` computes ``fb(1 / (c^h * beta * E[inside^{h+1}]) - 1, sav^h / c^h)``
"""

from typing import Dict

import jax.numpy as jnp
from jax import Array

from deqn_jax.models._complementarity import fischer_burmeister
from deqn_jax.models.olg_lifecycle.variables import H

EQUATION_NAMES = tuple(f"euler_{h}" for h in range(H - 1))


def _cohort_block(
    Z: Array, k: Array, saving_rates: Array, constants: Dict
) -> Dict[str, Array]:
    """Within-period prices ``r, w`` (``[b, 1]``) and per-cohort ``cah, sav, c`` (``[b, H]``, ``s^{H-1}=0``)."""
    alpha = constants["alpha"]
    delta = constants["delta"]
    l_cycle = jnp.asarray(constants["l_cycle"])  # [H]
    L = jnp.sum(l_cycle)

    K = jnp.sum(k, axis=1, keepdims=True)  # [b,1]
    Y = Z * K**alpha * L ** (1.0 - alpha)  # [b,1]
    r = alpha * (Y / K)  # [b,1]
    w = (1.0 - alpha) * (Y / L)  # [b,1]

    cah = l_cycle[None, :] * w + k * (1.0 - delta + r)  # [b,H]
    s_full = jnp.concatenate(
        [saving_rates, jnp.zeros((saving_rates.shape[0], 1))], axis=1
    )  # [b,H]; last cohort saves 0 (eats everything)
    sav = cah * s_full  # [b,H] = k'^{h+1}
    c = cah - sav  # [b,H]
    return {"r": r, "w": w, "cah": cah, "sav": sav, "c": c}


def inside_fn(
    state: Array,
    policy: Array,
    next_state: Array,
    next_policy: Array,
    constants: Dict,
) -> Dict[str, Array]:
    """Per-shock terms ``inside_j = (1 - delta + r') / c'_j`` (averaged over shocks before ``combine_fn``)."""
    delta = constants["delta"]
    n_gen = len(constants["l_cycle"])
    Z_next = next_state[:, :1]
    k_next = next_state[:, 1 : 1 + n_gen]
    blk = _cohort_block(Z_next, k_next, next_policy, constants)
    inside = (1.0 - delta + blk["r"]) / blk["c"]  # [b,H]
    return {f"inside_{j}": inside[:, j] for j in range(n_gen)}


def combine_fn(
    state: Array,
    policy: Array,
    expectations: Dict[str, Array],
    constants: Dict,
) -> Dict[str, Array]:
    """Apply ``fb(1/(c^h * beta * E[inside^{h+1}]) - 1, sav^h / c^h)`` for ``h = 0..H-2``."""
    beta = constants["beta"]
    n_gen = len(constants["l_cycle"])
    Z = state[:, :1]
    k = state[:, 1 : 1 + n_gen]
    blk = _cohort_block(Z, k, policy, constants)
    c = blk["c"]
    sav = blk["sav"]
    out: Dict[str, Array] = {}
    for h in range(n_gen - 1):
        e_next = expectations[f"inside_{h + 1}"]  # E[(1-δ+r')/c'^{h+1}]
        a = 1.0 / (c[:, h] * beta * e_next) - 1.0
        b = sav[:, h] / c[:, h]
        out[f"euler_{h}"] = fischer_burmeister(a, b)
    return out


def equations(
    state: Array,
    policy: Array,
    next_state: Array,
    next_policy: Array,
    constants: Dict,
) -> Dict[str, Array]:
    """Single-draw ``combine_fn(inside_fn(...))`` for contract tests and probes (training/eval use two-stage ``expected_residuals``)."""
    inside = inside_fn(state, policy, next_state, next_policy, constants)
    return combine_fn(state, policy, inside, constants)


def definitions(state: Array, policy: Array, constants: Dict) -> Dict[str, Array]:
    """Return ``K_agg, r, w, c_min`` for batched ``[b, n_states]`` or single ``[n_states]`` inputs."""
    single = state.ndim == 1
    s2 = state[None, :] if single else state
    p2 = policy[None, :] if single else policy
    n_gen = len(constants["l_cycle"])
    k = s2[:, 1 : 1 + n_gen]
    blk = _cohort_block(s2[:, :1], k, p2, constants)
    out = {
        "K_agg": jnp.sum(k, axis=1),
        "r": blk["r"][:, 0],
        "w": blk["w"][:, 0],
        "c_min": jnp.min(blk["c"], axis=1),
    }
    return {key: v[0] for key, v in out.items()} if single else out
