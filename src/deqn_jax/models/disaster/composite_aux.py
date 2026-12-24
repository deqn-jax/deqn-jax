"""Disaster composite-loss auxiliaries: feasibility barriers (``n``, ``L``, ``c``) and ``omega_bar`` Newton conditioning."""

from typing import Any, Dict, Tuple

import jax.numpy as jnp
from jax import Array

from deqn_jax.types import ModelSpec


def composite_aux_constants(model: ModelSpec) -> Dict[str, Any]:
    """Precompute ``{"ss_leverage": float}`` at SS for ``CompositeData.aux_constants``."""
    assert model.steady_state_fn is not None, (
        "disaster composite_aux_constants requires steady_state_fn"
    )
    assert model.definitions_fn is not None, (
        "disaster composite_aux_constants requires definitions_fn"
    )
    ss_state, ss_policy = model.steady_state_fn(model.constants)
    ss_defs = model.definitions_fn(ss_state, ss_policy, model.constants)
    return {"ss_leverage": float(ss_defs["L"])}


def composite_aux(
    model: ModelSpec,
    defs: Dict[str, Array],
    data: Any,
    weights: Dict[str, float],
) -> Tuple[Dict[str, Array], Array]:
    """Return ``(aux_entries, weighted_total)`` for ``n``/``L``/``c`` barriers (``barrier_weight``, ``leverage_mult``) and Newton terms (``newton_weight``)."""
    barrier_weight = float(weights.get("barrier_weight", 0.0))
    leverage_mult = float(weights.get("leverage_mult", 5.0))
    newton_weight = float(weights.get("newton_weight", 0.0))
    ss_leverage = float(data.aux_constants["ss_leverage"])

    n = defs["n"]
    aux_barrier_n = jnp.mean(jnp.maximum(0.0, -jnp.log(jnp.maximum(n, 1e-8))) ** 2)

    L = defs["L"]
    L_threshold = leverage_mult * ss_leverage
    excess = jnp.maximum(L - L_threshold, 0.0)
    aux_barrier_L = jnp.mean((excess / ss_leverage) ** 2)

    c = defs["c"]
    aux_barrier_c = jnp.mean(jnp.maximum(0.0, -jnp.log(jnp.maximum(c, 1e-8))) ** 2)

    h_prime = defs["newton_h_prime"]
    deficit = jnp.maximum(0.1 - h_prime, 0.0)
    aux_newton_cond = jnp.mean(deficit**2)

    newton_resid = defs["newton_residual"]
    aux_newton_resid = jnp.mean(newton_resid**2)

    entries = {
        "aux_barrier_n": aux_barrier_n,
        "aux_barrier_L": aux_barrier_L,
        "aux_barrier_c": aux_barrier_c,
        "aux_newton_cond": aux_newton_cond,
        "aux_newton_resid": aux_newton_resid,
    }
    total = barrier_weight * (
        aux_barrier_n + aux_barrier_L + aux_barrier_c
    ) + newton_weight * (aux_newton_cond + aux_newton_resid)
    return entries, total
