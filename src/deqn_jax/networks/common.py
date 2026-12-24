"""Shared bounding, clipping, output-link, activation, and init helpers.

Bound and normalization parameters are stored as ``eqx.field(static=True)``
tuples of floats via ``_to_tuple`` / ``_to_array`` so optimizers never update
them (``stop_gradient`` alone does not prevent optimizer state updates).
"""

from typing import Callable, Optional, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array


def _to_tuple(x) -> Optional[Tuple[float, ...]]:
    """Convert Array/sequence to a hashable tuple of floats (``None`` passes through)."""
    if x is None:
        return None
    return tuple(float(v) for v in x)


def _to_array(x, dtype=None) -> Array:
    """Convert a non-None static tuple/sequence/Array to a JAX array."""
    if isinstance(x, Array):
        return x
    return jnp.asarray(x, dtype=dtype)


ACTIVATION_FNS = {
    "tanh": jax.nn.tanh,
    "relu": jax.nn.relu,
    "gelu": jax.nn.gelu,
    "silu": jax.nn.silu,
    "softplus": jax.nn.softplus,
}

INIT_FNS = {
    "xavier_normal": jax.nn.initializers.glorot_normal(),
    "xavier_uniform": jax.nn.initializers.glorot_uniform(),
    "he_normal": jax.nn.initializers.he_normal(),
    "he_uniform": jax.nn.initializers.he_uniform(),
    "lecun_normal": jax.nn.initializers.lecun_normal(),
}


def _resolve_activation(name: str) -> Callable:
    """Resolve activation name to callable."""
    return ACTIVATION_FNS.get(name, jax.nn.tanh)


def _apply_init(layer: eqx.nn.Linear, init_fn: Callable, key: Array) -> eqx.nn.Linear:
    """Re-initialize a Linear layer's weights using the given initializer."""
    new_weight = init_fn(key, layer.weight.shape)
    return eqx.tree_at(lambda l: l.weight, layer, new_weight)


def _sanitize_upper(output_upper, output_lower):
    """Return ``(safe_upper_tuple, has_upper_mask)`` replacing ``inf`` with ``lower + 1`` (or ``0``)."""
    if output_upper is None:
        return None, None
    upper_arr = _to_array(output_upper)
    lower_arr = _to_array(output_lower) if output_lower is not None else None
    mask = jnp.isfinite(upper_arr)
    if lower_arr is not None:
        safe = jnp.where(mask, upper_arr, lower_arr + 1.0)
    else:
        safe = jnp.where(mask, upper_arr, jnp.zeros_like(upper_arr))
    return _to_tuple(safe), tuple(bool(m) for m in mask)


def _apply_bounds(
    x: Array,
    output_lower,
    output_upper,
    has_upper_mask: Optional[tuple],
) -> Array:
    """Per-element output bounding: sigmoid (finite upper), softplus (inf upper), or raw (``lower is None`` / ``-inf``)."""
    if output_lower is None:
        return x

    # Resolve -inf (unbounded) outputs at trace time when bounds are static.
    try:
        lower_vals = np.asarray(output_lower, dtype=np.float64)
    except jax.errors.TracerArrayConversionError:
        lo = _to_array(output_lower)
        free = jnp.isneginf(lo)
        bounded = _finite_bounds(
            x, jnp.where(free, 0.0, lo), output_upper, has_upper_mask
        )
        return jnp.where(free, x, bounded)
    free = tuple(bool(f) for f in np.isneginf(lower_vals))
    if not any(free):
        return _finite_bounds(x, output_lower, output_upper, has_upper_mask)
    lo_bounded = tuple(0.0 if f else float(v) for v, f in zip(lower_vals, free))
    bounded = _finite_bounds(x, lo_bounded, output_upper, has_upper_mask)
    return jnp.where(jnp.array(free), x, bounded)


def _finite_bounds(x: Array, output_lower, output_upper, has_upper_mask) -> Array:
    """``_apply_bounds`` for finite lower bounds (softplus / sigmoid per output)."""
    lo = jax.lax.stop_gradient(_to_array(output_lower))

    if output_upper is None:
        return lo + jax.nn.softplus(x)

    hi = jax.lax.stop_gradient(_to_array(output_upper))
    has_upper = jnp.array(has_upper_mask)

    # Keep dead sigmoid branch finite so where's VJP cannot emit 0 * NaN.
    hi_safe = jnp.where(jnp.isfinite(hi), hi, lo + 1.0)
    sigmoid_out = lo + (hi_safe - lo) * jax.nn.sigmoid(x)
    softplus_out = lo + jax.nn.softplus(x)
    return jnp.where(has_upper, sigmoid_out, softplus_out)


def _normalize_input(
    x: Array,
    input_shift,
    input_scale,
) -> Array:
    """Apply frozen ``(x - shift) / scale`` when both are provided."""
    if input_shift is not None and input_scale is not None:
        shift = jax.lax.stop_gradient(_to_array(input_shift))
        scale = jax.lax.stop_gradient(_to_array(input_scale))
        x = (x - shift) / scale
    return x


def _apply_hard_clip(
    x: Array,
    lower,
    upper,
    margin: float = 0.0,
) -> Array:
    """Clip ``x`` into ``[lower + margin, upper - margin]``; replaces ``inf`` uppers with ``1e10`` so ``minimum``'s VJP stays NaN-free."""
    if lower is not None:
        lo = jax.lax.stop_gradient(_to_array(lower))
        if margin:
            lo = lo + margin
        x = jnp.maximum(x, lo)
    if upper is not None:
        hi = jax.lax.stop_gradient(_to_array(upper))
        safe_hi = jnp.where(jnp.isinf(hi), jnp.array(1e10), hi)
        if margin:
            safe_hi = safe_hi - margin
        x = jnp.minimum(x, safe_hi)
    return x


def _apply_output_links(
    ss_policy: Array,
    bk_corr: Array,
    delta: Array,
    output_links: Tuple[int, ...],
) -> Array:
    """Combine SS level, BK correction, and delta per static link code (``0`` = linear, ``1`` = log).

    Mixed links unroll without ``jnp.where`` so large linear terms never overflow
    ``exp`` in a dead branch. All-linear stays left-associated (``ss + bk + delta``)
    for bit-identical checkpoint parity.
    """
    if all(code == 0 for code in output_links):
        return ss_policy + bk_corr + delta
    if all(code == 1 for code in output_links):
        return ss_policy * jnp.exp(bk_corr + delta)
    add = bk_corr + delta
    return jnp.stack(
        [
            ss_policy[i] * jnp.exp(add[i]) if code == 1 else ss_policy[i] + add[i]
            for i, code in enumerate(output_links)
        ]
    )
