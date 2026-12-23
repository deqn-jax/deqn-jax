"""Pre-LN Transformer policy network mapping state histories ``[B, H, D]`` to ``[B, P]``."""

from typing import Optional

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from deqn_jax.networks.common import (
    _apply_bounds,
    _normalize_input,
    _sanitize_upper,
    _to_tuple,
)


class MultiHeadSelfAttention(eqx.Module):
    """Dropout-free multi-head self-attention (avoids ``eqx.nn.MultiheadAttention``'s non-static ``inference`` flag)."""

    q_proj: eqx.nn.Linear
    k_proj: eqx.nn.Linear
    v_proj: eqx.nn.Linear
    o_proj: eqx.nn.Linear
    num_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)

    def __init__(self, hidden_dim: int, num_heads: int, *, key: Array):
        k1, k2, k3, k4 = jax.random.split(key, 4)
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.q_proj = eqx.nn.Linear(hidden_dim, hidden_dim, key=k1)  # pyright: ignore[reportAssignmentType]  # ty: ignore[invalid-assignment]
        self.k_proj = eqx.nn.Linear(hidden_dim, hidden_dim, key=k2)  # pyright: ignore[reportAssignmentType]  # ty: ignore[invalid-assignment]
        self.v_proj = eqx.nn.Linear(hidden_dim, hidden_dim, key=k3)  # pyright: ignore[reportAssignmentType]  # ty: ignore[invalid-assignment]
        self.o_proj = eqx.nn.Linear(hidden_dim, hidden_dim, key=k4)  # pyright: ignore[reportAssignmentType]  # ty: ignore[invalid-assignment]

    def __call__(self, x: Array) -> Array:
        seq_len = x.shape[0]
        q = jax.vmap(self.q_proj)(x)
        k = jax.vmap(self.k_proj)(x)
        v = jax.vmap(self.v_proj)(x)

        q = q.reshape(seq_len, self.num_heads, self.head_dim).transpose(1, 0, 2)
        k = k.reshape(seq_len, self.num_heads, self.head_dim).transpose(1, 0, 2)
        v = v.reshape(seq_len, self.num_heads, self.head_dim).transpose(1, 0, 2)

        scale = jnp.sqrt(jnp.array(self.head_dim, dtype=q.dtype))
        attn_weights = jnp.matmul(q, k.transpose(0, 2, 1)) / scale
        attn_weights = jax.nn.softmax(attn_weights, axis=-1)

        attn_out = jnp.matmul(attn_weights, v)
        attn_out = attn_out.transpose(1, 0, 2).reshape(seq_len, -1)
        return jax.vmap(self.o_proj)(attn_out)


class TransformerBlock(eqx.Module):
    """Pre-LN Transformer block (LayerNorm -> Self-Attention -> LayerNorm -> 4x GELU FFN)."""

    attn: MultiHeadSelfAttention
    ln1: eqx.nn.LayerNorm
    ln2: eqx.nn.LayerNorm
    ffn_up: eqx.nn.Linear
    ffn_down: eqx.nn.Linear

    def __init__(self, hidden_dim: int, num_heads: int, *, key: Array):
        k1, k2, k3 = jax.random.split(key, 3)
        self.attn = MultiHeadSelfAttention(hidden_dim, num_heads, key=k1)  # pyright: ignore[reportAssignmentType]  # ty: ignore[invalid-assignment]
        self.ln1 = eqx.nn.LayerNorm(hidden_dim)  # pyright: ignore[reportAssignmentType]  # ty: ignore[invalid-assignment]
        self.ln2 = eqx.nn.LayerNorm(hidden_dim)  # pyright: ignore[reportAssignmentType]  # ty: ignore[invalid-assignment]
        ffn_dim = hidden_dim * 4
        self.ffn_up = eqx.nn.Linear(hidden_dim, ffn_dim, key=k2)  # pyright: ignore[reportAssignmentType]  # ty: ignore[invalid-assignment]
        self.ffn_down = eqx.nn.Linear(ffn_dim, hidden_dim, key=k3)  # pyright: ignore[reportAssignmentType]  # ty: ignore[invalid-assignment]

    def __call__(self, x: Array) -> Array:
        normed = jax.vmap(self.ln1)(x)
        attn_out = self.attn(normed)
        x = x + attn_out

        normed = jax.vmap(self.ln2)(x)
        ffn_out = jax.vmap(lambda h: self.ffn_down(jax.nn.gelu(self.ffn_up(h))))(normed)
        x = x + ffn_out

        return x


class TransformerPolicy(eqx.Module):
    """Transformer policy: normalize -> Linear + pos_embed -> N blocks -> last step -> LayerNorm -> Linear -> bounds."""

    input_proj: eqx.nn.Linear
    pos_embed: Array
    blocks: list
    final_ln: eqx.nn.LayerNorm
    output_proj: eqx.nn.Linear
    hidden_dim: int = eqx.field(static=True)
    n_layers: int = eqx.field(static=True)
    history_len: int = eqx.field(static=True)
    output_lower: Optional[tuple] = eqx.field(static=True)
    output_upper: Optional[tuple] = eqx.field(static=True)
    _has_upper: Optional[tuple] = eqx.field(static=True)
    input_shift: Optional[tuple] = eqx.field(static=True)
    input_scale: Optional[tuple] = eqx.field(static=True)

    def __init__(
        self,
        in_features: int,
        out_features: int,
        hidden_dim: int = 64,
        n_layers: int = 2,
        num_heads: int = 4,
        history_len: int = 10,
        output_lower: Optional[Array] = None,
        output_upper: Optional[Array] = None,
        input_shift: Optional[Array] = None,
        input_scale: Optional[Array] = None,
        *,
        key: Array,
    ):
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.history_len = history_len
        self.output_lower = _to_tuple(output_lower)
        safe_upper, mask = _sanitize_upper(output_upper, output_lower)
        self.output_upper = safe_upper
        self._has_upper = mask
        self.input_shift = _to_tuple(input_shift)
        self.input_scale = _to_tuple(input_scale)

        keys = jax.random.split(key, n_layers + 3)
        self.input_proj = eqx.nn.Linear(in_features, hidden_dim, key=keys[0])  # pyright: ignore[reportAssignmentType]  # ty: ignore[invalid-assignment]
        self.pos_embed = jax.random.normal(keys[1], (history_len, hidden_dim)) * 0.02
        self.blocks = [
            TransformerBlock(hidden_dim, num_heads, key=keys[i + 2])
            for i in range(n_layers)
        ]
        self.final_ln = eqx.nn.LayerNorm(hidden_dim)  # pyright: ignore[reportAssignmentType]  # ty: ignore[invalid-assignment]
        self.output_proj = eqx.nn.Linear(hidden_dim, out_features, key=keys[-1])  # pyright: ignore[reportAssignmentType]  # ty: ignore[invalid-assignment]

    def _forward_single(self, x: Array) -> Array:
        x = jax.vmap(
            lambda x_t: _normalize_input(x_t, self.input_shift, self.input_scale)
        )(x)
        x = jax.vmap(self.input_proj)(x)
        x = x + self.pos_embed[: x.shape[0]]
        for block in self.blocks:
            x = block(x)
        last = self.final_ln(x[-1])
        raw = self.output_proj(last)
        return _apply_bounds(raw, self.output_lower, self.output_upper, self._has_upper)

    def __call__(self, x: Array) -> Array:
        """Evaluate on ``[batch, history_len, n_states]`` or ``[history_len, n_states]``."""
        if x.ndim == 2:
            return self._forward_single(x)
        else:
            return jax.vmap(self._forward_single)(x)


def create_transformer(
    n_states: int,
    n_policies: int,
    hidden_dim: int = 64,
    n_layers: int = 2,
    num_heads: int = 4,
    history_len: int = 10,
    policy_lower: Optional[Array] = None,
    policy_upper: Optional[Array] = None,
    input_shift: Optional[Array] = None,
    input_scale: Optional[Array] = None,
    *,
    key: Array,
) -> TransformerPolicy:
    """Build a ``TransformerPolicy`` (``hidden_dim`` must be divisible by ``num_heads``)."""
    return TransformerPolicy(
        in_features=n_states,
        out_features=n_policies,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        num_heads=num_heads,
        history_len=history_len,
        output_lower=policy_lower,
        output_upper=policy_upper,
        input_shift=input_shift,
        input_scale=input_scale,
        key=key,
    )
