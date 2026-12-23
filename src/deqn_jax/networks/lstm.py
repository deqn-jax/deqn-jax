"""Stacked LSTM policy network mapping state histories ``[B, H, D]`` to ``[B, P]``."""

from typing import Optional, Sequence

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


class LSTMPolicy(eqx.Module):
    """Stacked LSTM policy: normalize -> Linear+tanh -> L LSTMCells -> Linear -> bounds."""

    input_proj: eqx.nn.Linear
    cells: list
    output_proj: eqx.nn.Linear
    hidden_size: int = eqx.field(static=True)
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
        hidden_sizes: Sequence[int] = (64,),
        history_len: int = 10,
        output_lower: Optional[Array] = None,
        output_upper: Optional[Array] = None,
        input_shift: Optional[Array] = None,
        input_scale: Optional[Array] = None,
        *,
        key: Array,
    ):
        self.history_len = history_len
        self.output_lower = _to_tuple(output_lower)
        safe_upper, mask = _sanitize_upper(output_upper, output_lower)
        self.output_upper = safe_upper
        self._has_upper = mask
        self.input_shift = _to_tuple(input_shift)
        self.input_scale = _to_tuple(input_scale)

        if isinstance(hidden_sizes, int):
            hidden_sizes = [hidden_sizes]
        else:
            hidden_sizes = list(hidden_sizes)
        self.hidden_size = hidden_sizes[0]
        self.n_layers = len(hidden_sizes)

        keys = jax.random.split(key, self.n_layers + 2)
        self.input_proj = eqx.nn.Linear(in_features, hidden_sizes[0], key=keys[0])  # pyright: ignore[reportAssignmentType]  # ty: ignore[invalid-assignment]

        self.cells = []
        for i in range(self.n_layers):
            cell_in = hidden_sizes[i]
            cell_hidden = hidden_sizes[i]
            if i > 0:
                cell_in = hidden_sizes[i - 1]
            self.cells.append(eqx.nn.LSTMCell(cell_in, cell_hidden, key=keys[i + 1]))

        self.output_proj = eqx.nn.Linear(hidden_sizes[-1], out_features, key=keys[-1])  # pyright: ignore[reportAssignmentType]  # ty: ignore[invalid-assignment]

    def _forward_single(self, x: Array) -> Array:
        def norm_step(x_t):
            return _normalize_input(x_t, self.input_shift, self.input_scale)

        x = jax.vmap(norm_step)(x)
        x = jax.vmap(lambda x_t: jax.nn.tanh(self.input_proj(x_t)))(x)

        layer_input = x
        for layer_idx in range(self.n_layers):
            cell = self.cells[layer_idx]
            h_size = cell.hidden_size

            init_state = (jnp.zeros(h_size), jnp.zeros(h_size))

            def scan_fn(carry, x_t, cell=cell):
                (h, c) = cell(x_t, carry)
                return (h, c), h

            (final_h, _), all_h = jax.lax.scan(scan_fn, init_state, layer_input)
            layer_input = all_h

        raw = self.output_proj(final_h)
        return _apply_bounds(raw, self.output_lower, self.output_upper, self._has_upper)

    def __call__(self, x: Array) -> Array:
        """Evaluate on ``[batch, history_len, n_states]`` or ``[history_len, n_states]``."""
        if x.ndim == 2:
            return self._forward_single(x)
        else:
            return jax.vmap(self._forward_single)(x)


def create_lstm(
    n_states: int,
    n_policies: int,
    hidden_sizes: Sequence[int] = (64,),
    history_len: int = 10,
    policy_lower: Optional[Array] = None,
    policy_upper: Optional[Array] = None,
    input_shift: Optional[Array] = None,
    input_scale: Optional[Array] = None,
    *,
    key: Array,
) -> LSTMPolicy:
    """Build an ``LSTMPolicy`` with one LSTM cell per entry of ``hidden_sizes``."""
    return LSTMPolicy(
        in_features=n_states,
        out_features=n_policies,
        hidden_sizes=hidden_sizes,
        history_len=history_len,
        output_lower=policy_lower,
        output_upper=policy_upper,
        input_shift=input_shift,
        input_scale=input_scale,
        key=key,
    )
