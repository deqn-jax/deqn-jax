"""Sliding windows for sequence policies; histories contain states from one path only."""

import jax
import jax.numpy as jnp
from jax import Array


def get_history_len(net) -> int:
    """Read net.history_len, defaulting to 1 for Markov policies."""
    return getattr(net, "history_len", 1)


def shift_history(history: Array, new_state: Array) -> Array:
    """Drop oldest and append new_state: [B, H, D] + [B, D], or unbatched equivalents."""
    if history.ndim == 3:
        return jnp.concatenate([history[:, 1:, :], new_state[:, None, :]], axis=1)
    else:
        return jnp.concatenate([history[1:, :], new_state[None, :]], axis=0)


def make_constant_history(state: Array, history_len: int) -> Array:
    """Tile [B, D] to [B, H, D], or [D] to [H, D]."""
    if state.ndim == 2:
        return jnp.tile(state[:, None, :], (1, history_len, 1))
    else:
        return jnp.tile(state[None, :], (history_len, 1))


def align_history(history: Array, state: Array) -> Array:
    """Keep continuous rows; tile the current state for rows whose endpoint jumped."""
    aligned = jnp.all(history[:, -1, :] == state, axis=-1)
    fresh = make_constant_history(state, history.shape[1])
    return jnp.where(aligned[:, None, None], history, fresh)


def current_states(states: Array) -> Array:
    """Take [B, H, D] windows' last timestep; leave [B, D] inputs unchanged."""
    return states[:, -1, :] if states.ndim == 3 else states


def build_history_windows(trajectory: Array, history_len: int) -> Array:
    """Convert [T, B, D] to [(T-H+1)*B, H, D], without mixing paths.

    Each window spans H consecutive states; caller must ensure T >= H.
    """
    T, B, D = trajectory.shape

    n_windows = T - history_len + 1

    def extract_window(start_idx):
        window = jax.lax.dynamic_slice(
            trajectory,
            (start_idx, 0, 0),
            (history_len, B, D),
        )
        return jnp.transpose(window, (1, 0, 2))

    starts = jnp.arange(n_windows)
    all_windows = jax.vmap(extract_window)(starts)

    # Window-start-major, then path-major; never combine states from different paths.
    return all_windows.reshape(-1, history_len, D)
