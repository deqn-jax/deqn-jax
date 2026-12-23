"""Float32 prioritized replay (PER: Schaul et al., 2015).

Write-time priorities persist until FIFO eviction; no importance correction.
"""

from __future__ import annotations

from typing import Any, Callable, Tuple

import jax
import jax.numpy as jnp
from jax import Array

from deqn_jax.types import ReplayState, make_replay_state

__all__ = [
    "ReplayState",
    "make_replay_state",
    "write",
    "sample",
    "is_warm",
    "compute_priorities",
    "make_replay_hook",
]


def write(state: ReplayState, samples: Array, priorities: Array) -> ReplayState:
    """Write [N, states] samples and [N] priorities to a fixed-capacity ring.

    For N > capacity, retain only the last capacity rows: the cursor advances
    by capacity (unchanged modulo capacity), not by original N. Cast to buffer
    dtypes and cap n_filled at capacity.
    """
    capacity = state.buffer.shape[0]
    n = samples.shape[0]

    if n > capacity:
        samples = samples[-capacity:]
        priorities = priorities[-capacity:]
        n = capacity

    indices = (state.write_idx + jnp.arange(n, dtype=jnp.int32)) % capacity

    new_buffer = state.buffer.at[indices].set(samples.astype(state.buffer.dtype))
    new_priorities = state.priorities.at[indices].set(
        priorities.astype(state.priorities.dtype)
    )
    new_write_idx = (state.write_idx + jnp.int32(n)) % jnp.int32(capacity)
    new_n_filled = jnp.minimum(state.n_filled + jnp.int32(n), jnp.int32(capacity))

    return state._replace(
        buffer=new_buffer,
        priorities=new_priorities,
        write_idx=new_write_idx,
        n_filled=new_n_filled,
    )


def sample(
    state: ReplayState,
    key: Array,
    n: int,
    alpha: float,
    eps: float,
) -> Tuple[Array, Array]:
    """Draw n rows with replacement; probability ∝ (priority+eps)**alpha.

    Only rows below n_filled have weight; alpha=0 is uniform. Caller must ensure
    nonempty buffer (normally via is_warm). Return (samples [n,states], new_key).
    """
    capacity = state.buffer.shape[0]
    mask = jnp.arange(capacity, dtype=jnp.int32) < state.n_filled
    weights = jnp.where(mask, (state.priorities + eps) ** alpha, jnp.float32(0.0))
    # The denominator floor avoids division by zero, not invalid empty-buffer draws.
    weights_sum = jnp.sum(weights)
    weights = weights / jnp.maximum(weights_sum, jnp.float32(1e-30))

    sub_key, new_key = jax.random.split(key)
    indices = jax.random.choice(sub_key, capacity, shape=(n,), replace=True, p=weights)
    samples = state.buffer[indices]
    return samples, new_key


def is_warm(state: ReplayState, capacity: int, min_fill_frac: float) -> bool:
    """Python-only fill-threshold test; int(n_filled) concretizes outside JIT."""
    threshold = int(capacity * min_fill_frac)
    return int(state.n_filled) >= threshold


def compute_priorities(
    model: Any,
    policy_fn: Callable[[Array], Array],
    states: Array,
    key: Array,
    shock_scale: float | Array = 1.0,
) -> Array:
    """Sum squared single-realization residuals per state; scrub nonfinite values to zero.

    Draw Gaussian shocks scaled by shock_scale, not an expected residual or
    discrete-chain draw. states is [N,D] (sequence [N,H,D] is blocked at setup).
    """
    from deqn_jax.training.loss import compute_residuals

    n = states.shape[0]
    shock = jax.random.normal(key, (n, model.n_shocks)) * jnp.asarray(shock_scale)
    residuals_dict = compute_residuals(model, policy_fn, states, shock)
    res_arr = jnp.stack(list(residuals_dict.values()), axis=0)  # [n_eq, N]
    prio = jnp.sum(res_arr**2, axis=0)  # [N]
    prio = jnp.where(jnp.isfinite(prio), prio, jnp.float32(0.0))
    return prio


def make_replay_hook(model: Any, replay_cfg: Any):
    """Build (on_rollout, on_dataset) hooks with independent write/sample keys.

    Write current trajectory before testing warmup, then append
    int(mix_ratio * dataset_size) sampled rows. No replacement of trajectory
    rows or enforced replay fraction per minibatch.
    """

    def on_rollout(state, trajectory: Array, shock_scale: Array):
        traj_flat = trajectory.reshape(-1, model.n_states)
        prio_key, state_key = jax.random.split(state.key)
        state = state._replace(key=state_key)
        prios = compute_priorities(
            model, state.params, traj_flat, prio_key, shock_scale=shock_scale
        )
        return state._replace(replay_state=write(state.replay_state, traj_flat, prios))

    def on_dataset(state, dataset: Array):
        if is_warm(state.replay_state, replay_cfg.capacity, replay_cfg.min_fill_frac):
            n_buffered = int(replay_cfg.mix_ratio * dataset.shape[0])
            if n_buffered > 0:
                sample_key, state_key = jax.random.split(state.key)
                state = state._replace(key=state_key)
                buffered, _ = sample(
                    state.replay_state,
                    sample_key,
                    n_buffered,
                    alpha=replay_cfg.priority_alpha,
                    eps=replay_cfg.priority_eps,
                )
                dataset = jnp.concatenate([dataset, buffered], axis=0)
        return state, dataset

    return on_rollout, on_dataset
