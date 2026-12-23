"""Python rollout/minibatch orchestration around separately JIT-compiled steps."""

from typing import Callable, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
from jax import Array

from deqn_jax.training.episode import (
    RolloutBound,
    _run_episode,
    draw_ergodic_reset,
    run_episode_with_history,
)
from deqn_jax.training.history import build_history_windows, make_constant_history
from deqn_jax.types import Metrics, ModelSpec, TrainState


def apply_ss_reset(
    reset_key: Array,
    ep_states: Array,
    ss_reset_frac: float,
    ss_state: Array,
    reset_std: Optional[Array] = None,
) -> Array:
    """Reset random rows near SS, using relative ±5% or ±1.5 reset_std noise."""
    return _ss_reset(reset_key, ep_states, ss_reset_frac, ss_state, reset_std)[0]


def _ss_reset(
    reset_key: Array,
    ep_states: Array,
    ss_reset_frac: float,
    ss_state: Array,
    reset_std: Optional[Array],
) -> Tuple[Array, Array]:
    """Return reset states and selected row indices, including unchanged endpoints."""
    batch_n = ep_states.shape[0]
    n_reset = int(ss_reset_frac * batch_n)
    if n_reset <= 0:
        return ep_states, jnp.empty((0,), dtype=jnp.int32)
    idx_key, noise_key = jax.random.split(reset_key)
    idx = jax.random.choice(idx_key, batch_n, (n_reset,), replace=False)
    if reset_std is not None:
        fresh = draw_ergodic_reset(
            noise_key, (n_reset, ep_states.shape[1]), ss_state, reset_std
        )
    else:
        noise = jax.random.uniform(
            noise_key,
            (n_reset, ep_states.shape[1]),
            minval=-0.05,
            maxval=0.05,
        )
        fresh = ss_state * (1 + noise)
    return ep_states.at[idx].set(fresh), idx


def make_rollout_fn(
    model: ModelSpec,
    episode_length: int,
    history_len: int,
    ss_reset_frac: float,
    initialize_each_episode: bool = False,
    reset_std: Optional[Array] = None,
    rollout_bound: Optional[RolloutBound] = None,
):
    """JIT rollout returning trajectory, final state/history, key and reset count.

    Trajectory is [T, paths, states]. initialize_each_episode redraws all seeds
    when init_state_fn exists; otherwise ss_reset_frac applies. The optional
    bound checks seeds after ordinary resets and also every next-state proposal.
    """
    if rollout_bound is not None and history_len > 1:
        raise ValueError(
            "rollout_max_sigma is not supported for sequence networks: "
            "training windows would cross replaced paths."
        )

    @jax.jit
    def rollout_fn(
        state: TrainState,
        shock_scale: Array = jnp.array(1.0),
    ) -> Tuple[Array, Array, Optional[Array], Array, Optional[Array]]:
        key, episode_key, reset_key = jax.random.split(state.key, 3)
        ep_states = state.episode_state
        init_history = state.history_state
        if initialize_each_episode and model.init_state_fn is not None:
            ep_states = model.init_state_fn(
                reset_key, ep_states.shape[0], model.constants
            )
            init_history = None
        elif ss_reset_frac > 0.0:
            assert model.steady_state_fn is not None, (
                "ss_reset_frac>0 requires a model with steady_state_fn"
            )
            ss_state, _ = model.steady_state_fn(model.constants)
            ep_states, reset_idx = _ss_reset(
                reset_key, ep_states, ss_reset_frac, ss_state, reset_std
            )
            if history_len > 1 and init_history is not None:
                init_history = init_history.at[reset_idx].set(
                    make_constant_history(ep_states[reset_idx], history_len)
                )
        replacements = None
        if history_len > 1:
            trajectory, final_state, final_history = run_episode_with_history(
                model,
                state.params,
                ep_states,
                episode_key,
                episode_length,
                history_len,
                shock_scale=shock_scale,
                init_history=init_history,
            )
        else:
            trajectory, final_state, replacements = _run_episode(
                model,
                state.params,
                ep_states,
                episode_key,
                episode_length,
                shock_scale=shock_scale,
                bound=rollout_bound,
            )
            final_history = state.history_state
        return trajectory, final_state, final_history, key, replacements

    return rollout_fn


def make_cycle_step(
    rollout_fn: Callable,
    grad_step: Callable,
    model: ModelSpec,
    batch_size: int,
    n_epochs_per_rollout: int,
    n_minibatches_per_epoch: Optional[int],
    history_len: int = 1,
    sorted_within_batch: bool = False,
    replay_hook: Optional[Tuple[Callable, Callable]] = None,
    rollout_bound: Optional[RolloutBound] = None,
):
    """Roll once, then run n_epochs sweeps of (state, batch, lr_scale, shock_scale).

    Sequence seeds use s_T with its final history; memoryless seeds keep s_{T-1}
    for bitwise compatibility.
    Sequence windows use this trajectory only, not the carried prefix. Sorted
    mode shuffles contiguous path-major chunks, which may cross path boundaries;
    otherwise shuffle individual rows. Drop incomplete minibatches unless the
    whole dataset is smaller than batch_size. Optional replay hooks write after
    rollout and append dataset rows; incompatible with sorted/sequence modes.
    """
    if replay_hook is not None and sorted_within_batch:
        raise ValueError(
            "replay_buffer.enabled and sorted_within_batch are incompatible: "
            "buffer rows break the trajectory-contiguous-chunk semantics that "
            "sorted_within_batch relies on. Disable one."
        )
    if replay_hook is not None and history_len > 1:
        raise NotImplementedError(
            "Replay buffer for sequence networks (history_len > 1) is a v2 "
            "follow-up. v1 supports MLP only."
        )
    if sorted_within_batch and history_len > 1:
        raise ValueError(
            "sorted_within_batch=True is not supported for sequence networks "
            "(history_len > 1): sequence training operates on [batch, H, n_states] "
            "history windows rather than flat trajectory slices. Disable "
            "sorted_within_batch or use a non-sequence network."
        )

    def cycle_step(
        state: TrainState,
        lr_scale: Array,
        shock_scale: Array = jnp.array(1.0),
    ) -> Tuple[TrainState, Metrics]:
        trajectory, final_after_T, final_history, new_key, replacements = rollout_fn(
            state, shock_scale
        )
        state = state._replace(
            episode_state=final_after_T if history_len > 1 else trajectory[-1],
            key=new_key,
            history_state=final_history,
        )

        if replay_hook is not None:
            state = replay_hook[0](state, trajectory, shock_scale)

        if history_len > 1:
            dataset = build_history_windows(trajectory, history_len)
        elif sorted_within_batch:
            dataset = jnp.transpose(trajectory, (1, 0, 2)).reshape(-1, model.n_states)
        else:
            dataset = trajectory.reshape(-1, model.n_states)

        if replay_hook is not None:
            state, mixed = replay_hook[1](state, dataset)
            if rollout_bound is not None and mixed.shape[0] > dataset.shape[0]:
                # Resumed replay may contain old, unbounded rows (or float32
                # rounding may put a row over the threshold). Use live rows instead.
                buffered = mixed[dataset.shape[0] :]
                fallback = dataset[jnp.arange(buffered.shape[0]) % dataset.shape[0]]
                buffered = jnp.where(
                    rollout_bound.outside(buffered)[:, None], fallback, buffered
                )
                mixed = jnp.concatenate([dataset, buffered])
            dataset = mixed

        n_samples = dataset.shape[0]
        n_mbs_available = max(1, n_samples // batch_size)
        n_mbs = (
            min(n_minibatches_per_epoch, n_mbs_available)
            if n_minibatches_per_epoch is not None
            else n_mbs_available
        )

        # Average minibatch losses, but retain peak grad_norm to expose update spikes.
        last_metrics = None
        loss_acc = jnp.array(0.0)
        grad_max = jnp.array(0.0)
        eq_acc: Optional[Dict[str, Array]] = None
        n_steps = 0
        for _ in range(n_epochs_per_rollout):
            perm_key, state_key = jax.random.split(state.key)
            state = state._replace(key=state_key)
            if sorted_within_batch and history_len == 1:
                batch_perm = jax.random.permutation(perm_key, n_mbs_available)
            else:
                perm = jax.random.permutation(perm_key, n_samples)
            for mb_idx in range(n_mbs):
                if sorted_within_batch and history_len == 1:
                    b = batch_perm[mb_idx]
                    start = b * batch_size
                    minibatch = jax.lax.dynamic_slice_in_dim(dataset, start, batch_size)
                else:
                    idx = perm[mb_idx * batch_size : (mb_idx + 1) * batch_size]
                    minibatch = dataset[idx]
                state, last_metrics = grad_step(state, minibatch, lr_scale, shock_scale)
                loss_acc = loss_acc + last_metrics.loss
                grad_max = jnp.maximum(grad_max, last_metrics.grad_norm)
                if eq_acc is None:
                    eq_acc = {k: v * 0.0 for k, v in last_metrics.residuals.items()}
                for k, v in last_metrics.residuals.items():
                    eq_acc[k] = eq_acc[k] + v
                n_steps += 1

        state = state._replace(episode=state.episode + 1)

        if n_steps == 0 or last_metrics is None:
            return state, last_metrics
        n_steps_f = float(n_steps)
        avg_loss = loss_acc / n_steps_f
        avg_eq = {k: v / n_steps_f for k, v in (eq_acc or {}).items()}
        aggregated = Metrics(
            loss=avg_loss,
            residuals=avg_eq,
            grad_norm=grad_max,
            rollout_replacements=replacements,
        )
        return state, aggregated

    return cycle_step
