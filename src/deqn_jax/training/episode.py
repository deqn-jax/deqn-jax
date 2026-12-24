"""JIT-compatible lax.scan rollouts with shared simulation shock conventions."""

from typing import Any, Callable, Optional, Tuple

import jax
from jax import Array, lax

from deqn_jax.training.shocks import simulation_step
from deqn_jax.types import EpisodeState, ModelSpec


def run_episode(
    model: ModelSpec,
    policy_fn: Callable[[Array], Array],
    init_state: Array,
    key: Array,
    episode_length: int = 100,
    shock_scale: Any = 1.0,
    shock_mask: Optional[Array] = None,
) -> Tuple[Array, Array]:
    """Return pre-transition trajectory s_0..s_{T-1} [T, batch, states] and final s_T.

    policy_fn accepts state batches. shock_scale and shock_mask multiply the
    Gaussian shocks at every step; discrete-chain/disaster draws are unaffected.
    """

    def scan_fn(carry: EpisodeState, _) -> Tuple[EpisodeState, Array]:
        state, key = carry.state, carry.key
        key, step_key = jax.random.split(key)

        next_state, _ = simulation_step(
            model,
            policy_fn,
            state,
            step_key,
            shock_scale=shock_scale,
            shock_mask=shock_mask,
        )

        new_carry = EpisodeState(state=next_state, key=key)
        return new_carry, state

    init_carry = EpisodeState(state=init_state, key=key)

    final_carry, trajectory = lax.scan(
        scan_fn,
        init_carry,
        None,
        length=episode_length,
    )

    return trajectory, final_carry.state


def sample_initial_states(
    model: ModelSpec,
    key: Array,
    batch_size: int,
) -> Array:
    """Use init_state_fn, else SS + N(0, 0.1²), else per-state U[0.1, 2.0]."""
    if model.init_state_fn is not None:
        return model.init_state_fn(key, batch_size, model.constants)

    if model.steady_state_fn is not None:
        ss_state, _ = model.steady_state_fn(model.constants)
        noise = jax.random.normal(key, (batch_size, model.n_states)) * 0.1
        return ss_state + noise

    return jax.random.uniform(
        key,
        (batch_size, model.n_states),
        minval=0.1,
        maxval=2.0,
    )


def run_episode_with_history(
    model: ModelSpec,
    policy_fn: Callable[[Array], Array],
    init_state: Array,
    key: Array,
    episode_length: int = 100,
    history_len: int = 10,
    shock_scale: Any = 1.0,
    shock_mask: Optional[Array] = None,
    init_history: Optional[Array] = None,
) -> Tuple[Array, Array, Array]:
    """Roll policy_fn([B, H, states]) while shifting history at every step.

    Return trajectory s_0..s_{T-1} [T, B, states], final s_T [B, states] and
    final_history [B, H, states]. Missing history tiles init_state; rows whose
    endpoint differs from init_state are rebuilt. Gaussian shock_scale/mask
    semantics match run_episode.
    """
    from deqn_jax.training.history import (
        align_history,
        make_constant_history,
        shift_history,
    )

    if init_history is None:
        init_history = make_constant_history(init_state, history_len)  # [B, H, D]
    else:
        init_history = align_history(init_history, init_state)

    def scan_fn(carry, _):
        state, history, key = carry
        key, step_key = jax.random.split(key)

        def _history_policy_fn(s):
            return policy_fn(history)

        next_state, _ = simulation_step(
            model,
            _history_policy_fn,
            state,
            step_key,
            shock_scale=shock_scale,
            shock_mask=shock_mask,
        )

        next_history = shift_history(history, next_state)

        return (next_state, next_history, key), state

    init_carry = (init_state, init_history, key)

    (final_state, final_history, _), trajectory = lax.scan(
        scan_fn,
        init_carry,
        None,
        length=episode_length,
    )

    return trajectory, final_state, final_history
