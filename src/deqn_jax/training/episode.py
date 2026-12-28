"""JIT-compatible lax.scan rollouts with shared simulation shock conventions."""

from typing import Any, Callable, NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp
from jax import Array, lax

from deqn_jax.training.shocks import simulation_step
from deqn_jax.types import ModelSpec

# Keep restart draws in a separate domain from either child of split(key).
_RESET_KEY_TAG = 0x424F554E


def draw_ergodic_reset(
    key: Array, shape: Tuple[int, ...], center: Array, std: Array, width: float = 1.5
) -> Array:
    """Draw a steady-state perturbation in units of the ergodic std."""
    noise = jax.random.uniform(key, shape, minval=-width, maxval=width)
    return center + noise * std


class RolloutBound(NamedTuple):
    max_sigma: float
    center: Array
    std: Array

    def mean_square(self, states: Array) -> Array:
        """Squared RMS distance from the center, in standard deviations."""
        active = self.std > 0
        scaled = (states - self.center) / jnp.where(active, self.std, 1)
        return jnp.sum(jnp.where(active, scaled**2, 0), axis=-1) / jnp.maximum(
            jnp.sum(active), 1
        )

    def outside(self, states: Array) -> Array:
        rms = jnp.sqrt(self.mean_square(states))
        return (rms > self.max_sigma) | ~jnp.all(jnp.isfinite(states), axis=-1)

    def replace(self, states: Array, key: Array) -> Tuple[Array, Array]:
        outside = self.outside(states)

        def redraw():
            fresh = draw_ergodic_reset(
                key, states.shape, self.center, self.std, min(1.5, self.max_sigma)
            ).astype(states.dtype)
            # Rounding at very tight bounds can put a fresh draw outside.
            fresh = jnp.where(
                self.outside(fresh)[:, None], self.center.astype(states.dtype), fresh
            )
            return jnp.where(outside[:, None], fresh, states)

        return lax.cond(jnp.any(outside), redraw, lambda: states), jnp.sum(
            outside, dtype=jnp.int32
        )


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

    trajectory, final_state, _ = _run_episode(
        model, policy_fn, init_state, key, episode_length, shock_scale, shock_mask
    )
    return trajectory, final_state


def _run_episode(
    model: ModelSpec,
    policy_fn: Callable[[Array], Array],
    init_state: Array,
    key: Array,
    episode_length: int,
    shock_scale: Any = 1.0,
    shock_mask: Optional[Array] = None,
    bound: Optional[RolloutBound] = None,
) -> Tuple[Array, Array, Optional[Array]]:
    """Optionally replace training continuations without changing shock keys."""
    replacements = None
    if bound is not None:
        init_state, replacements = bound.replace(
            init_state, jax.random.fold_in(key, _RESET_KEY_TAG)
        )

    def scan_fn(carry, _):
        state, key, replacements = carry
        key, step_key = jax.random.split(key)

        next_state, _ = simulation_step(
            model,
            policy_fn,
            state,
            step_key,
            shock_scale=shock_scale,
            shock_mask=shock_mask,
        )

        if bound is not None:
            next_state, count = bound.replace(
                next_state, jax.random.fold_in(step_key, _RESET_KEY_TAG)
            )
            assert replacements is not None
            replacements = replacements + count

        return (next_state, key, replacements), state

    (final_state, _, replacements), trajectory = lax.scan(
        scan_fn, (init_state, key, replacements), None, length=episode_length
    )
    return trajectory, final_state, replacements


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
