"""Shock draws, discrete-chain detection, and disaster-branch helpers for rollouts and loss."""

import inspect
from typing import Any, Callable, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
from jax import Array


def has_discrete_chain(model) -> bool:
    """Whether ``model`` declares a finite-state Markov-chain shock."""
    return (
        getattr(model, "transition_matrix", None) is not None
        and getattr(model, "z_state_idx", None) is not None
    )


def step_accepts_disaster(step_fn: Callable) -> bool:
    """Whether ``step_fn`` accepts ``d_disaster`` (or ``**kwargs``); trace-time bool."""
    try:
        parameters = inspect.signature(step_fn).parameters
    except (ValueError, TypeError):
        return False
    return "d_disaster" in parameters or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
    )


def disaster_branches(model) -> Tuple[Tuple[float, Dict[str, Any]], ...]:
    """``((1.0, {}),)`` if ``p_disaster <= 0``, else ``((1-p, {d_disaster:0}), (p, {d_disaster:1}))``."""
    p = float((model.constants or {}).get("p_disaster", 0.0))
    if p <= 0.0:
        return ((1.0, {}),)
    if not step_accepts_disaster(model.step_fn):
        raise ValueError(
            f"model {model.name!r} has p_disaster={p} but its step_fn takes no "
            "d_disaster argument, so the risk would be dropped from the expectation"
        )
    return (
        (1.0 - p, {"d_disaster": 0.0}),
        (p, {"d_disaster": 1.0}),
    )


def draw_training_shocks(
    key: Array,
    batch_size: int,
    n_shocks: int,
    shock_scale: Any = 1.0,
    shock_mask: Optional[Array] = None,
) -> Array:
    """Draw ``[batch, n_shocks]`` standard normals scaled by ``shock_scale`` and ``shock_mask``."""
    shock = jax.random.normal(key, (batch_size, n_shocks))
    shock = shock * jnp.asarray(shock_scale)
    if shock_mask is not None:
        shock = shock * jnp.asarray(shock_mask)
    return shock


def draw_discrete_shocks(
    key: Array,
    current_z: Array,
    transition_matrix: Array,
) -> Array:
    """Sample next-period ``z' ~ Categorical(Π[z])`` (``[batch]`` int32); unaffected by ``shock_scale``/``shock_mask``."""
    log_probs = jnp.log(transition_matrix + 1e-30)
    rows = log_probs[current_z]
    return jax.random.categorical(key, rows, axis=-1).astype(jnp.int32)


def neutral_shock(model, state: Array, *, dtype: Any = None) -> Array:
    """Zero Gaussian shock ``[B, n_shocks]`` or current discrete-chain index ``[B]`` int32."""
    if has_discrete_chain(model):
        cur = state[:, -1, :] if state.ndim == 3 else state
        return cur[:, int(model.z_state_idx)].astype(jnp.int32)
    return jnp.zeros((state.shape[0], model.n_shocks), dtype=dtype)


def draw_shock(
    model,
    key: Array,
    state: Array,
    shock_scale: Any = 1.0,
    shock_mask: Optional[Array] = None,
) -> Array:
    """Draw one step's shock for ``model`` (discrete chain or Gaussian)."""
    if has_discrete_chain(model):
        z_idx = int(model.z_state_idx)
        current_z = state[:, z_idx].astype(jnp.int32)
        return draw_discrete_shocks(
            key, current_z, jnp.asarray(model.transition_matrix)
        )
    return draw_training_shocks(
        key, state.shape[0], model.n_shocks, shock_scale, shock_mask
    )


def maybe_draw_disaster(
    key: Array,
    batch_size: int,
    model,
) -> Optional[Array]:
    """Draw ``[batch]`` float32 Bernoulli(``p_disaster``), or ``None`` if inactive."""
    branches = disaster_branches(model)
    if len(branches) == 1:
        return None
    p = branches[1][0]
    u = jax.random.uniform(key, (batch_size,))
    return (u < p).astype(jnp.float32)


def simulation_step(
    model,
    policy_fn: Callable[[Array], Array],
    state: Array,
    key: Array,
    shock_scale: Any = 1.0,
    shock_mask: Optional[Array] = None,
) -> Tuple[Array, Array]:
    """One rollout step ``-> (next_state, shock)`` with discrete/Gaussian shock and optional disaster draw."""
    batch_size = state.shape[0]
    shock_key, disaster_key = jax.random.split(key)

    shock = draw_shock(model, shock_key, state, shock_scale, shock_mask)
    policy = policy_fn(state)

    d_disaster = maybe_draw_disaster(disaster_key, batch_size, model)
    if d_disaster is None:
        next_state = model.step_fn(state, policy, shock, model.constants)
    else:
        next_state = model.step_fn(
            state,
            policy,
            shock,
            model.constants,
            d_disaster=d_disaster,
        )
    return next_state, shock
