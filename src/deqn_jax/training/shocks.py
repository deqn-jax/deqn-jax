"""Shock-drawing helpers for rollout, evaluation, and IRF paths.

Training rollouts (``episode.run_episode`` via ``simulation_step``) and
evaluation simulation (``evaluate.simulate``) share these helpers for
sampling the shocks that drive the state forward, so the disaster
indicator, the curriculum ``shock_scale`` and the ``shock_mask`` reach
the rollout as well as the loss.

- ``has_discrete_chain``: whether a model carries a finite-state Markov chain.
- ``disaster_branches``: discrete disaster mixture branches
  ``(probability, step_kwargs)`` shared by residual expectations,
  linearization, simulation draws and evaluation.
- ``draw_training_shocks``: Gaussian draws with curriculum scale + mask.
- ``draw_discrete_shocks``: next-z categorical draws for a finite Markov
  chain.
- ``draw_shock``: dispatches to ``draw_discrete_shocks`` or
  ``draw_training_shocks`` for one rollout step.
- ``maybe_draw_disaster``: Bernoulli(p_disaster) draw when
  ``disaster_branches`` has an active disaster branch; else ``None``.
- ``step_accepts_disaster``: signature introspection helper. Called
  at setup time (outside JIT).
- ``simulation_step``: one-step roll-forward that composes the above
  and dispatches to ``step_fn`` with or without the disaster kwarg.
"""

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
    """Does ``step_fn`` accept a ``d_disaster`` kwarg, by name or via ``**kwargs``?

    Inspected from the function signature. Safe to call at setup time
    (outside JIT); returns a plain Python bool that becomes a
    compile-time constant when used inside a JIT-compiled function.
    """
    try:
        parameters = inspect.signature(step_fn).parameters
    except (ValueError, TypeError):
        return False
    return "d_disaster" in parameters or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
    )


def disaster_branches(model) -> Tuple[Tuple[float, Dict[str, Any]], ...]:
    """Discrete disaster mixture branches as ``(probability, step_kwargs)`` pairs.

    Returns ``((1.0, {}),)`` when ``p_disaster <= 0``, and
    ``((1.0 - p, {"d_disaster": 0.0}), (p, {"d_disaster": 1.0}))`` when active.
    Raises when the risk is positive but ``step_fn`` cannot take the branch.
    """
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
    """Draw ``[batch, n_shocks]`` Gaussian shocks with curriculum scale + mask.

    ``shock_scale`` can be a scalar (ramps all shock dimensions together)
    or a length-``n_shocks`` vector (per-dimension ramp). ``shock_mask``,
    when provided, is a length-``n_shocks`` vector of 0/1 entries that
    zeros specific shock dimensions (used for shock ablations).

    Both are multiplicative, so ``shock_scale=0`` zeroes these Gaussian
    shocks. Disaster indicators and discrete-chain draws do not go through
    this function and are unaffected.
    """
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
    """Sample next-z categorical indices from a finite Markov chain.

    For each batch element b, draws ``z_{t+1}[b] ~ Multinomial(Π[z_t[b]])``
    using ``jax.random.categorical`` on log-probabilities of the row of Π
    indexed by the current z-state.

    Args:
        key: PRNG key.
        current_z: Current z-state indices, shape ``[batch]`` int32.
        transition_matrix: Π of shape ``[K, K]``, rows must sum to 1.

    Returns:
        ``[batch]`` int32 of next-z indices in ``[0, K)``.

    The shock returned is the *next-period* z (what step_fn embeds into
    state, conventionally at ``state[z_state_idx]``). Curriculum scale
    and shock_mask are not applied — discrete chains have no continuous
    magnitude to ramp; curriculum on a discrete chain would mean
    something model-specific (e.g. concentrating mass on the central
    state) and is left to the caller.
    """
    log_probs = jnp.log(transition_matrix + 1e-30)  # [K, K]
    rows = log_probs[current_z]  # [batch, K]
    return jax.random.categorical(key, rows, axis=-1).astype(jnp.int32)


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
    """Draw per-sample Bernoulli(p_disaster) if the model supports disasters.

    Returns a flat ``[batch]`` array of 0/1 float32 values, or ``None`` when
    ``disaster_branches(model)`` has no active disaster branch. ``None`` is
    the caller's signal to call ``step_fn`` without the ``d_disaster`` kwarg.
    """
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
    """One rollout step under training-time shock conventions.

    Returns ``(next_state, shock)``. Dispatches to ``draw_shock`` (discrete
    chain or Gaussian) and draws a per-sample disaster indicator via
    ``maybe_draw_disaster`` when the model has an active disaster branch.
    """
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
