"""Shared evaluation rollout loop (using ``training.shocks``) and memoryless-policy guard."""

from typing import Any, Callable, Optional, Tuple

import jax
import jax.numpy as jnp

from deqn_jax.training.shocks import (
    disaster_branches,
    draw_shock,
    draw_training_shocks,
    has_discrete_chain,
    maybe_draw_disaster,
)

StepFn = Callable[[Any, Any, Optional[Any]], Tuple]
RecordFn = Callable[[int, Tuple], Any]


def reject_sequence_policy(policy_net: Any, caller: str) -> None:
    """Raise ``NotImplementedError`` if ``policy_net`` is a sequence policy (has ``history_len``)."""
    if hasattr(policy_net, "history_len"):
        raise NotImplementedError(
            f"{caller} evaluates a memoryless policy on [1, n_states] states and "
            f"does not support sequence networks (history_len={policy_net.history_len}): "
            "calling it on 2D states would silently score a different policy."
        )


def _clip(model, state):
    """Trajectory-propagation clip (identity when the model has none)."""
    return model.clip_state_fn(state) if model.clip_state_fn is not None else state


def _rollout(model, state, n_periods, step_fn, record, draw, after_step):
    for t in range(n_periods):
        shock, d_disaster = draw(state)
        outputs = step_fn(state, shock, d_disaster)
        if record(t, outputs):
            break
        state = _clip(model, outputs[0])
        if after_step is not None:
            after_step(t, state)
    return state


def eval_rollout(
    model,
    state,
    key,
    n_periods: int,
    step_fn: StepFn,
    record: RecordFn,
    after_step: Optional[Callable[[int, Any], None]] = None,
):
    """Run a stochastic ``[1, n_states]`` rollout for ``n_periods`` and return the final state.

    Splits ``key`` per step as ``(key, shock, disaster)`` when ``p_disaster > 0``
    and ``(key, shock)`` otherwise. ``step_fn(state, shock, d_disaster)`` returns
    ``(next_state, ...)`` with ``d_disaster=None`` when ``p_disaster <= 0``.
    ``record(t, outputs)`` runs before ``clip_state_fn``; returning truthy stops
    with the pre-step state.
    """
    has_disaster = len(disaster_branches(model)) > 1
    if has_disaster and has_discrete_chain(model):
        raise NotImplementedError(
            "eval_rollout does not support a model that is both a discrete "
            "Markov chain (transition_matrix set) and disaster-capable "
            "(p_disaster > 0): the order in which the chain draw and the "
            "Bernoulli draw consume the PRNG key is undefined, so any choice "
            "here would silently fix a convention. Define it in "
            "training/shocks.py first."
        )

    def draw(state):
        nonlocal key
        if has_disaster:
            key, shock_key, d_key = jax.random.split(key, 3)
            shock = draw_training_shocks(shock_key, 1, model.n_shocks)
            return shock, maybe_draw_disaster(d_key, 1, model)
        key, shock_key = jax.random.split(key)
        return draw_shock(model, shock_key, state), None

    return _rollout(model, state, n_periods, step_fn, record, draw, after_step)


def deterministic_rollout(
    model,
    state,
    n_periods: int,
    step_fn: StepFn,
    record: RecordFn,
):
    """Run a zero-shock rollout (the IRF path). No PRNG is consumed."""
    zero_shock = jnp.zeros((1, model.n_shocks))
    return _rollout(
        model,
        state,
        n_periods,
        step_fn,
        record,
        lambda _state: (zero_shock, None),
        None,
    )
