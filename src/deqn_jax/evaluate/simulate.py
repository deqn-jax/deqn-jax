"""Shared eval-rollout loop and memoryless-policy guard.

Every evaluation-side simulation (Euler residuals, simulated moments,
stability, the deterministic IRF path) is the same loop: draw a shock, step,
record, clip, repeat. The loop lives here once; callers supply the per-step
function (still JIT-compiled on their side) and a ``record`` callback.

Shock dispatch, discrete-chain detection and disaster branches come directly
from ``deqn_jax.training.shocks`` so the evaluator samples from the same
primitives the trainer does.
"""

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

# ``step_fn(state, shock, d_disaster) -> outputs``; ``outputs[0]`` must be the
# next state, the rest is whatever the caller wants to record.
StepFn = Callable[[Any, Any, Optional[Any]], Tuple]
# ``record(t, outputs) -> bool``; return truthy to stop the rollout early.
RecordFn = Callable[[int, Tuple], Any]


def reject_sequence_policy(policy_net: Any, caller: str) -> None:
    """Refuse sequence networks on memoryless evaluation paths.

    Sequence policies (LSTM, Transformer — identified by a ``history_len``
    attribute) treat a 2D ``[T, n_states]`` input as a single unbatched history
    window rather than a batch of memoryless states, so passing ``[1, n_states]``
    silently scores a 1-step window instead of the trained sequence policy.
    """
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
    """Run a stochastic single-path rollout, recording each period.

    Args:
        model: ModelSpec (used for ``n_shocks``, the discrete chain, the
            disaster draw, and ``clip_state_fn``).
        state: ``[1, n_states]`` start state.
        key: PRNG key. Split per period — ``split(key, 3)`` when the model
            has disaster risk (key, shock, disaster), ``split(key)``
            otherwise. This order is the historical one and is what makes
            reported numbers reproducible across releases.
        n_periods: number of steps.
        step_fn: ``(state, shock, d_disaster) -> outputs`` with
            ``outputs[0]`` the next state. Callers pass their own JIT'd
            step; ``d_disaster`` is ``None`` when the model has no disaster
            branch (``p_disaster <= 0``), and a per-step Bernoulli(p_disaster)
            indicator array otherwise.
        record: ``(t, outputs) -> bool``; called after the step, before
            the clip. Return truthy to stop (the rollout then leaves
            ``state`` at the *pre*-step value, as the hand-rolled loops did).
        after_step: optional ``(t, state)`` hook called after the clip.

    Returns:
        The final state.

    Raises:
        NotImplementedError: for a model that is both a discrete chain and
            disaster-capable.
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
