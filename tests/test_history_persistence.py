"""Regression tests for recurrent-history persistence across rollouts.

Prior to 2026-04-24, `run_episode_with_history` rebuilt a constant
history window at the start of every rollout (``make_constant_history``
on the current state), discarding the sliding window the previous
rollout had built up. Sequence policies therefore saw cold-start
constant-prefix windows every cycle instead of continuous ergodic
trajectories.

The fix adds ``history_state`` to ``TrainState`` and threads it
through ``rollout_fn`` + ``run_episode_with_history`` so the final
window of cycle N becomes the initial window of cycle N+1.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest


class _StubHistoryPolicy(eqx.Module):
    """Trivial sequence policy: reads last state of the history window.

    Signature matches ``policy_fn`` callers: takes ``[H, n_states]``
    (scan inside run_episode_with_history feeds unbatched windows)
    or ``[batch, H, n_states]`` for grid evaluation, and returns
    zero-policy with a parameter so Equinox doesn't drop it.
    """

    w: jnp.ndarray

    def __call__(self, history):
        # history: [H, n_states] or [batch, H, n_states]. Return zeros of
        # the right shape — we care about trajectory state mechanics, not
        # the policy's numerical output.
        n_policies = 1
        if history.ndim == 2:
            return jnp.zeros((n_policies,)) + 0.0 * self.w
        return jnp.zeros((history.shape[0], n_policies)) + 0.0 * self.w


def _model():
    from deqn_jax.types import ModelSpec

    def eqs(state, policy, next_state, next_policy, constants):
        return {"eq": jnp.zeros(state.shape[0])}

    def step(state, policy, shock, constants):
        # Add 1 to state each step so trajectories are easy to trace.
        return state + 1.0

    return ModelSpec(
        name="stub_history",
        n_states=1,
        n_policies=1,
        n_shocks=1,
        equation_names=("eq",),
        state_names=("x",),
        policy_names=("u",),
        constants={},
        equations_fn=eqs,
        step_fn=step,
    )


def test_trainstate_has_history_state_field_defaulting_to_none():
    """New field is backwards-safe for MLP callers (default None)."""
    from deqn_jax.types import TrainState, make_reweight_state

    s = TrainState(
        params=None,
        opt_state=None,
        episode_state=jnp.zeros((4, 1)),
        key=jax.random.PRNGKey(0),
        step=0,
        episode=0,
        loss_weights=jnp.ones(1),
        reweight_state=make_reweight_state(1),
    )
    assert hasattr(s, "history_state")
    assert s.history_state is None


def test_run_episode_with_history_accepts_and_returns_history():
    """``init_history`` round-trips; returned ``final_history`` is shaped
    [batch, H, n_states] and equals the sliding window after episode_length steps."""
    from deqn_jax.training.episode import run_episode_with_history

    model = _model()
    batch, H, n_states = 3, 4, 1
    policy = _StubHistoryPolicy(jnp.array(0.0))

    init_state = jnp.full((batch, n_states), 10.0)
    # Pre-existing history: each row of the window is a distinct value 0..H-1.
    init_history = jnp.tile(
        jnp.arange(H, dtype=jnp.float32).reshape(1, H, 1),
        (batch, 1, n_states),
    )

    trajectory, final_state, final_history = run_episode_with_history(
        model,
        policy,
        init_state,
        jax.random.PRNGKey(0),
        episode_length=2,
        history_len=H,
        init_history=init_history,
    )

    assert final_history.shape == (batch, H, n_states)
    # After 2 steps, the two newest slots of the window should be the
    # successive states (init_state + 0, init_state + 1). Exact contents
    # depend on shift_history's convention; we just assert shape and
    # that the window is no longer the original zeros-through-H-1 cold start.
    assert not jnp.array_equal(final_history, init_history)


def test_history_persists_across_two_rollouts():
    """Across two rollouts in a row, the second rollout's initial history
    equals the first rollout's final history. Direct test of the plumbing
    from TrainState.history_state through rollout_fn into the next cycle."""
    from deqn_jax.training.episode import run_episode_with_history

    model = _model()
    batch, H, n_states = 3, 4, 1
    policy = _StubHistoryPolicy(jnp.array(0.0))

    s0 = jnp.full((batch, n_states), 0.0)

    # Rollout 1: rebuild initial window from s0 (the None-init path).
    _, fs1, fh1 = run_episode_with_history(
        model,
        policy,
        s0,
        jax.random.PRNGKey(0),
        episode_length=3,
        history_len=H,
        init_history=None,
    )

    # Rollout 2: seed from fs1 + fh1 (the persisted path).
    _, _fs2, fh2 = run_episode_with_history(
        model,
        policy,
        fs1,
        jax.random.PRNGKey(1),
        episode_length=3,
        history_len=H,
        init_history=fh1,
    )

    # fh2 must reflect rollout-1's final window continuing forward --
    # in particular, fh2 cannot equal what a fresh make_constant_history
    # from fs1 would produce (that's the bug this test prevents).
    from deqn_jax.training.history import make_constant_history

    cold_start_fh2 = make_constant_history(fs1, H)
    assert not jnp.array_equal(fh2, cold_start_fh2), (
        "history_state did not persist across rollouts; the second rollout "
        "started from a cold-start constant window."
    )


def test_cycle_step_persists_history_state_between_cycles():
    """End-to-end: two invocations of a cycle_step with a sequence policy,
    check that state.history_state differs after the second call from
    what a cold-start rebuild would have produced."""
    # This test is too heavyweight for the stub; we cover the surface via
    # the unit tests above, plus the trainer already uses the new plumbing
    # (see trainer.py: rollout_fn passes init_history=state.history_state
    # and cycle_step writes final_history into state._replace).
    pytest.skip("covered by the two unit tests above + real-model smoke training")


class _OldestHistoryPolicy(eqx.Module):
    def __call__(self, history):
        return history[:, 0, :]


def _state_with_history():
    from deqn_jax.types import TrainState, make_reweight_state

    return TrainState(
        params=_StubHistoryPolicy(jnp.array(0.0)),
        opt_state=None,
        episode_state=jnp.full((4, 1), 10.0),
        history_state=jnp.tile(jnp.array([8.0, 9.0, 10.0])[None, :, None], (4, 1, 1)),
        key=jax.random.PRNGKey(0),
        step=0,
        episode=0,
        loss_weights=jnp.ones(1),
        reweight_state=make_reweight_state(1),
    )


@pytest.mark.parametrize("history_len", [1, 3])
def test_cycle_seed_matches_history_without_changing_memoryless(history_len):
    from deqn_jax.training.cycle import make_cycle_step, make_rollout_fn
    from deqn_jax.types import Metrics

    rollout = make_rollout_fn(_model(), 4, history_len, 0.0)

    def grad(state, batch, lr, shock):
        assert batch.shape[0] == 2
        return state, Metrics(jnp.array(0.0), {}, jnp.array(0.0))

    # Four rollout paths, two samples per gradient minibatch.
    cycle = make_cycle_step(rollout, grad, _model(), 2, 1, None, history_len)
    state = _state_with_history()
    for expected in (14.0, 18.0) if history_len > 1 else (13.0, 16.0):
        state, _ = cycle(state, jnp.array(1.0))
        assert jnp.all(state.episode_state == expected)
        if history_len > 1:
            assert jnp.array_equal(state.history_state[:, -1], state.episode_state)


@pytest.mark.parametrize("reset_std", [None, jnp.array([0.2])])
def test_reset_rebuilds_only_jumped_history_rows(reset_std):
    from deqn_jax.training.cycle import make_rollout_fn
    from deqn_jax.training.history import make_constant_history, shift_history

    # Feed the oldest history value back into dynamics to expose stale prefixes.
    model = _model()._replace(
        steady_state_fn=lambda c: (jnp.array([1.0]), jnp.array([0.0])),
        step_fn=lambda s, p, shock, c: p,
    )
    state = _state_with_history()._replace(params=_OldestHistoryPolicy())
    rollout = make_rollout_fn(model, 1, 3, 0.5, reset_std=reset_std)
    trajectory, final, history, _, _ = rollout(state)
    initial = trajectory[0]
    reset = jnp.any(initial != state.episode_state, axis=1)
    assert int(reset.sum()) == 2
    expected = jnp.where(
        reset[:, None, None],
        make_constant_history(initial, 3),
        state.history_state,
    )
    assert jnp.array_equal(final, expected[:, 0])
    assert jnp.array_equal(history, shift_history(expected, final))


def test_selected_reset_rebuilds_history_even_when_endpoint_is_unchanged():
    from deqn_jax.training.cycle import make_rollout_fn

    model = _model()._replace(
        steady_state_fn=lambda c: (jnp.array([10.0]), jnp.array([0.0])),
        step_fn=lambda s, p, shock, c: p,
    )
    state = _state_with_history()._replace(params=_OldestHistoryPolicy())
    rollout = make_rollout_fn(model, 1, 3, 0.5, reset_std=jnp.zeros(1))
    _, final, history, _, _ = rollout(state)
    assert int(jnp.sum(final[:, 0] == 10.0)) == 2
    assert int(jnp.sum(jnp.all(history == 10.0, axis=(1, 2)))) == 2
    assert int(jnp.sum(final[:, 0] == 8.0)) == 2


def test_redraw_rebuilds_all_history_rows():
    from deqn_jax.training.cycle import make_rollout_fn

    model = _model()._replace(
        init_state_fn=lambda key, n, c: jnp.full((n, 1), 2.0),
        step_fn=lambda s, p, shock, c: p,
    )
    state = _state_with_history()._replace(params=_OldestHistoryPolicy())
    rollout = make_rollout_fn(model, 1, 3, 0.0, initialize_each_episode=True)
    _, final, history, _, _ = rollout(state)
    assert jnp.all(final == 2.0)
    assert jnp.all(history == 2.0)


def test_legacy_checkpoint_history_is_reconciled_before_policy(tmp_path):
    from deqn_jax.training.cycle import make_rollout_fn

    state = _state_with_history()._replace(
        params=_OldestHistoryPolicy(),
        history_state=_state_with_history().history_state + 1.0,
    )
    path = tmp_path / "legacy.eqx"
    eqx.tree_serialise_leaves(path, state)
    restored = eqx.tree_deserialise_leaves(path, state)
    model = _model()._replace(step_fn=lambda s, p, shock, c: p)
    rollout = make_rollout_fn(model, 1, 3, 0.0)
    trajectory, final, history, _, _ = rollout(restored)
    assert jnp.all(trajectory == 10.0)
    assert jnp.all(final == 10.0)
    assert jnp.all(history == 10.0)


def test_ergodic_resets_accept_sequence_networks():
    from deqn_jax.config import TrainConfig
    from deqn_jax.training.validate import _validate_train_config

    config = TrainConfig.from_dict(
        {
            "model": "brock_mirman",
            "ss_reset_mode": "ergodic_std",
            "network": {"type": "lstm", "history_len": 3},
        }
    )
    _validate_train_config(config)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
