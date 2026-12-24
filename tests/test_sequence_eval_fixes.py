"""Regression cases for conditional diagnostics, GIRF residuals and log parsing."""

from typing import get_args, get_type_hints

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from deqn_jax.evaluate.diagnostics import euler_equation_errors, stability_check
from deqn_jax.types import ModelSpec


@pytest.mark.parametrize("two_stage", [False, True])
@pytest.mark.parametrize("conditional", [False, True])
def test_disaster_only_diagnostics_integrate_or_label_draw(conditional, two_stage):
    model = ModelSpec(
        name="disaster_only",
        n_states=1,
        n_policies=1,
        n_shocks=0,
        constants={"p_disaster": 0.25},
        equation_names=("eq",),
        steady_state_fn=lambda c: (jnp.zeros(1), jnp.zeros(1)),
        step_fn=lambda s, p, shock, c, d_disaster=0.0: s * 0.0 + d_disaster,
        equations_fn=lambda s, p, sn, pn, c: {"eq": sn[:, 0] - 0.1},
    )
    if two_stage:
        model = model._replace(
            inside_fn=model.equations_fn,
            combine_fn=lambda s, p, inside, c: inside,
        )
    result = euler_equation_errors(
        lambda s: jnp.zeros_like(s),
        model,
        n_periods=6,
        burn_in=0,
        conditional_expectation=conditional,
    )
    if conditional or two_stage:
        np.testing.assert_allclose(result["residuals"], 0.15, atol=1e-15)
        assert "disaster" in result["measure"]
        assert "exact" in result["measure"]
    else:
        assert "single draw" in result["measure"]
        assert "deterministic" not in result["measure"]


def test_stability_return_annotation_includes_floats():
    value_type = get_args(get_type_hints(stability_check)["return"])[1]
    assert set(get_args(value_type)) == {bool, float}


def test_girf_keeps_shocked_equation_residuals(monkeypatch):
    from deqn_jax.evaluate import irf

    def fake_run(net, model, name, size, horizon):
        return {
            "period": [0, 1],
            "x": [4.0, 5.0 + size],
            "eq": [float("nan"), 0.25 + size],
            "_equation_names": ["eq"],
        }

    monkeypatch.setattr(irf, "run_irf", fake_run)
    result = irf.run_girf(None, None, "shock", 1.0, 1)
    assert result["x"] == [0.0, 1.0]
    assert np.isnan(result["eq"][0])
    assert result["eq"][1] == 1.25


def test_log_parser_accepts_space_padded_episode_numbers():
    from deqn_jax.plots.compare import _extract_history_from_block

    result = _extract_history_from_block(
        "[  1/100] loss=1.2e-3 | grad=2.0e+1\n"
        "[ 20/100] loss=9e-4 | grad=1.0\n"
        "[100/100] loss=1e-4 | grad=0.1\n"
    )
    np.testing.assert_array_equal(result["episodes"], [1, 20, 100])


@pytest.mark.parametrize("evaluation", [False, True])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_disaster_multiplier_preserves_legacy_precision(dtype, evaluation):
    from deqn_jax.training.shocks import simulation_step

    def step(state, policy, shock, constants, d_disaster):
        assert d_disaster.dtype == jnp.float32
        return jnp.exp(-0.2 * d_disaster)[:, None]

    model = ModelSpec(
        name="rng_dtype",
        n_states=1,
        n_policies=1,
        n_shocks=0,
        constants={"p_disaster": 0.25},
        equations_fn=lambda *a: {},
        step_fn=step,
    )
    key = jax.random.PRNGKey(0)
    if evaluation:
        from deqn_jax.evaluate.simulate import eval_rollout

        _, _, disaster_key = jax.random.split(key, 3)
        expected = (jax.random.uniform(disaster_key, (1,)) < 0.25).astype(jnp.float32)

        def eval_step(state, shock, disaster):
            return (step(state, None, shock, model.constants, disaster),)

        actual = eval_rollout(
            model,
            jnp.zeros((1, 1), dtype=dtype),
            key,
            1,
            eval_step,
            lambda t, outputs: None,
        )
    else:
        _, disaster_key = jax.random.split(key)
        expected = (jax.random.uniform(disaster_key, (128,)) < 0.25).astype(jnp.float32)
        actual, _ = simulation_step(
            model, lambda s: jnp.zeros_like(s), jnp.zeros((128, 1), dtype=dtype), key
        )
    np.testing.assert_array_equal(actual[:, 0], jnp.exp(-0.2 * expected))


def test_disaster_dtype_change_would_change_decisions():
    from deqn_jax.training.shocks import maybe_draw_disaster

    model = ModelSpec(
        name="rng",
        n_states=1,
        n_policies=1,
        n_shocks=0,
        constants={"p_disaster": 0.25},
        equations_fn=lambda *a: {},
        step_fn=lambda *a, d_disaster=0.0: None,
    )
    key = jax.random.PRNGKey(0)
    original = maybe_draw_disaster(key, 128, model)
    # Existing uniform uses JAX's configured default dtype (fp64 here).
    decisions64 = jax.random.uniform(key, (128,), dtype=jnp.float64) < 0.25
    decisions32 = jax.random.uniform(key, (128,), dtype=jnp.float32) < 0.25
    np.testing.assert_array_equal(original, decisions64.astype(jnp.float32))
    assert not jnp.array_equal(decisions64, decisions32)
    # The real disaster transition computes this multiplier before promotion
    # to state dtype; even casting just the indicator changes fp64 trajectories.
    factor32 = jnp.exp(-0.2 * jnp.ones(1, dtype=jnp.float32)).astype(jnp.float64)
    factor64 = jnp.exp(-0.2 * jnp.ones(1, dtype=jnp.float64))
    assert not jnp.array_equal(factor32, factor64)
