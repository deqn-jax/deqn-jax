"""The risky anchor satisfies its defining conditions and reaches the network."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from deqn_jax.config import TrainConfig
from deqn_jax.models import load_model
from deqn_jax.models.disaster import risky_anchor as anchor_module
from deqn_jax.models.disaster.risky_anchor import risky_anchor
from deqn_jax.networks.linear_plus_mlp import anchor_kwargs
from deqn_jax.training.assemble import calibrate_model
from deqn_jax.training.linearize import linearize_model
from deqn_jax.training.loss import expected_residuals


def _model(p, theta, **config):
    return calibrate_model(
        load_model("disaster"),
        TrainConfig(
            model="disaster",
            constants={"p_disaster": p, "theta_disaster": theta},
            verbose=False,
            **config,
        ),
    )


@pytest.mark.parametrize("p, theta", [(0.01, 0.15), (0.10, 0.05)])
def test_anchor_rests_and_prices_risk_to_first_order(p, theta):
    model = _model(p, theta)
    s, y = model.steady_state_fn(model.constants)
    P, _ = linearize_model(model, verbose=False)

    no_shock = jnp.zeros((1, model.n_shocks))
    rest = model.step_fn(s[None], y[None], no_shock, model.constants)[0]
    np.testing.assert_allclose(rest, s, atol=1e-10)

    def residual(u):
        res = expected_residuals(
            model,
            jax.vmap(lambda x: y + P @ (x - s)),
            (s + u)[None],
            expectation_type="quadrature",
            n_quadrature_points=3,
        )
        return jnp.stack([res[name][0] for name in model.equation_names])

    zero = jnp.zeros(model.n_states)
    np.testing.assert_allclose(residual(zero), 0.0, atol=1e-9)
    np.testing.assert_allclose(jax.jacfwd(residual)(zero), 0.0, atol=1e-8)


def test_network_and_linearization_share_the_anchor():
    model = _model(0.01, 0.15)
    s, y, P = risky_anchor(model.constants)
    kwargs = anchor_kwargs(model, None)
    np.testing.assert_array_equal(kwargs["ss_state"], s)
    np.testing.assert_array_equal(kwargs["ss_policy"], y)
    np.testing.assert_array_equal(kwargs["P"], P)


def test_masked_shocks_are_not_priced():
    masked = _model(0.01, 0.05, shock_mask=[0, 0, 0, 0, 0])
    full = _model(0.01, 0.05)
    k_masked = masked.steady_state_fn(masked.constants)[0][1]
    k_full = full.steady_state_fn(full.constants)[0][1]
    assert abs(float(k_masked) - 27.58984) < 1e-4
    assert abs(float(k_full) - 27.71502) < 1e-4


def test_anchor_is_solved_in_fp64_for_an_fp32_run(monkeypatch):
    constants = _model(0.01, 0.05).constants
    want = risky_anchor(constants)
    monkeypatch.setattr(anchor_module, "_anchor_cache", {})
    with jax.enable_x64(False):
        got = risky_anchor(constants)
    for a, b in zip(got, want):
        assert a.dtype == jnp.float32
        np.testing.assert_allclose(a, b, rtol=2e-7, atol=2e-7)


def test_recalibrating_without_risk_restores_the_deterministic_anchor():
    config = TrainConfig(model="disaster", constants={"p_disaster": 0.0}, verbose=False)
    fresh = calibrate_model(load_model("disaster"), config)
    again = calibrate_model(_model(0.01, 0.05), config)
    assert again.anchor_slope_fn is None
    np.testing.assert_array_equal(
        again.steady_state_fn(again.constants)[0],
        fresh.steady_state_fn(fresh.constants)[0],
    )


def test_unreachable_calibration_is_refused():
    # Without Gaussian risk the branch folds back near p_disaster = 0.0894.
    model = _model(0.10, 0.05, shock_mask=[0, 0, 0, 0, 0])
    with pytest.raises(RuntimeError, match="continuation stopped at p_disaster=0.089"):
        model.steady_state_fn(model.constants)
