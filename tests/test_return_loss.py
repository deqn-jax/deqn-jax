"""Return condition (composite_loss.return_weight): zero-shock paths must come back."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from deqn_jax.config import TrainConfig
from deqn_jax.config.loss import CompositeLossConfig
from deqn_jax.training.composite_loss import (
    _return_loss,
    make_composite_loss,
    prepare_composite_data,
)
from deqn_jax.training.episode import RolloutBound
from deqn_jax.training.loss import compute_loss
from deqn_jax.training.validate import _check_resume_config
from deqn_jax.types import ModelSpec

STD = 2.0
METRIC = RolloutBound(3.0, jnp.array([10.0]), jnp.array([STD]))


def _model():
    """Closed loop s' - 10 = p(s): the policy is the next deviation."""
    return ModelSpec(
        name="toy",
        n_states=1,
        n_policies=1,
        n_shocks=1,
        equations_fn=lambda *a: {},
        step_fn=lambda s, p, shock, c: 10.0 + p,
        constants={},
    )


def _loss(factor, start_sigma, horizon=200):
    probes = jnp.array([[10.0 + STD * start_sigma], [10.0 - STD * start_sigma]])
    policy = lambda s: factor * (s - 10.0)
    return _return_loss(_model(), policy, METRIC, probes, horizon)


@pytest.mark.parametrize("factor", [0.0, 0.5, 0.996])
def test_returning_paths_cost_nothing_and_push_nothing(factor):
    # 0.996**200 = 0.45: just inside the limit of one half.
    value, grad = jax.value_and_grad(_loss)(factor, 3.0)
    assert float(value) == 0.0
    assert float(grad) == 0.0


def test_a_path_that_starts_near_may_stay_near():
    assert float(_loss(1.0, 0.4)) == 0.0
    assert float(_loss(1.0, 0.6)) > 0.0


@pytest.mark.parametrize("factor", [0.999, 1.0, 1.02])
def test_paths_that_stay_or_leave_are_penalized_by_log_excess(factor):
    value, grad = jax.value_and_grad(_loss)(factor, 2.0)
    # Limit is half the starting distance, so the excess is log(2 * factor**200).
    np.testing.assert_allclose(value, np.log(2 * factor**200) ** 2, rtol=1e-9)
    assert float(grad) > 0.0  # descent lowers the growth factor


@pytest.fixture(scope="module")
def brock_mirman():
    from deqn_jax.models import load_model
    from deqn_jax.training.linearize import linearize_model

    model = load_model("brock_mirman")
    P, Q = linearize_model(model, verbose=False)
    data = prepare_composite_data(model, P, Q, n_anchor_points=8, verbose=False)
    return model, data, lambda s: data.ss_policy + (s - data.ss_state) @ P.T


def test_composite_wiring(brock_mirman):
    model, data, stable = brock_mirman
    states = jnp.tile(data.ss_state[None, :], (4, 1))
    key = jax.random.PRNGKey(1)
    off = make_composite_loss(model, data)
    on = make_composite_loss(model, data, CompositeLossConfig(return_weight=2.0))

    total_off, eq_off = off(model, stable, states, key, mc_samples=2)
    total_on, eq_on = on(model, stable, states, key, mc_samples=2)
    assert "aux_return" not in eq_off
    # The stable first-order rule returns, so the total does not change at all.
    assert float(eq_on["aux_return"]) == 0.0
    assert float(total_on) == float(total_off)

    # Saving a constant 1.5 times too much settles at another capital stock.
    away = lambda s: jnp.broadcast_to(1.5 * data.ss_policy, (*s.shape[:-1], 1))
    total_off, _ = off(model, away, states, key, mc_samples=2)
    total_on, eq_on = on(model, away, states, key, mc_samples=2)
    assert float(eq_on["aux_return"]) > 0.0
    np.testing.assert_allclose(
        total_on - total_off, 2.0 * eq_on["aux_return"], rtol=1e-9
    )


def test_zero_weights_leave_terms_out(brock_mirman):
    model, data, stable = brock_mirman
    states = jnp.tile(data.ss_state[None, :], (4, 1))
    key = jax.random.PRNGKey(1)
    off = CompositeLossConfig(anchor_weight=0.0, jac_weight=0.0)
    total, logged = make_composite_loss(model, data, off)(model, stable, states, key)
    base, base_logged = compute_loss(model, stable, states, key)
    assert float(total) == float(base)
    assert logged.keys() == base_logged.keys()


def test_sparse_evaluation_is_all_or_nothing_at_the_stated_rate(brock_mirman):
    model, data, _ = brock_mirman
    states = jnp.tile(data.ss_state[None, :], (4, 1))
    away = lambda s: jnp.broadcast_to(1.5 * data.ss_policy, (*s.shape[:-1], 1))
    cfg = CompositeLossConfig(return_weight=1.0, return_horizon=20)
    every = make_composite_loss(model, data, cfg)
    sparse = make_composite_loss(
        model, data, cfg.model_copy(update={"return_every": 5})
    )
    keys = jax.random.split(jax.random.PRNGKey(0), 400)
    value = lambda fn: jax.jit(
        jax.vmap(lambda k: fn(model, away, states, k, mc_samples=2)[1]["aux_return"])
    )(keys)
    dense, thin = value(every), value(sparse)
    assert bool(jnp.all((thin == 0) | (thin == dense)))
    assert 0.14 < float(jnp.mean(thin > 0)) < 0.26  # 3 standard errors around 1/5


def test_resume_may_turn_the_condition_on_but_not_other_loss_terms():
    base = {"model": "disaster", "loss_type": "composite"}
    saved = TrainConfig.from_dict(base)
    _check_resume_config(
        saved, TrainConfig.from_dict(base | {"composite_loss": {"return_weight": 1.0}})
    )
    with pytest.raises(ValueError, match="composite_loss.anchor_weight"):
        _check_resume_config(
            saved,
            TrainConfig.from_dict(base | {"composite_loss": {"anchor_weight": 0.7}}),
        )


@pytest.mark.parametrize(
    "bad",
    [
        {"return_weight": -1.0},
        {"return_weight": 1.0, "return_horizon": 0},
        {"return_weight": 1.0, "return_n_probes": 0},
        {"return_weight": 1.0, "return_every": 0},
        {"return_weight": 1.0, "return_sigma": [2.0, 1.0]},
        {"return_weight": 1.0, "return_sigma": [0.0, 1.0]},
    ],
)
def test_bad_settings_are_refused(bad):
    with pytest.raises(ValueError, match="return_"):
        TrainConfig.from_dict({"model": "disaster", "composite_loss": bad})
