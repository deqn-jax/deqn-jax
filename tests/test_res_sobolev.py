"""Residual-Sobolev loss (composite_loss.res_sobolev_weight): unit guards."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from deqn_jax.models import load_model
from deqn_jax.training.composite_loss import _residual_sobolev_loss
from deqn_jax.training.loss import gauss_hermite_nd


def _bm_setup():
    model = load_model("brock_mirman")
    qn, qw = gauss_hermite_nd(7, model.n_shocks)
    ss_state, _ = model.steady_state_fn(model.constants)
    # states around the SS, spread in k
    k = jnp.linspace(0.8, 1.2, 6)[:, None] * ss_state[0]
    z = jnp.zeros((6, 1))
    states = jnp.concatenate([k, z], axis=1)
    dirs = jnp.array([[1.0, 0.0], [0.0, 1.0]])
    return model, states, jnp.array(qn), jnp.array(qw), dirs


def _toy_model():
    """1-state toy with exact semantics: r = policy - state.

    True policy p(s) = s zeroes the residual EVERYWHERE, so its residual
    gradient is exactly 0. Impostor p(s) = c·s has d/ds E[r] = c - 1
    exactly, so the Sobolev value is (c-1)² — assertable to the digit.
    Deterministic step; single dummy quadrature node.
    """
    from deqn_jax.types import ModelSpec

    return ModelSpec(
        name="toy_rsob",
        n_states=1,
        n_policies=1,
        n_shocks=1,
        equations_fn=lambda s, p, sn, pn, c: {"eq": (p - s).reshape(-1)},
        step_fn=lambda s, p, shock, c: 0.5 * s,
        constants={},
        equation_names=("eq",),
    )


TOY_STATES = jnp.linspace(0.5, 1.5, 5)[:, None]
TOY_QN = jnp.zeros((1, 1))
TOY_QW = jnp.ones(1)
TOY_DIRS = jnp.array([[1.0]])


def test_true_policy_beats_impostor_exactly():
    model = _toy_model()

    v_true = float(
        _residual_sobolev_loss(
            model, lambda s: s, TOY_STATES, TOY_QN, TOY_QW, 1.0, TOY_DIRS
        )
    )
    v_imp = float(
        _residual_sobolev_loss(
            model, lambda s: 0.9 * s, TOY_STATES, TOY_QN, TOY_QW, 1.0, TOY_DIRS
        )
    )
    assert v_true < 1e-12, f"true policy residual-gradient must be 0, got {v_true}"
    np.testing.assert_allclose(v_imp, 0.01, rtol=1e-6)  # (0.9 - 1)² exactly


def test_gradient_flows():
    model = _toy_model()

    def loss_of_scale(a):
        return _residual_sobolev_loss(
            model, lambda s: a * s, TOY_STATES, TOY_QN, TOY_QW, 1.0, TOY_DIRS
        )

    g = jax.grad(loss_of_scale)(0.9)  # d/da (a-1)² = 2(a-1) = -0.2
    np.testing.assert_allclose(float(g), -0.2, rtol=1e-6)


def test_composite_wiring_off_and_on():
    from deqn_jax.networks.mlp import MLP
    from deqn_jax.training.composite_loss import (
        make_composite_loss,
        prepare_composite_data,
    )
    from deqn_jax.training.linearize import linearize_model

    model, states, qn, qw, _dirs = _bm_setup()
    P, Q = linearize_model(model, verbose=False)
    data = prepare_composite_data(model, P, Q, n_anchor_points=8, verbose=False)
    net = MLP(
        in_features=model.n_states,
        out_features=model.n_policies,
        hidden_sizes=(8,),
        activations=(jax.nn.tanh,),
        key=jax.random.PRNGKey(0),
    )
    key = jax.random.PRNGKey(1)

    fn_off = make_composite_loss(model, data)
    total_off, eq_off = fn_off(model, net, states, key, quad_nodes=qn, quad_weights=qw)
    assert "aux_res_sobolev" not in eq_off

    fn_on = make_composite_loss(
        model, data, res_sobolev_weight=2.0, res_sobolev_n_states=4
    )
    total_on, eq_on = fn_on(model, net, states, key, quad_nodes=qn, quad_weights=qw)
    assert "aux_res_sobolev" in eq_on
    np.testing.assert_allclose(
        float(total_on) - 2.0 * float(eq_on["aux_res_sobolev"]),
        float(total_off),
        rtol=1e-5,
    )


def test_validator_requires_quadrature():
    from deqn_jax.config import TrainConfig
    from deqn_jax.training.state_init import _validate_train_config

    cfg = TrainConfig.from_dict(
        {
            "model": "brock_mirman",
            "episodes": 2,
            "batch_size": 16,
            "verbose": False,
            "loss_type": "composite",
            "expectation_type": "mc",
            "composite_loss": {"res_sobolev_weight": 1.0},
            "network": {"type": "mlp", "hidden_sizes": [8]},
        }
    )
    with pytest.raises(ValueError, match="quadrature"):
        _validate_train_config(cfg)


def _toy_disaster_model(p_disaster: float):
    """1-state toy with a disaster branch: s' = s * (1 - 0.5 * d_disaster), r = p - s'.

    Expected residual: E[r](s) = p(s) - (1 - 0.5 * p_disaster) * s.
    """
    from deqn_jax.types import ModelSpec

    return ModelSpec(
        name="toy_rsob_disaster",
        n_states=1,
        n_policies=1,
        n_shocks=1,
        equations_fn=lambda s, p, sn, pn, c: {"eq": (p - sn).reshape(-1)},
        step_fn=lambda s, p, shock, c, d_disaster=0.0: s * (1.0 - 0.5 * d_disaster),
        constants={"p_disaster": p_disaster},
        equation_names=("eq",),
    )


def test_disaster_branch_enters_residual_sobolev():
    """With p_disaster > 0, _residual_sobolev_loss includes the disaster branch.

    Fails on the old implementation, which called step_fn without d_disaster
    and therefore treated E[r](s) as p(s) - s even when p_disaster = 0.2.
    """
    p_disaster = 0.2
    model = _toy_disaster_model(p_disaster)
    slope = 1.0 - 0.5 * p_disaster  # 0.9

    # True policy under the disaster mixture: p(s) = 0.9 * s -> d/ds E[r] = 0.
    v_true = float(
        _residual_sobolev_loss(
            model, lambda s: slope * s, TOY_STATES, TOY_QN, TOY_QW, 1.0, TOY_DIRS
        )
    )
    # No-disaster policy: p(s) = s -> d/ds E[r] = 1 - 0.9 = 0.1 -> loss = 0.01.
    v_nodis = float(
        _residual_sobolev_loss(
            model, lambda s: s, TOY_STATES, TOY_QN, TOY_QW, 1.0, TOY_DIRS
        )
    )
    assert v_true < 1e-12, f"expected 0 for disaster-aware policy, got {v_true}"
    np.testing.assert_allclose(v_nodis, (1.0 - slope) ** 2, rtol=1e-12, atol=1e-12)


def test_real_disaster_model_sobolev_changes_with_p_disaster():
    """On the real disaster model, p_disaster > 0 moves the residual-Sobolev value."""
    from deqn_jax.networks.factory import build_policy_net

    m0 = load_model("disaster")
    m1 = m0._replace(constants={**m0.constants, "p_disaster": 0.05})
    qn, qw = gauss_hermite_nd(2, m0.n_shocks)
    ss, _ = m0.steady_state_fn(m0.constants)
    states = ss[None, :] + 0.01 * jax.random.normal(
        jax.random.PRNGKey(1), (3, m0.n_states)
    )
    dirs = jax.random.normal(jax.random.PRNGKey(2), (2, m0.n_states))
    dirs = dirs / jnp.linalg.norm(dirs, axis=1, keepdims=True)
    net = build_policy_net(m0, jax.random.PRNGKey(0), (16,), None)

    v0 = float(
        _residual_sobolev_loss(
            m0, net, states, jnp.asarray(qn), jnp.asarray(qw), 1.0, dirs
        )
    )
    v1 = float(
        _residual_sobolev_loss(
            m1, net, states, jnp.asarray(qn), jnp.asarray(qw), 1.0, dirs
        )
    )
    assert np.isfinite(v0) and np.isfinite(v1)
    assert abs(v1 - v0) > 1e-4, f"disaster branch had no effect: v0={v0}, v1={v1}"
