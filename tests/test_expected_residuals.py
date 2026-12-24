"""Contract tests for the shared expected-residual owner and its consumers.

Covers:
1. ``disaster_branches`` across disaster-free, p_disaster=0 and p_disaster>0 models.
2. ``expected_residuals`` across integration rules (mc, quadrature, monomial,
   discrete) and its ``sample_residuals`` / ``average_residuals`` split.
3. Training-vs-evaluation parity (<= 1e-13 in fp64) on the same states and nodes
   for single-stage, two-stage, discrete-chain, and disaster (p_disaster=0 and 0.05).
4. Gauss-Newton residual parity via ``expected_residuals`` (with and without disasters).
5. Sequence-network rejection on every memoryless evaluation path and on 2D states.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from deqn_jax.evaluate.diagnostics import (
    euler_equation_errors,
    market_clearing_errors,
    simulated_moments,
    stability_check,
)
from deqn_jax.evaluate.solution import check_solution
from deqn_jax.models import load_model
from deqn_jax.networks.factory import build_policy_net
from deqn_jax.networks.lstm import create_lstm
from deqn_jax.networks.transformer import create_transformer
from deqn_jax.optimizers._step_common import StepConfig
from deqn_jax.training.loss import (
    average_residuals,
    build_quadrature,
    compute_loss,
    expected_residuals,
    sample_antithetic_shocks,
    sample_residuals,
)
from deqn_jax.training.shocks import disaster_branches
from deqn_jax.types import ModelSpec


def _stack_by_names(res_dict, eq_names):
    return jnp.stack([res_dict[name] for name in eq_names], axis=-1)


def _make_chain_model():
    """2-state Markov chain whose residual depends on next-period z and policy."""
    Π = np.array([[0.7, 0.3], [0.25, 0.75]])

    def step(state, policy, shock, constants):
        del constants
        k_next = 0.8 * state[:, 0] + 0.2 * policy[:, 0]
        z_next = shock.astype(state.dtype)
        return jnp.stack([k_next, z_next], axis=1)

    def equations(state, policy, next_state, next_policy, constants):
        del constants
        # Depends nonlinearly on next_state and next_policy so Π rows matter.
        return {
            "euler": policy[:, 0]
            - 0.5 * next_state[:, 1] ** 2
            - 0.3 * next_policy[:, 0],
            "resource": state[:, 0] - policy[:, 0] + 0.1 * next_state[:, 1],
        }

    def steady_state(constants):
        del constants
        return jnp.array([1.0, 0.0]), jnp.array([0.5])

    return ModelSpec(
        name="chain_parity",
        n_states=2,
        n_policies=1,
        n_shocks=1,
        constants={},
        equations_fn=equations,
        step_fn=step,
        steady_state_fn=steady_state,
        state_names=("k", "z"),
        policy_names=("c",),
        equation_names=("euler", "resource"),
        transition_matrix=jnp.asarray(Π),
        z_state_idx=1,
    )


def _make_nonlinear_two_stage_model():
    """Two-stage model with a nonlinear combine_fn wrapping E[inside]."""

    def step(state, policy, shock, constants):
        del constants
        return jnp.stack(
            [0.9 * state[:, 0] + 0.1 * policy[:, 0] + 0.2 * shock[:, 0]], axis=1
        )

    def inside(state, policy, next_state, next_policy, constants):
        del state, policy, constants
        return {"mu": jnp.exp(0.3 * next_state[:, 0]) + 0.2 * next_policy[:, 0]}

    def combine(state, policy, expectations, constants):
        del constants
        e_mu = expectations["mu"]
        # Nonlinear Fischer-Burmeister-style wrapper around the expectation.
        a = policy[:, 0] - state[:, 0]
        b = e_mu - 1.0
        return {"fb": a + b - jnp.sqrt(a**2 + b**2 + 1e-8)}

    def equations(state, policy, next_state, next_policy, constants):
        ins = inside(state, policy, next_state, next_policy, constants)
        return combine(state, policy, ins, constants)

    def steady_state(constants):
        del constants
        return jnp.array([1.0]), jnp.array([0.8])

    return ModelSpec(
        name="two_stage_parity",
        n_states=1,
        n_policies=1,
        n_shocks=1,
        constants={},
        equations_fn=equations,
        step_fn=step,
        steady_state_fn=steady_state,
        inside_fn=inside,
        combine_fn=combine,
        state_names=("k",),
        policy_names=("c",),
        equation_names=("fb",),
    )


# ---------------------------------------------------------------------------
# 1. disaster_branches
# ---------------------------------------------------------------------------


def test_disaster_branches_inactive_and_active():
    bm = load_model("brock_mirman")
    assert disaster_branches(bm) == ((1.0, {}),)

    dis0 = load_model("disaster")
    assert disaster_branches(dis0) == ((1.0, {}),)

    dis05 = dis0._replace(constants={**dis0.constants, "p_disaster": 0.05})
    branches = disaster_branches(dis05)
    assert len(branches) == 2
    assert branches[0] == (pytest.approx(0.95), {"d_disaster": 0.0})
    assert branches[1] == (pytest.approx(0.05), {"d_disaster": 1.0})


def test_disaster_risk_is_never_dropped_silently():
    model = load_model("disaster")
    model = model._replace(constants={**model.constants, "p_disaster": 0.05})
    step = model.step_fn

    wrapped = model._replace(step_fn=lambda *args, **kwargs: step(*args, **kwargs))
    assert disaster_branches(wrapped) == disaster_branches(model)

    blind = model._replace(step_fn=lambda s, p, shock, c: step(s, p, shock, c))
    with pytest.raises(ValueError, match="p_disaster=0.05"):
        disaster_branches(blind)


# ---------------------------------------------------------------------------
# 2. expected_residuals integration rules & decomposition
# ---------------------------------------------------------------------------


def test_expected_residuals_supports_all_rules_and_validates():
    bm = load_model("brock_mirman")
    net = build_policy_net(bm, jax.random.PRNGKey(0), (16,), None)
    ss, _ = bm.steady_state_fn(bm.constants)
    states = ss[None, :] + 0.02 * jax.random.normal(jax.random.PRNGKey(1), (4, 2))

    # Quadrature by rule name matches prebuilt nodes
    qn, qw = build_quadrature("quadrature", bm.n_shocks, 5)
    r_named = expected_residuals(bm, net, states, "quadrature", n_quadrature_points=5)
    r_nodes = expected_residuals(
        bm, net, states, quad_nodes=jnp.asarray(qn), quad_weights=jnp.asarray(qw)
    )
    np.testing.assert_allclose(r_named["euler"], r_nodes["euler"], atol=1e-15, rtol=0)

    # Monomial by rule name matches prebuilt monomial nodes
    mn, mw = build_quadrature("monomial", bm.n_shocks, 5)
    r_mon_named = expected_residuals(bm, net, states, "monomial")
    r_mon_nodes = expected_residuals(
        bm, net, states, quad_nodes=jnp.asarray(mn), quad_weights=jnp.asarray(mw)
    )
    np.testing.assert_allclose(
        r_mon_named["euler"], r_mon_nodes["euler"], atol=1e-15, rtol=0
    )

    # MC matches sample_residuals + average_residuals and compute_loss
    key = jax.random.PRNGKey(9)
    r_mc = expected_residuals(
        bm, net, states, "mc", key=key, mc_samples=6, shock_scale=0.5
    )
    shocks = sample_antithetic_shocks(key, 6, states.shape[0], bm.n_shocks, 0.5)
    samples = sample_residuals(bm, net, states, shocks)
    r_avg = average_residuals(bm, net, states, samples)
    np.testing.assert_allclose(r_mc["euler"], r_avg["euler"], atol=1e-14, rtol=1e-14)

    loss_val, _ = compute_loss(bm, net, states, key, mc_samples=6, shock_scale=0.5)
    np.testing.assert_allclose(
        float(loss_val), float(jnp.mean(r_mc["euler"] ** 2)), atol=1e-14, rtol=1e-14
    )

    # Validation guards
    with pytest.raises(ValueError, match="key"):
        expected_residuals(bm, net, states, "mc")
    with pytest.raises(ValueError, match="together"):
        expected_residuals(bm, net, states, quad_nodes=jnp.asarray(qn))
    with pytest.raises(ValueError, match="discrete"):
        expected_residuals(bm, net, states, "discrete")


# ---------------------------------------------------------------------------
# 3. Training vs evaluation parity (<= 1e-13, fp64)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("expectation_type", ["gauss_hermite", "monomial"])
def test_train_eval_parity_single_stage(expectation_type):
    model = load_model("brock_mirman")
    net = build_policy_net(model, jax.random.PRNGKey(0), (16,), None)
    n_pts = 5
    ev = euler_equation_errors(
        net,
        model,
        n_periods=20,
        seed=3,
        burn_in=5,
        expectation_type=expectation_type,
        n_quadrature_points=n_pts,
        conditional_expectation=True,
    )
    train_r = expected_residuals(
        model,
        net,
        ev["states"],
        expectation_type,
        n_quadrature_points=n_pts,
    )
    train_arr = _stack_by_names(train_r, ev["equation_names"])
    max_diff = float(jnp.max(jnp.abs(ev["residuals"] - train_arr)))
    assert max_diff < 1e-13, f"{expectation_type}: max |eval - train| = {max_diff}"


@pytest.mark.parametrize("expectation_type", ["gauss_hermite", "monomial"])
def test_train_eval_parity_two_stage(expectation_type):
    model = _make_nonlinear_two_stage_model()
    net = build_policy_net(model, jax.random.PRNGKey(0), (16,), None)
    n_pts = 5
    ev = euler_equation_errors(
        net,
        model,
        n_periods=20,
        seed=4,
        burn_in=5,
        expectation_type=expectation_type,
        n_quadrature_points=n_pts,
    )
    train_r = expected_residuals(
        model,
        net,
        ev["states"],
        expectation_type,
        n_quadrature_points=n_pts,
    )
    train_arr = _stack_by_names(train_r, ev["equation_names"])
    max_diff = float(jnp.max(jnp.abs(ev["residuals"] - train_arr)))
    assert max_diff < 1e-13, f"two-stage {expectation_type}: max diff = {max_diff}"


def test_train_eval_parity_olg_lifecycle_two_stage():
    model = load_model("olg_lifecycle")
    net = build_policy_net(model, jax.random.PRNGKey(0), (16,), None)
    ev = euler_equation_errors(
        net,
        model,
        n_periods=12,
        seed=5,
        burn_in=2,
        expectation_type="gauss_hermite",
        n_quadrature_points=5,
    )
    train_r = expected_residuals(
        model,
        net,
        ev["states"],
        "gauss_hermite",
        n_quadrature_points=5,
    )
    train_arr = _stack_by_names(train_r, ev["equation_names"])
    max_diff = float(jnp.max(jnp.abs(ev["residuals"] - train_arr)))
    assert max_diff < 1e-13, f"olg_lifecycle: max diff = {max_diff}"


def test_train_eval_parity_discrete_chain():
    model = _make_chain_model()
    net = build_policy_net(model, jax.random.PRNGKey(0), (16,), None)
    ev = euler_equation_errors(net, model, n_periods=25, seed=6, burn_in=5)
    train_r = expected_residuals(model, net, ev["states"], "discrete")
    train_arr = _stack_by_names(train_r, ev["equation_names"])
    max_diff = float(jnp.max(jnp.abs(ev["residuals"] - train_arr)))
    assert max_diff < 1e-13, f"discrete chain: max diff = {max_diff}"


@pytest.mark.parametrize("p_disaster", [0.0, 0.05])
@pytest.mark.parametrize("expectation_type", ["gauss_hermite", "monomial"])
def test_train_eval_parity_disaster(p_disaster, expectation_type):
    base = load_model("disaster")
    model = base._replace(constants={**base.constants, "p_disaster": p_disaster})
    net = build_policy_net(model, jax.random.PRNGKey(0), (16,), None)
    n_pts = 2
    ev = euler_equation_errors(
        net,
        model,
        n_periods=10,
        seed=7,
        burn_in=2,
        expectation_type=expectation_type,
        n_quadrature_points=n_pts,
        conditional_expectation=True,
    )
    train_r = expected_residuals(
        model,
        net,
        ev["states"],
        expectation_type,
        n_quadrature_points=n_pts,
    )
    train_arr = _stack_by_names(train_r, ev["equation_names"])
    max_diff = float(jnp.max(jnp.abs(ev["residuals"] - train_arr)))
    assert max_diff < 1e-13, (
        f"disaster (p={p_disaster}, {expectation_type}): max diff = {max_diff}"
    )


def test_disaster_conditional_expectation_preserves_rollout_states():
    """Turning on conditional_expectation leaves the Bernoulli disaster path untouched."""
    base = load_model("disaster")
    model = base._replace(constants={**base.constants, "p_disaster": 0.2})
    net = build_policy_net(model, jax.random.PRNGKey(0), (16,), None)
    single = euler_equation_errors(net, model, n_periods=15, seed=11, burn_in=3)
    cond = euler_equation_errors(
        net,
        model,
        n_periods=15,
        seed=11,
        burn_in=3,
        n_quadrature_points=2,
        conditional_expectation=True,
    )
    assert single["measure"] == "single draw (residual at the drawn shock)"
    assert cond["measure"].startswith("conditional expectation")
    np.testing.assert_array_equal(cond["states"], single["states"])


# ---------------------------------------------------------------------------
# 4. Gauss-Newton uses expected_residuals
# ---------------------------------------------------------------------------


def test_gauss_newton_step_matches_expected_residuals_with_and_without_disaster():
    """GN update reduces ||expected_residuals||^2 for both p_disaster=0 and p_disaster>0."""
    from deqn_jax.optimizers.gauss_newton import gauss_newton, make_grad_step_gn
    from deqn_jax.types import TrainState, make_reweight_state

    class _LinearPolicy(eqx.Module):
        slope: jax.Array

        def __call__(self, state):
            return self.slope * state

    for p_disaster in (0.0, 0.2):
        model = ModelSpec(
            name="gn_toy",
            n_states=1,
            n_policies=1,
            n_shocks=1,
            equations_fn=lambda s, p, sn, pn, c: {"eq": (p - sn).reshape(-1)},
            step_fn=lambda s, p, shock, c, d_disaster=0.0: s * (1.0 - 0.5 * d_disaster),
            constants={"p_disaster": p_disaster},
            equation_names=("eq",),
        )
        opt = gauss_newton(learning_rate=1.0, damping=1e-6)
        params = _LinearPolicy(slope=jnp.array(0.5))
        qn = jnp.zeros((1, 1))
        qw = jnp.ones(1)
        grad_step = make_grad_step_gn(
            model,
            opt,
            StepConfig(
                mc_samples=1,
                batch_size=4,
                quad_nodes=qn,
                quad_weights=qw,
                compute_loss_fn=compute_loss,
            ),
        )
        batch = jnp.array([[1.0], [2.0], [3.0], [4.0]])
        state = TrainState(
            params=params,
            opt_state=opt.init(params),
            episode_state=batch,
            key=jax.random.PRNGKey(0),
            step=jnp.asarray(0, dtype=jnp.int32),
            episode=jnp.asarray(0, dtype=jnp.int32),
            loss_weights=jnp.ones(1),
            reweight_state=make_reweight_state(1),
        )
        new_state, _ = grad_step(state, batch, jnp.array(1.0), jnp.array(1.0))
        target_slope = 1.0 - 0.5 * p_disaster
        np.testing.assert_allclose(
            float(new_state.params.slope), target_slope, atol=1e-5
        )


# ---------------------------------------------------------------------------
# 5. Sequence network rejection on memoryless paths
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("net_kind", ["lstm", "transformer"])
def test_sequence_network_rejected_on_memoryless_eval_paths(net_kind):
    model = load_model("brock_mirman")
    key = jax.random.PRNGKey(0)
    if net_kind == "lstm":
        seq_net = create_lstm(
            n_states=model.n_states,
            n_policies=model.n_policies,
            hidden_sizes=(8,),
            history_len=4,
            key=key,
        )
    else:
        seq_net = create_transformer(
            n_states=model.n_states,
            n_policies=model.n_policies,
            hidden_dim=8,
            num_heads=2,
            n_layers=1,
            history_len=4,
            key=key,
        )

    with pytest.raises(NotImplementedError, match="sequence"):
        euler_equation_errors(seq_net, model, n_periods=5, burn_in=1)
    with pytest.raises(NotImplementedError, match="sequence"):
        market_clearing_errors(seq_net, model, n_periods=5, burn_in=1)
    with pytest.raises(NotImplementedError, match="sequence"):
        simulated_moments(seq_net, model, n_periods=5, burn_in=1)
    with pytest.raises(NotImplementedError, match="sequence"):
        stability_check(seq_net, model, n_periods=5)
    with pytest.raises(NotImplementedError, match="sequence"):
        check_solution(seq_net, model)

    # Direct expected_residuals also rejects 2D states for a sequence policy,
    # while accepting 3D history windows [batch, history_len, n_states].
    ss, _ = model.steady_state_fn(model.constants)
    states_2d = jnp.tile(ss[None, :], (2, 1))
    with pytest.raises(ValueError, match="3D history"):
        expected_residuals(
            model, seq_net, states_2d, "quadrature", n_quadrature_points=3
        )

    states_3d = jnp.tile(ss[None, None, :], (2, 4, 1))
    out_3d = expected_residuals(
        model, seq_net, states_3d, "quadrature", n_quadrature_points=3
    )
    assert out_3d["euler"].shape == (2,)
    assert bool(jnp.all(jnp.isfinite(out_3d["euler"])))
