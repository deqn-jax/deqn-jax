"""Properties of the audited second-order paths, checked against independent algebra."""

import io
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from deqn_jax.config import TrainConfig
from deqn_jax.optimizers._step_common import StepConfig
from deqn_jax.optimizers.gauss_newton import (
    CAPABILITIES,
    GaussNewton,
    ImplicitGaussNewton,
    LevenbergMarquardt,
    make_grad_step_gn,
)
from deqn_jax.optimizers.lbfgs import make_grad_step_lbfgs
from deqn_jax.optimizers.shampoo import shampoo
from deqn_jax.training.loss import compute_loss, expected_residuals
from deqn_jax.training.validate import (
    _resolve_model_for_training,
    _validate_train_config,
)
from deqn_jax.types import ModelSpec, TrainState


class Policy(eqx.Module):
    theta: jax.Array

    def __call__(self, states):
        return (self.theta[0] * states[:, 0] + self.theta[1])[:, None]


def _model(two_stage=False, n_shocks=1, disaster=False):
    def step(s, p, shock, c, d_disaster=0.0):
        innovation = shock[:, :1] ** 2 if n_shocks else jnp.zeros_like(s)
        return s + 0.2 * innovation - 0.1 * d_disaster

    def equations(s, p, ns, np_, c):
        return {
            "alpha": 2 * p[:, 0] - np_[:, 0] + 0.5,
            "zeta": p[:, 0] + 0.3 * np_[:, 0] - s[:, 0],
        }

    def inside(s, p, ns, np_, c):
        return {"continuation": np_[:, 0] + 0.2 * ns[:, 0]}

    def combine(s, p, expectations, c):
        e = expectations["continuation"]
        return {"alpha": 2 * p[:, 0] - e, "zeta": p[:, 0] - e**2}

    return ModelSpec(
        name="second_order_toy",
        n_states=1,
        n_policies=1,
        n_shocks=n_shocks,
        constants={"p_disaster": 0.25} if disaster else {},
        equations_fn=equations,
        step_fn=step,
        equation_names=("zeta", "alpha"),
        inside_fn=inside if two_stage else None,
        combine_fn=combine if two_stage else None,
    )


def _state(policy, opt, batch, weights):
    return TrainState(
        params=policy,
        opt_state=opt.init(eqx.filter(policy, eqx.is_array)),
        episode_state=batch,
        key=jax.random.PRNGKey(12),
        step=jnp.array(0),
        episode=jnp.array(0),
        loss_weights=weights,
        reweight_state=None,
    )


class ResidualProbe:
    """Observe the residual/Jacobian passed to the optimizer, without taking a step."""

    def init(self, params):
        return None

    def update(self, residual_fn, params, state, lr_scale=1.0):
        r = residual_fn(params)
        J = jax.jacfwd(lambda theta: residual_fn(Policy(theta)))(params.theta)
        return params, (r, J)


@pytest.mark.parametrize("two_stage", [False, True])
@pytest.mark.parametrize("weights", [None, [0.0, 3.0], [5.0, 0.2]])
@pytest.mark.parametrize("integration", ["mc", "quadrature", "disaster", "discrete"])
def test_residual_norm_and_2jtr_equal_logged_weighted_mse(
    two_stage, weights, integration
):
    model = _model(
        two_stage,
        n_shocks=0 if integration == "disaster" else 1,
        disaster=integration == "disaster",
    )
    if integration == "discrete":
        model = model._replace(
            transition_matrix=jnp.array([[0.8, 0.2], [0.3, 0.7]]),
            z_state_idx=0,
            step_fn=lambda s, p, shock, c: shock[:, None].astype(s.dtype),
        )
    batch = jnp.array([[0.0], [1.0], [0.0]])
    weights = None if weights is None else jnp.array(weights)
    kwargs = {}
    if integration == "quadrature":
        kwargs = dict(
            quad_nodes=jnp.array([[-1.0], [0.0], [2.0]]),
            quad_weights=jnp.array([0.2, 0.5, 0.3]),
        )

    theta = jnp.array([0.4, -0.2])
    opt = ResidualProbe()
    state = _state(Policy(theta), opt, batch, weights)
    key = jax.random.split(state.key)[0]
    new, metrics = make_grad_step_gn(model, opt, StepConfig(mc_samples=5, **kwargs))(
        state, batch, jnp.array(1.0)
    )
    r, J = new.opt_state

    def loss(theta):
        return compute_loss(
            model, Policy(theta), batch, key, mc_samples=5, weights=weights, **kwargs
        )[0]

    np.testing.assert_allclose(r @ r, metrics.loss, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(metrics.loss, loss(theta), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(
        2 * J.T @ r, jax.grad(loss)(theta), rtol=1e-12, atol=1e-14
    )


@pytest.mark.parametrize("kind", ["gn", "ign", "lm"])
@pytest.mark.parametrize("two_stage", [False, True])
def test_gn_train_step_uses_weighted_shared_residual(kind, two_stage):
    model = _model(two_stage)
    batch = jnp.array([[0.1], [0.5], [1.0]])
    policy = Policy(jnp.array([0.4, -0.2]))
    weights = jnp.array([5.0, 0.2])
    damping, rate = 0.02, 0.05
    opt = {
        "gn": GaussNewton(rate, damping),
        "ign": ImplicitGaussNewton(rate, damping, cg_iters=10, cg_tol=1e-12),
        "lm": LevenbergMarquardt(rate, initial_damping=damping),
    }[kind]
    state = _state(policy, opt, batch, weights)
    key = jax.random.split(state.key)[0]

    def residual(theta):
        values = expected_residuals(model, Policy(theta), batch, key=key, mc_samples=4)
        # Independent scaling, deliberately not the production helper.
        return jnp.concatenate(
            [
                values[name] * jnp.sqrt(weights[i] / 6)
                for i, name in enumerate(model.equation_names)
            ]
        )

    r = np.asarray(residual(policy.theta))
    J = np.asarray(jax.jacfwd(residual)(policy.theta))
    delta = -np.linalg.solve(J.T @ J + damping * np.eye(2), J.T @ r)
    new, metrics = make_grad_step_gn(model, opt, StepConfig(mc_samples=4))(
        state, batch, jnp.array(1.0)
    )
    expected = policy.theta + rate * delta
    np.testing.assert_allclose(new.params.theta, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(metrics.loss, r @ r, rtol=1e-12)
    np.testing.assert_allclose(
        metrics.grad_norm, np.linalg.norm(2 * J.T @ r), rtol=1e-12
    )
    np.testing.assert_allclose(
        new.opt_state.last_loss, jnp.sum(residual(new.params.theta) ** 2), rtol=1e-12
    )


@pytest.mark.parametrize("kind", ["gn", "ign", "lm"])
@pytest.mark.parametrize("damping", [0.0, 1e-14, 1e-8])
@pytest.mark.parametrize("dual", [False, True])
def test_solve_uses_stored_damping_without_floor(kind, damping, dual):
    # Small singular values make either old hidden floor observable.
    A = jnp.diag(jnp.array([1e-5, 2e-5]))
    if dual:
        A = jnp.concatenate([A, jnp.zeros((2, 1))], axis=1)
    theta = jnp.ones(A.shape[1])
    opt = {
        "gn": GaussNewton(damping=damping),
        "ign": ImplicitGaussNewton(damping=damping, cg_iters=10, cg_tol=1e-12),
        "lm": LevenbergMarquardt(initial_damping=damping),
    }[kind]
    state = opt.init(theta)
    actual, new = jax.jit(opt.update, static_argnums=0)(lambda x: A @ x, theta, state)
    expected = np.ones(A.shape[1])
    expected[:2] = float(state.damping) / (
        np.array([1e-10, 4e-10]) + float(state.damping)
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-12)
    if kind != "lm":
        assert new.damping == state.damping


@pytest.mark.parametrize("kind", ["gn", "ign", "lm"])
@pytest.mark.parametrize("damping", [0.0, 0.01])
def test_zero_weights_make_gn_family_a_parameter_noop(kind, damping):
    model = _model()
    batch = jnp.array([[0.1], [0.5], [1.0]])
    policy = Policy(jnp.array([0.4, -0.2]))
    opt = {
        "gn": GaussNewton(damping=damping),
        "ign": ImplicitGaussNewton(damping=damping),
        "lm": LevenbergMarquardt(initial_damping=damping),
    }[kind]
    state = _state(policy, opt, batch, jnp.zeros(2))
    new, metrics = make_grad_step_gn(model, opt, StepConfig(mc_samples=4))(
        state, batch, jnp.array(1.0)
    )
    np.testing.assert_array_equal(new.params.theta, policy.theta)
    assert metrics.loss == 0
    assert metrics.grad_norm == 0
    assert new.opt_state.last_loss == 0


@pytest.mark.parametrize("opt", [GaussNewton(), ImplicitGaussNewton(damping=0)])
def test_undamped_rank_deficient_jacobian_uses_minimum_norm_step(opt):
    A = jnp.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
    theta = jnp.array([0.5, -0.25])
    b = jnp.array([1.0, 2.0, 3.0])
    actual, _ = opt.update(lambda x: A @ x - b, theta, opt.init(theta))
    expected = theta - np.linalg.pinv(A) @ (A @ theta - b)
    np.testing.assert_allclose(actual, expected, rtol=1e-12)


@pytest.mark.parametrize("kind", ["gn", "ign", "lm"])
@pytest.mark.parametrize("switch", [False, True])
def test_gn_declares_and_validation_accepts_weights_two_stage(kind, switch):
    assert CAPABILITIES.weights and CAPABILITIES.two_stage
    assert not CAPABILITIES.reweighting
    cfg = TrainConfig.from_dict(
        {
            "model": "olg_lifecycle",
            "verbose": False,
            **(
                {
                    "optimizer": {"name": "adam"},
                    "switch_optimizer": kind,
                    "switch_episode": 2,
                }
                if switch
                else {"optimizer": {"name": kind}}
            ),
        }
    )
    _validate_train_config(cfg)
    _resolve_model_for_training(cfg)


@pytest.mark.parametrize("n_shocks", [0, 1])
def test_aio_rejects_every_two_stage_model_without_linearity_declaration(n_shocks):
    model = _model(True, n_shocks=n_shocks)
    with pytest.raises(ValueError, match="two-stage.*combine_fn"):
        compute_loss(
            model,
            Policy(jnp.array([0.3, 0.2])),
            jnp.ones((2, 1)),
            jax.random.PRNGKey(0),
            loss_choice="aio",
        )


def test_setup_rejects_two_stage_aio():
    cfg = TrainConfig.from_dict({"model": "olg_lifecycle", "loss_choice": "aio"})
    _validate_train_config(cfg)
    with pytest.raises(ValueError, match="two-stage.*combine_fn"):
        _resolve_model_for_training(cfg)


@pytest.mark.parametrize("mc_samples", [1, 2, 3, 5, 8])
def test_aio_no_gaussian_shocks_uses_exact_disaster_expectation(mc_samples):
    model = _model(n_shocks=0, disaster=True)
    batch = jnp.array([[0.2], [1.0]])
    policy = Policy(jnp.array([0.4, -0.2]))
    weights = jnp.array([3.0, 0.5])

    def loss(theta):
        return compute_loss(
            model,
            Policy(theta),
            batch,
            jax.random.PRNGKey(0),
            mc_samples=mc_samples,
            loss_choice="aio",
            weights=weights,
        )[0]

    def exact(theta):
        p = Policy(theta)(batch)
        values = {}
        for probability, disaster in [(0.75, 0.0), (0.25, 1.0)]:
            ns = batch - 0.1 * disaster
            r = model.equations_fn(batch, p, ns, Policy(theta)(ns), model.constants)
            for name, v in r.items():
                values[name] = values.get(name, 0.0) + probability * v
        return (
            sum(
                weights[i] * jnp.mean(values[name] ** 2)
                for i, name in enumerate(model.equation_names)
            )
            / 2
        )

    np.testing.assert_allclose(loss(policy.theta), exact(policy.theta), rtol=1e-12)
    np.testing.assert_allclose(
        jax.grad(loss)(policy.theta), jax.grad(exact)(policy.theta), rtol=1e-12
    )


def _quadratic_loss(model, policy, batch, key, mc_samples, **kwargs):
    loss = jnp.sum(0.5 * batch[:, 0] * (policy.theta - batch[:, 1]) ** 2)
    return loss, {"q": loss}


def _lbfgs():
    opt = optax.lbfgs(learning_rate=0.7, memory_size=3)
    model = _model()._replace(equation_names=("q",))
    step = make_grad_step_lbfgs(
        model, opt, StepConfig(2, compute_loss_fn=_quadratic_loss)
    )
    batch = jnp.array([[2.0, 0.0], [4.0, 1.0]])
    state = _state(Policy(jnp.array([1.0, -2.0])), opt, batch, jnp.ones(1))
    return opt, step, state, batch


@pytest.mark.parametrize("scale", [0.01, 0.3, 2.0, 10.0])
def test_lbfgs_line_search_evaluates_the_actual_scaled_point(scale):
    _, step, state, batch = _lbfgs()
    new, metrics = step(state, batch, jnp.array(scale))
    actual_loss = _quadratic_loss(None, new.params, batch, None, 2)[0]
    # Optax caches the value and derivative of the accepted line-search point.
    search = new.opt_state[-1]
    np.testing.assert_allclose(search.value, actual_loss, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(
        search.grad.theta,
        batch[:, 0] * (new.params.theta - batch[:, 1]),
        rtol=1e-12,
        atol=1e-13,
    )
    assert actual_loss < metrics.loss


def test_lbfgs_curvature_pair_uses_same_minibatch_and_retains_history():
    _, step, state, batch = _lbfgs()
    first, _ = step(state, batch, jnp.array(0.5))
    # Dramatically changing the optimum exposes cross-minibatch gradient differences.
    current = jnp.array([[5.0, 20.0], [0.5, -50.0]])
    second, _ = step(first, current, jnp.array(1.5))
    curvature = second.opt_state[0]
    s = first.params.theta - state.params.theta
    y = current[:, 0] * s
    np.testing.assert_allclose(curvature.diff_params_memory.theta[0], s, atol=1e-13)
    np.testing.assert_allclose(curvature.diff_updates_memory.theta[0], y, atol=1e-12)
    np.testing.assert_allclose(
        curvature.weights_memory[0], 1 / jnp.dot(s, y), rtol=1e-12
    )
    third, _ = step(second, current, jnp.array(0.3))
    np.testing.assert_array_equal(
        third.opt_state[0].diff_updates_memory.theta[0],
        curvature.diff_updates_memory.theta[0],
    )


def test_lbfgs_zero_schedule_preserves_parameters_and_optimizer_state():
    _, step, state, batch = _lbfgs()
    state, _ = step(state, batch, jnp.array(1.0))
    new, _ = step(state, batch, jnp.array(0.0))
    for a, b in zip(
        jax.tree.leaves((new.params, new.opt_state)),
        jax.tree.leaves((state.params, state.opt_state)),
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)


def test_lm_normalizes_init_and_restored_damping_to_declared_interval():
    opt = LevenbergMarquardt(initial_damping=0.0, min_damping=1e-8, max_damping=1e2)
    theta = jnp.array([0.0])
    state = opt.init(theta)
    assert state.damping == 1e-8
    # A legacy zero or out-of-interval value must not trap adaptation at zero.
    state = state._replace(damping=jnp.array(0.0))
    actual, new = opt.update(lambda x: 1e-4 * (x - 1), theta, state)
    np.testing.assert_allclose(actual, jnp.array([0.5]), rtol=1e-12)
    assert 1e-8 <= new.damping <= 1e2


def _quartic_loss(model, policy, batch, key, mc_samples, **kwargs):
    loss = jnp.sum((policy.theta**2 - 1) ** 2)
    return loss, {"q": loss}


def test_lbfgs_restarts_on_negative_curvature():
    opt = optax.lbfgs(learning_rate=0.7, memory_size=3)
    model = _model()._replace(equation_names=("q",))
    step = make_grad_step_lbfgs(
        model, opt, StepConfig(2, compute_loss_fn=_quartic_loss)
    )
    batch = jnp.ones((2, 1))
    state = _state(Policy(jnp.array([0.2, 0.3])), opt, batch, jnp.ones(1))
    h, *tail = state.opt_state
    previous = Policy(jnp.array([0.1, 0.2]))
    h = h._replace(
        count=jnp.array(1, dtype=h.count.dtype), params=previous, updates=previous
    )
    state = state._replace(opt_state=(h, *tail))
    new, metrics = step(state, batch, jnp.array(1.0))
    # The secant is negative on this concave part of the quartic.
    assert new.opt_state[0].count == 1
    np.testing.assert_array_equal(new.opt_state[0].weights_memory, jnp.zeros(3))
    assert _quartic_loss(None, new.params, batch, None, 2)[0] < metrics.loss


def _isolated_domain_loss(model, policy, batch, key, mc_samples, **kwargs):
    value = jnp.sum((policy.theta - 2) ** 2)
    loss = jnp.where(jnp.all(policy.theta == 0), value, jnp.inf)
    return loss, {"q": loss}


def test_lbfgs_failed_nonfinite_search_rolls_back_parameters_and_history():
    opt = optax.lbfgs(learning_rate=1.0, memory_size=3)
    model = _model()._replace(equation_names=("q",))
    step = make_grad_step_lbfgs(
        model, opt, StepConfig(2, compute_loss_fn=_isolated_domain_loss)
    )
    batch = jnp.ones((2, 1))
    state = _state(Policy(jnp.zeros(2)), opt, batch, jnp.ones(1))
    new, _ = step(state, batch, jnp.array(1.0))
    for actual, expected in zip(
        jax.tree.leaves((new.params, new.opt_state)),
        jax.tree.leaves((state.params, state.opt_state)),
        strict=True,
    ):
        np.testing.assert_array_equal(actual, expected)


def _root(matrix, epsilon):
    vals, vecs = np.linalg.eigh((matrix + matrix.T) / 2)
    largest = max(vals.max(), 0)
    if largest == 0:
        return np.eye(matrix.shape[0])
    relative = 1e-3 if matrix.dtype == np.float32 else 1e-4
    floor = max(epsilon, relative * largest)
    return (vecs * np.maximum(vals, floor) ** -0.25) @ vecs.T


@pytest.mark.parametrize("shape", [(), (2,), (2, 2)])
@pytest.mark.parametrize("freq", [1, 3])
def test_shampoo_accumulates_every_step_and_caches_roots(shape, freq):
    beta, epsilon, rate = 0.7, 1e-12, 0.01
    opt = shampoo(rate, beta, freq, epsilon)
    params = jnp.zeros(shape)
    state = opt.init(params)
    np.testing.assert_array_equal(state.L, jnp.zeros_like(state.L))
    np.testing.assert_array_equal(state.R, jnp.zeros_like(state.R))
    L, R = np.zeros_like(state.L), np.zeros_like(state.R)
    update = jax.jit(opt.update)
    for i in range(7):
        gradient = (1 + np.arange(params.size).reshape(shape) + i) * 1e-4
        G = gradient.reshape(1, -1) if len(shape) < 2 else gradient
        L = beta * L + (1 - beta) * (G @ G.T)
        R = beta * R + (1 - beta) * (G.T @ G)
        refresh = i < freq or (i + 1) % freq == 0
        if refresh:
            left, right = _root(L, epsilon), _root(R, epsilon)
        old = state
        updates, state = update(jnp.asarray(gradient), state)
        np.testing.assert_allclose(state.L, L, rtol=1e-12)
        np.testing.assert_allclose(state.R, R, rtol=1e-12)
        np.testing.assert_allclose(state.L_inv4, left, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(state.R_inv4, right, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(
            updates, (-rate * left @ G @ right).reshape(shape), rtol=1e-9, atol=1e-12
        )
        if not refresh:
            np.testing.assert_array_equal(state.L_inv4, old.L_inv4)
            np.testing.assert_array_equal(state.R_inv4, old.R_inv4)


def test_shampoo_small_gradients_have_no_identity_prior():
    opt = shampoo(learning_rate=0.1, beta=0.0, precond_update_freq=10)
    gradient = jnp.diag(jnp.array([1e-5, 2e-5]))
    updates, _ = opt.update(gradient, opt.init(jnp.zeros((2, 2))))
    np.testing.assert_allclose(updates, -0.1 * np.eye(2), atol=1e-12)


def test_shampoo_rejects_unimplemented_tensor_preconditioning():
    with pytest.raises(ValueError, match="scalar.*vector.*matrix"):
        shampoo().init(jnp.zeros((2, 2, 2)))


@pytest.mark.parametrize("weight", [float("nan"), float("inf")])
def test_nonfinite_gn_weights_are_rejected_at_setup(weight):
    with pytest.raises(ValueError, match="loss_weights.*finite"):
        cfg = TrainConfig.from_dict(
            {
                "model": "bm_labor",
                "optimizer": {"name": "gn"},
                "loss_weights": [weight, 1.0],
            }
        )
        _validate_train_config(cfg)


def test_shampoo_checkpoint_roundtrip_and_old_layout_refusal():
    opt = shampoo(precond_update_freq=3)
    template = opt.init({"w": jnp.zeros((2, 2))})
    _, state = opt.update({"w": jnp.eye(2)}, template)
    data = io.BytesIO()
    eqx.tree_serialise_leaves(data, state)
    data.seek(0)
    restored = eqx.tree_deserialise_leaves(data, template)
    for a, b in zip(jax.tree.leaves(restored), jax.tree.leaves(state), strict=True):
        np.testing.assert_array_equal(a, b)

    class OldState(NamedTuple):
        count: jax.Array
        L: object
        R: object

    old_data = io.BytesIO()
    eqx.tree_serialise_leaves(old_data, OldState(state.count, state.L, state.R))
    old_data.seek(0)
    with pytest.raises(Exception, match="L_inv4"):
        eqx.tree_deserialise_leaves(old_data, template)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("shape", [(4,), (4, 4)])
def test_shampoo_first_twenty_steps_bound_rotating_normalized_gradients(dtype, shape):
    # For these unit-norm blocks, allow twice the worst relative-ridge
    # amplification, including the EMA's first-step normalization.
    relative = 1e-4 if dtype == jnp.float64 else 1e-3
    multiple = 2 / np.sqrt(0.1 * relative)
    rate = 1e-3
    opt = shampoo(rate, precond_update_freq=10)
    state = opt.init(jnp.zeros(shape, dtype))
    update = jax.jit(opt.update)
    for i in range(20):
        flat = np.zeros(np.prod(shape))
        if i:
            flat[(i - 1) % flat.size] = 1.0
        gradient = jnp.asarray(flat.reshape(shape), dtype)
        delta, state = update(gradient, state)
        assert np.isfinite(np.asarray(delta)).all()
        assert float(jnp.linalg.norm(delta)) <= multiple * rate
        if i < 10:
            # Warm-up uses the current statistics, not a stale nullspace root.
            from deqn_jax.optimizers.shampoo import _matrix_power_neg_quarter

            np.testing.assert_allclose(
                state.L_inv4,
                _matrix_power_neg_quarter(state.L, ridge=1e-12),
                rtol=2e-5,
                atol=2e-5,
            )


@pytest.mark.parametrize("fp64", [True, False])
@pytest.mark.parametrize("network", ["mlp", "linear_plus_mlp"])
def test_shampoo_brock_mirman_loss_falls_in_four_tiny_episodes(fp64, network):
    import json
    import os
    import subprocess
    import sys

    script = """
import json, sys
import equinox as eqx
import jax
from deqn_jax.config import TrainConfig
from deqn_jax.training.trainer import train_from_config
from deqn_jax.training.assemble import build_state_from_config
from deqn_jax.training.loss import compute_loss, gauss_hermite_nd
cfg = TrainConfig.from_dict({
    "model": "brock_mirman", "episodes": 4, "batch_size": 8,
    "episode_length": 4, "mc_samples": 2, "fp64": bool(int(sys.argv[2])), "seed": 0,
    "network": {"type": sys.argv[1], "hidden_sizes": [8], "init_scale": 0.0},
    "optimizer": {"name": "shampoo", "learning_rate": 1e-3}, "verbose": False,
})
state, _, _, model = build_state_from_config(cfg)
batch = state.episode_state
nodes, weights = gauss_hermite_nd(5, model.n_shocks)
def heldout(policy):
    return float(compute_loss(model, policy, batch, jax.random.PRNGKey(9),
        quad_nodes=jax.numpy.asarray(nodes), quad_weights=jax.numpy.asarray(weights))[0])
before = heldout(state.params)
params, history = train_from_config(cfg)
print(json.dumps({"loss": history["loss"], "heldout": [before, heldout(params)],
 "dtype": sorted({str(x.dtype) for x in jax.tree.leaves(eqx.filter(params, eqx.is_array))})}))
"""
    result = subprocess.run(
        [sys.executable, "-c", script, network, str(int(fp64))],
        env={**os.environ, "JAX_ENABLE_X64": str(int(fp64)), "JAX_PLATFORMS": "cpu"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    values = json.loads(result.stdout.splitlines()[-1])
    assert values["dtype"] == ["float64" if fp64 else "float32"]
    losses = np.asarray(values["loss"])
    print(f"Shampoo {network} fp64={fp64}: history={losses}, fixed={values['heldout']}")
    assert np.isfinite(losses).all()
    assert values["heldout"][1] < values["heldout"][0]


@pytest.mark.parametrize("scale", [1.0, 1e-6])
def test_lm_gain_ratio_is_relative_to_objective_scale(scale):
    opt = LevenbergMarquardt(
        learning_rate=1.3 / 3.96,
        initial_damping=0.01 * scale**2,
        min_damping=1e-20,
    )
    theta = jnp.array([0.1])
    _, state = opt.update(lambda x: scale * (x**2 - 1), theta, opt.init(theta))
    # This is an improving but poor-gain overshoot, rho < 0.25 at both scales.
    np.testing.assert_allclose(state.damping, 0.1 * scale**2, rtol=1e-12)


def test_lm_zero_schedule_preserves_every_state_leaf():
    opt = LevenbergMarquardt()
    theta = jnp.array([0.1])
    state = opt.init(theta)
    new, new_state = jax.jit(opt.update, static_argnums=0)(
        lambda x: x**2 - 1, theta, state, jnp.array(0.0)
    )
    for a, b in zip(
        jax.tree.leaves((new, new_state)), jax.tree.leaves((theta, state)), strict=True
    ):
        np.testing.assert_array_equal(a, b)


def test_cg_stops_at_nonpositive_curvature_breakdown():
    from deqn_jax.optimizers.gauss_newton import _conjugate_gradient

    x, residual, iterations = _conjugate_gradient(
        lambda p: -p, jnp.array([1.0, 2.0]), max_iters=20, tol=1e-6
    )
    assert iterations == 1
    np.testing.assert_array_equal(x, jnp.zeros(2))
    np.testing.assert_allclose(residual, np.sqrt(5))


@pytest.mark.parametrize("kind", ["gn", "ign"])
def test_fp32_tiny_damping_rank_deficient_jacobian_is_finite(kind):
    A = jnp.array([[1, 2], [2, 4], [3, 6]], dtype=jnp.float32)
    theta = jnp.zeros(2, dtype=jnp.float32)
    opt = (
        GaussNewton(damping=1e-8)
        if kind == "gn"
        else ImplicitGaussNewton(damping=1e-8, cg_iters=20, cg_tol=1e-5)
    )
    actual, state = opt.update(lambda x: A @ x - 1, theta, opt.init(theta))
    assert np.isfinite(np.asarray(actual)).all()
    expected = np.linalg.lstsq(np.asarray(A, dtype=float), np.ones(3), rcond=None)[0]
    np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-3)
    if kind == "ign":
        assert np.isfinite(state.last_cg_residual)


def test_lbfgs_failed_history_is_reset_and_next_step_progresses():
    opt, step, state, batch = _lbfgs()
    batch = jnp.array([[1.0, 0.0], [1.0, 0.0]])
    state = state._replace(params=Policy(jnp.ones(2)))
    h, *tail = state.opt_state
    h = h._replace(
        count=jnp.array(2, h.count.dtype),
        params=Policy(jnp.array([1.0, 0.0])),
        diff_params_memory=Policy(
            h.diff_params_memory.theta.at[0].set(jnp.array([1e8, 0.0]))
        ),
        diff_updates_memory=Policy(
            h.diff_updates_memory.theta.at[0].set(jnp.array([1e-8, 0.0]))
        ),
        weights_memory=h.weights_memory.at[0].set(1.0),
    )
    state = state._replace(opt_state=(h, *tail))
    failed, _ = step(state, batch, jnp.array(1.0))
    assert failed.opt_state[0].count == 0
    recovered, _ = step(failed, batch, jnp.array(1.0))
    assert jnp.linalg.norm(recovered.params.theta) < jnp.linalg.norm(state.params.theta)


def test_lbfgs_accepts_safe_decreasing_budget_limited_step():
    opt = optax.lbfgs(
        learning_rate=0.01,
        memory_size=3,
        linesearch=optax.scale_by_zoom_linesearch(max_linesearch_steps=1),
    )
    model = _model()._replace(equation_names=("q",))
    step = make_grad_step_lbfgs(
        model, opt, StepConfig(2, compute_loss_fn=_quadratic_loss)
    )
    batch = jnp.array([[1.0, 0.0], [1.0, 0.0]])
    state = _state(Policy(jnp.ones(2)), opt, batch, jnp.ones(1))
    new, metrics = step(state, batch, jnp.array(1.0))
    assert _quadratic_loss(None, new.params, batch, None, 2)[0] < metrics.loss
    assert new.opt_state[-1].info.curvature_error > 0


def test_gn_target_and_incomplete_minibatch_use_logged_objective():
    model = _model()
    batch = jnp.array([[0.1], [0.5], [1.0]])
    opt = ResidualProbe()
    state = _state(Policy(jnp.array([0.4, -0.2])), opt, batch, jnp.array([5.0, 0.2]))
    state = state._replace(target_params=Policy(jnp.array([-0.7, 0.9])))
    new, metrics = make_grad_step_gn(
        model, opt, StepConfig(mc_samples=4, batch_size=8, use_target_network=True)
    )(state, batch, jnp.array(1.0))
    key = jax.random.split(state.key)[0]

    def loss(theta):
        return compute_loss(
            model,
            Policy(theta),
            batch,
            key,
            mc_samples=4,
            weights=state.loss_weights,
            target_policy_fn=state.target_params,
        )[0]

    r, J = new.opt_state
    np.testing.assert_allclose(r @ r, loss(state.params.theta), rtol=1e-12)
    np.testing.assert_allclose(
        2 * J.T @ r, jax.grad(loss)(state.params.theta), rtol=1e-12
    )
    np.testing.assert_allclose(metrics.loss, r @ r, rtol=1e-12)


def _contextual_quadratic(
    model,
    policy,
    batch,
    key,
    mc_samples,
    *,
    weights=None,
    target_policy_fn=None,
    aux_params=None,
    **kwargs,
):
    scale = 1.0 if aux_params is None else aux_params["scale"]
    target = jnp.zeros(2) if target_policy_fn is None else target_policy_fn.theta
    center = batch[:, 1] + target + 0.1 * jax.random.normal(key, (2,))
    weight = 1.0 if weights is None else weights[0]
    value = weight * jnp.sum(0.5 * scale * (policy.theta - center) ** 2)
    return value, {"q": value}


def test_lbfgs_trials_share_key_target_weights_and_auxiliary_parameters():
    opt = optax.lbfgs(learning_rate=0.7, memory_size=3)
    model = _model()._replace(equation_names=("q",))
    step = make_grad_step_lbfgs(
        model,
        opt,
        StepConfig(2, use_target_network=True, compute_loss_fn=_contextual_quadratic),
    )
    batch = jnp.array([[1.0, 0.0], [1.0, 1.0]])
    state = _state(Policy(jnp.array([1.0, -2.0])), opt, batch, jnp.array([3.0]))
    state = state._replace(
        target_params=Policy(jnp.array([0.4, -0.3])),
        aux_params={"scale": jnp.array(2.0)},
    )
    for scale in [0.3, 1.5]:
        key = jax.random.split(state.key)[0]
        new, _ = step(state, batch, jnp.array(scale))

        def objective(theta):
            return _contextual_quadratic(
                None,
                Policy(theta),
                batch,
                key,
                2,
                weights=state.loss_weights,
                target_policy_fn=state.target_params,
                aux_params=state.aux_params,
            )[0]

        np.testing.assert_allclose(
            new.opt_state[-1].value, objective(new.params.theta), rtol=1e-12, atol=1e-14
        )
        np.testing.assert_allclose(
            new.opt_state[-1].grad.theta,
            jax.grad(objective)(new.params.theta),
            rtol=1e-12,
            atol=1e-13,
        )
        state = new._replace(
            target_params=Policy(jnp.array([-0.2, 0.8])),
            aux_params={"scale": jnp.array(0.7)},
        )


def test_stochastic_aio_keeps_weights_and_frozen_target():
    from deqn_jax.training.loss import compute_residuals, sample_antithetic_shocks

    model = _model()
    batch = jnp.array([[0.1], [0.5], [1.0]])
    theta = jnp.array([0.4, -0.2])
    target = Policy(jnp.array([-0.7, 0.9]))
    weights = jnp.array([4.0, 0.2])
    key = jax.random.PRNGKey(3)

    def oracle(x):
        groups = []
        for k in jax.random.split(key):
            shocks = sample_antithetic_shocks(k, 2, len(batch), 1)
            values = jax.vmap(
                lambda shock: compute_residuals(
                    model, Policy(x), batch, shock, target_policy_fn=target
                )
            )(shocks)
            groups.append({name: jnp.mean(v, axis=0) for name, v in values.items()})
        return (
            sum(
                weights[i] * jnp.mean(groups[0][name] * groups[1][name])
                for i, name in enumerate(model.equation_names)
            )
            / 2
        )

    def actual(x):
        return compute_loss(
            model,
            Policy(x),
            batch,
            key,
            mc_samples=4,
            loss_choice="aio",
            weights=weights,
            target_policy_fn=target,
        )[0]

    np.testing.assert_allclose(actual(theta), oracle(theta), rtol=1e-12)
    np.testing.assert_allclose(
        jax.grad(actual)(theta), jax.grad(oracle)(theta), rtol=1e-12
    )


def test_single_sample_aio_is_resolved_against_model_shocks(monkeypatch):
    import deqn_jax.models

    cfg = TrainConfig.from_dict(
        {"model": "brock_mirman", "loss_choice": "aio", "mc_samples": 1}
    )
    monkeypatch.setattr(
        deqn_jax.models, "load_model", lambda name: _model(n_shocks=0, disaster=True)
    )
    _resolve_model_for_training(cfg)
    monkeypatch.setattr(deqn_jax.models, "load_model", lambda name: _model())
    with pytest.raises(ValueError, match="mc_samples >= 2"):
        _resolve_model_for_training(cfg)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_shampoo_rank_one_update_matches_polar_factor(dtype):
    u = np.array([0.3, 0.7, -0.2, 0.4])
    v = np.array([-0.5, 0.2, 0.6, 0.9])
    gradient = jnp.asarray(np.outer(u, v), dtype)
    opt = shampoo(learning_rate=0.01)
    delta, _ = opt.update(gradient, opt.init(jnp.zeros_like(gradient)))
    expected = (
        -0.01 / np.sqrt(0.1) * np.outer(u / np.linalg.norm(u), v / np.linalg.norm(v))
    )
    np.testing.assert_allclose(delta, expected, rtol=2e-4, atol=1e-6)


@pytest.mark.parametrize("kind", ["gn", "ign", "lm"])
def test_fp32_zero_weight_objective_is_a_noop(kind):
    opt = {
        "gn": GaussNewton(),
        "ign": ImplicitGaussNewton(),
        "lm": LevenbergMarquardt(),
    }[kind]
    theta = jnp.array([0.1, 0.2], dtype=jnp.float32)
    new, state = opt.update(lambda x: jnp.zeros_like(x), theta, opt.init(theta))
    np.testing.assert_array_equal(new, theta)
    assert state.last_loss == 0


def test_shampoo_nondefault_epsilon_controls_roots():
    opt = shampoo(learning_rate=0.1, beta=0.0, epsilon=1e-2)
    g = jnp.array([1e-4])
    delta, _ = opt.update(g, opt.init(g))
    np.testing.assert_allclose(delta, -0.1 * g / np.sqrt(1e-2), rtol=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"epsilon": 0.0},
        {"beta": 1.0},
        {"precond_update_freq": 0},
    ],
)
def test_shampoo_invalid_constructor_options_rejected(kwargs):
    with pytest.raises(ValueError):
        shampoo(**kwargs)


@pytest.mark.parametrize("kind", ["gn", "ign"])
def test_fp32_gn_and_ign_ridge_does_not_ratchet_damping(kind):
    """A high-curvature step's fp32 safety ridge must not carry into later steps."""
    theta = jnp.array([1.0, -1.0], dtype=jnp.float32)
    cfg_damping = 1e-6
    opt = (
        GaussNewton(learning_rate=1.0, damping=cfg_damping)
        if kind == "gn"
        else ImplicitGaussNewton(
            learning_rate=1.0, damping=cfg_damping, cg_iters=20, cg_tol=1e-6
        )
    )
    state = opt.init(theta)

    # Step 1: large Jacobian triggers an elevated fp32 safety ridge (> 1.0).
    _, state1 = opt.update(lambda x: 1e3 * x - 1.0, theta, state)
    assert float(state1.damping) > 1.0

    # Step 2: small Jacobian whose own ridge is far below cfg_damping.
    # Damping must revert to self.damping (not stay stuck at step 1's ridge).
    A_small = jnp.array([[0.1, 0.0], [0.0, 0.1]], dtype=jnp.float32)
    b_small = jnp.array([0.05, -0.05], dtype=jnp.float32)
    theta2, state2 = opt.update(lambda x: A_small @ x - b_small, theta, state1)
    assert float(state2.damping) == pytest.approx(cfg_damping, rel=1e-6)
    expected = np.linalg.solve(
        np.asarray(A_small).T @ np.asarray(A_small) + cfg_damping * np.eye(2),
        np.asarray(A_small).T @ np.asarray(b_small),
    )
    np.testing.assert_allclose(np.asarray(theta2), expected, rtol=1e-3, atol=1e-4)


def test_fp32_lm_ridge_is_not_fed_back_into_adaptive_damping():
    """LM's fp32 safety ridge protects the solve without polluting adaptive state.damping."""
    theta = jnp.array([1.0, -1.0], dtype=jnp.float32)
    opt = LevenbergMarquardt(
        learning_rate=1.0,
        initial_damping=1e-4,
        damping_decrease=0.1,
        min_damping=1e-8,
    )
    state = opt.init(theta)

    # Step 1: linear residual with large A = 1e3 * I -> ridge ~ 7.6 >> 1e-4,
    # step is accepted with rho ~ 1 > 0.75, so adaptive damping shrinks 1e-4 -> 1e-5.
    _, state1 = opt.update(lambda x: 1e3 * x - 1.0, theta, state)
    assert float(state1.damping) == pytest.approx(1e-5, rel=1e-5)

    # Step 2: unit-scale problem uses the adapted 1e-5 damping and shrinks to 1e-6.
    _, state2 = opt.update(lambda x: x - 0.5, theta, state1)
    assert float(state2.damping) == pytest.approx(1e-6, rel=1e-5)
