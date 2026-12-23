"""Defining-property tests for first-order optimizer and reweighting fixes.

Covers audit items:
  (1) PCGrad: exact zero-norm masked projection, mean over equations on
      both bare-MSE and composite paths, no extra forward pass.
  (2) PCGrad and MAO: refuse all ignored loss weights (non-uniform,
      uniform non-unit, all-zero).
  (3) Lion: forwards configured ``weight_decay``.
  (6) MAO: per-equation gradient norm clipping before moments (and
      equivalence between constant LR and scheduled ``lr_scale``).
  (9) ReLoBRaLo: published recurrence with stochastic lookback, per-equation
      scale invariance (including independent rescaling ``[1, 1e-12]``),
      unchanged ``ReweightState`` pytree, AiO rejection.
 (10) lr_annealing: published mean-absolute-gradient balancing on STANDARD
      steps, scale invariance, NaN propagation, refused (not silently
      approximated) where per-equation gradients are unavailable (L-BFGS).
"""

from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from deqn_jax.config import OptimizerConfig, TrainConfig
from deqn_jax.optimizers._step_common import StepConfig, step_variant
from deqn_jax.optimizers.lbfgs import make_grad_step_lbfgs
from deqn_jax.optimizers.mao import (
    MAOTransform,
    _clip_per_equation_gradients,
    make_grad_step_mao,
)
from deqn_jax.optimizers.pcgrad import make_grad_step_pcgrad
from deqn_jax.optimizers.registry import OptimizerKind, create_optimizer
from deqn_jax.optimizers.standard import make_grad_step_standard
from deqn_jax.training.loss import compute_loss
from deqn_jax.training.reweighting import (
    _update_weights_lr_annealing,
    _update_weights_relobralo,
    update_reweighting,
)
from deqn_jax.training.validate import _validate_train_config
from deqn_jax.types import ModelSpec, TrainState, make_reweight_state

QN = jnp.zeros((1, 1))
QW = jnp.ones(1)
BATCH = jnp.array([[1.0], [1.0]])


class _VecPolicy(eqx.Module):
    """Constant policy returning parameter vector ``theta`` of shape [n_policies]."""

    theta: jax.Array

    def __call__(self, states):
        return jnp.broadcast_to(self.theta[None, :], (states.shape[0], self.theta.size))


def _make_state(params, opt, n_eq, *, key_seed=0, loss_weights=None):
    opt_state = opt.init(eqx.filter(params, eqx.is_array))
    return TrainState(
        params=params,
        opt_state=opt_state,
        episode_state=BATCH,
        key=jax.random.PRNGKey(key_seed),
        step=0,
        episode=0,
        loss_weights=(
            jnp.ones(n_eq) if loss_weights is None else jnp.asarray(loss_weights)
        ),
        reweight_state=make_reweight_state(n_eq),
    )


def _linear_eq_model(A: np.ndarray, b: np.ndarray, *, counter=None):
    """Model with per-equation residual r_i(theta) = A[i] @ theta - b[i].

    Per-equation MSE loss is L_i(theta) = (A[i] @ theta - b[i])^2,
    so grad L_i(theta) = 2 * (A[i] @ theta - b[i]) * A[i].
    """
    A_j = jnp.asarray(A)
    b_j = jnp.asarray(b)
    n_eq, n_pol = A.shape
    names = tuple(f"eq{i}" for i in range(n_eq))

    def equations(state, policy, next_state, next_policy, constants):
        if counter is not None:
            counter["calls"] += 1
        r = policy @ A_j.T - b_j[None, :]
        return {names[i]: r[:, i] for i in range(n_eq)}

    return ModelSpec(
        name="toy_linear_eq",
        n_states=1,
        n_policies=n_pol,
        n_shocks=1,
        equation_names=names,
        constants={},
        equations_fn=equations,
        step_fn=lambda state, policy, shock, constants: state,
    )


def _quad_aux_loss(c_aux: float, *, counter=None):
    """Composite loss: compute_loss + c_aux * sum(theta**2)."""

    def fn(
        model_,
        policy_fn,
        states,
        key,
        mc_samples=2,
        weights=None,
        shock_scale=1.0,
        quad_nodes=None,
        quad_weights=None,
        target_policy_fn=None,
    ):
        if counter is not None:
            counter["calls"] += 1
        base, eq_losses = compute_loss(
            model_,
            policy_fn,
            states,
            key,
            mc_samples,
            weights=weights,
            shock_scale=shock_scale,
            quad_nodes=quad_nodes,
            quad_weights=quad_weights,
            target_policy_fn=target_policy_fn,
        )
        phi = jnp.sum(policy_fn.theta**2)
        eq_losses = dict(eq_losses)
        eq_losses["aux_phi"] = phi
        return base + c_aux * phi, eq_losses

    return fn


# ---------------------------------------------------------------------------
# (1) PCGrad: exact masked projection, mean over equations, no extra forward
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_composite", [False, True])
def test_pcgrad_exact_projection_tiny_opposed_scalar(use_composite):
    """Opposed 1-D residuals 1e-3(a+0.5), 1e-3(a-1) -> ||g||^2 ~ 1e-12 << 1e-8."""
    A = np.array([[1e-3], [1e-3]])
    b = np.array([-0.5e-3, 1.0e-3])
    model = _linear_eq_model(A, b)
    opt = optax.sgd(1.0)
    state = _make_state(_VecPolicy(theta=jnp.array([0.0])), opt, n_eq=2)
    cfg = StepConfig(
        mc_samples=1,
        quad_nodes=QN,
        quad_weights=QW,
        compute_loss_fn=_quad_aux_loss(0.0) if use_composite else None,
    )
    new_state, _ = make_grad_step_pcgrad(model, opt, cfg)(state, BATCH, jnp.array(1.0))
    np.testing.assert_allclose(np.asarray(new_state.params.theta), [0.0], atol=1e-18)


def test_pcgrad_exact_projection_tiny_2d_vectors():
    """In 2-D with ||g_i||^2 ~ 4e-12 << 1e-8, simultaneous projection is exact."""
    s = 1e-6
    a1 = np.array([1.0, 0.0])
    a2 = np.array([-0.6, 0.8])
    model = _linear_eq_model(np.stack([a1, a2]), np.array([s, s]))
    theta0 = jnp.array([0.0, 0.0])
    opt = optax.sgd(1.0)
    state = _make_state(_VecPolicy(theta=theta0), opt, n_eq=2)
    step = make_grad_step_pcgrad(
        model, opt, StepConfig(mc_samples=1, quad_nodes=QN, quad_weights=QW)
    )
    new_state, metrics = step(state, BATCH, jnp.array(1.0))

    g1 = -2.0 * s * a1
    g2 = -2.0 * s * a2
    g1_proj = g1 - (np.dot(g1, g2) / np.dot(g2, g2)) * g2
    g2_proj = g2 - (np.dot(g2, g1) / np.dot(g1, g1)) * g1
    g_expected = 0.5 * (g1_proj + g2_proj)

    np.testing.assert_allclose(
        np.asarray(new_state.params.theta - theta0), -g_expected, rtol=1e-12, atol=0.0
    )
    np.testing.assert_allclose(
        float(metrics.grad_norm), np.linalg.norm(g_expected), rtol=1e-12
    )


def test_pcgrad_zero_norm_equation_is_masked_without_nan():
    """One or all zero-gradient equations produce finite, exact updates."""
    A = np.array([[0.0, 0.0], [1.0, -2.0]])
    b = np.array([0.0, 3.0])
    model = _linear_eq_model(A, b)
    theta0 = jnp.array([0.5, 0.5])
    opt = optax.sgd(0.1)
    state = _make_state(_VecPolicy(theta=theta0), opt, n_eq=2)
    step = make_grad_step_pcgrad(
        model, opt, StepConfig(mc_samples=1, quad_nodes=QN, quad_weights=QW)
    )
    new_state, metrics = step(state, BATCH, jnp.array(1.0))

    g2 = 2.0 * (np.dot(A[1], np.asarray(theta0)) - b[1]) * A[1]
    assert jnp.all(jnp.isfinite(new_state.params.theta))
    np.testing.assert_allclose(
        np.asarray(new_state.params.theta - theta0), -0.1 * 0.5 * g2, rtol=1e-12
    )
    assert jnp.isfinite(metrics.grad_norm)

    model_zero = _linear_eq_model(np.zeros((2, 2)), np.zeros(2))
    ns0, m0 = make_grad_step_pcgrad(
        model_zero, opt, StepConfig(mc_samples=1, quad_nodes=QN, quad_weights=QW)
    )(state, BATCH, jnp.array(1.0))
    np.testing.assert_array_equal(np.asarray(ns0.params.theta), np.asarray(theta0))
    assert float(m0.grad_norm) == 0.0


@pytest.mark.parametrize("use_composite", [False, True])
def test_pcgrad_matches_standard_when_no_conflict_on_both_paths(use_composite):
    """No-conflict 3-eq model: PCGrad matches STANDARD on both MSE and composite."""
    A = np.array([[1.0, 0.2], [0.3, 1.0], [0.8, 0.7]])
    b = np.array([2.0, 3.0, 4.0])
    model = _linear_eq_model(A, b)
    theta0 = jnp.array([0.0, 0.0])
    opt = optax.sgd(0.1)
    state = _make_state(_VecPolicy(theta=theta0), opt, n_eq=3)
    loss_fn = _quad_aux_loss(1e-6) if use_composite else None
    cfg = StepConfig(
        mc_samples=1, quad_nodes=QN, quad_weights=QW, compute_loss_fn=loss_fn
    )
    ns_std, m_std = make_grad_step_standard(model, opt, cfg)(
        state, BATCH, jnp.array(1.0)
    )
    ns_pc, m_pc = make_grad_step_pcgrad(model, opt, cfg)(state, BATCH, jnp.array(1.0))

    np.testing.assert_allclose(
        np.asarray(ns_pc.params.theta), np.asarray(ns_std.params.theta), rtol=1e-13
    )
    np.testing.assert_allclose(
        float(m_pc.grad_norm), float(m_std.grad_norm), rtol=1e-13
    )
    np.testing.assert_allclose(float(m_pc.loss), float(m_std.loss), rtol=1e-14)


def test_pcgrad_no_extra_forward_pass():
    """Bare MSE traces equations_fn once; composite traces base once + total once (2 total)."""
    A = np.array([[1.0, 0.0], [-0.5, 1.0]])
    b = np.array([1.0, 1.0])
    opt = optax.sgd(0.1)

    base_counter = {"calls": 0}
    model_mse = _linear_eq_model(A, b, counter=base_counter)
    state = _make_state(_VecPolicy(theta=jnp.array([0.0, 0.0])), opt, n_eq=2)
    make_grad_step_pcgrad(
        model_mse, opt, StepConfig(mc_samples=1, quad_nodes=QN, quad_weights=QW)
    )(state, BATCH, jnp.array(1.0))
    assert base_counter["calls"] == 1

    eq_counter = {"calls": 0}
    comp_counter = {"calls": 0}
    model_comp = _linear_eq_model(A, b, counter=eq_counter)
    make_grad_step_pcgrad(
        model_comp,
        opt,
        StepConfig(
            mc_samples=1,
            quad_nodes=QN,
            quad_weights=QW,
            compute_loss_fn=_quad_aux_loss(0.1, counter=comp_counter),
        ),
    )(state, BATCH, jnp.array(1.0))
    assert comp_counter["calls"] == 1
    assert eq_counter["calls"] == 2


# ---------------------------------------------------------------------------
# (2) PCGrad and MAO refuse any loss weights they would ignore
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_weights",
    [
        [1.0, 2.0],
        [2.0, 2.0],
        [0.5, 0.5],
        [0.0, 0.0],
        [1.0, 0.0],
    ],
    ids=["non_uniform", "uniform_gt1", "uniform_lt1", "all_zero", "mixed_zero"],
)
@pytest.mark.parametrize(
    "over",
    [
        {"gradient_surgery": "pcgrad", "loss_type": "mse"},
        {"gradient_surgery": "pcgrad", "loss_type": "composite"},
        {"optimizer": {"name": "mao"}},
        {"switch_optimizer": "mao", "switch_episode": 2},
    ],
    ids=["pcgrad_mse", "pcgrad_composite", "mao", "switch_mao"],
)
def test_pcgrad_and_mao_refuse_all_non_unit_loss_weights(bad_weights, over):
    cfg = TrainConfig.from_dict(
        {
            "model": "bm_labor",
            "verbose": False,
            "network": {"type": "mlp", "hidden_sizes": [8]},
            "loss_weights": bad_weights,
            **over,
        }
    )
    with pytest.raises(ValueError, match="non-unit loss_weights"):
        _validate_train_config(cfg)


@pytest.mark.parametrize(
    "over",
    [
        {"gradient_surgery": "pcgrad", "loss_type": "mse"},
        {"gradient_surgery": "pcgrad", "loss_type": "composite"},
        {"optimizer": {"name": "mao"}},
    ],
)
def test_pcgrad_and_mao_allow_unit_and_none_loss_weights(over):
    for weights in (None, [1.0, 1.0]):
        cfg = TrainConfig.from_dict(
            {
                "model": "bm_labor",
                "verbose": False,
                "network": {"type": "mlp", "hidden_sizes": [8]},
                "loss_weights": weights,
                **over,
            }
        )
        _validate_train_config(cfg)


# ---------------------------------------------------------------------------
# (3) Lion forwards configured weight_decay
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("wd", [0.0, 0.05, 0.2])
def test_lion_forwards_configured_weight_decay(wd):
    lr, b1, b2 = 0.1, 0.9, 0.99
    opt, kind = create_optimizer(
        OptimizerConfig(
            name="lion", learning_rate=lr, beta1=b1, beta2=b2, weight_decay=wd
        )
    )
    assert kind is OptimizerKind.STANDARD
    ref = optax.lion(lr, b1=b1, b2=b2, weight_decay=wd)

    p = jnp.array([2.0])
    u0, _ = opt.update(jnp.zeros_like(p), opt.init(p), p)
    np.testing.assert_allclose(np.asarray(u0), [-lr * wd * 2.0], atol=1e-12)

    params = {"w": jnp.array([[1.0, -2.0], [0.5, 3.0]]), "b": jnp.array([0.2, -0.4])}
    s_opt, s_ref = opt.init(params), ref.init(params)
    rng = np.random.default_rng(7)
    p_opt, p_ref = params, params
    for _ in range(5):
        g = {k: jnp.asarray(rng.standard_normal(v.shape)) for k, v in params.items()}
        u_opt, s_opt = opt.update(g, s_opt, p_opt)
        u_ref, s_ref = ref.update(g, s_ref, p_ref)
        p_opt = optax.apply_updates(p_opt, u_opt)
        p_ref = optax.apply_updates(p_ref, u_ref)
        for k in params:
            np.testing.assert_allclose(
                np.asarray(p_opt[k]), np.asarray(p_ref[k]), rtol=1e-13
            )


# ---------------------------------------------------------------------------
# (6) MAO clips each equation's gradient before the moments
# ---------------------------------------------------------------------------


def test_mao_single_task_with_grad_clip_matches_clipped_adam():
    """1-equation make_grad_step_mao with grad_clip matches clipped Adam over steps."""
    lr, b1, b2, eps, clip = 1e-2, 0.8, 0.95, 1e-8, 0.5
    A = np.array([[5.0, -3.0]])
    b = np.array([10.0])
    model = _linear_eq_model(A, b)
    p0 = _VecPolicy(theta=jnp.array([0.0, 0.0]))

    mao_opt = MAOTransform(learning_rate=lr, beta1=b1, beta2=b2, epsilon=eps, n_tasks=1)
    adam_opt = optax.chain(
        optax.clip_by_global_norm(clip),
        optax.adam(lr, b1=b1, b2=b2, eps=eps),
    )
    s_mao = _make_state(p0, mao_opt, n_eq=1)
    s_adam = _make_state(p0, adam_opt, n_eq=1)
    cfg = StepConfig(mc_samples=1, quad_nodes=QN, quad_weights=QW, grad_clip=clip)
    step_mao = make_grad_step_mao(model, mao_opt, cfg)
    step_adam = make_grad_step_standard(model, adam_opt, cfg)

    for _ in range(4):
        s_mao, _ = step_mao(s_mao, BATCH, jnp.array(1.0))
        s_adam, _ = step_adam(s_adam, BATCH, jnp.array(1.0))
        np.testing.assert_allclose(
            np.asarray(s_mao.params.theta), np.asarray(s_adam.params.theta), rtol=1e-12
        )


def test_mao_clips_each_equation_independently_before_moments():
    """Spike on eq 0 is clipped before m[0], v[0] and never affects eq 1."""
    lr, b1, b2, eps, clip = 1e-2, 0.9, 0.999, 1e-8, 1.0
    # At theta=[0, 0]:
    # eq 0: r0 = 3*theta0 + 4*theta1 - 50 -> grad0 = [-300, -400] (norm 500 > 1) -> [-0.6, -0.8]
    # eq 1: r1 = 0.3*theta0 + 0.4*theta1 - 0.5 -> grad1 = [-0.3, -0.4] (norm 0.5 <= 1) -> untouched
    A = np.array([[3.0, 4.0], [0.3, 0.4]])
    b = np.array([50.0, 0.5])
    model = _linear_eq_model(A, b)
    mao_opt = MAOTransform(learning_rate=lr, beta1=b1, beta2=b2, epsilon=eps, n_tasks=2)
    state = _make_state(_VecPolicy(theta=jnp.array([0.0, 0.0])), mao_opt, n_eq=2)
    step = make_grad_step_mao(
        model,
        mao_opt,
        StepConfig(mc_samples=1, quad_nodes=QN, quad_weights=QW, grad_clip=clip),
    )
    new_state, _ = step(state, BATCH, jnp.array(1.0))

    expected_g0 = np.array([-0.6, -0.8])
    expected_g1 = np.array([-0.3, -0.4])
    np.testing.assert_allclose(
        np.asarray(new_state.opt_state.m.theta[0]), (1 - b1) * expected_g0, rtol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(new_state.opt_state.v.theta[0]),
        (1 - b2) * expected_g0**2,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(new_state.opt_state.m.theta[1]), (1 - b1) * expected_g1, rtol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(new_state.opt_state.v.theta[1]),
        (1 - b2) * expected_g1**2,
        rtol=1e-12,
    )

    # Zero-gradient Jacobian stays finite under per-equation clipping
    jac_zero = {"w": jnp.zeros((2, 2)), "b": jnp.zeros((2,))}
    clipped_zero = _clip_per_equation_gradients(jac_zero, clip)
    assert jnp.all(jnp.isfinite(clipped_zero["w"]))
    np.testing.assert_array_equal(np.asarray(clipped_zero["w"]), np.zeros((2, 2)))


def test_mao_grad_step_constant_and_scheduled_lr_agree_on_step_and_moments():
    """(internal_lr, lr_scale) = (0.01, 1) and (1, 0.01) give identical steps and moments."""
    # Parallel residuals a - 1, 2(a - 1) at a = 0 -> raw grads [-2, -8], clip = 0.1
    A = np.array([[1.0], [2.0]])
    b = np.array([1.0, 2.0])
    model = _linear_eq_model(A, b)
    got = []
    for internal_lr, scale in ((0.01, 1.0), (1.0, 0.01)):
        opt = MAOTransform(learning_rate=internal_lr, n_tasks=2)
        state = _make_state(_VecPolicy(theta=jnp.array([0.0])), opt, n_eq=2)
        step = make_grad_step_mao(
            model,
            opt,
            StepConfig(mc_samples=1, quad_nodes=QN, quad_weights=QW, grad_clip=0.1),
        )
        ns, _ = step(state, BATCH, jnp.array(scale))
        got.append([float(ns.params.theta[0]), *np.asarray(ns.opt_state.m.theta[:, 0])])
    want = [0.01 * 0.1 / (0.1 + 1e-8), -0.01, -0.01]
    np.testing.assert_allclose(got, [want, want], atol=1e-12)


# ---------------------------------------------------------------------------
# (9) ReLoBRaLo: published recurrence, stochastic lookback, per-eq invariance
# ---------------------------------------------------------------------------


def test_relobralo_independent_per_equation_scale_invariance_and_lookback():
    """Exact published recurrence: x=[1, 1e-12] and x=[1, 1] produce identical trajectories."""
    for x in (jnp.array([1.0, 1e-12]), jnp.ones(2)):
        for seed, want_step2 in ((0, 1.01709868), (1, 0.97550813)):
            w = jnp.ones(2)
            rw = make_reweight_state(2)
            got = []
            for i, losses in enumerate((x, x * jnp.array([2.0, 1.0]), x)):
                rk = jax.random.split(jax.random.PRNGKey(seed if i == 2 else 0))[1]
                w, rw = _update_weights_relobralo(
                    losses, rw, 0.9, 2, old=w, key=rk, T=1.0, keep_prob=0.5
                )
                assert jax.tree.structure(rw) == jax.tree.structure(
                    make_reweight_state(2)
                )
                np.testing.assert_allclose(float(jnp.sum(w)), 2.0, rtol=1e-12)
                got.append(float(w[0]))
            np.testing.assert_allclose(got, [1.0, 1.04621172, want_step2], atol=1e-8)


def test_relobralo_stochastic_lookback_samples_both_branches():
    """Each step draws Bernoulli(keep_prob) between previous weights and b(t, 0)."""
    alpha, n_eq = 0.8, 2
    rw = make_reweight_state(n_eq)
    w, rw = _update_weights_relobralo(
        jnp.array([1.0, 1.0]),
        rw,
        alpha,
        n_eq,
        old=jnp.ones(2),
        key=jax.random.PRNGKey(0),
        keep_prob=1.0,
    )
    w, rw = _update_weights_relobralo(
        jnp.array([4.0, 1.0]),
        rw,
        alpha,
        n_eq,
        old=w,
        key=jax.random.PRNGKey(1),
        keep_prob=1.0,
    )
    l2 = jnp.array([1.0, 4.0])
    w_keep, _ = _update_weights_relobralo(
        l2, rw, alpha, n_eq, old=w, key=jax.random.PRNGKey(2), keep_prob=1.0
    )
    w_reset, _ = _update_weights_relobralo(
        l2, rw, alpha, n_eq, old=w, key=jax.random.PRNGKey(2), keep_prob=0.0
    )
    assert not np.allclose(np.asarray(w_keep), np.asarray(w_reset))

    n_keep = n_reset = 0
    for seed in range(200):
        out, _ = _update_weights_relobralo(
            l2,
            rw,
            alpha,
            n_eq,
            old=w,
            key=jax.random.PRNGKey(100 + seed),
            keep_prob=0.5,
        )
        if np.allclose(np.asarray(out), np.asarray(w_keep), rtol=1e-12):
            n_keep += 1
        elif np.allclose(np.asarray(out), np.asarray(w_reset), rtol=1e-12):
            n_reset += 1
        else:
            pytest.fail(f"Unexpected ReLoBRaLo branch output: {out}")
    assert n_keep + n_reset == 200
    assert 60 < n_keep < 140
    assert 60 < n_reset < 140


def test_relobralo_zero_and_revival_losses_are_finite():
    rw = make_reweight_state(2)
    w0, rw = _update_weights_relobralo(
        jnp.zeros(2), rw, 0.9, 2, old=jnp.ones(2), key=jax.random.PRNGKey(0)
    )
    w1, rw = _update_weights_relobralo(
        jnp.zeros(2), rw, 0.9, 2, old=w0, key=jax.random.PRNGKey(1)
    )
    # Revival from 0 -> positive caps ratio at 1e6 without NaN/Inf
    w2, _ = _update_weights_relobralo(
        jnp.array([1e-3, 0.0]), rw, 0.9, 2, old=w1, key=jax.random.PRNGKey(2)
    )
    np.testing.assert_allclose(np.asarray(w0), [1.0, 1.0])
    np.testing.assert_allclose(np.asarray(w1), [1.0, 1.0])
    assert jnp.all(jnp.isfinite(w2))
    np.testing.assert_allclose(float(jnp.sum(w2)), 2.0, rtol=1e-12)


def test_relobralo_runs_end_to_end_on_standard_and_lbfgs_and_rejects_aio():
    A = np.array([[1.0, 0.0], [0.0, 2.0]])
    b = np.array([1.0, 1.0])
    model = _linear_eq_model(A, b)
    for opt_name, factory in [
        ("sgd", make_grad_step_standard),
        ("lbfgs", make_grad_step_lbfgs),
    ]:
        opt, _ = create_optimizer(OptimizerConfig(name=opt_name, learning_rate=0.05))
        state = _make_state(_VecPolicy(theta=jnp.array([0.0, 0.0])), opt, n_eq=2)
        step = factory(
            model,
            opt,
            StepConfig(
                mc_samples=1,
                quad_nodes=QN,
                quad_weights=QW,
                loss_reweight="relobralo",
                reweight_alpha=0.5,
            ),
        )
        s1, _ = step(state, BATCH, jnp.array(1.0))
        s2, _ = step(s1, BATCH, jnp.array(1.0))
        assert jax.tree.structure(s2.reweight_state) == jax.tree.structure(
            state.reweight_state
        )
        np.testing.assert_allclose(float(jnp.sum(s2.loss_weights)), 2.0, rtol=1e-12)
        assert jnp.all(jnp.isfinite(s2.loss_weights))

    # Direct update_reweighting for relobralo requires an explicit key (never falls back to state.key)
    st_with_key = SimpleNamespace(
        loss_weights=jnp.ones(2),
        reweight_state=make_reweight_state(2),
        key=jax.random.PRNGKey(0),
    )
    with pytest.raises(ValueError, match="explicit PRNG key"):
        update_reweighting(
            {"eq0": jnp.array(1.0), "eq1": jnp.array(2.0)},
            st_with_key,
            "relobralo",
            0.9,
            2,
            ("eq0", "eq1"),
        )

    cfg_aio = TrainConfig.from_dict(
        {
            "model": "brock_mirman",
            "verbose": False,
            "network": {"type": "mlp", "hidden_sizes": [8]},
            "expectation_type": "mc",
            "mc_samples": 2,
            "loss_choice": "aio",
            "loss_reweight": "relobralo",
        }
    )
    with pytest.raises(ValueError, match="relobralo"):
        _validate_train_config(cfg_aio)


# ---------------------------------------------------------------------------
# (10) lr_annealing: gradient-based balancing, refused where unsupported
# ---------------------------------------------------------------------------


def test_lr_annealing_balances_mean_abs_gradients_not_loss_levels():
    """Target weights equalize target_i * mean_p |dL_i/dtheta_p|, independent of loss level."""
    alpha, n_eq = 0.9, 2
    rw = make_reweight_state(n_eq)

    # Huge loss level mismatch, equal gradient stats -> stays [1, 1]
    w_eq, _ = _update_weights_lr_annealing(
        jnp.array([1e-6, 1e6]), jnp.array([3.0, 3.0]), rw, alpha, n_eq
    )
    np.testing.assert_allclose(np.asarray(w_eq), [1.0, 1.0], rtol=1e-12)

    # Equal losses, 10:1 gradient stats [2, 20]
    w1, rw1 = _update_weights_lr_annealing(
        jnp.array([1.0, 1.0]), jnp.array([2.0, 20.0]), rw, alpha, n_eq
    )
    target = (np.asarray(w1) - alpha) / (1.0 - alpha)
    np.testing.assert_allclose(target, [20.0 / 11.0, 2.0 / 11.0], rtol=1e-12)
    np.testing.assert_allclose(target[0] * 2.0, target[1] * 20.0, rtol=1e-12)
    np.testing.assert_allclose(float(jnp.sum(w1)), 2.0, rtol=1e-12)


@pytest.mark.parametrize("scale", [1e-14, 1e-3, 1.0, 1e12])
def test_lr_annealing_scale_invariance_zero_and_nan(scale):
    rw = make_reweight_state(3)
    base_g = jnp.array([1.0, 2.0, 4.0])
    w_ref, _ = _update_weights_lr_annealing(jnp.ones(3), base_g, rw, 0.5, 3)
    w_sc, _ = _update_weights_lr_annealing(jnp.ones(3), scale * base_g, rw, 0.5, 3)
    np.testing.assert_allclose(np.asarray(w_sc), np.asarray(w_ref), rtol=1e-12)

    # Zero-gradient task gets zero target; active tasks share full budget n_eq
    w_partial, _ = _update_weights_lr_annealing(
        jnp.ones(3), jnp.array([0.0, 1.0, 3.0]), rw, 0.0, 3
    )
    np.testing.assert_allclose(np.asarray(w_partial), [0.0, 2.25, 0.75], rtol=1e-12)

    # All-zero gradients retain previous weights
    prev = rw._replace(running_ema=jnp.array([0.5, 1.0, 1.5]))
    w_all0, _ = _update_weights_lr_annealing(jnp.zeros(3), jnp.zeros(3), prev, 0.5, 3)
    np.testing.assert_allclose(np.asarray(w_all0), [0.5, 1.0, 1.5], rtol=1e-12)

    # Non-finite gradient stats propagate NaN rather than masking as inactive
    w_nan, _ = _update_weights_lr_annealing(
        jnp.ones(3), jnp.array([jnp.nan, 1.0, 2.0]), rw, 0.5, 3
    )
    assert jnp.all(jnp.isnan(w_nan))


def test_lr_annealing_end_to_end_on_standard_step():
    """L(a) = [(1+a)^2, (1+10a)^2] at a=0: equal losses, gradients 2 and 20."""
    A = np.array([[1.0], [10.0]])
    b = np.array([-1.0, -1.0])
    model = _linear_eq_model(A, b)
    opt = optax.sgd(0.01)
    state = _make_state(_VecPolicy(theta=jnp.array([0.0])), opt, n_eq=2)
    step = make_grad_step_standard(
        model,
        opt,
        StepConfig(
            mc_samples=1,
            quad_nodes=QN,
            quad_weights=QW,
            loss_reweight="lr_annealing",
            reweight_alpha=0.9,
        ),
    )
    ns, _ = step(state, BATCH, jnp.array(1.0))
    target = (np.asarray(ns.loss_weights) - 0.9) / 0.1
    np.testing.assert_allclose(target[0] * 2.0, target[1] * 20.0, rtol=1e-12)
    np.testing.assert_allclose(
        np.asarray(ns.loss_weights),
        [1.0818181818181818, 0.9181818181818182],
        rtol=1e-12,
    )


def test_lr_annealing_refused_without_per_equation_gradients():
    """Direct call without stats and L-BFGS validation both refuse lr_annealing."""
    state = SimpleNamespace(
        loss_weights=jnp.ones(2), reweight_state=make_reweight_state(2)
    )
    with pytest.raises(ValueError, match="per-equation gradient"):
        update_reweighting(
            {"eq0": jnp.array(1.0), "eq1": jnp.array(2.0)},
            state,
            "lr_annealing",
            0.9,
            2,
            ("eq0", "eq1"),
        )

    for kind, surgery, expected in [
        (OptimizerKind.STANDARD, "none", True),
        (OptimizerKind.STANDARD, "pcgrad", False),
        (OptimizerKind.MAO, "none", False),
        (OptimizerKind.LBFGS, "none", False),
        (OptimizerKind.GN, "none", False),
    ]:
        _, caps = step_variant(kind, surgery)
        assert caps.lr_annealing is expected

    base = {
        "model": "brock_mirman",
        "verbose": False,
        "network": {"type": "mlp", "hidden_sizes": [8]},
    }
    for over in [
        {"optimizer": {"name": "lbfgs"}, "loss_reweight": "lr_annealing"},
        {
            "switch_optimizer": "lbfgs",
            "switch_episode": 2,
            "loss_reweight": "lr_annealing",
        },
    ]:
        with pytest.raises(ValueError, match="lr_annealing"):
            _validate_train_config(TrainConfig.from_dict({**base, **over}))

    _validate_train_config(
        TrainConfig.from_dict(
            {**base, "optimizer": {"name": "lbfgs"}, "loss_reweight": "relobralo"}
        )
    )


def test_per_equation_grad_stats_helper():
    from deqn_jax.training.reweighting import per_equation_grad_stats

    jac = {
        "w": jnp.array([[[3.0, -1.0], [0.0, 4.0]], [[-2.0, 0.0], [5.0, -12.0]]]),
        "b": jnp.array([2.0, -1.0]),
    }
    np.testing.assert_allclose(
        np.asarray(per_equation_grad_stats(jac)), [10.0, 20.0], rtol=1e-13
    )
