"""Policy-metric NGD: independent algebra, invariance, and real training paths."""

import json
import time
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from jax.flatten_util import ravel_pytree

from deqn_jax.config import OptimizerConfig, TrainConfig
from deqn_jax.models import load_model
from deqn_jax.optimizers._step_common import StepConfig
from deqn_jax.optimizers.natural_gradient import (
    make_grad_step_ngd,
    policy_direction,
)
from deqn_jax.training.assemble import (
    _build_custom_loss_fn,
    create_train_state,
)
from deqn_jax.training.checkpointing import (
    load_policy_from_checkpoint,
    save_checkpoint,
)
from deqn_jax.training.trainer import train_from_config


def _flat(net):
    arrays, static = eqx.partition(net, eqx.is_inexact_array)
    theta, unravel = ravel_pytree(arrays)
    return theta, lambda p, s: eqx.combine(unravel(p), static)(s)


def _loop_fisher(policy, theta, batch, scales):
    # Independent plain loop over samples/outputs, never the solver's jacrev.
    F = np.zeros((len(theta), len(theta)))
    for b in range(len(batch)):
        for j in range(len(scales)):
            row = np.asarray(
                jax.grad(lambda p: policy(p, batch[b : b + 1])[0, j])(theta)
            )
            F += np.outer(row, row) / float(scales[j]) ** 2 / len(batch)
    return F


def test_direction_matches_independent_dense_small_network():
    from deqn_jax.networks.mlp import MLP

    net = MLP(
        2, 2, hidden_sizes=(3,), activations=(jax.nn.tanh,), key=jax.random.PRNGKey(4)
    )
    theta, policy = _flat(net)
    batch = jnp.array([[0.1, 0.5], [-0.5, 0.9], [1.2, -0.4]])
    scales = jnp.array([0.7, 1.3])
    g = jax.grad(lambda p: jnp.sum(jnp.sin(p)))(theta)
    F = _loop_fisher(policy, theta, batch, scales)
    d = policy_direction(policy, theta, g, batch, scales, 0.07)
    expected = np.linalg.solve(
        F + 0.07 * np.trace(F) * np.eye(len(theta)), -np.asarray(g)
    )
    np.testing.assert_allclose(d, expected, atol=1e-10, rtol=1e-10)


def test_policy_change_is_reparametrization_invariant_but_rmsprop_is_not():
    batch = jnp.array(
        [[1.0, 0.5, -0.3], [0.2, -1.0, 0.8], [0.7, 0.1, 0.4], [-0.5, 0.9, 1.1]]
    )
    theta = jnp.array([0.1, -0.2, 0.3])
    C = jnp.array([2.0, 0.5, 3.0])
    target = jnp.array([[0.3], [-0.2], [1.0], [0.5]])
    p1 = lambda p, s: (s @ p)[:, None]
    p2 = lambda p, s: (s @ (C * p))[:, None]
    g1 = jax.grad(lambda p: jnp.mean((p1(p, batch) - target) ** 2))(theta)
    g2 = C * g1
    errors = []
    for damping in (1e-2, 1e-5, 1e-9):
        d1 = policy_direction(p1, theta, g1, batch, jnp.ones(1), damping)
        d2 = policy_direction(p2, theta / C, g2, batch, jnp.ones(1), damping)
        errors.append(float(jnp.linalg.norm(batch @ (d1 - C * d2))))
    assert errors[-1] < 1e-7
    assert errors[-1] < errors[0] * 1e-4
    rms = optax.rmsprop(0.01, eps=1e-14, eps_in_sqrt=False)
    u1, _ = rms.update(g1, rms.init(theta), theta)
    u2, _ = rms.update(g2, rms.init(theta / C), theta / C)
    assert float(jnp.linalg.norm(batch @ (u1 - C * u2))) > 0.01


def test_large_damping_is_gradient_direction():
    batch = jnp.array([[1.0, 0.3], [-0.2, 0.7]])
    g = jnp.array([0.4, -0.8])
    d = policy_direction(
        lambda p, s: (s @ p)[:, None], jnp.ones(2), g, batch, jnp.ones(1), 1e9
    )
    trace = float(jnp.sum(batch**2) / len(batch))
    np.testing.assert_allclose(1e9 * trace * d, -g, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize(
    "dtype,damping,tolerance", [(jnp.float64, 1e-12, 1e-10), (jnp.float32, 1e-8, 1e-5)]
)
def test_small_damping_cancellation_uses_accurate_direction(dtype, damping, tolerance):
    batch = jnp.diag(jnp.array([1.0, 3.0, 7.0], dtype=dtype))
    theta = jnp.ones(3, dtype=dtype)
    g = jnp.array([0.2, -0.5, 0.9], dtype=dtype)
    A = batch / jnp.sqrt(jnp.asarray(3, dtype=dtype))
    raw = (
        -(
            g
            - A.T @ jnp.linalg.solve(A @ A.T + damping * jnp.eye(3, dtype=dtype), A @ g)
        )
        / damping
    )
    expected = -g / (jnp.diag(A) ** 2 + damping)
    d = policy_direction(
        lambda p, s: (s @ p)[:, None],
        theta,
        g,
        batch,
        jnp.ones(1, dtype=dtype),
        damping / jnp.sum(A**2),
    )
    print(
        f"cancellation {dtype}: raw error={float(jnp.max(jnp.abs(raw - expected))):.6g}, checked error={float(jnp.max(jnp.abs(d - expected))):.6g}"
    )
    assert float(jnp.max(jnp.abs(raw - expected))) > tolerance
    np.testing.assert_allclose(d, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize(
    "dtype,absolute_damping,tol",
    [(jnp.float64, 1e-12, 1e-9), (jnp.float32, 1e-8, 2e-4)],
)
def test_ill_conditioned_diagonal_direction_is_verified(dtype, absolute_damping, tol):
    singular = jnp.geomspace(1.0, 1e-5, 64).astype(dtype)
    trace = jnp.sum(singular**2)
    g = jnp.ones(64, dtype=dtype)
    d = policy_direction(
        lambda p, s: (singular * p)[None, :],
        jnp.zeros_like(g),
        g,
        jnp.ones((1, 1), dtype=dtype),
        jnp.ones(64, dtype=dtype),
        absolute_damping / trace,
    )
    residual = (singular**2 + absolute_damping) * d + g
    assert float(jnp.linalg.norm(residual) / jnp.linalg.norm(g)) < tol
    np.testing.assert_allclose(
        d, -g / (singular**2 + absolute_damping), rtol=tol, atol=tol
    )


@pytest.mark.parametrize("dtype,tol", [(jnp.float64, 1e-10), (jnp.float32, 1e-4)])
def test_nearly_duplicate_states_never_return_unverified_direction(dtype, tol):
    rng = np.random.default_rng(7)
    batch = jnp.asarray(
        np.ones((32, 24)) + 1e-5 * rng.normal(size=(32, 24)), dtype=dtype
    )
    g = jnp.asarray(rng.normal(size=24), dtype=dtype)
    A = batch / jnp.sqrt(jnp.asarray(len(batch), dtype=dtype))
    initial = jnp.asarray(1e-12 if dtype == jnp.float64 else 1e-8, dtype=dtype)
    d = policy_direction(
        lambda p, s: (s @ p)[:, None],
        jnp.zeros_like(g),
        g,
        batch,
        jnp.ones(1, dtype=dtype),
        initial / jnp.sum(A**2),
    )
    assert jnp.isfinite(d).all()
    # The solver may strengthen damping, but must verify a true residual
    # against one of its bounded x10 attempts, not the recursive CG residual.
    residuals = [
        jnp.linalg.norm(A.T @ (A @ d) + initial * 10.0**i * d + g) / jnp.linalg.norm(g)
        for i in range(9)
    ]
    assert min(float(r) for r in residuals) <= tol


def test_unverifiable_solve_returns_nonfinite_direction():
    rng = np.random.default_rng(19)
    batch = jnp.asarray(np.tile(rng.normal(size=24), (4, 1)))
    g = jnp.asarray(rng.normal(size=24))
    direction = policy_direction(
        lambda p, s: (s @ p)[:, None],
        jnp.zeros(24),
        g,
        batch,
        jnp.ones(1),
        1e-100,
    )
    assert jnp.isnan(direction).all()


def test_damping_is_relative_to_fisher_trace():
    batch = jnp.array([[1.0, 0.4], [-0.2, 3.0], [0.8, 0.6]])
    g = jnp.array([0.7, -1.2])
    policy = lambda p, s: (s @ p)[:, None]
    F = np.asarray(batch.T @ batch / len(batch))
    d = policy_direction(policy, jnp.ones(2), g, batch, jnp.ones(1), 0.03)
    expected = np.linalg.solve(F + 0.03 * np.trace(F) * np.eye(2), -np.asarray(g))
    np.testing.assert_allclose(d, expected, atol=1e-10, rtol=1e-10)


def test_zero_fisher_trace_uses_plain_gradient_step():
    g = jnp.array([0.7, -1.2])
    d = policy_direction(
        lambda p, s: jnp.zeros((len(s), 1)),
        jnp.ones(2),
        g,
        jnp.ones((3, 1)),
        jnp.ones(1),
        0.03,
    )
    np.testing.assert_array_equal(d, -g)


class _ScalarPolicy(eqx.Module):
    a: jax.Array
    nonlinear: bool = eqx.field(static=True, default=False)

    def __call__(self, s):
        return jnp.exp(self.a * s) if self.nonlinear else self.a * s


def _scalar_step(*, ss=None, clip=None, radius=None, nonlinear=False, lr_scale=0.3):
    from deqn_jax.optimizers.registry import create_optimizer
    from deqn_jax.types import ModelSpec, TrainState, make_reweight_state

    batch = jnp.array([[1.0], [2.0]])
    model = ModelSpec(
        name="scalar_ngd",
        n_states=1,
        n_policies=1,
        n_shocks=1,
        equation_names=("eq",),
        constants={},
        equations_fn=None,
        step_fn=None,
        steady_state_fn=None
        if ss is None
        else lambda _: (jnp.ones(1), jnp.array([ss])),
    )
    opt, _ = create_optimizer(
        OptimizerConfig(
            name="ngd", learning_rate=0.2, damping=0.1, policy_radius=radius
        )
    )
    net = _ScalarPolicy(jnp.array(0.5), nonlinear)
    state = TrainState(
        params=net,
        opt_state=opt.init(net),
        episode_state=batch,
        key=jax.random.PRNGKey(0),
        step=0,
        episode=0,
        loss_weights=jnp.ones(1),
        reweight_state=make_reweight_state(1),
    )

    def loss(
        model,
        policy,
        batch,
        key,
        mc_samples,
        *,
        weights,
        shock_scale,
        quad_nodes,
        quad_weights,
        target_policy_fn,
        aux_params=None,
    ):
        return -10.0 * policy.a, {"eq": policy.a**2}

    step = make_grad_step_ngd(
        model, opt, StepConfig(mc_samples=1, grad_clip=clip, compute_loss_fn=loss)
    )
    new, _ = step(state, batch, jnp.array(lr_scale))
    return state, new, batch


@pytest.mark.parametrize("ss,scale", [(None, 1.0), (0.0, 1e-3), (-1e-5, 1e-3)])
def test_exact_clipped_update_and_output_scales(ss, scale):
    old, new, batch = _scalar_step(ss=ss, clip=0.5)
    F = float(jnp.mean(batch**2)) / scale**2
    expected = 0.2 * 0.3 * 0.5 / (F * 1.1)
    np.testing.assert_allclose(
        new.params.a - old.params.a, expected, atol=1e-14, rtol=1e-8
    )


def test_policy_radius_bounds_actual_small_policy_change():
    radius = 1e-5
    old, bounded, batch = _scalar_step(radius=radius, nonlinear=True, lr_scale=0.3)
    _, unbounded, _ = _scalar_step(nonlinear=True, lr_scale=0.3)
    change = float(jnp.sqrt(jnp.mean((bounded.params(batch) - old.params(batch)) ** 2)))
    large = float(
        jnp.sqrt(jnp.mean((unbounded.params(batch) - old.params(batch)) ** 2))
    )
    assert radius * 0.999 < change < radius * 1.001
    assert large > 100 * radius


def test_policy_radius_does_not_change_adam_updates():
    from deqn_jax.optimizers.registry import create_optimizer

    params = jnp.array([0.2, -0.7])
    gradient = jnp.array([0.8, -0.3])
    updates = []
    for radius in (None, 1e-8):
        opt, _ = create_optimizer(OptimizerConfig(name="adam", policy_radius=radius))
        updates.append(opt.update(gradient, opt.init(params), params)[0])
    np.testing.assert_array_equal(updates[0], updates[1])


@pytest.mark.parametrize("value", [0.0, -0.1, float("nan"), float("inf"), True])
def test_policy_radius_rejects_invalid_values(value):
    with pytest.raises((ValueError, TypeError), match="policy_radius"):
        OptimizerConfig(name="ngd", policy_radius=value)


def _cfg(**over):
    base = dict(
        model="brock_mirman",
        fp64=True,
        episodes=2,
        batch_size=4,
        sim_batch=4,
        episode_length=3,
        mc_samples=2,
        n_minibatches_per_epoch=1,
        seed=0,
        verbose=False,
        network={"hidden_sizes": [4]},
        optimizer={"name": "ngd", "learning_rate": 1e-3, "damping": 0.01},
    )
    base.update(over)
    return TrainConfig.from_dict(base)


def _state_and_opt(model=None):
    model = load_model("brock_mirman") if model is None else model
    state, opt, _ = create_train_state(
        model,
        jax.random.PRNGKey(0),
        hidden_sizes=(4,),
        batch_size=4,
        n_equations=len(model.equation_names),
        optimizer_config=OptimizerConfig(name="ngd", learning_rate=0.01, damping=0.1),
    )
    return model, state, opt


@pytest.mark.parametrize("feature", ["composite", "coverage"])
def test_configured_scalar_loss_reaches_update(feature):
    from deqn_jax.training.loss import compute_loss

    model, state, opt = _state_and_opt()
    batch = state.episode_state
    if feature == "composite":
        cfg = _cfg(
            loss_type="composite",
            composite_loss={
                "anchor_weight": 2.0,
                "jac_weight": 0.0,
                "n_anchor_points": 4,
            },
        )
    else:
        cfg = _cfg(
            coverage={
                "enabled": True,
                "rho_base": 0.0,
                "rho_stress": 1.0,
                "rho_local": 0.0,
                "n_stress": 4,
                "n_local": 4,
                "rollout_horizon": 1,
                "stress_ranges": {"k": [0.2, 0.6], "z": [-0.15, -0.05]},
            }
        )
    custom = _build_custom_loss_fn(cfg, model, history_len=1)
    step = make_grad_step_ngd(
        model, opt, StepConfig(mc_samples=2, compute_loss_fn=custom)
    )
    new, metrics = step(state, batch, jnp.array(0.3))
    theta, policy = _flat(state.params)
    arrays, static = eqx.partition(state.params, eqx.is_inexact_array)
    _, unravel = ravel_pytree(arrays)
    key = jax.random.split(state.key)[0]

    def scalar(p, fn):
        return fn(
            model,
            eqx.combine(unravel(p), static),
            batch,
            key,
            2,
            weights=state.loss_weights,
        )[0]

    g = jax.grad(lambda p: scalar(p, custom))(theta)
    g_base = jax.grad(lambda p: scalar(p, compute_loss))(theta)
    assert float(jnp.linalg.norm(g - g_base)) > 1e-8
    scales = jnp.maximum(jnp.abs(model.steady_state_fn(model.constants)[1]), 1e-3)
    F = _loop_fisher(policy, theta, batch, scales)
    expected = (
        -0.3
        * opt.learning_rate
        * np.linalg.solve(
            F + opt.damping * np.trace(F) * np.eye(len(theta)), np.asarray(g)
        )
    )
    actual = _flat(new.params)[0] - theta
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10)
    assert np.isfinite(float(metrics.loss))


def test_grad_clip_lr_scale_and_zero_gradient():
    model, state, opt = _state_and_opt()
    step = make_grad_step_ngd(model, opt, StepConfig(mc_samples=2, grad_clip=1e-5))
    zero, _ = step(state, state.episode_state, jnp.array(0.0))
    np.testing.assert_array_equal(_flat(zero.params)[0], _flat(state.params)[0])
    clipped, metrics = step(state, state.episode_state, jnp.array(1.0))
    assert float(metrics.grad_norm) > 1e-5
    assert (
        float(jnp.linalg.norm(_flat(clipped.params)[0] - _flat(state.params)[0]))
        <= opt.learning_rate * 1e-5 / opt.damping * 1.00001
    )
    d = policy_direction(
        lambda p, s: (s @ p)[:, None],
        jnp.ones(2),
        jnp.zeros(2),
        jnp.eye(2),
        jnp.ones(1),
        1e-4,
    )
    np.testing.assert_array_equal(d, np.zeros(2))


@pytest.mark.parametrize(
    "over",
    [
        {"model": "olg_lifecycle"},
        {"network": {"type": "lstm", "hidden_sizes": [4], "history_len": 3}},
    ],
    ids=["two_stage", "lstm"],
)
def test_model_paths_run(over):
    _, history = train_from_config(_cfg(**over))
    assert np.isfinite(history["loss"]).all()


class LegacyNGDState(NamedTuple):
    count: jax.Array
    fisher_diag: object


@pytest.mark.parametrize("sidecar", [False, True])
def test_old_ngd_run_cannot_be_resumed(tmp_path, sidecar):
    from deqn_jax.training.checkpoint_record import make_record, record_path

    model, state, _ = _state_and_opt()
    cfg = _cfg()
    legacy = state._replace(
        opt_state=LegacyNGDState(
            jnp.array(0),
            jax.tree.map(jnp.zeros_like, eqx.filter(state.params, eqx.is_array)),
        )
    )
    path = tmp_path / "checkpoint_000000.eqx"
    eqx.tree_serialise_leaves(path, legacy)
    cfg.to_yaml(str(tmp_path / "config.yaml"))
    if sidecar:
        record = make_record(legacy, cfg, model, 0)
        record.pop("training_state_version")
        record_path(path).write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Cannot resume.*optimizer 'ngd'"):
        train_from_config(cfg.model_copy(update={"resume": str(path)}))


def test_new_ngd_checkpoint_roundtrip(tmp_path):
    from deqn_jax.training.checkpoint_record import read_checkpoint_config
    from deqn_jax.training.checkpointing import load_checkpoint_state

    cfg = _cfg()
    model, state, _ = _state_and_opt()
    # Save with exactly the construction config.
    cfg = cfg.with_overrides(
        {"optimizer.learning_rate": 0.01, "optimizer.damping": 0.1}
    )
    save_checkpoint(state, str(tmp_path), 0, cfg, model=model)
    path = str(tmp_path / "checkpoint_000000.eqx")
    saved, record = read_checkpoint_config(path)
    loaded, _, _ = load_checkpoint_state(path, saved, record)
    np.testing.assert_array_equal(_flat(loaded.params)[0], _flat(state.params)[0])
    assert int(loaded.opt_state.policy_metric_version) == 1


def test_new_ngd_resume_matches_uninterrupted_training(tmp_path):
    cfg = _cfg(
        episodes=3,
        checkpoint_dir=str(tmp_path),
        checkpoint_every=1,
        save_best_checkpoint=False,
    )
    full, history = train_from_config(cfg)
    resumed, continued = train_from_config(
        cfg.model_copy(update={"resume": str(tmp_path / "checkpoint_000001.eqx")})
    )
    np.testing.assert_array_equal(_flat(resumed)[0], _flat(full)[0])
    np.testing.assert_array_equal(continued["loss"], history["loss"][1:])


def test_cosine_schedule_scales_the_actual_ngd_update():
    from deqn_jax.optimizers.registry import _build_lr_schedule
    from deqn_jax.training.assemble import build_state_from_config
    from deqn_jax.training.loss import compute_loss

    cfg = _cfg(
        episodes=4,
        optimizer={
            "name": "ngd",
            "learning_rate": 0.03,
            "damping": 0.1,
            "lr_schedule": "cosine",
            "lr_warmup": 1,
            "lr_min_factor": 0.2,
        },
    )
    state, opt, _, model = build_state_from_config(cfg)
    assert opt.learning_rate == 1.0
    schedule = _build_lr_schedule(cfg.optimizer, cfg.episodes)
    step = make_grad_step_ngd(model, opt, StepConfig(mc_samples=2))
    theta, policy = _flat(state.params)
    arrays, static = eqx.partition(state.params, eqx.is_inexact_array)
    _, unravel = ravel_pytree(arrays)
    key = jax.random.split(state.key)[0]
    g = jax.grad(
        lambda p: compute_loss(
            model,
            eqx.combine(unravel(p), static),
            state.episode_state,
            key,
            2,
            weights=state.loss_weights,
        )[0]
    )(theta)
    scales = jnp.maximum(jnp.abs(model.steady_state_fn(model.constants)[1]), 1e-3)
    F = _loop_fisher(policy, theta, state.episode_state, scales)
    direction = np.linalg.solve(
        F + 0.1 * np.trace(F) * np.eye(len(theta)), -np.asarray(g)
    )
    for episode in (0, 1, 3):
        new, _ = step(state, state.episode_state, schedule(episode))
        np.testing.assert_allclose(
            _flat(new.params)[0] - theta,
            float(schedule(episode)) * direction,
            atol=1e-10,
            rtol=1e-9,
        )
    assert float(schedule(0)) == 0.0
    assert 0 < float(schedule(3)) < float(schedule(1))


def test_brock_mirman_identical_fixed_batch_comparison():
    """Separate common-data experiment: 20 updates, no policy-dependent rollout."""
    from deqn_jax.optimizers._step_common import step_variant
    from deqn_jax.optimizers.registry import create_optimizer

    model = load_model("brock_mirman")
    state, _, _ = create_train_state(
        model,
        jax.random.PRNGKey(0),
        hidden_sizes=(16,),
        batch_size=16,
        n_equations=len(model.equation_names),
    )
    batch = state.episode_state
    for name in ("ngd", "adam"):
        opt, kind = create_optimizer(
            OptimizerConfig(name=name, learning_rate=1e-3, damping=0.01)
        )
        current = state._replace(
            opt_state=opt.init(eqx.filter(state.params, eqx.is_array))
        )
        factory, _ = step_variant(kind)
        step = factory(model, opt, StepConfig(mc_samples=2))
        losses = []
        started = time.perf_counter()
        for _ in range(20):
            current, metrics = step(current, batch, jnp.array(1.0))
            losses.append(float(metrics.loss))
        elapsed = time.perf_counter() - started
        print(
            f"fixed_batch {name}: losses={losses}, total_s={elapsed:.6f}, "
            f"s/update_including_compile={elapsed / 20:.6f}"
        )
        assert np.isfinite(losses).all()
        assert losses[-1] < losses[0]


@pytest.mark.parametrize("name", ["ngd", "adam"])
def test_brock_mirman_twenty_episodes(name):
    cfg = _cfg(
        episodes=20,
        batch_size=16,
        sim_batch=16,
        episode_length=10,
        network={"hidden_sizes": [16]},
        optimizer={"name": name, "learning_rate": 1e-3, "damping": 0.01},
    )
    start = time.perf_counter()
    params, history = train_from_config(cfg)
    jax.block_until_ready(eqx.filter(params, eqx.is_array))
    elapsed = time.perf_counter() - start
    loss = np.asarray(history["loss"])
    print(
        f"{name}: losses={loss.tolist()}, total_s={elapsed:.6f}, s/episode_including_compile={elapsed / 20:.6f}"
    )
    assert np.isfinite(loss).all()
    assert loss[-1] < loss[0]
