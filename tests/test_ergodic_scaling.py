"""Behavioral and contract tests for ergodic_std input scaling and SS resets."""

import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from deqn_jax.config import NetworkConfig, TrainConfig
from deqn_jax.models import load_model
from deqn_jax.networks.common import _apply_bounds
from deqn_jax.networks.factory import build_policy_net
from deqn_jax.training import linearize as linearize_mod
from deqn_jax.training.assemble import (
    _build_initial_state,
    create_train_state,
    make_config_train_step,
)
from deqn_jax.training.checkpointing import load_policy_from_checkpoint
from deqn_jax.training.linearize import ergodic_state_std, linearize_model
from deqn_jax.training.trainer import train_from_config
from deqn_jax.training.validate import _validate_train_config
from deqn_jax.types import ModelSpec


def _make_linear_model(
    *,
    a: float = 0.6,
    b: float = 0.8,
    c: float = 0.5,
    sigma_shock: float = 0.2,
    g_p_coeff: float = 0.5,
    p_disaster: float = 0.0,
    include_ss: bool = True,
    bk_violate: bool = False,
    name: str = "toy_linear",
) -> ModelSpec:
    """Two-state linear model with asymmetric Q = [[a, c], [0, b]] and B = [[0], [sigma]].

    Closed-form stationary variances (for |a| < 1, |b| < 1):
        var(z) = sigma^2 / (1 - b^2)
        cov(x, z) = c * b * var(z) / (1 - a * b)
        var(x) = (2 * a * c * cov(x, z) + c^2 * var(z)) / (1 - a^2)
    Steady state is s* = (2.0, 0.0), p* = (1.0,), so one state has zero SS.
    """
    ss_s = jnp.array([2.0, 0.0])
    ss_p = jnp.array([1.0])
    constants = {
        "a": a,
        "b": b,
        "c": c,
        "sigma_shock": sigma_shock,
        "g_p_coeff": g_p_coeff,
    }
    if p_disaster != 0.0:
        constants["p_disaster"] = p_disaster

    def steady_state_fn(_const):
        return ss_s, ss_p

    def equations_fn(state, policy, _next_state, next_policy, _const):
        if bk_violate:
            # Stable forward eigenvalue 0.5 -> 3 stable roots vs n_s = 2
            return {"eq": (next_policy[:, 0] - 1.0) - 0.5 * (policy[:, 0] - 1.0)}
        # Static linear policy rule: p = 1.0 + 0.2 * (x - 2.0) -> P = [[0.2, 0.0]]
        return {"eq": (policy[:, 0] - 1.0) - 0.2 * (state[:, 0] - 2.0)}

    def step_fn(state, policy, shock, const, d_disaster=None):
        del d_disaster
        dx = state[:, 0] - 2.0
        dz = state[:, 1]
        dp = policy[:, 0] - 1.0
        # G_s[0,0] + G_p[0,0] * P[0,0] = (a - 0.2 * g_p_coeff) + g_p_coeff * 0.2 = a
        x_next = (
            2.0
            + (const["a"] - 0.2 * const["g_p_coeff"]) * dx
            + const["g_p_coeff"] * dp
            + const["c"] * dz
        )
        z_next = const["b"] * dz + const["sigma_shock"] * shock[:, 0]
        return jnp.stack([x_next, z_next], axis=-1)

    def init_state_fn(_key, batch_size, _const):
        # Deliberately far from SS so falling back to init_state_fn is unmistakable.
        return jnp.broadcast_to(jnp.array([8.0, 5.0]), (batch_size, 2))

    return ModelSpec(
        name=name,
        n_states=2,
        n_policies=1,
        n_shocks=1,
        state_names=("x", "z"),
        policy_names=("p",),
        equation_names=("eq",),
        constants=constants,
        equations_fn=equations_fn,
        step_fn=step_fn,
        steady_state_fn=steady_state_fn if include_ss else None,
        init_state_fn=init_state_fn,
        policy_lower=jnp.array([-10.0]),
        policy_upper=jnp.array([10.0]),
    )


def _closed_form_std(
    a: float = 0.6,
    b: float = 0.8,
    c: float = 0.5,
    sigma_shock: float = 0.2,
) -> np.ndarray:
    """Analytical stationary std for Q = [[a, c], [0, b]], B = [[0], [sigma]]."""
    var_z = (sigma_shock**2) / (1.0 - b**2)
    cov_xz = (c * b * var_z) / (1.0 - a * b)
    var_x = (2.0 * a * c * cov_xz + (c**2) * var_z) / (1.0 - a**2)
    return np.array([np.sqrt(var_x), np.sqrt(var_z)], dtype=np.float64)


def _manual_mlp_forward(mlp, x_batch, shift, scale):
    """Independent manual evaluation of MLP forward pass with explicit scaling."""

    def single(x):
        h = (x - shift) / scale
        for i, layer in enumerate(mlp.layers[:-1]):
            h = mlp.activations[i](layer.weight @ h + layer.bias)
        h = mlp.layers[-1].weight @ h + mlp.layers[-1].bias
        return _apply_bounds(h, mlp.output_lower, mlp.output_upper, mlp._has_upper)

    return jax.vmap(single)(x_batch)


# ---------------------------------------------------------------------------
# Closed-form covariance and forward-pass scaling
# ---------------------------------------------------------------------------


def test_ergodic_state_std_matches_closed_form_asymmetric_linear_model():
    model = _make_linear_model(a=0.6, b=0.8, c=0.5, sigma_shock=0.2)
    got = np.asarray(ergodic_state_std(model), dtype=np.float64)
    expected = _closed_form_std(a=0.6, b=0.8, c=0.5, sigma_shock=0.2)
    assert np.allclose(got, expected, rtol=1e-10, atol=1e-10)


def test_mlp_forward_pass_divides_by_ergodic_scale():
    model = _make_linear_model()
    ss_state, _ = model.steady_state_fn(model.constants)
    expected_scale = jnp.asarray(_closed_form_std(), dtype=ss_state.dtype)

    cfg = NetworkConfig(
        type="mlp",
        hidden_sizes=(8, 6),
        activation="tanh",
        input_scale_mode="ergodic_std",
    )
    net = build_policy_net(model, jax.random.PRNGKey(11), (8, 6), cfg)

    states = ss_state[None, :] + jnp.array(
        [[0.4, -0.25], [-0.3, 0.35], [0.7, 0.5], [-0.6, -0.4]]
    )
    got = net(states)
    manual = _manual_mlp_forward(net, states, ss_state, expected_scale)
    assert jnp.allclose(got, manual, rtol=1e-10, atol=1e-10)

    # Confirm the scale actually changed the output relative to unit scale.
    unscaled = _manual_mlp_forward(net, states, ss_state, jnp.ones_like(expected_scale))
    assert float(jnp.max(jnp.abs(got - unscaled))) > 1e-2


@pytest.mark.parametrize("net_type", ["mlp", "linear_plus_mlp"])
def test_input_scale_mode_applies_to_mlp_and_linear_plus_mlp(net_type):
    model = _make_linear_model()
    ss_state, ss_policy = model.steady_state_fn(model.constants)
    expected_erg = jnp.asarray(_closed_form_std(), dtype=ss_state.dtype)
    expected_ss = jnp.maximum(jnp.abs(ss_state), 0.01)

    extra = {"init_scale": 0.25} if net_type == "linear_plus_mlp" else {}
    cfg_erg = NetworkConfig(
        type=net_type,
        hidden_sizes=(8,),
        activation="tanh",
        input_scale_mode="ergodic_std",
        **extra,
    )
    cfg_ss = NetworkConfig(
        type=net_type,
        hidden_sizes=(8,),
        activation="tanh",
        input_scale_mode="ss",
        **extra,
    )
    net_erg = build_policy_net(model, jax.random.PRNGKey(5), (8,), cfg_erg)
    net_ss = build_policy_net(model, jax.random.PRNGKey(5), (8,), cfg_ss)

    mlp_erg = net_erg.mlp if net_type == "linear_plus_mlp" else net_erg
    mlp_ss = net_ss.mlp if net_type == "linear_plus_mlp" else net_ss
    assert jnp.allclose(jnp.asarray(mlp_erg.input_scale), expected_erg, rtol=1e-10)
    assert jnp.allclose(jnp.asarray(mlp_ss.input_scale), expected_ss, rtol=1e-10)

    states = ss_state[None, :] + jnp.array(
        [[0.5, 0.2], [-0.4, 0.3], [0.2, -0.35], [-0.5, -0.25]]
    )
    out_erg = net_erg(states)
    out_ss = net_ss(states)
    assert float(jnp.max(jnp.abs(out_erg - out_ss))) > 1e-3

    if net_type == "linear_plus_mlp":
        P, _ = linearize_model(model, verbose=False)
        manual_delta = _manual_mlp_forward(mlp_erg, states, ss_state, expected_erg)
        manual_total = (
            ss_policy[None, :] + (states - ss_state[None, :]) @ P.T + manual_delta
        )
        assert jnp.allclose(out_erg, manual_total, rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------
# Config-driven seeding and rollout resets (with bounds, spread, sim_batch)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("net_type", ["mlp", "linear_plus_mlp"])
def test_config_driven_seeding_bounds_spread_and_sim_batch(net_type):
    model = _make_linear_model(g_p_coeff=0.0)
    ss_state, _ = model.steady_state_fn(model.constants)
    ss_np = np.asarray(ss_state, dtype=np.float64)
    erg_std = _closed_form_std()

    cfg = TrainConfig(
        model="brock_mirman",
        batch_size=32,
        sim_batch=512,
        ss_reset_mode="ergodic_std",
        ss_reset_frac=0.0,
        warm_start=False,
        network=NetworkConfig(
            type=net_type,
            hidden_sizes=(8,),
            input_scale_mode="ergodic_std",
        ),
    )
    state, _, _, _, _ = _build_initial_state(
        cfg,
        model,
        jax.random.PRNGKey(17),
        n_equations=1,
        effective_opt_cfg=cfg.optimizer,
    )
    init = np.asarray(state.episode_state, dtype=np.float64)
    assert init.shape == (512, 2)

    z = (init - ss_np[None, :]) / erg_std[None, :]
    # Strict +-1.0 std envelope and near-full coverage of the interval
    assert np.max(np.abs(z)) <= 1.0 + 1e-12
    assert np.min(np.max(np.abs(z), axis=0)) > 0.85
    # Theoretical std of U[-1, 1] is 1/sqrt(3) ~= 0.577
    emp_std = np.std(z, axis=0)
    assert np.all((emp_std > 0.48) & (emp_std < 0.68))
    # Independent draws across state dimensions (not one shared draw)
    corr = float(np.corrcoef(z[:, 0], z[:, 1])[0, 1])
    assert abs(corr) < 0.25

    # The run's key drives the draw: another seed starts from other states
    other, _, _, _, _ = _build_initial_state(
        cfg,
        model,
        jax.random.PRNGKey(18),
        n_equations=1,
        effective_opt_cfg=cfg.optimizer,
    )
    assert not np.allclose(np.asarray(other.episode_state), init)

    # Contrast with default relative mode: uses model.init_state_fn ([8.0, 5.0])
    cfg_rel = cfg.with_overrides({"ss_reset_mode": "relative"})
    state_rel, _, _, _, _ = _build_initial_state(
        cfg_rel,
        model,
        jax.random.PRNGKey(17),
        n_equations=1,
        effective_opt_cfg=cfg_rel.optimizer,
    )
    assert np.allclose(np.asarray(state_rel.episode_state), np.array([8.0, 5.0]))


@pytest.mark.parametrize("net_type", ["mlp", "linear_plus_mlp"])
def test_config_driven_rollout_resets_bounds_spread_and_sim_batch(net_type):
    a, b, c, sigma_shock = 0.6, 0.8, 0.5, 0.2
    model = _make_linear_model(a=a, b=b, c=c, sigma_shock=sigma_shock, g_p_coeff=0.0)
    ss_state, _ = model.steady_state_fn(model.constants)
    ss_np = np.asarray(ss_state, dtype=np.float64)
    erg_std = _closed_form_std(a=a, b=b, c=c, sigma_shock=sigma_shock)
    Q_np = np.array([[a, c], [0.0, b]], dtype=np.float64)
    # cycle_step sets episode_state = trajectory[-1] = s_{T-1}; for T=2 that is s_1 = s* + Q (s_reset - s*).
    Q_inv_T = np.linalg.inv(Q_np.T)

    cfg = TrainConfig(
        model="brock_mirman",
        episode_length=2,
        batch_size=32,
        sim_batch=512,
        n_epochs_per_rollout=1,
        n_minibatches_per_epoch=1,
        ss_reset_mode="ergodic_std",
        ss_reset_frac=1.0,
        warm_start=False,
        network=NetworkConfig(
            type=net_type,
            hidden_sizes=(8,),
            input_scale_mode="ergodic_std",
        ),
    )
    state, opt, kind, _, _ = _build_initial_state(
        cfg,
        model,
        jax.random.PRNGKey(23),
        n_equations=1,
        effective_opt_cfg=cfg.optimizer,
    )
    step_fn = make_config_train_step(
        cfg,
        model,
        opt,
        kind,
        history_len=1,
        quad_nodes=None,
        quad_weights=None,
        compute_loss_fn=None,
        use_target_network=False,
    )

    sentinel = jnp.full((512, 2), 100.0)
    state_s = state._replace(episode_state=sentinel)
    # Zero lr_scale and zero shock_scale: deterministic 1-step map s_1 - s* = Q (s_reset - s*).
    new_state, _ = step_fn(state_s, jnp.array(0.0), jnp.array(0.0))
    final = np.asarray(new_state.episode_state, dtype=np.float64)
    assert final.shape == (512, 2)

    recovered = ss_np[None, :] + (final - ss_np[None, :]) @ Q_inv_T
    z = (recovered - ss_np[None, :]) / erg_std[None, :]

    # Strict +-1.5 std envelope and full width coverage (kills 0.9 width, variance, dropped reset_std)
    assert np.max(np.abs(z)) <= 1.5 + 1e-6
    assert np.min(np.max(np.abs(z), axis=0)) > 1.35
    # Theoretical std of U[-1.5, 1.5] is 1.5/sqrt(3) ~= 0.866
    emp_std = np.std(z, axis=0)
    assert np.all((emp_std > 0.74) & (emp_std < 0.99))
    # Independent draws across states
    corr = float(np.corrcoef(z[:, 0], z[:, 1])[0, 1])
    assert abs(corr) < 0.25

    # Partial reset fraction: exactly half reset, half stay at sentinel
    cfg_half = cfg.with_overrides({"ss_reset_frac": 0.5})
    step_half = make_config_train_step(
        cfg_half,
        model,
        opt,
        kind,
        history_len=1,
        quad_nodes=None,
        quad_weights=None,
        compute_loss_fn=None,
        use_target_network=False,
    )
    new_half, _ = step_half(state_s, jnp.array(0.0), jnp.array(0.0))
    rec_half = (
        ss_np[None, :]
        + (np.asarray(new_half.episode_state, dtype=np.float64) - ss_np[None, :])
        @ Q_inv_T
    )
    is_sentinel = np.all(np.abs(rec_half - 100.0) < 1e-3, axis=1)
    assert int(np.sum(~is_sentinel)) == 256
    assert int(np.sum(is_sentinel)) == 256

    # ss_reset_frac=0.0: rollout performs no resets (only initial batch is affected)
    cfg_zero = cfg.with_overrides({"ss_reset_frac": 0.0})
    step_zero = make_config_train_step(
        cfg_zero,
        model,
        opt,
        kind,
        history_len=1,
        quad_nodes=None,
        quad_weights=None,
        compute_loss_fn=None,
        use_target_network=False,
    )
    new_zero, _ = step_zero(state_s, jnp.array(0.0), jnp.array(0.0))
    rec_zero = (
        ss_np[None, :]
        + (np.asarray(new_zero.episode_state, dtype=np.float64) - ss_np[None, :])
        @ Q_inv_T
    )
    assert np.allclose(rec_zero, 100.0, atol=1e-4)


# ---------------------------------------------------------------------------
# Checkpoint round-trip off steady state with nonzero nonlinear correction
# ---------------------------------------------------------------------------


def test_unblocked_config_checkpoint_roundtrip_off_ss(tmp_path: Path):
    cfg = TrainConfig.from_yaml("configs/disaster_unblocked_bkpin.yaml")
    assert cfg.ss_reset_mode == "ergodic_std"
    assert cfg.network.input_scale_mode == "ergodic_std"

    ckpt_dir = tmp_path / "bkpin_smoke"
    cfg = cfg.with_overrides(
        {
            "episodes": 2,
            "episode_length": 4,
            "batch_size": 8,
            "n_minibatches_per_epoch": 1,
            "expectation_type": "monomial",
            "network.hidden_sizes": [16],
            "optimizer.lr_warmup": 1,
            "checkpoint_dir": str(ckpt_dir),
            "checkpoint_every": 2,
            "tensorboard_dir": None,
            "verbose": False,
        }
    )
    net, _ = train_from_config(cfg)
    loaded, model = load_policy_from_checkpoint(str(ckpt_dir / "checkpoint_000002.eqx"))

    ss_state, ss_policy = model.steady_state_fn(model.constants)
    erg_std = ergodic_state_std(model)
    P, _ = linearize_model(model, verbose=False)

    # Evaluate at off-SS states where input_scale materially changes MLP output.
    offsets = jax.random.uniform(
        jax.random.PRNGKey(99), (6, model.n_states), minval=-2.0, maxval=2.0
    )
    off_ss = ss_state[None, :] + offsets * erg_std[None, :]

    pi_bk_off = ss_policy[None, :] + (off_ss - ss_state[None, :]) @ P.T
    net_off = net(off_ss)
    loaded_off = loaded(off_ss)

    # Guard against vacuous comparison: training must have moved off the linear rule.
    assert float(jnp.max(jnp.abs(net_off - pi_bk_off))) > 1e-5
    assert jnp.allclose(loaded_off, net_off, rtol=1e-12, atol=1e-12)
    assert jnp.allclose(jnp.asarray(loaded.mlp.input_scale), erg_std, rtol=1e-10)

    # BK-pin still holds at s*
    assert jnp.allclose(loaded(ss_state), ss_policy, atol=1e-10)
    assert jnp.allclose(jax.jacfwd(loaded)(ss_state), P, atol=1e-10)


# ---------------------------------------------------------------------------
# Rejections and warnings
# ---------------------------------------------------------------------------


def test_ergodic_state_std_rejections(monkeypatch):
    # 1. Missing steady_state_fn
    no_ss = _make_linear_model(include_ss=False, name="no_ss_model")
    with pytest.raises(ValueError, match="no_ss_model.*steady_state_fn"):
        ergodic_state_std(no_ss)

    # 2. p_disaster > 0
    dis_model = _make_linear_model(p_disaster=0.01, name="risky_model")
    with pytest.raises(ValueError, match="risky_model.*p_disaster"):
        ergodic_state_std(dis_model)

    disaster_p = load_model("disaster")
    disaster_p = disaster_p._replace(
        constants={**disaster_p.constants, "p_disaster": 0.01}
    )
    with pytest.raises(ValueError, match="disaster.*p_disaster"):
        ergodic_state_std(disaster_p)

    # 3. Spectral radius of Q >= 1 (unit root and explosive)
    for bad_a in (1.0, 1.05):
        unstable = _make_linear_model(a=bad_a, name="unstable_model")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with pytest.raises(ValueError, match="unstable_model.*spectral radius"):
                ergodic_state_std(unstable)

    # 4. Non-finite covariance diagonal
    good = _make_linear_model(name="bad_cov_model")
    for bad_val in (np.nan, np.inf):
        monkeypatch.setattr(
            linearize_mod,
            "compute_ergodic_covariance",
            lambda _Q, _m, verbose=False, v=bad_val: jnp.diag(jnp.array([v, 0.1])),
        )
        with pytest.raises(ValueError, match="bad_cov_model.*non-finite"):
            ergodic_state_std(good)

    # 5. Negative covariance diagonal beyond rounding
    monkeypatch.setattr(
        linearize_mod,
        "compute_ergodic_covariance",
        lambda _Q, _m, verbose=False: jnp.diag(jnp.array([-1e-3, 0.1])),
    )
    with pytest.raises(ValueError, match="bad_cov_model.*negative"):
        ergodic_state_std(good)

    # Tiny negative rounding noise is tolerated and clamped to 0.0
    monkeypatch.setattr(
        linearize_mod,
        "compute_ergodic_covariance",
        lambda _Q, _m, verbose=False: jnp.diag(jnp.array([-1e-15, 0.04])),
    )
    clamped = ergodic_state_std(good)
    assert float(clamped[0]) == 0.0
    assert np.isclose(float(clamped[1]), 0.2, rtol=1e-6)


def test_input_scale_mode_rejections():
    # Invalid mode name and unsupported network type
    with pytest.raises(ValueError, match="input_scale_mode"):
        NetworkConfig(type="mlp", input_scale_mode="bogus")
    with pytest.raises(ValueError, match="input_scale_mode"):
        NetworkConfig(type="lstm", input_scale_mode="ergodic_std")
    with pytest.raises(ValueError, match="input_scale_mode"):
        NetworkConfig(type="transformer", input_scale_mode="ergodic_std")

    # Zero ergodic std (bm_deterministic) must raise naming the model and state 'k'
    bm_det = load_model("bm_deterministic")
    cfg = NetworkConfig(type="mlp", hidden_sizes=(8,), input_scale_mode="ergodic_std")
    with pytest.raises(ValueError, match="bm_deterministic.*\\bk\\b"):
        build_policy_net(bm_det, jax.random.PRNGKey(0), (8,), cfg)

    # Near-zero ergodic std (<= 1e-6) must also raise naming the offending state(s)
    tiny = _make_linear_model(sigma_shock=1e-9, name="tiny_shock_model")
    with pytest.raises(ValueError, match="tiny_shock_model.*\\bx\\b.*\\bz\\b"):
        build_policy_net(tiny, jax.random.PRNGKey(0), (8,), cfg)

    # Helper rejections propagate through factory
    no_ss = _make_linear_model(include_ss=False, name="no_ss_net")
    with pytest.raises(ValueError, match="no_ss_net.*steady_state_fn"):
        build_policy_net(no_ss, jax.random.PRNGKey(0), (8,), cfg)

    risky = _make_linear_model(p_disaster=0.02, name="risky_net")
    with pytest.raises(ValueError, match="risky_net.*p_disaster"):
        build_policy_net(risky, jax.random.PRNGKey(0), (8,), cfg)


@pytest.mark.parametrize("verbose", [False, True])
def test_linearize_model_warns_on_bk_violation_regardless_of_verbose(verbose):
    bad_bk = _make_linear_model(bk_violate=True, name="bk_viol")
    with pytest.warns(UserWarning, match="Blanchard-Kahn violation"):
        P, Q = linearize_model(bad_bk, verbose=verbose)
    assert P.shape == (1, 2)
    assert Q.shape == (2, 2)


def test_ergodic_reset_with_real_sequence_policy():
    from deqn_jax.training.cycle import make_rollout_fn

    model = _make_linear_model()
    state, _, _ = create_train_state(
        model,
        jax.random.PRNGKey(0),
        hidden_sizes=(4,),
        batch_size=4,
        network_config=NetworkConfig(type="lstm", hidden_sizes=(4,), history_len=3),
        ss_reset_mode="ergodic_std",
    )
    rollout = make_rollout_fn(
        model,
        episode_length=3,
        history_len=3,
        ss_reset_frac=1.0,
        reset_std=ergodic_state_std(model),
    )
    trajectory, final, history, _, _ = rollout(state)
    assert trajectory.shape == (3, 4, model.n_states)
    np.testing.assert_array_equal(history[:, -1], final)
    assert jnp.all(jnp.isfinite(history))


def test_ss_reset_mode_validation_and_create_train_state_errors():
    # Config-level enum validation
    with pytest.raises(ValueError, match="ss_reset_mode"):
        TrainConfig(ss_reset_mode="bogus")

    # _validate_train_config rejects initialize_each_episode=True with ergodic_std
    cfg_init = TrainConfig(
        model="brock_mirman",
        ss_reset_mode="ergodic_std",
        initialize_each_episode=True,
    )
    with pytest.raises(ValueError, match="initialize_each_episode"):
        _validate_train_config(cfg_init)

    # Sequence resets now rebuild their histories.
    cfg_hist = TrainConfig(
        model="brock_mirman",
        ss_reset_mode="ergodic_std",
        network=NetworkConfig(type="lstm", history_len=4),
    )
    _validate_train_config(cfg_hist)

    # create_train_state fails with helper's ValueError (not bare AssertionError)
    no_ss = _make_linear_model(include_ss=False, name="no_ss_state")
    with pytest.raises(ValueError, match="no_ss_state.*steady_state_fn"):
        create_train_state(
            no_ss,
            jax.random.PRNGKey(0),
            hidden_sizes=(8,),
            batch_size=8,
            ss_reset_mode="ergodic_std",
        )

    risky = _make_linear_model(p_disaster=0.01, name="risky_state")
    with pytest.raises(ValueError, match="risky_state.*p_disaster"):
        create_train_state(
            risky,
            jax.random.PRNGKey(0),
            hidden_sizes=(8,),
            batch_size=8,
            ss_reset_mode="ergodic_std",
        )

    good = _make_linear_model()
    with pytest.raises(ValueError, match="ss_reset_mode"):
        create_train_state(
            good,
            jax.random.PRNGKey(0),
            hidden_sizes=(8,),
            batch_size=8,
            ss_reset_mode="bogus",
        )
