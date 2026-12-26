"""Training-only rollout replacement tests with a known linearized covariance."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
import tensorboardX

from deqn_jax import models
from deqn_jax.config import NetworkConfig, OptimizerConfig, TrainConfig
from deqn_jax.optimizers.registry import OptimizerKind
from deqn_jax.training import linearize as linearize_mod
from deqn_jax.training.assemble import (
    build_state_from_config,
    create_train_state,
    make_config_train_step,
)
from deqn_jax.training.checkpointing import save_checkpoint
from deqn_jax.training.cycle import make_cycle_step, make_rollout_fn
from deqn_jax.training.episode import RolloutBound, run_episode
from deqn_jax.training.reporting import runaway_warning
from deqn_jax.training.trainer import train_from_config
from deqn_jax.types import Metrics, ModelSpec, TrainState, make_reweight_state

SS = jnp.array([1.0, 0.0, 0.0])
STD = jnp.array([1.0, 2.0, 0.0])
# The third row exceeds 4 RMS only if the zero-std coordinate is excluded.
SEEDS = jnp.array([[1.0, 0.0, 1e6], [3.0, 0.0, 0.0], [7.0, 0.0, 0.0]])


class _Policy(eqx.Module):
    def __call__(self, s):
        return (s[..., :1] > 2.5).astype(s.dtype)


def _model():
    def step(s, p, eps, c, d_disaster=None):
        del d_disaster
        x = jnp.where(
            p[:, 0] > 0.5,
            jnp.where(s[:, 0] > 6, jnp.inf, 4 * s[:, 0]),
            1 + c["persistence"] * (s[:, 0] - 1) + jnp.clip(eps[:, 0], -0.5, 0.5),
        )
        return jnp.stack([x, 2 * jnp.clip(eps[:, 1], -0.5, 0.5), 0.5 * s[:, 2]], -1)

    return ModelSpec(
        name="runaway_toy",
        n_states=3,
        n_policies=1,
        n_shocks=2,
        equations_fn=lambda s, p, sn, pn, c: {"eq": sn[:, 0] - 1 + p[:, 0]},
        step_fn=step,
        constants={"persistence": 0.0, "p_disaster": 0.0},
        steady_state_fn=lambda c: (SS, jnp.zeros(1)),
        init_state_fn=lambda key, n, c: SEEDS[:n],
    )


def _state(seeds=SEEDS, opt=None):
    policy = _Policy()
    return TrainState(
        params=policy,
        opt_state=None if opt is None else opt.init(policy),
        episode_state=seeds,
        key=jax.random.PRNGKey(5),
        step=0,
        episode=0,
        loss_weights=jnp.ones(1),
        reweight_state=make_reweight_state(1),
    )


def _assert_bounded(states, limit):
    assert np.isfinite(states).all()
    sigma = (states[..., :2] - SS[:2]) / STD[:2]
    assert np.all(np.sqrt(np.mean(sigma**2, axis=-1)) <= limit)


@pytest.mark.parametrize("redraw", [False, True])
def test_bounded_rollout_and_dataset_preserve_healthy_paths_and_keys(redraw):
    model = _model()
    # When redrawing, init_state_fn must win even over these bad checkpoint seeds.
    state = _state(jnp.full_like(SEEDS, jnp.nan) if redraw else SEEDS)
    opts = {"initialize_each_episode": redraw}
    off = make_rollout_fn(model, 4, 1, 0.0, **opts)
    on = make_rollout_fn(
        model, 4, 1, 0.0, rollout_bound=RolloutBound(4.0, SS, STD), **opts
    )
    raw, raw_final, _, raw_key, raw_count = off(state)
    bounded, bounded_final, _, key, count = on(state)

    assert raw[1, 1, 0] == 12 and np.isinf(raw[2, 1, 0])
    assert raw_count is None
    assert int(count) == 2  # One bad seed and one finite next-state escape.
    np.testing.assert_array_equal(bounded[:, 0], raw[:, 0])
    np.testing.assert_array_equal(bounded_final[0], raw_final[0])
    np.testing.assert_array_equal(key, raw_key)
    _assert_bounded(bounded, 4.0)
    _assert_bounded(bounded_final, 4.0)
    assert bounded[0, 0, 2] == 1e6  # Zero-std states don't enter the distance.

    batches = []

    def collect(st, batch, lr_scale, shock_scale):
        batches.append(batch)
        return st, Metrics(jnp.array(0.0), {}, jnp.array(0.0))

    # Replay from an earlier unbounded run must not reintroduce rejected states.
    replay = (
        lambda st, *_: st,
        lambda st, data: (st, jnp.concatenate([data, SEEDS[2:]])),
    )
    cycle = make_cycle_step(
        on,
        collect,
        model,
        13,
        2,
        None,
        replay_hook=replay,
        rollout_bound=RolloutBound(4.0, SS, STD),
    )
    _, metrics = cycle(state, jnp.array(1.0))
    assert int(metrics.rollout_replacements) == 2  # Count once, not per epoch.
    assert len(batches) == 2
    _assert_bounded(jnp.stack(batches), 4.0)


def test_nonfinite_seed_and_next_state_and_tight_bound():
    model = _model()._replace(
        step_fn=lambda s, p, e, c: jnp.full_like(s, jnp.inf),
    )
    seeds = SEEDS.at[0, 2].set(jnp.nan)  # Non-finite even in an ignored coordinate.
    rollout = make_rollout_fn(
        model, 2, 1, 0.0, rollout_bound=RolloutBound(0.1, SS, STD)
    )
    states, final, _, _, count = rollout(_state(seeds))
    _assert_bounded(states, 0.1)
    _assert_bounded(final, 0.1)
    assert int(count) == 9  # Three bad seeds, then three bad proposals at each step.


def _train_step(config, model, opt, history_len=1):
    return make_config_train_step(
        config,
        model,
        opt,
        OptimizerKind.STANDARD,
        history_len=history_len,
        quad_nodes=None,
        quad_weights=None,
        compute_loss_fn=None,
        use_target_network=False,
    )


def test_loss_still_sees_true_next_state():
    model = _model()
    config = TrainConfig(
        rollout_max_sigma=4.0, episode_length=2, batch_size=2, mc_samples=1
    )
    opt = optax.sgd(0.0)
    state = _state(SEEDS[1:2], opt)
    cycle = _train_step(config, model, opt)
    updated, metrics = cycle(state, jnp.array(1.0), jnp.array(0.0))
    _assert_bounded(updated.episode_state, 4.0)
    assert int(metrics.rollout_replacements) == 1
    # Equations see x'=12 from x=3, p=1, then x'=1 from the fresh state, p=0.
    assert float(metrics.loss) == pytest.approx(12**2 / 2)
    raw, _ = run_episode(model, state.params, state.episode_state, state.key, 2)
    assert raw[1, 0, 0] == 12  # The unbounded simulation entry point remains unchanged.


@pytest.mark.parametrize("limit", [0.0, -1.0, float("inf"), float("nan")])
def test_invalid_limits(limit):
    with pytest.raises(ValueError, match="rollout_max_sigma"):
        TrainConfig(rollout_max_sigma=limit)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("no_ss", "steady_state_fn"),
        ("invalid_p", "p_disaster"),
        ("unstable", "spectral radius"),
    ],
)
def test_ergodic_std_refusals(case, message, monkeypatch):
    model = _model()
    if case == "no_ss":
        model = model._replace(steady_state_fn=None)
    elif case == "invalid_p":
        model = model._replace(constants={**model.constants, "p_disaster": -0.1})
    else:
        monkeypatch.setattr(
            linearize_mod, "linearize_model", lambda *a, **kw: (None, 1.1 * jnp.eye(3))
        )
    with pytest.raises(ValueError, match=message):
        _train_step(TrainConfig(rollout_max_sigma=4.0), model, optax.sgd(0.0))


def test_refuses_sequence_rollout():
    with pytest.raises(ValueError, match="rollout_max_sigma.*sequence"):
        _train_step(
            TrainConfig(rollout_max_sigma=4.0), _model(), optax.sgd(0.0), history_len=3
        )


def test_resume_counts_replacements_in_history_console_and_tensorboard(
    tmp_path, monkeypatch, capsys
):
    raw_model = _model()
    model = raw_model._replace(
        step_fn=lambda s, p, e, c: raw_model.step_fn(s, jnp.zeros_like(p), e, c)
    )
    monkeypatch.setattr(models, "load_model", lambda name: model)
    config = TrainConfig(
        model=model.name,
        fp64=True,
        network=NetworkConfig(hidden_sizes=(4,)),
        episodes=1,
        batch_size=3,
        episode_length=2,
        mc_samples=1,
        warm_start=False,
        verbose=False,
    )
    state, _, _, _ = build_state_from_config(config)
    state = state._replace(episode=1, episode_state=SEEDS.at[0, 2].set(jnp.nan))
    save_checkpoint(state, str(tmp_path), 1, config, model=model)
    checkpoint = tmp_path / "checkpoint_000001.eqx"

    counts = []

    class Writer:
        def __init__(self, log_dir):
            pass

        def add_scalar(self, tag, value, step):
            if tag == "train/rollout_replacements":
                counts.append((step, value))

        def close(self):
            pass

    monkeypatch.setattr(tensorboardX, "SummaryWriter", Writer)
    resumed = config.with_overrides(
        {
            "resume": str(checkpoint),
            "episodes": 3,
            "log_every": 2,
            "rollout_max_sigma": 4.0,
            "tensorboard_dir": str(tmp_path / "tb"),
            "verbose": True,
        }
    )
    _, history = train_from_config(resumed)
    assert history["rollout_replacements"] == [2, 0]
    assert counts == [(2, 2), (3, 0)]
    out = capsys.readouterr().out
    assert "rollout_replacements=2" in out
    assert "running away" not in out  # The last episode restarted nothing.


@pytest.mark.parametrize(
    "replacements,warns",
    [
        ([], False),
        ([0] * 3000, False),
        ([40] * 2000 + [0] * 1000, False),  # Early bursts that die out.
        ([0] * 2995 + [1] * 5, False),  # Rare restarts of a sound policy.
        ([44] * 3000, True),
        ([0] * 2700 + [44] * 300, True),
        ([5], True),
    ],
)
def test_runaway_warning_looks_at_the_end_of_training(replacements, warns):
    assert (runaway_warning(replacements, 64, 20) is not None) == warns


def test_training_that_ends_with_runaway_paths_warns_when_quiet(monkeypatch, capsys):
    base = _model()
    model = base._replace(step_fn=lambda s, p, e, c: s + 100.0)
    monkeypatch.setattr(models, "load_model", lambda name: model)
    config = TrainConfig(
        model=model.name,
        fp64=True,
        network=NetworkConfig(hidden_sizes=(4,)),
        episodes=2,
        batch_size=3,
        episode_length=2,
        mc_samples=1,
        warm_start=False,
        verbose=False,
        rollout_max_sigma=4.0,
    )
    monkeypatch.setattr(
        "deqn_jax.training.linearize.ergodic_state_moments", lambda model: (SS, STD)
    )
    train_from_config(config)
    assert "100.00% of simulated states" in capsys.readouterr().out


def _shifted_disaster_model():
    """1-state additive disaster model with stationary mean shifted far from s*."""
    s_star = jnp.array([1.0])
    a, j_jump, sigma, p = 0.5, -2.0, 0.1, 0.2

    def step(s, policy, eps, c, d_disaster=0.0):
        del policy
        d = jnp.asarray(d_disaster, dtype=s.dtype)
        x = s[:, 0] - 1.0
        x_next = c["a"] * x + c["j"] * d + c["sigma"] * eps[:, 0]
        return (1.0 + x_next)[:, None]

    return ModelSpec(
        name="shifted_disaster_toy",
        n_states=1,
        n_policies=1,
        n_shocks=1,
        state_names=("x",),
        policy_names=("p",),
        equation_names=("eq",),
        constants={"a": a, "j": j_jump, "sigma": sigma, "p_disaster": p},
        equations_fn=lambda s, p, sn, pn, c: {"eq": p[:, 0]},
        step_fn=step,
        steady_state_fn=lambda c: (s_star, jnp.zeros(1)),
    )


def test_bounded_rollout_with_active_disaster_uses_stationary_mean_center():
    # Toy model: s* = 1.0, a = 0.5, j = -2.0, sigma = 0.1, p = 0.2
    # => mean = 1.0 + 0.2 * (-2.0) / 0.5 = 0.2, std = sqrt((0.01 + 0.16*4) / 0.75) ~= 0.93095.
    toy = _shifted_disaster_model()
    mean, std = linearize_mod.ergodic_state_moments(toy)
    ss_state, _ = toy.steady_state_fn(toy.constants)
    assert float(mean[0]) == pytest.approx(0.2, abs=1e-12)
    expected_std = float(np.sqrt((0.1**2 + 0.2 * 0.8 * (-2.0) ** 2) / (1.0 - 0.5**2)))
    assert float(std[0]) == pytest.approx(expected_std, rel=1e-12)

    # Distance from mean is 1.5 (inside 2.0), but distance from s* is ~2.36 (outside 2.0).
    near_mean = jnp.array([[float(mean[0] - 1.5 * std[0])]])
    # Distance from s* is 1.8 (inside 2.0), but distance from mean is ~2.66 (outside 2.0).
    near_ss_far_from_mean = jnp.array([[float(ss_state[0] + 1.8 * std[0])]])

    class _ZeroPolicy(eqx.Module):
        def __call__(self, s):
            return jnp.zeros((s.shape[0], 1), dtype=s.dtype)

    opt = optax.sgd(0.0)
    policy = _ZeroPolicy()
    cfg = TrainConfig(
        rollout_max_sigma=2.0,
        episode_length=1,
        batch_size=1,
        mc_samples=1,
    )
    cycle = _train_step(cfg, toy, opt)

    st_ok = TrainState(
        params=policy,
        opt_state=opt.init(policy),
        episode_state=near_mean,
        key=jax.random.PRNGKey(0),
        step=0,
        episode=0,
        loss_weights=jnp.ones(1),
        reweight_state=make_reweight_state(1),
    )
    # With shock_scale=0 and episode_length=1, a non-disaster step maps x to 0.5*x
    # (closer to mean), so only the initial seed could trigger replacement if centred at s*.
    _, m_ok = cycle(st_ok, jnp.array(0.0), jnp.array(0.0))
    assert int(m_ok.rollout_replacements) == 0

    st_far = st_ok._replace(episode_state=near_ss_far_from_mean)
    updated_far, m_far = cycle(st_far, jnp.array(0.0), jnp.array(0.0))
    assert int(m_far.rollout_replacements) >= 1
    assert np.isfinite(np.asarray(updated_far.episode_state)).all()
    assert float(jnp.abs(updated_far.episode_state[0, 0] - mean[0]) / std[0]) <= 2.0

    # ss_reset_mode='ergodic_std' still seeds around s*, not the stationary mean.
    seeded, _, _ = create_train_state(
        toy,
        jax.random.PRNGKey(42),
        hidden_sizes=(4,),
        batch_size=256,
        ss_reset_mode="ergodic_std",
    )
    init_np = np.asarray(seeded.episode_state[:, 0], dtype=np.float64)
    assert abs(float(np.mean(init_np)) - float(ss_state[0])) < 0.15
    assert abs(float(np.mean(init_np)) - float(mean[0])) > 0.5
    assert np.max(np.abs(init_np - float(ss_state[0])) / expected_std) <= 1.0 + 1e-12


def test_short_bounded_rollout_real_disaster_model_public_assembly():
    cfg = TrainConfig(
        model="disaster",
        fp64=True,
        constants={"p_disaster": 0.02, "theta_disaster": 0.05},
        rollout_max_sigma=4.0,
        episode_length=2,
        batch_size=4,
        mc_samples=1,
        warm_start=False,
        verbose=False,
        network=NetworkConfig(hidden_sizes=(8,)),
        optimizer=OptimizerConfig(name="adam", learning_rate=1e-4),
    )
    state, opt, kind, model = build_state_from_config(cfg)
    mean, std = linearize_mod.ergodic_state_moments(model)
    cycle = make_config_train_step(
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
    bad_seeds = state.episode_state.at[0, 1].set(jnp.inf)
    updated, metrics = cycle(
        state._replace(episode_state=bad_seeds), jnp.array(1.0), jnp.array(1.0)
    )
    assert int(metrics.rollout_replacements) >= 1
    assert np.isfinite(np.asarray(updated.episode_state)).all()
    active = np.asarray(std) > 0
    diff = (np.asarray(updated.episode_state) - np.asarray(mean)[None, :])[:, active]
    rms = np.sqrt(np.mean((diff / np.asarray(std)[active][None, :]) ** 2, axis=-1))
    assert np.all(rms <= 4.0 + 1e-12)
