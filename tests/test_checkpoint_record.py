"""A snapshot must reconstruct the policy/model it actually recorded."""

import json
import warnings
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from deqn_jax.config import NetworkConfig, OptimizerConfig, TrainConfig
from deqn_jax.models import load_model
from deqn_jax.training.assemble import _build_initial_state, build_state_from_config
from deqn_jax.training.checkpoint_record import record_path
from deqn_jax.training.checkpointing import (
    CheckpointMismatchError,
    load_policy_from_checkpoint,
    prune_checkpoints,
    save_best_checkpoint,
    save_checkpoint,
)
from deqn_jax.training.validate import calibrate_model, switch_optimizer_config


def config(tmp_path, **changes):
    base = dict(
        model="brock_mirman",
        batch_size=4,
        episode_length=4,
        warm_start=False,
        verbose=False,
        checkpoint_dir=str(tmp_path),
        network=NetworkConfig(hidden_sizes=(8,)),
    )
    return TrainConfig(**(base | changes))


def snapshot(tmp_path, cfg=None, episode=2, best=False):
    cfg = cfg or config(tmp_path)
    state, _, _, model = build_state_from_config(cfg, checkpoint_episode=episode)
    state = state._replace(episode=episode)
    if best:
        save_best_checkpoint(state, str(tmp_path), episode, 0.1, cfg, model=model)
        path = tmp_path / "checkpoint_best.eqx"
    else:
        save_checkpoint(state, str(tmp_path), episode, cfg, model=model)
        path = tmp_path / f"checkpoint_{episode:06d}.eqx"
    return path, state, model


@pytest.mark.parametrize(
    "kind", ["mlp", "linear_plus_mlp", "disaster_policy_net", "lstm"]
)
def test_probe_round_trip(tmp_path, kind):
    opts = {"bk_pin": True} if kind == "disaster_policy_net" else {}
    if kind == "lstm":
        opts["history_len"] = 3
    cfg = config(
        tmp_path,
        model="disaster" if kind == "disaster_policy_net" else "brock_mirman",
        network=NetworkConfig(type=kind, hidden_sizes=(8,), **opts),
    )
    path, state, _ = snapshot(tmp_path, cfg)
    record = json.loads(record_path(path).read_text())
    assert record["dtype"] == "float64"
    assert record["package_version"]
    assert record["config"] == cfg.model_dump(mode="json")
    states = jnp.asarray(record["probe"]["states"])
    assert states.shape == (16, load_model(cfg.model).n_states)
    net, model = load_policy_from_checkpoint(str(path))
    assert set(record["probe"]["equations"]) == set(model.equation_names)
    from deqn_jax.training.history import make_constant_history

    inputs = make_constant_history(states, 3) if kind == "lstm" else states
    np.testing.assert_allclose(
        jax.vmap(net)(inputs), jax.vmap(state.params)(inputs), rtol=1e-12
    )


@pytest.mark.parametrize(
    "change,match",
    [
        ("equation", "equations.euler"),
        ("constant", "constants.alpha"),
        ("bound", "policy"),
        ("scale", "policy"),
        ("transition", "transition"),
    ],
)
def test_model_drift_is_refused(tmp_path, monkeypatch, change, match):
    path, _, model = snapshot(tmp_path)
    if change == "equation":

        def equations(*args):
            return {k: v + 0.02 for k, v in model.equations_fn(*args).items()}

        changed = model._replace(equations_fn=equations)
    elif change == "constant":
        changed = model._replace(
            constants={**model.constants, "alpha": model.constants["alpha"] + 0.01}
        )
    elif change == "bound":
        changed = model._replace(policy_upper=model.policy_upper * 0.8)
    elif change == "transition":
        changed = model._replace(step_fn=lambda *a: model.step_fn(*a) * 1.01)
    else:
        import deqn_jax.networks.factory as factory

        original = factory.create_mlp

        def create(**kwargs):
            kwargs["input_scale"] = kwargs["input_scale"] * 1.3
            return original(**kwargs)

        monkeypatch.setattr(factory, "create_mlp", create)
        changed = model
    monkeypatch.setattr("deqn_jax.models.load_model", lambda _: changed)
    with pytest.raises(CheckpointMismatchError, match=match + ".*difference"):
        load_policy_from_checkpoint(str(path))
    with pytest.warns(UserWarning, match="loading despite mismatch"):
        load_policy_from_checkpoint(str(path), allow_mismatch=True)


def test_equation_name_drift_is_refused(tmp_path, monkeypatch):
    path, _, model = snapshot(tmp_path)

    def equations(*args):
        return {"renamed": model.equations_fn(*args)["euler"]}

    monkeypatch.setattr(
        "deqn_jax.models.load_model", lambda _: model._replace(equations_fn=equations)
    )
    with pytest.raises(CheckpointMismatchError, match="equations names differ"):
        load_policy_from_checkpoint(str(path))


def test_second_run_cannot_relabel_first_checkpoint(tmp_path):
    path1, state1, _ = snapshot(tmp_path, config(tmp_path, constants={"alpha": 0.3}))
    path2, _, _ = snapshot(
        tmp_path, config(tmp_path, constants={"alpha": 0.4}), episode=3
    )
    # Even an explicit, now-wrong config must not override the first witness.
    config(tmp_path, constants={"alpha": 0.4}).to_yaml(str(tmp_path / "config.yaml"))
    net1, model1 = load_policy_from_checkpoint(
        str(path1), str(tmp_path / "config.yaml")
    )
    _, model2 = load_policy_from_checkpoint(str(path2))
    assert model1.constants["alpha"] == 0.3
    assert model2.constants["alpha"] == 0.4
    np.testing.assert_array_equal(net1(jnp.ones(2)), state1.params(jnp.ones(2)))


def test_legacy_checkpoint_warns(tmp_path):
    path, _, _ = snapshot(tmp_path)
    record_path(path).unlink()
    with pytest.warns(UserWarning, match="policy could not be verified"):
        net, _ = load_policy_from_checkpoint(str(path))
    assert net is not None


def resume(cfg, model):
    return _build_initial_state(
        cfg, model, jax.random.PRNGKey(0), len(model.equation_names), cfg.optimizer
    )


@pytest.mark.parametrize(
    "field,update",
    [
        ("network.input_scale_mode", {"network.input_scale_mode": "ergodic_std"}),
        ("network.activation", {"network.activation": "relu"}),
        ("constants.alpha", {"constants": {"alpha": 0.4}}),
        ("batch_size", {"batch_size": 8}),
        ("loss_weights", {"loss_weights": [2.0]}),
    ],
)
def test_resume_names_ignored_changes(tmp_path, field, update):
    cfg = config(tmp_path)
    path, _, model = snapshot(tmp_path, cfg)
    requested = cfg.with_overrides(update).model_copy(update={"resume": str(path)})
    with pytest.raises(ValueError, match=field):
        resume(requested, model)


def test_resume_new_horizon_learning_rate_and_directory(tmp_path):
    cfg = config(tmp_path)
    path, state, model = snapshot(tmp_path, cfg)
    requested = cfg.model_copy(
        update={
            "resume": str(path),
            "episodes": 20,
            "checkpoint_dir": str(tmp_path / "next"),
            "optimizer": OptimizerConfig(learning_rate=0.02),
        }
    )
    loaded, opt, _, start, horizon = resume(requested, model)
    assert start == 2 and horizon == 20
    for a, b in zip(
        jax.tree_util.tree_leaves(loaded.params),
        jax.tree_util.tree_leaves(state.params),
    ):
        np.testing.assert_array_equal(a, b)
    expected = opt.init(eqx.filter(loaded.params, eqx.is_array))
    for a, b in zip(
        jax.tree_util.tree_leaves(loaded.opt_state), jax.tree_util.tree_leaves(expected)
    ):
        np.testing.assert_array_equal(a, b)


def test_resume_verifies_probe(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    path, _, model = snapshot(tmp_path, cfg)
    changed = model._replace(
        equations_fn=lambda *a: {"euler": model.equations_fn(*a)["euler"] + 1}
    )
    monkeypatch.setattr("deqn_jax.models.load_model", lambda _: changed)
    with pytest.raises(CheckpointMismatchError, match="equations.euler"):
        resume(cfg.model_copy(update={"resume": str(path)}), changed)


@pytest.mark.parametrize("best", [False, True])
def test_post_switch_template(tmp_path, best):
    cfg = config(tmp_path, switch_optimizer="sgd", switch_episode=1, switch_lr=0.01)
    path, _, _ = snapshot(tmp_path, cfg, best=best)
    assert load_policy_from_checkpoint(str(path))[0] is not None
    assert switch_optimizer_config(cfg).name == "sgd"


def test_pruning_removes_record_but_keeps_best(tmp_path):
    p1, _, _ = snapshot(tmp_path, episode=1)
    p2, _, _ = snapshot(tmp_path, episode=2)
    best, _, _ = snapshot(tmp_path, best=True)
    prune_checkpoints(str(tmp_path), 1)
    assert not p1.exists() and not record_path(p1).exists()
    assert p2.exists() and record_path(p2).exists()
    assert best.exists() and record_path(best).exists()


def test_bad_constant_has_suggestion(tmp_path):
    with pytest.raises(ValueError, match="'alpah' \\(did you mean: 'alpha'"):
        calibrate_model(
            load_model("brock_mirman"), config(tmp_path, constants={"alpah": 0.3})
        )


def test_shipped_configs_have_known_constants():
    for path in Path("configs").rglob("*.yaml"):
        if "archive" in path.parts:
            continue
        cfg = TrainConfig.from_yaml(str(path))
        model = load_model(cfg.model)
        assert set(cfg.constants or {}) <= set(model.constants), str(path)


def test_legacy_saved_options_bk_pin_migrates_on_checkpoint_load(tmp_path):
    """Saved checkpoints carrying network.options.bk_pin load via explicit
    migration, while fresh configs reject network.options.bk_pin."""
    from deqn_jax.training.checkpoint_record import migrate_saved_config

    cfg = config(
        tmp_path,
        model="disaster",
        network=NetworkConfig(
            type="disaster_policy_net",
            hidden_sizes=(8,),
            bk_pin=True,
            options={"kf_names": ()},
        ),
    )
    path, state, _ = snapshot(tmp_path, cfg)

    # Rewrite sidecar record to the pre-5a layout (bk_pin inside options + inert reparam).
    rec_file = record_path(path)
    rec = json.loads(rec_file.read_text())
    rec["config"]["network"].pop("bk_pin")
    rec["config"]["network"]["options"]["bk_pin"] = True
    rec["config"]["network"]["options"]["reparam_q_as_m"] = False
    rec_file.write_text(json.dumps(rec))

    # Fresh TrainConfig.from_dict rejects the unmigrated dict (no schema alias).
    with pytest.raises(ValueError, match="bk_pin"):
        TrainConfig.from_dict(rec["config"])

    # Checkpoint loader migrates the saved config and passes probe verification.
    loaded, model = load_policy_from_checkpoint(str(path))
    assert loaded.bk_pin is True
    ss, _ = model.steady_state_fn(model.constants)
    s_off = jnp.asarray(ss) * 1.03
    np.testing.assert_array_equal(
        np.asarray(loaded(s_off)), np.asarray(state.params(s_off))
    )

    import yaml

    from deqn_jax.config import load_config

    legacy_yaml = tmp_path / "legacy.yaml"
    legacy_yaml.write_text(yaml.safe_dump(rec["config"]))
    resumed_cfg = load_config(str(legacy_yaml), resume=str(path))
    resumed, _, _, start, _ = resume(resumed_cfg, model)
    assert resumed.params.bk_pin is True
    assert start == int(resumed.episode) == rec["episode"]

    # Conflicting bk_pin or enabled removed reparam flag must fail loudly.
    with pytest.raises(ValueError, match="conflicting"):
        migrate_saved_config(
            {"network": {"bk_pin": False, "options": {"bk_pin": True}}}
        )
    with pytest.raises(ValueError, match="reparam_q_as_m"):
        migrate_saved_config({"network": {"options": {"reparam_q_as_m": True}}})


@pytest.mark.parametrize("weight", [0.0, 1.0])
def test_checkpoint_from_before_the_loss_terms_were_removed_loads(tmp_path, weight):
    """Every older record lists the removed fields, whether or not a run used them."""
    path, state, _ = snapshot(tmp_path)
    rec = json.loads(record_path(path).read_text())
    rec["config"]["loss_type"] = "composite"
    rec["config"]["composite_loss"] |= {
        "jac_anchor_weight": 0.0,
        "drift_weight": weight,
        "drift_horizon": 20,
        "drift_eps": 1e-3,
        "drift_n_probes": 4,
        "drift_target": 0.99,
        "res_sobolev_weight": 0.0,
        "res_sobolev_n_states": 16,
        "res_sobolev_n_dirs": 2,
    }
    record_path(path).write_text(json.dumps(rec))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        net, _ = load_policy_from_checkpoint(str(path))
    np.testing.assert_array_equal(net(jnp.ones(2)), state.params(jnp.ones(2)))
    said = [w for w in caught if "removed loss terms" in str(w.message)]
    assert len(said) == (1 if weight else 0)


def test_old_lr_annealing_checkpoint_refused_on_resume_but_policy_loads(tmp_path):
    """Old lr_annealing checkpoints held a loss EMA in running_ema; resume must
    refuse them (including sidecar-less legacy files), while policy-only load
    and unaffected checkpoints still work."""
    from deqn_jax.training.checkpoint_record import TRAINING_STATE_VERSION

    cfg_ann = config(tmp_path, model="bm_labor", loss_reweight="lr_annealing")
    path, _, model = snapshot(tmp_path, cfg_ann, episode=2)
    rec_file = record_path(path)
    rec = json.loads(rec_file.read_text())
    assert rec["training_state_version"] == TRAINING_STATE_VERSION

    # Current-version checkpoint resumes cleanly.
    resumed_cfg = cfg_ann.model_copy(update={"episodes": 4, "resume": str(path)})
    st, _, _, start_ep, _ = _build_initial_state(
        resumed_cfg,
        model,
        jax.random.PRNGKey(0),
        len(model.equation_names),
        cfg_ann.optimizer,
    )
    assert start_ep == 2 and st is not None

    # Pre-version sidecar (missing training_state_version) -> refused on resume, policy loads.
    old_rec = dict(rec)
    old_rec.pop("training_state_version")
    rec_file.write_text(json.dumps(old_rec))
    with pytest.raises(ValueError, match="lr_annealing.*training_state_version"):
        _build_initial_state(
            resumed_cfg,
            model,
            jax.random.PRNGKey(0),
            len(model.equation_names),
            cfg_ann.optimizer,
        )
    net, _ = load_policy_from_checkpoint(str(path))
    assert net is not None

    # Legacy checkpoint with no sidecar + affected option -> refused on resume, policy loads.
    rec_file.unlink()
    with pytest.warns(UserWarning, match="no sidecar"):
        with pytest.raises(ValueError, match="no sidecar"):
            _build_initial_state(
                resumed_cfg,
                model,
                jax.random.PRNGKey(0),
                len(model.equation_names),
                cfg_ann.optimizer,
            )
    with pytest.warns(UserWarning, match="no sidecar"):
        net_legacy, _ = load_policy_from_checkpoint(str(path))
    assert net_legacy is not None

    # Unaffected option (loss_reweight='none') without training_state_version still resumes.
    dir_plain = tmp_path / "plain"
    dir_plain.mkdir()
    cfg_plain = config(dir_plain, model="bm_labor", loss_reweight="none")
    p_plain, _, m_plain = snapshot(dir_plain, cfg_plain, episode=2)
    pf = record_path(p_plain)
    r_plain = json.loads(pf.read_text())
    r_plain.pop("training_state_version", None)
    pf.write_text(json.dumps(r_plain))
    st_plain, _, _, ep_plain, _ = _build_initial_state(
        cfg_plain.model_copy(update={"episodes": 4, "resume": str(p_plain)}),
        m_plain,
        jax.random.PRNGKey(0),
        len(m_plain.equation_names),
        cfg_plain.optimizer,
    )
    assert ep_plain == 2 and st_plain is not None
