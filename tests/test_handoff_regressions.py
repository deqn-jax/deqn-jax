"""Checkpoint/CLI handoffs must retain the run's episode, model and rule."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest
import yaml

from deqn_jax.config import TrainConfig, load_config
from deqn_jax.models import load_model
from deqn_jax.training.assemble import _build_initial_state, build_state_from_config
from deqn_jax.training.checkpoint_record import (
    TRAINING_STATE_VERSION,
    read_checkpoint_config,
    record_path,
)
from deqn_jax.training.checkpointing import load_checkpoint_state, save_checkpoint
from deqn_jax.training.trainer import train_from_config


def small_config(tmp_path, **updates):
    return TrainConfig.from_dict(
        dict(
            model="brock_mirman",
            episodes=4,
            episode_length=2,
            batch_size=2,
            mc_samples=1,
            warm_start=False,
            verbose=False,
            network={"hidden_sizes": [4]},
            checkpoint_dir=str(tmp_path),
            checkpoint_every=1,
        )
        | updates
    )


def snapshot(tmp_path, **updates):
    cfg = small_config(tmp_path, **updates)
    state, _, _, model = build_state_from_config(cfg)
    state = state._replace(episode=1)
    save_checkpoint(state, str(tmp_path), 1, cfg, model=model)
    return tmp_path / "checkpoint_000001.eqx", cfg, model


@pytest.mark.parametrize("switch", [False, True])
def test_rollback_episode_record_and_resume_agree(tmp_path, monkeypatch, switch):
    import deqn_jax.training.trainer as trainer

    cfg = small_config(
        tmp_path,
        **({"switch_optimizer": "sgd", "switch_episode": 3} if switch else {}),
    )
    original = trainer.make_config_train_step
    calls = 0

    def build(*args, **kwargs):
        step = original(*args, **kwargs)

        def flaky(state, *scales):
            nonlocal calls
            calls += 1
            state, metrics = step(state, *scales)
            if calls == 2:
                metrics = metrics._replace(loss=jnp.asarray(jnp.nan))
            return state, metrics

        return flaky

    monkeypatch.setattr(trainer, "make_config_train_step", build)
    train_from_config(cfg)
    path = tmp_path / "checkpoint_000003.eqx"
    saved, record = read_checkpoint_config(path)
    state, _, opt_cfg = load_checkpoint_state(str(path), saved, record)
    assert int(state.episode) == record["episode"] == 3
    assert opt_cfg.name == ("sgd" if switch else "adam")
    requested = cfg.model_copy(update={"resume": str(path)})
    loaded, _, _, start, _ = _build_initial_state(
        requested,
        load_model(cfg.model),
        jax.random.PRNGKey(0),
        1,
        cfg.optimizer,
    )
    assert start == int(loaded.episode) == 3


def test_zero_switch_episode_is_refused_or_switches_on_first_episode(tmp_path):
    cfg = small_config(tmp_path, switch_optimizer="sgd", switch_episode=0)
    try:
        train_from_config(cfg)
    except ValueError as error:
        assert "switch_episode" in str(error)
        return
    path = tmp_path / "checkpoint_000001.eqx"
    saved, record = read_checkpoint_config(path)
    state, _, opt_cfg = load_checkpoint_state(str(path), saved, record)
    assert opt_cfg.name == "sgd"
    assert int(state.episode) == 1


def test_future_training_state_version_refused_for_plain_adam(tmp_path):
    path, cfg, model = snapshot(tmp_path)
    rec = json.loads(record_path(path).read_text())
    rec["training_state_version"] = TRAINING_STATE_VERSION + 1
    record_path(path).write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="training_state_version"):
        _build_initial_state(
            cfg.model_copy(update={"resume": str(path)}),
            model,
            jax.random.PRNGKey(0),
            1,
            cfg.optimizer,
        )


@pytest.mark.parametrize("resume_via", ["cli", "yaml", "override"])
def test_resume_explicit_config_migrates_legacy_bk_pin(tmp_path, resume_via):
    path = tmp_path / "legacy.yaml"
    data = {"network": {"type": "disaster_policy_net", "options": {"bk_pin": True}}}
    if resume_via == "yaml":
        data["resume"] = "checkpoint.eqx"
    path.write_text(yaml.safe_dump(data))
    kwargs = {"resume": "checkpoint.eqx"} if resume_via == "cli" else {}
    overrides = {"resume": "checkpoint.eqx"} if resume_via == "override" else None
    cfg = load_config(str(path), overrides, **kwargs)
    assert cfg.network.bk_pin is True
    with pytest.raises(ValueError, match="bk_pin"):
        load_config(str(path), resume=None, overrides={"resume": "none"})


def test_evaluate_record_rule_default_and_explicit_override(
    tmp_path, monkeypatch, capsys
):
    import deqn_jax.evaluate.cli as cli

    path, cfg, _ = snapshot(
        tmp_path, expectation_type="monomial", n_quadrature_points=2
    )
    cfg.model_copy(
        update={"expectation_type": "gauss_hermite", "n_quadrature_points": 7}
    ).to_yaml(str(tmp_path / "config.yaml"))
    seen = []
    monkeypatch.setattr(
        cli,
        "stability_check",
        lambda *a, **k: dict(
            nan_free=True, bound_hit_pct=0, max_ss_deviation_pct=0, stable=True
        ),
    )
    monkeypatch.setattr(
        cli,
        "euler_equation_errors",
        lambda *a, **k: seen.append(k) or {"measure": "conditional"},
    )
    monkeypatch.setattr(cli, "print_euler_errors", lambda *a, **k: None)
    monkeypatch.setattr(
        cli,
        "market_clearing_errors",
        lambda *a, **k: seen.append(k) or {"error": "none"},
    )
    monkeypatch.setattr(cli, "simulated_moments", lambda *a, **k: {})
    monkeypatch.setattr(cli, "print_moments", lambda *a, **k: None)
    args = SimpleNamespace(
        checkpoint=str(path), config=None, label=None, periods=20, seed=1
    )
    cli.run_evaluate_cli(args)
    assert seen[0]["expectation_type"] == "monomial"
    assert seen[0]["n_quadrature_points"] == 2
    assert seen[0]["burn_in"] == seen[1]["burn_in"] == 4
    assert "single draw" in capsys.readouterr().out.lower()
    args.config = str(tmp_path / "config.yaml")
    cli.run_evaluate_cli(args)
    assert seen[2]["expectation_type"] == "gauss_hermite"
    assert seen[2]["n_quadrature_points"] == 7
    assert "override" in capsys.readouterr().out.lower()


@pytest.mark.parametrize("command", ["evaluate", "irf"])
def test_folder_checkpoint_cli_in_fresh_process(tmp_path, command):
    from deqn_jax.models.folder import start_run

    folder = tmp_path / "custom_bm"
    shutil.copytree(Path(__file__).parent / "data" / "model_folder", folder)
    name, run = start_run(folder)
    path, _, _ = snapshot(run / "checkpoints", model=name)
    # Neither the original folder nor a stale registry may supply the model.
    (folder / "model.py").write_text("raise AssertionError('not the frozen model')")
    argv = [
        sys.executable,
        "-c",
        "from deqn_jax.cli import main; main()",
        command,
        str(path),
    ]
    argv += (
        ["-n", "5"]
        if command == "evaluate"
        else ["--horizon", "2", "-o", str(tmp_path / "irfs")]
    )
    result = subprocess.run(
        argv,
        capture_output=True,
        text=True,
        env={**os.environ, "JAX_ENABLE_X64": "1"},
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_resume_refuses_state_record_episode_disagreement(tmp_path):
    path, _, _ = snapshot(tmp_path)
    cfg, record = read_checkpoint_config(path)
    record["episode"] = 2
    with pytest.raises(ValueError, match="state episode 1.*record episode 2"):
        load_checkpoint_state(str(path), cfg, record)


@pytest.mark.parametrize(
    "requested,dimensions,points,rule",
    [
        ("mc", 1, 7, "gauss_hermite, nodes=7"),
        ("gauss_hermite", 2, 3, "gauss_hermite, nodes=9"),
        ("monomial", 3, 7, "monomial, nodes=6"),
        ("gauss_hermite", 5, 9, "monomial, nodes=10"),
    ],
)
def test_reported_rule_is_the_rule_actually_built(requested, dimensions, points, rule):
    from deqn_jax.evaluate.diagnostics import _evaluator_quadrature

    nodes, weights, label = _evaluator_quadrature(requested, dimensions, points)
    assert label.startswith(rule)
    assert len(nodes) == len(weights) == int(rule.split("nodes=")[1])


@pytest.mark.parametrize("early_stop", [False, True])
def test_best_fallback_uses_actual_episode_and_optimizer(
    tmp_path, monkeypatch, early_stop
):
    import deqn_jax.training.trainer as trainer

    cfg = small_config(tmp_path).model_copy(
        update={
            "episodes": 4 if early_stop else 2,
            "log_every": 100,
            "checkpoint_every": None if early_stop else 1,
            "early_stop_patience": 1 if early_stop else None,
            "switch_optimizer": None if early_stop else "sgd",
            "switch_episode": None if early_stop else 2,
        }
    )
    original = trainer.make_config_train_step

    def build(*args, **kwargs):
        step = original(*args, **kwargs)

        def controlled(state, *scales):
            updated, metrics = step(state, *scales)
            loss = 1.0 if early_stop or int(state.episode) < 1 else float("nan")
            return updated, metrics._replace(loss=jnp.asarray(loss))

        return controlled

    monkeypatch.setattr(trainer, "make_config_train_step", build)
    train_from_config(cfg)
    path = tmp_path / "checkpoint_best.eqx"
    saved, record = read_checkpoint_config(path)
    state, _, opt_cfg = load_checkpoint_state(str(path), saved, record)
    assert int(state.episode) == record["episode"] == 2
    assert opt_cfg.name == ("adam" if early_stop else "sgd")
    assert (tmp_path / "checkpoint_best.meta").read_text().splitlines()[
        0
    ] == "episode 2"
