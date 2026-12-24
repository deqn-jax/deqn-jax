"""Recipes and experiment arms have one lookup and retain full test coverage."""

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from deqn_jax.config import TrainConfig
from deqn_jax.config.paths import config_path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
YAMLS = sorted(p for p in CONFIGS.rglob("*.yaml") if "archive" not in p.parts)


@pytest.mark.parametrize("path", YAMLS, ids=lambda p: str(p.relative_to(CONFIGS)))
def test_every_shipped_config_loads_and_resolves(path):
    assert config_path(path.stem, CONFIGS) == path
    assert TrainConfig.from_yaml(path).model


def test_config_coverage_did_not_shrink():
    # 42 YAMLs before consolidation: 13 retained recipes and 29 experiment arms.
    assert len(YAMLS) >= 42
    assert len({p.stem for p in YAMLS}) == len(YAMLS)
    assert len(list(CONFIGS.glob("*.yaml"))) == 13
    assert len(list((CONFIGS / "experiments").glob("*.yaml"))) >= 29


def test_lookup_prefers_recipe_and_accepts_yaml_suffix(tmp_path):
    (tmp_path / "experiments").mkdir()
    recipe = tmp_path / "arm.yaml"
    experiment = tmp_path / "experiments" / "arm.yaml"
    experiment.touch()
    assert config_path("arm", tmp_path) == experiment
    recipe.touch()
    assert config_path("arm.yaml", tmp_path) == recipe


def test_unknown_arm_names_both_locations(tmp_path):
    with pytest.raises(FileNotFoundError, match="experiments"):
        config_path("missing", tmp_path)


@pytest.mark.parametrize("arm", ["", "..", "../arm", "experiments/arm.yaml"])
def test_lookup_requires_bare_arm(arm):
    with pytest.raises(ValueError, match="arm name"):
        config_path(arm, CONFIGS)


def test_shell_lookup_entry_point():
    result = subprocess.run(
        [sys.executable, "-m", "deqn_jax.config.paths", "irbc_ewm"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "configs/experiments/irbc_ewm.yaml"


@pytest.mark.parametrize("script", ["disaster_cert_sweep.sh", "ewm_seed_sweep.sh"])
def test_shell_sweeps_resolve_named_arms_without_training(
    tmp_path, monkeypatch, script
):
    scripts = tmp_path / "scripts" / "dgx"
    scripts.mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / "dgx" / script, scripts)
    configs = tmp_path / "configs"
    (configs / "experiments").mkdir(parents=True)
    (configs / "recipe.yaml").touch()
    (configs / "experiments" / "experiment.yaml").touch()
    # Let the real shared lookup run, but replace training by an argument log.
    bin_dir = tmp_path / ".local" / "bin"
    bin_dir.mkdir(parents=True)
    uv = bin_dir / "uv"
    uv.write_text(
        f'#!/bin/bash\nif [ "$2" = python ]; then\n'
        f'  shift 2; exec "{sys.executable}" "$@"\n'
        'fi\nprintf "%s\\n" "$*" >> calls.txt\n'
    )
    uv.chmod(0o755)
    monkeypatch.setenv("HOME", str(tmp_path))
    subprocess.run(
        ["bash", str(scripts / script), "recipe", "experiment"],
        check=True,
        capture_output=True,
        text=True,
    )
    calls = (tmp_path / "calls.txt").read_text()
    assert "--config configs/recipe.yaml " in calls
    assert "--config configs/experiments/experiment.yaml " in calls


def test_container_sweep_import_and_dry_run(monkeypatch, capsys):
    path = ROOT / "scripts" / "dgx" / "cert_sweep_container.py"
    spec = importlib.util.spec_from_file_location("cert_sweep_container", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def no_training(*args, **kwargs):
        pytest.fail("arm lookup must not train")

    monkeypatch.setattr(module, "train_from_config", no_training)
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sys, "argv", [str(path), "--dry-run"])
    module.main()
    assert len(capsys.readouterr().out.splitlines()) == len(module.ARMS)
    monkeypatch.setattr(
        sys, "argv", [str(path), "--dry-run", "disaster", "disaster_gated"]
    )
    module.main()
    output = capsys.readouterr().out
    assert "disaster: configs/disaster.yaml" in output
    assert "disaster_gated: configs/experiments/disaster_gated.yaml" in output
