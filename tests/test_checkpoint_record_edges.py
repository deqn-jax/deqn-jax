"""Precision, state subtrees and publication edges of checkpoint records."""

import json
import os
import subprocess
import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from deqn_jax.config import TrainConfig
from deqn_jax.training.assemble import _build_initial_state, build_state_from_config
from deqn_jax.training.checkpoint_record import record_path
from deqn_jax.training.checkpointing import (
    CheckpointMismatchError,
    load_checkpoint_state,
    load_policy_from_checkpoint,
    save_checkpoint,
)


def make_snapshot(tmp_path, **updates):
    cfg = TrainConfig.from_dict(
        {
            "model": "brock_mirman",
            "network": {"hidden_sizes": [8]},
            "batch_size": 4,
            "warm_start": False,
            "verbose": False,
            **updates,
        }
    )
    state, _, _, model = build_state_from_config(cfg, checkpoint_episode=2)
    state = state._replace(episode=2)
    save_checkpoint(state, str(tmp_path), 2, cfg, model=model)
    return tmp_path / "checkpoint_000002.eqx", state, cfg, model


@pytest.mark.parametrize(
    "updates",
    [
        {"sim_batch": 8},
        {"replay_buffer": {"enabled": True, "capacity": 16}},
        {"target_update_every": 3},
        {"switch_optimizer": "sgd", "switch_episode": 1},
    ],
)
def test_state_subtrees_share_template_on_load_and_resume(tmp_path, updates):
    path, state, cfg, model = make_snapshot(tmp_path, **updates)
    load_policy_from_checkpoint(str(path))
    requested = cfg.model_copy(update={"resume": str(path), "episodes": 10})
    loaded, _, _, _, _ = _build_initial_state(
        requested, model, jax.random.PRNGKey(0), 1, cfg.optimizer
    )
    for a, b in zip(
        jax.tree_util.tree_leaves(state), jax.tree_util.tree_leaves(loaded), strict=True
    ):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    "delta,refused", [(5e-10, False), (2e-9, True), (float("nan"), True)]
)
def test_fp64_tolerance_and_nonfinite_rejection(tmp_path, delta, refused):
    path, _, _, _ = make_snapshot(tmp_path)
    record = json.loads(record_path(path).read_text())
    record["probe"]["policy"][0][0] += delta
    record_path(path).write_text(json.dumps(record))
    if refused:
        with pytest.raises(CheckpointMismatchError, match="policy.*difference"):
            load_policy_from_checkpoint(str(path))
    else:
        load_policy_from_checkpoint(str(path))


def test_zero_correction_cannot_hide_changed_input_scale(tmp_path, monkeypatch):
    path, _, _, _ = make_snapshot(
        tmp_path,
        network={
            "type": "linear_plus_mlp",
            "hidden_sizes": [8],
            "init_scale": 0.0,
        },
    )
    import deqn_jax.networks.factory as factory

    original = factory.create_linear_plus_mlp

    def changed(**kwargs):
        kwargs["input_scale"] *= 1.5
        return original(**kwargs)

    monkeypatch.setattr(factory, "create_linear_plus_mlp", changed)
    with pytest.raises(
        CheckpointMismatchError, match="policy static fields.mlp.input_scale"
    ):
        load_policy_from_checkpoint(str(path))


def test_leaf_file_is_bound_to_record(tmp_path):
    path, state, _, _ = make_snapshot(tmp_path)
    eqx.tree_serialise_leaves(path, state._replace(step=999))
    with pytest.raises(CheckpointMismatchError, match="digest"):
        load_policy_from_checkpoint(str(path))


def test_probe_states_are_not_regenerated(tmp_path, monkeypatch):
    path, _, _, _ = make_snapshot(tmp_path)
    monkeypatch.setattr(
        "deqn_jax.training.checkpoint_record.probe_states",
        lambda *_: pytest.fail("load resampled probe"),
    )
    load_policy_from_checkpoint(str(path))


def test_diverged_run_is_saved_and_loads_unverified(tmp_path):
    path, state, cfg, model = make_snapshot(tmp_path)
    diverged = model._replace(
        equations_fn=lambda *args: {"euler": jnp.full((16,), jnp.nan)}
    )
    with pytest.warns(UserWarning, match="nonfinite probe"):
        save_checkpoint(state, str(tmp_path), 2, cfg, model=diverged)
    assert json.loads(record_path(path).read_text())["probe"] is None
    with pytest.warns(UserWarning, match="could not be verified"):
        load_policy_from_checkpoint(str(path))


def test_fp32_roundtrip_and_tolerance_in_separate_process(tmp_path):
    # Never toggle the suite's x64 setting. This is an actual fp32 process.
    script = """
import json
from pathlib import Path
import jax
from deqn_jax.config import TrainConfig
from deqn_jax.training.assemble import (build_state_from_config)
from deqn_jax.training.checkpointing import save_checkpoint, load_policy_from_checkpoint, CheckpointMismatchError
from deqn_jax.training.checkpoint_record import record_path
cfg = TrainConfig.from_dict({"model": "brock_mirman", "network": {"hidden_sizes": [8]}, "batch_size": 4})
state, _, _, model = build_state_from_config(cfg)
save_checkpoint(state, ROOT, 2, cfg, model=model)
path = Path(ROOT) / "checkpoint_000002.eqx"
record = json.loads(record_path(path).read_text())
assert record["dtype"] == "float32"
load_policy_from_checkpoint(str(path))
record["probe"]["policy"][0][0] += 5e-5
record_path(path).write_text(json.dumps(record))
load_policy_from_checkpoint(str(path))
record["probe"]["policy"][0][0] += 2e-4
record_path(path).write_text(json.dumps(record))
try:
    load_policy_from_checkpoint(str(path))
except CheckpointMismatchError:
    pass
else:
    raise AssertionError("fp32 mismatch was accepted")
# Even if the caller enables x64, evaluation reconstructs the recorded dtype.
jax.config.update("jax_enable_x64", True)
record["probe"]["policy"][0][0] -= 2e-4
record_path(path).write_text(json.dumps(record))
net, _ = load_policy_from_checkpoint(str(path))
assert all(x.dtype.name == "float32" for x in jax.tree_util.tree_leaves(net))
"""
    result = subprocess.run(
        [sys.executable, "-c", f"ROOT = {str(tmp_path)!r}\n" + script],
        env={**os.environ, "JAX_ENABLE_X64": "0"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_legacy_resume_warns(tmp_path):
    path, _, cfg, model = make_snapshot(tmp_path)
    record_path(path).unlink()
    with pytest.warns(UserWarning, match="could not be verified"):
        _build_initial_state(
            cfg.model_copy(update={"resume": str(path)}),
            model,
            jax.random.PRNGKey(0),
            1,
            cfg.optimizer,
        )


def test_loader_shared_template_returns_recorded_target(tmp_path):
    path, state, cfg, _ = make_snapshot(tmp_path, target_update_every=3)
    record = json.loads(record_path(path).read_text())
    loaded, _, _ = load_checkpoint_state(str(path), cfg.to_dict(), record)
    assert loaded.target_params is not None
    for a, b in zip(
        jax.tree_util.tree_leaves(state.target_params),
        jax.tree_util.tree_leaves(loaded.target_params),
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)


def test_old_shampoo_resume_is_refused_before_leaf_deserialization(tmp_path):
    from typing import NamedTuple

    from deqn_jax.training.checkpoint_record import checkpoint_digest

    path, state, cfg, model = make_snapshot(tmp_path, optimizer={"name": "shampoo"})

    class OldShampoo(NamedTuple):
        count: object
        L: object
        R: object

    old = state._replace(
        opt_state=OldShampoo(
            state.opt_state.count, state.opt_state.L, state.opt_state.R
        )
    )
    eqx.tree_serialise_leaves(path, old)
    record = json.loads(record_path(path).read_text())
    record["training_state_version"] = 1
    record["checkpoint_sha256"] = checkpoint_digest(path)
    record_path(path).write_text(json.dumps(record))
    with pytest.raises(ValueError, match="(?i)shampoo.*training_state_version"):
        _build_initial_state(
            cfg.model_copy(update={"resume": str(path)}),
            model,
            jax.random.PRNGKey(0),
            1,
            cfg.optimizer,
        )
    loaded, _ = load_policy_from_checkpoint(str(path))
    for a, b in zip(
        jax.tree.leaves(loaded), jax.tree.leaves(state.params), strict=True
    ):
        np.testing.assert_array_equal(a, b)
    record_path(path).unlink()
    with pytest.warns(UserWarning, match="no sidecar"):
        with pytest.raises(ValueError, match="(?i)shampoo.*no sidecar"):
            _build_initial_state(
                cfg.model_copy(update={"resume": str(path)}),
                model,
                jax.random.PRNGKey(0),
                1,
                cfg.optimizer,
            )
    with pytest.warns(UserWarning, match="no sidecar"):
        legacy, _ = load_policy_from_checkpoint(str(path))
    for a, b in zip(
        jax.tree.leaves(legacy), jax.tree.leaves(state.params), strict=True
    ):
        np.testing.assert_array_equal(a, b)


def test_policy_only_load_ignores_an_unrecognized_optimizer_tree(tmp_path):
    from deqn_jax.training.checkpoint_record import checkpoint_digest

    path, state, _, _ = make_snapshot(tmp_path)
    arbitrary = state._replace(opt_state={"obsolete_metric": jnp.zeros((7, 11))})
    eqx.tree_serialise_leaves(path, arbitrary)
    record = json.loads(record_path(path).read_text())
    record["checkpoint_sha256"] = checkpoint_digest(path)
    record_path(path).write_text(json.dumps(record))
    loaded, _ = load_policy_from_checkpoint(str(path))
    for a, b in zip(
        jax.tree.leaves(loaded), jax.tree.leaves(state.params), strict=True
    ):
        np.testing.assert_array_equal(a, b)
    # Policy-only loading must still run the unchanged behavioral witness.
    record["probe"]["policy"][0][0] += 0.1
    record_path(path).write_text(json.dumps(record))
    with pytest.raises(CheckpointMismatchError, match="policy"):
        load_policy_from_checkpoint(str(path))


def test_training_state_version_refusal_is_option_and_episode_specific():
    from deqn_jax.training.checkpoint_record import check_resume_training_state

    record = {"episode": 2, "training_state_version": 1}
    cfg = TrainConfig.from_dict(
        {"model": "brock_mirman", "switch_optimizer": "shampoo", "switch_episode": 3}
    )
    check_resume_training_state(cfg, record, "before-switch.eqx")
    with pytest.raises(ValueError, match="shampoo.*training_state_version"):
        check_resume_training_state(cfg, {**record, "episode": 3}, "after-switch.eqx")


def test_save_checkpoint_requires_config_argument(tmp_path):
    from deqn_jax.training.checkpointing import save_best_checkpoint

    _, state, _, _ = make_snapshot(tmp_path)
    with pytest.raises(TypeError):
        save_checkpoint(state, str(tmp_path), 1)
    with pytest.raises(TypeError):
        save_best_checkpoint(state, str(tmp_path), 1, 0.1)
