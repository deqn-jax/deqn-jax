"""Loader-template completeness: fields that shape the TrainState pytree.

load_policy_from_checkpoint builds a template TrainState from the run's
config.yaml and deserializes leaves into it. Any config field that changes
the pytree (episode_state via sim_batch, the replay_state subtree via
replay_buffer) must be forwarded, or loading crashes on shape mismatch —
the silent-drop class caught 2026-07-11 with static network fields.
"""

import equinox as eqx
import jax
import pytest
import yaml

from deqn_jax.config import ReplayBufferConfig
from deqn_jax.models import load_model
from deqn_jax.training.assemble import create_train_state
from deqn_jax.training.checkpointing import load_policy_from_checkpoint


def _save_run(tmp_path, sim_batch=None, replay_enabled=False):
    model = load_model("brock_mirman")
    replay_cfg = ReplayBufferConfig(enabled=replay_enabled, capacity=128)
    state, _, _ = create_train_state(
        model,
        jax.random.PRNGKey(0),
        hidden_sizes=(16,),
        batch_size=16,
        n_equations=len(model.equation_names),
        sim_batch=sim_batch,
        replay_config=replay_cfg,
    )
    ckpt = tmp_path / "checkpoint_000010.eqx"
    eqx.tree_serialise_leaves(str(ckpt), state)
    cfg = {
        "model": "brock_mirman",
        "batch_size": 16,
        "network": {"hidden_sizes": [16]},
    }
    if sim_batch is not None:
        cfg["sim_batch"] = sim_batch
    if replay_enabled:
        cfg["replay_buffer"] = {"enabled": True, "capacity": 128}
    with open(tmp_path / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f)
    return str(ckpt)


class TestLoaderTemplateCompleteness:
    def test_plain_roundtrip(self, tmp_path):
        ckpt = _save_run(tmp_path)
        net, model = load_policy_from_checkpoint(ckpt)
        assert net is not None and model.name == "brock_mirman"

    def test_sim_batch_roundtrip(self, tmp_path):
        # sim_batch != batch_size changes episode_state's leading dim;
        # a template built without it fails leaf deserialization.
        ckpt = _save_run(tmp_path, sim_batch=48)
        net, _ = load_policy_from_checkpoint(ckpt)
        assert net is not None

    def test_replay_buffer_roundtrip(self, tmp_path):
        # replay_buffer.enabled adds the replay_state subtree to the pytree.
        ckpt = _save_run(tmp_path, replay_enabled=True)
        net, _ = load_policy_from_checkpoint(ckpt)
        assert net is not None


if __name__ == "__main__":
    pytest.main([__file__, "-q"])


def test_enabled_removed_flag_in_a_saved_config_is_refused(tmp_path):
    """The loader routes the saved config through the removed-field shim:
    an *enabled* removed architecture flag belongs to older code and must
    not be dropped silently (the leaves would load into a different net)."""
    ckpt = _save_run(tmp_path)
    cfg_path = tmp_path / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["network"]["skip_connections"] = True
    cfg_path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="pre-prune-2026-09-15"):
        load_policy_from_checkpoint(ckpt)


def test_inert_removed_fields_in_a_saved_config_are_tolerated(tmp_path):
    ckpt = _save_run(tmp_path)
    cfg_path = tmp_path / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["network"]["multi_head"] = False
    cfg["optimizer"] = {"name": "adam", "weight_decay": 0.0, "lr_reduce_factor": 0.5}
    cfg_path.write_text(yaml.safe_dump(cfg))
    with pytest.warns(UserWarning, match="ignoring removed field"):
        net, _ = load_policy_from_checkpoint(ckpt)
    assert net is not None


def test_loader_returns_the_runs_calibration(tmp_path):
    ckpt = _save_run(tmp_path)
    cfg = yaml.safe_load((tmp_path / "config.yaml").read_text())
    cfg["constants"] = {"alpha": 0.3}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    _, model = load_policy_from_checkpoint(ckpt)
    assert model.constants["alpha"] == 0.3
    assert load_model("brock_mirman").constants["alpha"] != 0.3


def test_missing_checkpoint_is_not_called_a_layout_mismatch(tmp_path):
    ckpt = _save_run(tmp_path)
    with pytest.raises(FileNotFoundError):
        load_policy_from_checkpoint(ckpt.replace("000010", "000011"))
