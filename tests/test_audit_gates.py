"""Validator gates from the 2026-07 audit (batch B).

Silent-drop combos now rejected: pcgrad with non-STANDARD optimizers,
top-level barrier_weight under composite, grad_clip on LBFGS/GN paths,
while GN-family supports two-stage models. And the reverse direction: LBFGS was
wrongly blocked from composite/huber/weights — it differentiates
`compute_loss_fn or compute_loss` with weights and runs reweighting, so
those combos now validate.
"""

import pytest

from deqn_jax.config import TrainConfig
from deqn_jax.training.validate import (
    _resolve_model_for_training,
    _validate_train_config,
)


def _cfg(**over):
    base = {
        "model": "brock_mirman",
        "verbose": False,
        "network": {"type": "mlp", "hidden_sizes": [8]},
    }
    base.update(over)
    return TrainConfig.from_dict(base)


def test_pcgrad_with_mao_rejected_unconditionally():
    # Previously passed validation with an otherwise-default config and
    # silently trained plain MAO.
    cfg = _cfg(optimizer={"name": "mao"}, gradient_surgery="pcgrad")
    with pytest.raises(ValueError, match="pcgrad"):
        _validate_train_config(cfg)


def test_pcgrad_with_lbfgs_rejected():
    cfg = _cfg(optimizer={"name": "lbfgs"}, gradient_surgery="pcgrad")
    with pytest.raises(ValueError, match="pcgrad"):
        _validate_train_config(cfg)


def test_barrier_with_composite_rejected():
    # Top-level barrier_weight is never forwarded by the composite loss.
    cfg = _cfg(loss_type="composite", barrier_weight=0.05)
    with pytest.raises(ValueError, match="barrier_weight"):
        _validate_train_config(cfg)


def test_grad_clip_with_lbfgs_rejected():
    cfg = _cfg(optimizer={"name": "lbfgs", "grad_clip": 1.0})
    with pytest.raises(ValueError, match="grad_clip"):
        _validate_train_config(cfg)


def test_grad_clip_with_gn_rejected():
    cfg = _cfg(optimizer={"name": "gn", "grad_clip": 1.0})
    with pytest.raises(ValueError, match="grad_clip"):
        _validate_train_config(cfg)


def test_grad_clip_with_adam_still_fine():
    cfg = _cfg(optimizer={"name": "adam", "grad_clip": 1.0})
    _validate_train_config(cfg)  # must not raise


def test_lbfgs_with_composite_now_validates():
    # LBFGS differentiates the custom loss fn (compute_loss_fn or
    # compute_loss) — composite genuinely reaches its gradient/line search.
    cfg = _cfg(loss_type="composite", optimizer={"name": "lbfgs"})
    _validate_train_config(cfg)  # must not raise


def test_lbfgs_with_huber_now_validates():
    cfg = _cfg(loss_choice="huber", optimizer={"name": "lbfgs"})
    _validate_train_config(cfg)  # must not raise


@pytest.mark.parametrize("name", ["gn", "ign", "lm"])
def test_gn_family_on_two_stage_model_accepted(name):
    # The shared expectation averages inside_fn before applying combine_fn.
    cfg = _cfg(model="olg_lifecycle", optimizer={"name": name})
    model, _ = _resolve_model_for_training(cfg)
    assert model.combine_fn is not None


def test_gn_on_standard_model_still_fine():
    cfg = _cfg(model="brock_mirman", optimizer={"name": "gn"})
    model, n_eq = _resolve_model_for_training(cfg)
    assert n_eq >= 1


def _make_chain_model():
    import jax.numpy as jnp

    from deqn_jax.types import ModelSpec

    return ModelSpec(
        name="toy_chain",
        n_states=2,
        n_policies=1,
        n_shocks=1,
        state_names=("k", "z"),
        policy_names=("c",),
        equation_names=("euler",),
        constants={},
        equations_fn=lambda s, p, sn, pn, c: {"euler": p[:, 0]},
        step_fn=lambda s, p, z, c: s,
        transition_matrix=jnp.array([[0.8, 0.2], [0.3, 0.7]]),
        z_state_idx=1,
    )


def test_aio_on_discrete_chain_model_rejected_at_setup(monkeypatch):
    import deqn_jax.models as models_mod

    monkeypatch.setattr(models_mod, "load_model", lambda name: _make_chain_model())
    cfg = _cfg(model="toy_chain", loss_choice="aio", mc_samples=2)
    _validate_train_config(cfg)
    with pytest.raises(ValueError, match="aio.*discrete-chain"):
        _resolve_model_for_training(cfg)


def test_shock_mask_on_discrete_chain_model_rejected_at_setup(monkeypatch):
    import deqn_jax.models as models_mod

    monkeypatch.setattr(models_mod, "load_model", lambda name: _make_chain_model())
    cfg = _cfg(model="toy_chain", shock_mask=[1.0])
    with pytest.raises(ValueError, match="shock_mask.*discrete-chain"):
        _resolve_model_for_training(cfg)


def test_barrier_weight_rejected_without_state_barrier_fn():
    cfg = _cfg(model="brock_mirman", barrier_weight=0.1)
    _validate_train_config(cfg)
    with pytest.raises(ValueError, match="state_barrier_fn"):
        _resolve_model_for_training(cfg)


@pytest.mark.parametrize(
    "over",
    [
        {"switch_episode": 50},
        {"switch_lr": 1e-4},
        {"switch_episode": 50, "switch_lr": 1e-4},
    ],
    ids=["episode_only", "lr_only", "both"],
)
def test_switch_episode_or_lr_rejected_without_switch_optimizer(over):
    with pytest.raises(ValueError, match="switch_optimizer"):
        _cfg(**over)


@pytest.mark.parametrize(
    "net",
    [
        {"type": "lstm", "hidden_sizes": [8], "history_len": 4},
        {"type": "transformer", "hidden_sizes": [8], "num_heads": 2, "history_len": 4},
        {"type": "lstm", "hidden_sizes": [8], "history_len": 1},
    ],
    ids=["lstm_h4", "transformer_h4", "lstm_h1"],
)
def test_sorted_within_batch_rejected_with_sequence_network(net):
    cfg = _cfg(network=net, sorted_within_batch=True)
    with pytest.raises(ValueError, match="sorted_within_batch"):
        _validate_train_config(cfg)


def test_sorted_within_batch_rejected_in_make_train_step_with_history():
    import optax

    from deqn_jax.models import load_model
    from deqn_jax.training.assemble import make_train_step

    model = load_model("brock_mirman")
    with pytest.raises(ValueError, match="sorted_within_batch"):
        make_train_step(
            model,
            optax.adam(1e-3),
            episode_length=4,
            mc_samples=1,
            batch_size=4,
            history_len=2,
            sorted_within_batch=True,
        )


def test_transformer_rejects_extra_hidden_sizes():
    from deqn_jax.config import NetworkConfig

    with pytest.raises(ValueError, match="single entry"):
        NetworkConfig(type="transformer", hidden_sizes=(64, 32), num_heads=4)
    with pytest.raises(ValueError, match="single entry"):
        NetworkConfig(type="transformer")


def test_all_shipped_configs_pass_validation():
    from pathlib import Path

    configs_dir = Path(__file__).resolve().parents[1] / "configs"
    yamls = sorted(configs_dir.rglob("*.yaml"))
    assert len(yamls) == 42, f"Expected 42 shipped configs, found {len(yamls)}"
    for path in yamls:
        cfg = TrainConfig.from_yaml(str(path))
        _validate_train_config(cfg)
        _resolve_model_for_training(cfg)
