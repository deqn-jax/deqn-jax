"""Complete validator rejection coverage before & after StepCapabilities refactor.

Complements ``test_train_setup_optimizer_guards.py``, ``test_audit_gates.py``,
``test_pcgrad_composite.py``, ``test_coverage_wiring.py``, and
``test_train_setup_bound_penalty.py`` by covering every remaining rejection
branch (moment_matching across variants, PCGrad with each scalar-only feature,
coverage with non-MSE loss_choice, and MAO with grad_clip allowed).
"""

import pytest

from deqn_jax.config import TrainConfig
from deqn_jax.training.validate import (
    _resolve_model_for_training,
    _validate_train_config,
)


def _cfg(**over) -> TrainConfig:
    base = {
        "model": "brock_mirman",
        "verbose": False,
        "network": {"type": "mlp", "hidden_sizes": [8]},
    }
    base.update(over)
    return TrainConfig.from_dict(base)


@pytest.mark.parametrize(
    "over",
    [
        {"optimizer": {"name": "mao"}},
        {"optimizer": {"name": "gn"}},
        {"optimizer": {"name": "ign"}},
        {"optimizer": {"name": "lm"}},
        {"gradient_surgery": "pcgrad"},
        {"switch_optimizer": "mao", "switch_episode": 2},
        {"switch_optimizer": "gn", "switch_episode": 2},
    ],
)
def test_moment_matching_rejected_for_non_scalar_variants(over):
    cfg = _cfg(
        moment_matching={"enabled": True, "dynare_dir": "dynare/brock_mirman"},
        **over,
    )
    with pytest.raises(ValueError, match="ignores these configured options"):
        _validate_train_config(cfg)


@pytest.mark.parametrize("opt_name", ["adam", "lbfgs"])
def test_moment_matching_allowed_for_scalar_variants(opt_name):
    cfg = _cfg(
        optimizer={"name": opt_name},
        moment_matching={"enabled": True, "dynare_dir": "dynare/brock_mirman"},
    )
    _validate_train_config(cfg)


@pytest.mark.parametrize(
    "over",
    [
        {"model": "bm_labor", "loss_weights": [1.0, 2.0]},
        {"loss_reweight": "lr_annealing"},
        {"loss_choice": "huber"},
        {"barrier_weight": 0.1},
    ],
    ids=["weights", "reweight", "huber", "barrier"],
)
def test_pcgrad_rejects_scalar_only_options(over):
    cfg = _cfg(gradient_surgery="pcgrad", **over)
    with pytest.raises(ValueError, match="ignores these configured options"):
        _validate_train_config(cfg)


def test_pcgrad_with_gn_rejected():
    cfg = _cfg(optimizer={"name": "gn"}, gradient_surgery="pcgrad")
    with pytest.raises(ValueError, match="pcgrad"):
        _validate_train_config(cfg)


def test_grad_clip_with_mao_allowed():
    cfg = _cfg(optimizer={"name": "mao", "grad_clip": 1.0})
    _validate_train_config(cfg)


def test_coverage_with_lbfgs_and_gn_rejected():
    for opt_name in ("lbfgs", "gn", "lm"):
        cfg = _cfg(
            optimizer={"name": opt_name},
            coverage={"enabled": True, "stress_ranges": {"z": [-0.1, -0.05]}},
        )
        with pytest.raises(ValueError, match="STANDARD"):
            _validate_train_config(cfg)


def test_coverage_with_non_mse_loss_choice_rejected():
    cfg = _cfg(
        loss_choice="huber",
        coverage={"enabled": True, "stress_ranges": {"z": [-0.1, -0.05]}},
    )
    with pytest.raises(ValueError, match="coverage.enabled"):
        _validate_train_config(cfg)


def test_switch_to_gn_on_two_stage_model_accepted():
    cfg = _cfg(model="olg_lifecycle", switch_optimizer="gn", switch_episode=2)
    _validate_train_config(cfg)
    model, _ = _resolve_model_for_training(cfg)
    assert model.combine_fn is not None


def test_step_variant_declares_all_variants():
    from deqn_jax.optimizers._step_common import StepCapabilities, step_variant
    from deqn_jax.optimizers.registry import OptimizerKind

    for kind, surgery in (
        (OptimizerKind.STANDARD, "none"),
        (OptimizerKind.STANDARD, "pcgrad"),
        (OptimizerKind.MAO, "none"),
        (OptimizerKind.LBFGS, "none"),
        (OptimizerKind.GN, "none"),
        (OptimizerKind.NGD, "none"),
    ):
        factory, caps = step_variant(kind, surgery)
        assert callable(factory)
        assert isinstance(caps, StepCapabilities)


@pytest.mark.parametrize(
    "kind",
    [
        pytest.param("GN", id="gn"),
        pytest.param("MAO", id="mao"),
        pytest.param("LBFGS", id="lbfgs"),
        pytest.param("NGD", id="ngd"),
    ],
)
def test_step_variant_and_make_train_step_refuse_pcgrad_on_non_standard(kind):
    import optax

    from deqn_jax.models import load_model
    from deqn_jax.optimizers._step_common import step_variant
    from deqn_jax.optimizers.registry import OptimizerKind
    from deqn_jax.training.assemble import make_train_step

    opt_kind = getattr(OptimizerKind, kind)
    with pytest.raises(ValueError, match="pcgrad"):
        step_variant(opt_kind, "pcgrad")

    model = load_model("brock_mirman")
    with pytest.raises(ValueError, match="pcgrad"):
        make_train_step(
            model,
            optax.adam(1e-3),
            episode_length=2,
            mc_samples=1,
            batch_size=4,
            kind=opt_kind,
            gradient_surgery="pcgrad",
        )


def test_step_variant_refuses_unknown_gradient_surgery():
    from deqn_jax.optimizers._step_common import step_variant
    from deqn_jax.optimizers.registry import OptimizerKind

    with pytest.raises(ValueError, match="gradient_surgery"):
        step_variant(OptimizerKind.STANDARD, "bogus")
