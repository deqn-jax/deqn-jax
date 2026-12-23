"""Mid-run optimizer switch: the switched optimizer keeps the configured
optimizer fields.

Before, the switch rebuilt the optimizer from only ``name``, ``switch_lr`` and
``grad_clip``, so every other configured field (L-BFGS memory, damping, betas,
weight decay) silently fell back to its default, while the checkpoint loader
rebuilds the switched optimizer from the full configured block. A post-switch
checkpoint trained with a non-default ``memory_size`` then could not be loaded.
"""

import os
import shutil

from deqn_jax.config import TrainConfig
from deqn_jax.training.checkpointing import load_policy_from_checkpoint
from deqn_jax.training.trainer import train_from_config


def test_logged_lr_uses_switched_optimizer(tmp_path, monkeypatch):
    import pytest

    logged = []
    monkeypatch.setattr(
        "deqn_jax.training.trainer.log_episode",
        lambda *args: logged.append(args[8]),
    )
    cfg = TrainConfig.from_dict(
        {
            "model": "brock_mirman",
            "episodes": 3,
            "episode_length": 4,
            "batch_size": 4,
            "sim_batch": 4,
            "mc_samples": 1,
            "verbose": False,
            "log_every": 1,
            "network": {"hidden_sizes": [4]},
            "optimizer": {"name": "sgd", "learning_rate": 0.01},
            "switch_optimizer": "adam",
            "switch_episode": 2,
            "switch_lr": 0.002,
            "checkpoint_dir": str(tmp_path),
        }
    )
    train_from_config(cfg)
    assert logged == pytest.approx([0.01, 0.002, 0.002])


def test_post_switch_checkpoint_loads_with_configured_fields(tmp_path):
    ckpt_dir = str(tmp_path / "ck")
    cfg = TrainConfig.from_dict(
        {
            "model": "brock_mirman",
            "episodes": 3,
            "batch_size": 16,
            "seed": 0,
            "verbose": False,
            "network": {"type": "mlp", "hidden_sizes": [16]},
            "optimizer": {"name": "adam", "memory_size": 4},
            "switch_optimizer": "lbfgs",
            "switch_episode": 2,
            "checkpoint_dir": ckpt_dir,
            "checkpoint_every": 3,
        }
    )
    train_from_config(cfg)

    path = os.path.join(ckpt_dir, "checkpoint_000003.eqx")
    net, _ = load_policy_from_checkpoint(path)
    assert net is not None

    # checkpoint_best.eqx carries no episode in its name; the loader reads it
    # from the sidecar, or it would build the pre-switch optimizer's state.
    best = os.path.join(ckpt_dir, "checkpoint_best.eqx")
    shutil.copy(path, best)
    with open(os.path.join(ckpt_dir, "checkpoint_best.meta"), "w") as f:
        f.write("episode 3\nloss 1.000000e-03\n")
    net, _ = load_policy_from_checkpoint(best)
    assert net is not None


def test_nan_rollback_after_optimizer_switch_uses_post_switch_state(
    tmp_path, monkeypatch
):
    """Switch sgd -> adam, force NaN on first post-switch episode, verify rollback
    restores post-switch adam opt_state (not pre-switch EmptyState) and continues."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp

    from deqn_jax.training import assemble

    ckpt_dir = str(tmp_path / "ck_switch_nan")
    cfg = TrainConfig.from_dict(
        {
            "model": "brock_mirman",
            "episodes": 5,
            "batch_size": 16,
            "episode_length": 4,
            "mc_samples": 2,
            "seed": 0,
            "verbose": False,
            "network": {"type": "mlp", "hidden_sizes": [8]},
            "optimizer": {"name": "sgd", "learning_rate": 1e-3},
            "switch_optimizer": "adam",
            "switch_episode": 3,
            "checkpoint_dir": ckpt_dir,
            "checkpoint_every": 1,
        }
    )

    real_make_step = assemble.make_config_train_step
    fired = {"count": 0}

    def wrapped_make_step(*args, **kwargs):
        step = real_make_step(*args, **kwargs)
        opt = args[2]
        # Only wrap the post-switch adam step (after sgd step is already built).
        if args[3].value == "standard" and not isinstance(
            opt.init(jnp.zeros(1)), tuple
        ):
            return step
        # Trigger NaN once on the first call to the switched step (second build).
        wrapped_make_step._builds = getattr(wrapped_make_step, "_builds", 0) + 1
        if wrapped_make_step._builds < 2:
            return step

        def flaky_step(state, lr_scale, shock_scale):
            new_state, metrics = step(state, lr_scale, shock_scale)
            if fired["count"] == 0:
                fired["count"] += 1
                bad_params = jax.tree.map(
                    lambda a: jnp.full_like(a, jnp.nan) if eqx.is_array(a) else a,
                    new_state.params,
                )
                return new_state._replace(params=bad_params), metrics._replace(
                    loss=jnp.asarray(jnp.nan)
                )
            return new_state, metrics

        return flaky_step

    monkeypatch.setattr(
        "deqn_jax.training.trainer.make_config_train_step", wrapped_make_step
    )
    params, history = train_from_config(cfg)
    assert fired["count"] == 1
    assert len(history["loss"]) == 4  # ep 1, 2, (ep 3 rolled back), 4, 5
    leaves = jax.tree.leaves(eqx.filter(params, eqx.is_array))
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in leaves)


def test_nan_rollback_and_checkpoint_reject_nonfinite_params_with_finite_loss(tmp_path):
    """A step with finite loss but NaN parameters must roll back and never become last_good."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp

    from deqn_jax.training.assemble import build_state_from_config
    from deqn_jax.training.checkpointing import maybe_checkpoint
    from deqn_jax.training.loop_control import _handle_nan, _NanRollback

    cfg = TrainConfig.from_dict(
        {
            "model": "brock_mirman",
            "episodes": 3,
            "batch_size": 4,
            "episode_length": 4,
            "seed": 0,
            "verbose": False,
            "network": {"type": "mlp", "hidden_sizes": [8]},
            "checkpoint_dir": str(tmp_path),
            "checkpoint_every": 1,
        }
    )
    good_state, _, _, model = build_state_from_config(cfg)
    bad_params = jax.tree.map(
        lambda a: jnp.full_like(a, jnp.nan) if eqx.is_array(a) else a,
        good_state.params,
    )
    bad_state = good_state._replace(params=bad_params)

    # With a last_good_state present: finite loss + NaN params triggers rollback.
    nan = _NanRollback(enabled=True, last_good_state=good_state, last_good_episode=1)
    rolled, action = _handle_nan(cfg, bad_state, nan, ep_num=2, loss_val=0.1)
    assert action == "rollback"
    assert rolled.params is good_state.params
    assert rolled.opt_state is good_state.opt_state
    assert int(rolled.episode) == 2
    assert nan.count == 1

    # Without a last_good_state: maybe_checkpoint must NOT accept NaN params as last_good.
    nan_empty = _NanRollback(enabled=True, last_good_state=None, last_good_episode=0)
    maybe_checkpoint(cfg, bad_state, nan_empty, ep_num=1, model=model)
    assert nan_empty.last_good_state is None


def test_switch_optimizer_config_does_not_mask_zero_switch_lr():
    """switch_lr=0.0 must be passed through (failing LR > 0 validation), not masked by `or`."""
    from types import SimpleNamespace

    import pytest

    from deqn_jax.config import OptimizerConfig
    from deqn_jax.training.validate import switch_optimizer_config

    cfg = SimpleNamespace(
        optimizer=OptimizerConfig(name="adam", learning_rate=1e-3),
        switch_optimizer="sgd",
        switch_lr=0.0,
    )
    with pytest.raises(ValueError, match="learning_rate"):
        switch_optimizer_config(cfg)
