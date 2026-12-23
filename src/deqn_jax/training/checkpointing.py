"""Checkpoint I/O, pruning, verification, and in-loop save/fallback policies.

Layout: ``checkpoint_{ep:06d}.eqx``, ``checkpoint_best.eqx`` (+ ``.meta``),
per-snapshot ``<ckpt>.eqx.json`` sidecar, and legacy fallback ``config.yaml``.
"""

import glob as glob_mod
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Optional, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp

from deqn_jax.training.checkpoint_record import (
    CheckpointMismatchError,
    checkpoint_digest,
    make_record,
    read_checkpoint_config,
    record_path,
    verify_record,
)
from deqn_jax.types import TrainState

__all__ = [
    "CheckpointMismatchError",
    "load_policy_from_checkpoint",
    "save_checkpoint",
    "save_best_checkpoint",
    "resume_from",
    "prune_checkpoints",
]

BEST_CHECKPOINT_FILENAME = "checkpoint_best.eqx"
BEST_CHECKPOINT_META_FILENAME = "checkpoint_best.meta"


def best_checkpoint_path(checkpoint_dir: str) -> str:
    """Path to the best-so-far snapshot inside ``checkpoint_dir``."""
    return os.path.join(checkpoint_dir, BEST_CHECKPOINT_FILENAME)


def _save_snapshot(path, state, config, episode, model=None):
    """Build the witness before replacing either file; publish via renames."""
    if config is None:
        raise ValueError("Saving a checkpoint requires its full run config")
    if model is None:
        from deqn_jax.models import load_model
        from deqn_jax.training.validate import calibrate_model

        model = calibrate_model(load_model(config.model), config)
    # The explicitly named snapshot episode is also the serialized resume clock.
    state = state._replace(episode=int(episode))
    with jax.default_matmul_precision("highest"):
        record = make_record(state, config, model, int(state.episode))
    # Stage both files in the target dir so errors leave any prior snapshot intact.
    with tempfile.TemporaryDirectory(dir=Path(path).parent) as temp:
        staged = Path(temp) / "state.eqx"
        eqx.tree_serialise_leaves(staged, state)
        record["checkpoint_sha256"] = checkpoint_digest(staged)
        staged_record = Path(temp) / "record.json"
        staged_record.write_text(json.dumps(record, indent=2) + "\n")
        os.replace(staged, path)
        os.replace(staged_record, record_path(path))
    cfg_path = Path(path).parent / "config.yaml"
    if not cfg_path.exists():
        config.to_yaml(str(cfg_path))


def save_checkpoint(
    state: TrainState,
    checkpoint_dir: str,
    episode: int,
    config: Any,
    *,
    model=None,
) -> None:
    """Save ``checkpoint_{episode:06d}.eqx`` and its sidecar record (requires full ``config``)."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(checkpoint_dir, f"checkpoint_{episode:06d}.eqx")
    _save_snapshot(path, state, config, episode, model)


def save_best_checkpoint(
    state: TrainState,
    checkpoint_dir: str,
    episode: int,
    loss: float,
    config: Any,
    *,
    model=None,
) -> None:
    """Overwrite ``checkpoint_best.eqx`` and ``.meta`` (requires full ``config``)."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = best_checkpoint_path(checkpoint_dir)
    _save_snapshot(path, state, config, episode, model)
    meta_path = os.path.join(checkpoint_dir, BEST_CHECKPOINT_META_FILENAME)
    with open(meta_path, "w") as f:
        f.write(f"episode {episode}\nloss {loss:.6e}\n")


def prune_checkpoints(checkpoint_dir: str, max_keep: int) -> None:
    """Delete oldest periodic checkpoints, keeping only the most recent ``max_keep``."""
    pattern = os.path.join(checkpoint_dir, "checkpoint_*.eqx")
    existing = sorted(glob_mod.glob(pattern))
    existing = [p for p in existing if os.path.basename(p) != BEST_CHECKPOINT_FILENAME]
    while len(existing) > max_keep:
        path = existing.pop(0)
        os.remove(path)
        record_path(path).unlink(missing_ok=True)


def resume_from(template_state: Any, checkpoint_path: str) -> Any:
    """Deserialise ``checkpoint_path`` into ``template_state``; layout mismatch raises ``ValueError``, I/O raises ``OSError``."""
    try:
        return eqx.tree_deserialise_leaves(checkpoint_path, template_state)
    except OSError:
        raise
    except Exception as err:
        raise ValueError(
            f"Checkpoint {checkpoint_path} does not fit the state built from its "
            "config: it was saved with a different network, optimizer or precision, "
            "or by a version of deqn-jax with another checkpoint layout (the "
            "disaster network's anchors left the parameter tree after 0.2.0). Retrain "
            f"with the current code. Underlying error: {err}"
        ) from err


def maybe_checkpoint(
    config,
    state: TrainState,
    nan,
    ep_num: int,
    *,
    loss_val: Optional[float] = None,
    model=None,
) -> None:
    """Write periodic snapshot and refresh duck-typed ``nan.last_good_*`` if loss and params are finite."""
    if (
        config.checkpoint_dir is None
        or config.checkpoint_every is None
        or ep_num % config.checkpoint_every != 0
    ):
        return
    save_checkpoint(state, config.checkpoint_dir, ep_num, config=config, model=model)
    if config.max_checkpoints is not None:
        prune_checkpoints(config.checkpoint_dir, config.max_checkpoints)
    params_finite = all(
        bool(jnp.all(jnp.isfinite(leaf)))
        for leaf in jax.tree.leaves(eqx.filter(state.params, eqx.is_array))
    )
    loss_finite = loss_val is None or math.isfinite(loss_val)
    if loss_finite and params_finite:
        nan.last_good_state = state
        nan.last_good_episode = ep_num


def maybe_save_best(
    config, state: TrainState, tracker, loss_val: float, ep_num: int, *, model=None
) -> None:
    """Save best checkpoint when ``ep_num > tracker.grace`` and ``loss_val < tracker.best_loss``."""
    if not (
        config.save_best_checkpoint
        and config.checkpoint_dir is not None
        and ep_num > tracker.grace
        and not math.isnan(loss_val)
        and loss_val < tracker.best_loss
    ):
        return
    tracker.best_loss = loss_val
    tracker.best_episode = ep_num
    save_best_checkpoint(
        state, config.checkpoint_dir, ep_num, loss_val, config=config, model=model
    )


def final_save_best_fallback(
    config, state: TrainState, nan, tracker, history, *, model=None
) -> None:
    """Persist ``nan.last_good_state`` (or ``state``) if ``tracker.best_loss`` remained ``inf``."""
    if not (
        config.save_best_checkpoint
        and config.checkpoint_dir is not None
        and tracker.best_loss == float("inf")
    ):
        return
    fallback_state = nan.last_good_state if nan.last_good_state is not None else state
    finite_losses = [v for v in history.get("loss", []) if math.isfinite(v)]
    fallback_loss = min(finite_losses) if finite_losses else float("nan")
    fallback_episode = int(fallback_state.episode)
    save_best_checkpoint(
        fallback_state,
        config.checkpoint_dir,
        fallback_episode,
        fallback_loss,
        config=config,
        model=model,
    )
    if config.episodes <= tracker.grace:
        reason = (
            f"run shorter than grace period "
            f"(episodes={config.episodes} <= grace={tracker.grace})"
        )
    else:
        reason = "post-grace losses non-finite"
    # Append so the canonical episode/loss lines remain first in .meta.
    meta_path = os.path.join(config.checkpoint_dir, BEST_CHECKPOINT_META_FILENAME)
    with open(meta_path, "a") as f:
        f.write(f"fallback true  # save-best gate never fired during loop ({reason})\n")
    if config.verbose:
        print(
            f"Best checkpoint: FALLBACK save ({reason}) "
            f"→ {best_checkpoint_path(config.checkpoint_dir)}"
        )


def _checkpoint_episode(checkpoint_path, record):
    if record is not None:
        return record["episode"]
    stem = Path(checkpoint_path).stem.split("_")[-1]
    if stem.isdigit():
        return int(stem)
    meta = Path(checkpoint_path).with_name(BEST_CHECKPOINT_META_FILENAME)
    if Path(checkpoint_path).name == BEST_CHECKPOINT_FILENAME and meta.exists():
        first = meta.read_text().split()
        if first[:1] == ["episode"]:
            return int(first[1])
    return 0


def _load_checkpoint(checkpoint_path, cfg, record, *, allow_mismatch, policy_only):
    """Reconstruct the template and verify the same record on both load paths."""
    from deqn_jax.config import TrainConfig
    from deqn_jax.runtime import resolve_runtime
    from deqn_jax.training.assemble import (
        build_state_from_config,
        checkpoint_optimizer_config,
    )

    if (
        record is not None
        and checkpoint_digest(checkpoint_path) != record["checkpoint_sha256"]
    ):
        raise CheckpointMismatchError(
            f"Checkpoint {checkpoint_path} does not match its sidecar's leaf-file digest; "
            "the snapshot/record pair is incomplete or was replaced"
        )
    resolve_runtime(cfg)
    config = TrainConfig.from_dict(cfg).model_copy(update={"verbose": False})
    episode = _checkpoint_episode(checkpoint_path, record)
    # Match recorded dtype locally without mutating the caller's global x64 flag.
    use_x64 = record["dtype"] == "float64" if record else jax.config.x64_enabled
    if hasattr(jax, "enable_x64"):
        precision_context = jax.enable_x64(use_x64)
    else:  # JAX < 0.8
        from jax.experimental import enable_x64

        precision_context = enable_x64(use_x64)
    with precision_context, jax.default_matmul_precision("highest"):
        from deqn_jax.models.folder import register_checkpoint_model

        register_checkpoint_model(checkpoint_path, config.model)
        template, _, _, model = build_state_from_config(
            config, checkpoint_episode=episode
        )
        if policy_only:
            # Equinox serializes TrainState in field order; params is first, so an open
            # stream reads only the policy prefix and ignores optimizer/reweighting leaves.
            try:
                with open(checkpoint_path, "rb") as stream:
                    params = eqx.tree_deserialise_leaves(stream, template.params)
            except OSError:
                raise
            except Exception as err:
                raise ValueError(
                    f"Checkpoint {checkpoint_path} policy leaves do not fit its "
                    f"network/precision template: {err}"
                ) from err
            state = template._replace(params=params, episode=episode)
        else:
            from deqn_jax.training.checkpoint_record import check_resume_training_state

            check_resume_training_state(config, record, checkpoint_path)
            state = resume_from(template, checkpoint_path)
            if record is not None and int(state.episode) != episode:
                raise CheckpointMismatchError(
                    f"Checkpoint {checkpoint_path}: state episode {int(state.episode)} "
                    f"differs from record episode {episode}; cannot safely resume"
                )
        verify_record(
            state, model, record, checkpoint_path, allow_mismatch=allow_mismatch
        )
    return state, model, checkpoint_optimizer_config(config, episode)


def load_checkpoint_state(checkpoint_path, cfg, record, *, allow_mismatch=False):
    """Reconstruct and verify the complete state for training resume."""
    return _load_checkpoint(
        checkpoint_path, cfg, record, allow_mismatch=allow_mismatch, policy_only=False
    )


def load_policy_from_checkpoint(
    checkpoint_path: str,
    config_path: Optional[str] = None,
    *,
    allow_mismatch: bool = False,
) -> Tuple[eqx.Module, object]:
    """Rebuild and verify ``(params, model)``; ignores optimizer/reweighting leaves.

    Sidecar config overrides ``config_path``. ``allow_mismatch=True`` warns on
    constants/fields/probe mismatch (digest mismatch still raises).
    """
    cfg, record = read_checkpoint_config(checkpoint_path, config_path)
    state, model, _ = _load_checkpoint(
        checkpoint_path, cfg, record, allow_mismatch=allow_mismatch, policy_only=True
    )
    return state.params, model
