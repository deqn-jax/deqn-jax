"""Checkpoint I/O for the training loop.

Owns the on-disk layout for training checkpoints:
- ``checkpoint_{episode:06d}.eqx`` — periodic snapshots, used for
  resume + NaN rollback.
- ``checkpoint_best.eqx`` (+ ``.meta``) — overwritten whenever loss
  improves, persisted for the lifetime of the run.
- ``<checkpoint>.eqx.json`` — full config, precision, calibration and probe.
- ``config.yaml`` — first-run convenience copy; legacy loading fallback only.

The in-loop policy of *when* to save, prune and fall back
(``maybe_checkpoint``, ``maybe_save_best``, ``final_save_best_fallback``)
lives here too, so ``trainer.py`` only calls it.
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
    with jax.default_matmul_precision("highest"):
        record = make_record(state, config, model, episode)
    # Stage both files before publication, leaving the prior snapshot intact
    # on serialization/probe errors. These are a pair, not one atomic file.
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
    config=None,
    *,
    model=None,
) -> None:
    """Save a periodic training snapshot named by episode.

    Each snapshot has its own full config and behavioral record. The shared
    ``config.yaml`` is only a convenience/legacy fallback. ``config`` must be
    the full TrainConfig that produced this state.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(checkpoint_dir, f"checkpoint_{episode:06d}.eqx")
    _save_snapshot(path, state, config, episode, model)


def save_best_checkpoint(
    state: TrainState,
    checkpoint_dir: str,
    episode: int,
    loss: float,
    config=None,
    *,
    model=None,
) -> None:
    """Overwrite the best-so-far checkpoint and record the episode/loss.

    Called whenever loss improves past the running minimum. The
    resulting file is the "best achievable" artefact across the
    whole run -- useful when training finds a good solution mid-run
    and then gets destabilised. ``config`` must be the full TrainConfig
    that produced this state.
    """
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
    # Don't sweep up the best snapshot — it's not part of the periodic series.
    existing = [p for p in existing if os.path.basename(p) != BEST_CHECKPOINT_FILENAME]
    while len(existing) > max_keep:
        path = existing.pop(0)
        os.remove(path)
        record_path(path).unlink(missing_ok=True)


def resume_from(template_state: Any, checkpoint_path: str) -> Any:
    """Load a serialised TrainState from disk into the given template.

    Wrapper around ``eqx.tree_deserialise_leaves`` for training resume.
    ``template_state`` must
    have the same pytree structure as the saved state -- typically built
    from the config that produced the checkpoint. A file that does not fit
    the template raises ``ValueError`` naming the checkpoint; a file that
    cannot be read at all (missing, no permission) raises its own ``OSError``.
    """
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


# ---------------------------------------------------------------------------
# In-loop orchestration (when to save / refresh-rollback / fallback).
# ``nan`` / ``tracker`` are duck-typed (loop_control's _NanRollback /
# _SaveBestTracker) so this module stays free of loop imports.
# ---------------------------------------------------------------------------


def maybe_checkpoint(
    config,
    state: TrainState,
    nan,
    ep_num: int,
    *,
    loss_val: Optional[float] = None,
    model=None,
) -> None:
    """Periodic checkpoint write + refresh of the NaN-rollback snapshot.

    ``nan`` needs ``.last_good_state`` and ``.last_good_episode`` attributes.
    Only updates ``nan.last_good_state`` when both ``loss_val`` (if given) and
    every array leaf of ``state.params`` are finite.
    """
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
    """Save best-so-far checkpoint on improvement, after the grace period.

    ``tracker`` needs ``.grace``, ``.best_loss``, ``.best_episode`` attributes.
    """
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
    """End-of-training fallback when the in-loop save-best gate never fired.

    The save-best gate (``ep_num > grace AND loss_val < best_save_loss``) is
    correct for STANDARD training: the curriculum-ramp grace prevents
    artificially-low ramp losses from being labelled "best". But for a run
    whose post-grace losses are all NaN (curvature methods at aggressive
    lr/damping settle into NaN-update regions once shocks reach full
    magnitude), the gate never fires and no ``checkpoint_best.eqx`` is written
    even though we have a perfectly good ``last_good_state`` from the
    periodic-checkpoint NaN-rollback path. Without this fallback, eval tooling
    can't load anything from such runs.
    """
    if not (
        config.save_best_checkpoint
        and config.checkpoint_dir is not None
        and tracker.best_loss == float("inf")
    ):
        return
    fallback_state = nan.last_good_state if nan.last_good_state is not None else state
    # Synthesize a best-loss for meta from history if we have one; otherwise
    # leave NaN so post-hoc eval can detect it's a fallback.
    finite_losses = [v for v in history.get("loss", []) if not math.isnan(v)]
    fallback_loss = min(finite_losses) if finite_losses else float("nan")
    fallback_episode = (
        nan.last_good_episode if nan.last_good_state is not None else config.episodes
    )
    save_best_checkpoint(
        fallback_state,
        config.checkpoint_dir,
        fallback_episode,
        fallback_loss,
        config=config,
        model=model,
    )
    # Annotate fallback so downstream eval can distinguish from a real in-loop
    # save-best. Append rather than overwrite so the canonical episode/loss line
    # stays first.
    meta_path = os.path.join(config.checkpoint_dir, BEST_CHECKPOINT_META_FILENAME)
    with open(meta_path, "a") as f:
        f.write(
            "fallback true  # save-best gate never fired during loop "
            "(post-grace losses all NaN); persisted last_good_state\n"
        )
    if config.verbose:
        print(
            f"Best checkpoint: FALLBACK save (post-grace losses all NaN) "
            f"→ {best_checkpoint_path(config.checkpoint_dir)}"
        )


# ---------------------------------------------------------------------------
# Loading a trained policy back (evaluation, IRFs, probes)
# ---------------------------------------------------------------------------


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
    # Preserve the recorded dtype even in a process with another x64 default.
    # The context is local; do not globally disable a caller's x64 setting.
    use_x64 = record["dtype"] == "float64" if record else jax.config.x64_enabled
    if hasattr(jax, "enable_x64"):
        precision_context = jax.enable_x64(use_x64)
    else:  # JAX < 0.8
        from jax.experimental import enable_x64

        precision_context = enable_x64(use_x64)
    with precision_context, jax.default_matmul_precision("highest"):
        template, _, _, model = build_state_from_config(
            config, checkpoint_episode=episode
        )
        if policy_only:
            # Equinox writes TrainState fields in order; params is first.
            # Passing an open stream reads this prefix without requiring or
            # interpreting any optimizer/reweighting leaves that follow it.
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
            state = template._replace(params=params)
        else:
            state = resume_from(template, checkpoint_path)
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
    """Rebuild and verify a saved policy against its per-checkpoint record.

    A sidecar's config takes precedence over ``config_path``. Legacy files use
    the explicit config or sibling config.yaml with an unverifiable warning.
    ``allow_mismatch=True`` is an explicit diagnostic escape hatch: it warns
    instead of raising CheckpointMismatchError for a failed probe. It cannot
    repair incompatible policy leaves. Optimizer/reweighting state is not read,
    so changes to those layouts do not prevent loading a policy.
    """
    cfg, record = read_checkpoint_config(checkpoint_path, config_path)
    state, model, _ = _load_checkpoint(
        checkpoint_path, cfg, record, allow_mismatch=allow_mismatch, policy_only=True
    )
    return state.params, model
