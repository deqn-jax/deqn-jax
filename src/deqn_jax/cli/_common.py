"""Helpers shared by the CLI commands."""

from pathlib import Path


def enable_fp64(fp64: bool, config_path=None) -> None:
    """Switch JAX to 64-bit if ``fp64`` is set or the YAML at ``config_path`` asks.

    Call before importing any ``deqn_jax`` module that builds arrays (models,
    model folders, training, evaluation): an array made earlier keeps the
    precision that was in force when it was made.
    """
    from deqn_jax.runtime import resolve_runtime

    if fp64:
        resolve_runtime(fp64=True)
    else:
        resolve_runtime(config_path=config_path)


def enable_fp64_from_config(args):
    """Enable fp64 if the checkpoint's config (or ``--config``) requires it."""
    config_path = getattr(args, "config", None)
    if config_path is None:
        config_path = Path(args.checkpoint).parent / "config.yaml"
    enable_fp64(False, config_path)
