"""Helpers shared by the CLI commands."""

from pathlib import Path


def enable_fp64(fp64: bool, config_path=None) -> None:
    """Enable requested/YAML x64 before array construction; existing arrays keep their dtype."""
    from deqn_jax.runtime import resolve_runtime

    if fp64:
        resolve_runtime(fp64=True)
    else:
        resolve_runtime(config_path=config_path)


def enable_fp64_from_config(args):
    """Pre-enable x64 from --config or adjacent config.yaml, without disabling existing x64.

    Does not read sidecars; the checkpoint loader resolves recorded precision.
    """
    config_path = getattr(args, "config", None)
    if config_path is None:
        config_path = Path(args.checkpoint).parent / "config.yaml"
    enable_fp64(False, config_path)
