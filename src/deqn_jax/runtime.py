"""Single authoritative runtime initialization for precision and dtype.

Every entry point (``train_from_config``, ``load_policy_from_checkpoint``,
evaluation, IRF, and CLI commands) resolves runtime precision through
``resolve_runtime`` *before* loading models or constructing JAX arrays.
This prevents silent float32/float64 mixing from import-order effects.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple, Optional, Union


class RuntimeSpec(NamedTuple):
    """Resolved runtime configuration returned by :func:`resolve_runtime`."""

    fp64: bool
    dtype: Any


def fp64_from_yaml(config_path: Optional[Union[str, Path]]) -> bool:
    """Return ``bool(cfg.get('fp64', False))`` from ``config_path`` if present."""
    if config_path is None:
        return False
    path = Path(config_path)
    if not path.exists():
        return False
    import yaml

    with path.open() as fh:
        data = yaml.safe_load(fh) or {}
    return bool(data.get("fp64", False))


def configure_precision(fp64: bool) -> bool:
    """Enable JAX float64 mode when ``fp64`` is True; return effective flag.

    Does not forcibly disable x64 when ``fp64`` is False so process-level
    settings chosen by the caller or test fixtures remain intact.
    """
    import jax

    if fp64 and not jax.config.read("jax_enable_x64"):
        jax.config.update("jax_enable_x64", True)
    return bool(jax.config.read("jax_enable_x64"))


def resolve_runtime(
    config: Any = None,
    *,
    fp64: Optional[bool] = None,
    config_path: Optional[Union[str, Path]] = None,
) -> RuntimeSpec:
    """Resolve floating-point precision once before models or arrays are built.

    Resolution priority for requested ``fp64``:
      1. Explicit ``fp64`` keyword argument (when not ``None``)
      2. ``config`` mapping / config object (``config.get("fp64", False)`` or ``config.fp64``)
      3. YAML file at ``config_path``
      4. ``False``
    """
    if fp64 is not None:
        want_fp64 = bool(fp64)
    elif config is not None:
        if isinstance(config, dict):
            want_fp64 = bool(config.get("fp64", False))
        else:
            want_fp64 = bool(getattr(config, "fp64", False))
    elif config_path is not None:
        want_fp64 = fp64_from_yaml(config_path)
    else:
        want_fp64 = False

    effective_fp64 = configure_precision(want_fp64)
    import jax.numpy as jnp

    dtype = jnp.float64 if effective_fp64 else jnp.float32
    return RuntimeSpec(fp64=effective_fp64, dtype=dtype)
