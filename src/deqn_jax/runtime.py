"""Precision setup for training, checkpoint loading and CLI entry points.

Call before building arrays: enabling x64 does not recast existing arrays.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple, Optional, Union


class RuntimeSpec(NamedTuple):
    """Effective precision flag and JAX dtype."""

    fp64: bool
    dtype: Any


def fp64_from_yaml(config_path: Optional[Union[str, Path]]) -> bool:
    """Read the YAML fp64 flag; missing paths and empty files request False."""
    if config_path is None:
        return False
    path = Path(config_path)
    if not path.exists():
        return False
    import yaml

    with path.open() as fh:
        data = yaml.safe_load(fh) or {}
    return data.get("fp64", False) is True


def fp64_from_overrides(overrides) -> Optional[bool]:
    """Read the last ``fp64=<val>`` from ``--set`` overrides using config type inference.

    Returns ``None`` when ``fp64`` is not overridden, ``True`` when the last
    override parses as boolean ``True`` (every spelling ``_infer_type`` accepts),
    and ``False`` otherwise so ``--set`` outranks CLI flags and YAML.
    """
    from deqn_jax.config.io import _infer_type

    last: Optional[bool] = None
    for item in overrides or ():
        if "=" not in item:
            continue
        key, val = item.split("=", 1)
        if key == "fp64":
            last = _infer_type(val) is True
    return last


def configure_precision(fp64: bool) -> bool:
    """Enable requested x64; return the effective flag without disabling existing x64."""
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
    """Resolve precision: explicit fp64 > config dict/object > YAML > False.

    A supplied config without fp64 requests False, not YAML fallback.
    The returned flag/dtype reflect effective JAX precision: False never disables x64.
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
