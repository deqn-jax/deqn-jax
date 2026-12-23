"""Economic model registry (``load_model``, ``list_models``, ``register_model``).

Built-in subpackages in ``_BUILTIN_MODELS`` import lazily on first
``load_model`` (so runtime precision can be configured first); runtime models
register via ``register_model``.
"""

import importlib
from typing import Dict, List, Optional, Set, Tuple

from deqn_jax.types import ModelSpec

_BUILTIN_MODELS: Tuple[str, ...] = (
    "bm_deterministic",
    "brock_mirman",
    "brock_mirman_autodiff",
    "bm_labor",
    "bm_labor_autodiff",
    "bm_labor_constrained",
    "olg_analytic_6",
    "olg_analytic_6_autodiff",
    "olg_lifecycle",
    "olg_lifecycle_56",
    "irbc",
    "disaster",
    "rss_trade_ez_ref",
    "cdice_bau",
)

_LOADED_MODELS: Dict[str, ModelSpec] = {}
_CUSTOM_DESCRIPTIONS: Dict[str, str] = {}
_DESCRIPTIONS_CACHE: Dict[str, str] = {}
_UNREGISTERED_BUILTINS: Set[str] = set()


def _available_names() -> List[str]:
    names = [n for n in _BUILTIN_MODELS if n not in _UNREGISTERED_BUILTINS]
    builtin_set = set(_BUILTIN_MODELS)
    for name in _LOADED_MODELS:
        if name not in builtin_set:
            names.append(name)
    return names


def load_model(name: str) -> ModelSpec:
    """Return registered ``ModelSpec`` for ``name`` (importing built-ins lazily); raises ``ValueError`` if unknown."""
    if name in _LOADED_MODELS:
        return _LOADED_MODELS[name]
    if name in _BUILTIN_MODELS and name not in _UNREGISTERED_BUILTINS:
        mod = importlib.import_module(f"deqn_jax.models.{name}")
        spec = mod.MODEL
        _LOADED_MODELS[name] = spec
        return spec
    raise ValueError(f"Unknown model: {name!r}. Available: {_available_names()}")


def list_models() -> List[Tuple[str, str]]:
    """Return ``[(name, description), ...]`` for all built-in and runtime-registered models."""
    out: List[Tuple[str, str]] = []
    for name in _available_names():
        if name in _CUSTOM_DESCRIPTIONS:
            desc = _CUSTOM_DESCRIPTIONS[name]
        elif name in _DESCRIPTIONS_CACHE:
            desc = _DESCRIPTIONS_CACHE[name]
        else:
            desc = importlib.import_module(
                f"deqn_jax.models.{name}.variables"
            ).DESCRIPTION
            _DESCRIPTIONS_CACHE[name] = desc
        out.append((name, desc))
    return out


def register_model(
    spec: ModelSpec,
    *,
    description: Optional[str] = None,
    overwrite: bool = False,
) -> None:
    """Register ``spec`` under ``spec.name`` for ``load_model`` / ``list_models`` (raises if duplicate unless ``overwrite=True``)."""
    if not isinstance(spec, ModelSpec):
        raise TypeError(
            f"register_model expects a ModelSpec; got {type(spec).__name__}"
        )
    if not spec.name:
        raise ValueError("ModelSpec.name must be a non-empty string")
    available = _available_names()
    if spec.name in available and not overwrite:
        raise ValueError(
            f"Model {spec.name!r} is already registered. Pass overwrite=True "
            f"to replace it, or pick a different name. Currently registered: "
            f"{sorted(available)}"
        )
    _LOADED_MODELS[spec.name] = spec
    _CUSTOM_DESCRIPTIONS[spec.name] = description or ""
    _UNREGISTERED_BUILTINS.discard(spec.name)


def unregister_model(name: str) -> None:
    """Unregister ``name`` (built-in or runtime); no-op if absent."""
    _LOADED_MODELS.pop(name, None)
    _CUSTOM_DESCRIPTIONS.pop(name, None)
    _DESCRIPTIONS_CACHE.pop(name, None)
    if name in _BUILTIN_MODELS:
        _UNREGISTERED_BUILTINS.add(name)


__all__ = ["load_model", "list_models", "register_model", "unregister_model"]
