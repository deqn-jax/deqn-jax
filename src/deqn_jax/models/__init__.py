"""Economic models for DEQN-JAX.

Each model subpackage exports a ``MODEL: ModelSpec`` constant. Two
registration paths, both supported and orthogonal:

1. **In-tree** (this file's ``_BUILTIN_MODELS`` tuple):
   add the subpackage name. Models are imported lazily on first
   ``load_model(name)`` so importing ``deqn_jax.models`` or ``deqn_jax.api``
   triggers no model imports before runtime precision is configured.
2. **Programmatic** (``register_model(spec, description=...)``): add
   at runtime from anywhere. Right thing for agent-codegen'd models
   in user projects, notebook prototypes, or pluggable extensions
   that don't want to fork the library.

Both paths are visible identically through ``load_model`` and ``list_models``.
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
    """Return the registered model named ``name``, importing built-ins lazily.

    Raises ``ValueError`` with the available names if not found.
    """
    if name in _LOADED_MODELS:
        return _LOADED_MODELS[name]
    if name in _BUILTIN_MODELS and name not in _UNREGISTERED_BUILTINS:
        mod = importlib.import_module(f"deqn_jax.models.{name}")
        spec = mod.MODEL
        _LOADED_MODELS[name] = spec
        return spec
    raise ValueError(f"Unknown model: {name!r}. Available: {_available_names()}")


def list_models() -> List[Tuple[str, str]]:
    """Return ``[(name, description), ...]`` for every registered model.

    Sees both in-tree and runtime-registered entries. Reads each built-in
    subpackage's ``variables.DESCRIPTION`` without ``getattr`` defaults so a
    missing description still fails loudly.
    """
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
    """Register a model at runtime so ``load_model(spec.name)`` finds it.

    Equivalent to adding an entry to ``_BUILTIN_MODELS`` in this file,
    but at import / instantiation time. Intended for:

      * agent-codegen'd models in user projects (no fork required),
      * notebook prototyping,
      * plugin packages that add models to deqn-jax via ``register_model``
        on import.

    Args:
        spec: A populated ``ModelSpec``. Its ``spec.name`` field is the
            registry key. The framework consumes this object via the same
            ``load_model`` lookup as in-tree models.
        description: Human-readable one-liner for ``list_models``. Defaults
            to an empty string if omitted.
        overwrite: If True, an existing entry with the same name is
            replaced. If False (default) and ``spec.name`` is already
            registered, raises ``ValueError`` so you don't shadow an
            in-tree model by accident.

    Raises:
        ValueError: If ``spec.name`` is empty, or already registered and
            ``overwrite=False``.
        TypeError: If ``spec`` is not a ``ModelSpec``.

    Example::

        from deqn_jax.api import ModelSpec, register_model

        MY_MODEL = ModelSpec(name="my_model", ...)
        register_model(MY_MODEL, description="My agent-built model")

        # Now usable everywhere:
        from deqn_jax.api import load_model, train_from_config, TrainConfig
        cfg = TrainConfig(model="my_model", ...)
        params, history = train_from_config(cfg)
    """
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
    """Remove a runtime-registered model. No-op if not present.

    Mainly useful in tests so a leaked ``register_model`` from one test
    case doesn't bleed into another. Note: in-tree models can also be
    removed this way, but doing so is rarely a good idea.
    """
    _LOADED_MODELS.pop(name, None)
    _CUSTOM_DESCRIPTIONS.pop(name, None)
    _DESCRIPTIONS_CACHE.pop(name, None)
    if name in _BUILTIN_MODELS:
        _UNREGISTERED_BUILTINS.add(name)


__all__ = ["load_model", "list_models", "register_model", "unregister_model"]
