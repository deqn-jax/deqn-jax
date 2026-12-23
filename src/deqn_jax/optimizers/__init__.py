"""Optimizers for DEQN-JAX.

Core optax optimizers are registered in ``registry.py`` without importing
addon optimizer modules (``natural_gradient``, ``shampoo``, ``mao``, ``lbfgs``,
``gauss_newton``). Addon symbols remain importable from ``deqn_jax.optimizers``
lazily via ``__getattr__``.
"""

import importlib

from deqn_jax.optimizers.registry import (
    OptimizerKind,
    create_optimizer,
    list_optimizers,
    register_optimizer,
)

_LAZY_EXPORTS = {
    "MAOTransform": "mao",
    "MAOState": "mao",
    "ngd": "natural_gradient",
    "NGDState": "natural_gradient",
    "NaturalGradient": "natural_gradient",
    "shampoo": "shampoo",
    "ShampooState": "shampoo",
    "GaussNewton": "gauss_newton",
    "GaussNewtonState": "gauss_newton",
    "ImplicitGaussNewton": "gauss_newton",
    "ImplicitGaussNewtonState": "gauss_newton",
    "LevenbergMarquardt": "gauss_newton",
    "gauss_newton": "gauss_newton",
    "implicit_gauss_newton": "gauss_newton",
    "levenberg_marquardt": "gauss_newton",
}


def __getattr__(name: str):
    mod_name = _LAZY_EXPORTS.get(name)
    if mod_name is not None:
        mod = importlib.import_module(f"deqn_jax.optimizers.{mod_name}")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "OptimizerKind",
    "create_optimizer",
    "list_optimizers",
    "register_optimizer",
    *_LAZY_EXPORTS,
]
