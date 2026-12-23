"""Neural network architectures using Equinox.

Core feedforward and residual architectures are imported eagerly; sequence
architectures (``lstm``, ``transformer``) load lazily via ``__getattr__``.
"""

import importlib

from deqn_jax.networks.linear_plus_mlp import LinearPlusMLP, create_linear_plus_mlp
from deqn_jax.networks.mlp import MLP, create_mlp

_LAZY_EXPORTS = {
    "LSTMPolicy": "lstm",
    "create_lstm": "lstm",
    "TransformerPolicy": "transformer",
    "create_transformer": "transformer",
}


def __getattr__(name: str):
    mod_name = _LAZY_EXPORTS.get(name)
    if mod_name is not None:
        mod = importlib.import_module(f"deqn_jax.networks.{mod_name}")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "MLP",
    "create_mlp",
    "LinearPlusMLP",
    "create_linear_plus_mlp",
    *_LAZY_EXPORTS,
]
