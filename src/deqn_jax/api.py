"""Stable public entry points for discovery, configuration, training and evaluation.

Import from this module; underlying implementation modules may change.
"""

from __future__ import annotations

import importlib

from deqn_jax.config import (
    CompositeLossConfig,
    MomentMatchingConfig,
    NetworkConfig,
    OptimizerConfig,
    ReplayBufferConfig,
    TrainConfig,
    load_config,
)
from deqn_jax.evaluate import (
    euler_equation_errors,
    market_clearing_errors,
    print_euler_errors,
    print_moments,
    simulated_moments,
    stability_check,
)
from deqn_jax.evaluate.irf import (
    print_irf_summary,
    run_girf,
    run_irf,
    save_irf_csv,
)
from deqn_jax.evaluate.solution import (
    SolutionCheck,
    check_solution,
    print_solution_check,
)
from deqn_jax.models import list_models, load_model, register_model
from deqn_jax.networks import MLP, create_linear_plus_mlp, create_mlp
from deqn_jax.networks.linear_plus_mlp import LinearPlusMLP
from deqn_jax.optimizers.registry import list_optimizers
from deqn_jax.training.assemble import create_train_state, make_train_step
from deqn_jax.training.autodiff import euler_from_period_return
from deqn_jax.training.checkpointing import (
    CheckpointMismatchError,
    load_policy_from_checkpoint,
)
from deqn_jax.training.lagrangian import Constraint, residuals_from_lagrangian
from deqn_jax.training.linearize import linearize_model
from deqn_jax.training.steady_state import solve_steady_state, verify_steady_state
from deqn_jax.training.trainer import train, train_from_config
from deqn_jax.types import (
    Metrics,
    ModelSpec,
    ReweightState,
    TrainState,
    make_reweight_state,
)

_LAZY_NETWORK_EXPORTS = {
    "LSTMPolicy": "lstm",
    "create_lstm": "lstm",
    "TransformerPolicy": "transformer",
    "create_transformer": "transformer",
}


def __getattr__(name: str):
    mod_name = _LAZY_NETWORK_EXPORTS.get(name)
    if mod_name is not None:
        mod = importlib.import_module(f"deqn_jax.networks.{mod_name}")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


def list_networks() -> list[str]:
    """Names of built-in network architectures (NetworkConfig.type values)."""
    return sorted(NetworkConfig.VALID_TYPES)


__all__ = [
    "list_models",
    "list_optimizers",
    "list_networks",
    "load_model",
    "register_model",
    "TrainConfig",
    "OptimizerConfig",
    "NetworkConfig",
    "CompositeLossConfig",
    "ReplayBufferConfig",
    "MomentMatchingConfig",
    "load_config",
    "ModelSpec",
    "TrainState",
    "ReweightState",
    "Metrics",
    "make_reweight_state",
    "train",
    "train_from_config",
    "create_train_state",
    "make_train_step",
    "euler_from_period_return",
    "residuals_from_lagrangian",
    "Constraint",
    "linearize_model",
    "solve_steady_state",
    "verify_steady_state",
    "euler_equation_errors",
    "print_euler_errors",
    "stability_check",
    "simulated_moments",
    "print_moments",
    "market_clearing_errors",
    "check_solution",
    "print_solution_check",
    "SolutionCheck",
    "run_irf",
    "run_girf",
    "load_policy_from_checkpoint",
    "CheckpointMismatchError",
    "save_irf_csv",
    "print_irf_summary",
    "MLP",
    "LinearPlusMLP",
    "create_mlp",
    "create_linear_plus_mlp",
    *_LAZY_NETWORK_EXPORTS,
]
