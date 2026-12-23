"""Pydantic training configuration and YAML/CLI merging.

Priority: --set overrides > non-None CLI arguments > YAML > defaults.
"""

from deqn_jax.config.coverage import CoverageConfig
from deqn_jax.config.io import (
    _infer_type,
    load_config,
)
from deqn_jax.config.loss import CompositeLossConfig, MomentMatchingConfig
from deqn_jax.config.network import NetworkConfig
from deqn_jax.config.optimizer import OptimizerConfig
from deqn_jax.config.replay import ReplayBufferConfig
from deqn_jax.config.train import TrainConfig

__all__ = [
    "OptimizerConfig",
    "CompositeLossConfig",
    "CoverageConfig",
    "MomentMatchingConfig",
    "ReplayBufferConfig",
    "NetworkConfig",
    "TrainConfig",
    "load_config",
    "_infer_type",
]
