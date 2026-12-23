"""Subprocess import-blocking tests for the core vs addons boundary.

Installs a ``sys.meta_path`` import blocker in a fresh Python interpreter so
any accidental import of an addon module raises ``ModuleNotFoundError`` at
runtime — proving that deleting any addon does not break importing the core
or running short ``disaster`` training.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"

ADDON_MODULES: tuple[str, ...] = (
    "deqn_jax.training.coverage",
    "deqn_jax.training.replay",
    "deqn_jax.training.moment_loss",
    "deqn_jax.training.composite_loss",
    "deqn_jax.optimizers.natural_gradient",
    "deqn_jax.optimizers.shampoo",
    "deqn_jax.optimizers.mao",
    "deqn_jax.optimizers.pcgrad",
    "deqn_jax.optimizers.lbfgs",
    "deqn_jax.optimizers.gauss_newton",
    "deqn_jax.networks.lstm",
    "deqn_jax.networks.transformer",
    "deqn_jax.networks.rss_net",
)


def _run_py(code: str) -> None:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{_SRC_ROOT}{os.pathsep}{existing}" if existing else str(_SRC_ROOT)
    )
    env["JAX_PLATFORMS"] = "cpu"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Subprocess failed (exit {proc.returncode}).\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def test_core_import_and_disaster_train_with_all_addons_blocked():
    """Blocking every addon module must not prevent core import or disaster training."""
    _run_py(
        f"""
import sys
from importlib.abc import MetaPathFinder

BLOCKED = {ADDON_MODULES!r}

class _AddonBlocker(MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if any(fullname == m or fullname.startswith(m + ".") for m in BLOCKED):
            raise ModuleNotFoundError(f"Blocked addon module: {{fullname}}")
        return None

sys.meta_path.insert(0, _AddonBlocker())

import jax.numpy as jnp
import deqn_jax
import deqn_jax.api as api
from deqn_jax.api import NetworkConfig, OptimizerConfig, TrainConfig, train_from_config

assert api.list_networks()

cfg = TrainConfig(
    model="disaster",
    fp64=True,
    episodes=1,
    batch_size=4,
    sim_batch=4,
    episode_length=2,
    mc_samples=1,
    initialize_each_episode=True,
    loss_type="mse",
    network=NetworkConfig(
        type="disaster_policy_net",
        hidden_sizes=(8,),
        input_scale_mode="ergodic_std",
        bk_pin=True,
        options={{"kf_names": ()}},
    ),
    optimizer=OptimizerConfig(name="adam", learning_rate=1e-4),
    n_minibatches_per_epoch=1,
    verbose=False,
)
params, history = train_from_config(cfg)
assert params is not None
assert jnp.isfinite(jnp.asarray(history["loss"][-1]))
leaked = [m for m in BLOCKED if m in sys.modules]
assert leaked == [], f"Addon modules leaked into sys.modules: {{leaked}}"
"""
    )


def test_composite_disaster_train_with_other_addons_blocked():
    """Composite loss must not pull in coverage, replay, moment_loss, or extra optimizers/nets."""
    other_addons = tuple(
        m for m in ADDON_MODULES if m != "deqn_jax.training.composite_loss"
    )
    _run_py(
        f"""
import sys
from importlib.abc import MetaPathFinder

BLOCKED = {other_addons!r}

class _AddonBlocker(MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if any(fullname == m or fullname.startswith(m + ".") for m in BLOCKED):
            raise ModuleNotFoundError(f"Blocked addon module: {{fullname}}")
        return None

sys.meta_path.insert(0, _AddonBlocker())

import jax.numpy as jnp
from deqn_jax.config import CompositeLossConfig, NetworkConfig, OptimizerConfig, TrainConfig
from deqn_jax.training.trainer import train_from_config

cfg = TrainConfig(
    model="disaster",
    fp64=True,
    episodes=1,
    batch_size=4,
    sim_batch=4,
    episode_length=2,
    mc_samples=1,
    initialize_each_episode=True,
    loss_type="composite",
    composite_loss=CompositeLossConfig(anchor_weight=0.0, jac_weight=0.0),
    network=NetworkConfig(
        type="disaster_policy_net",
        hidden_sizes=(8,),
        input_scale_mode="ergodic_std",
        bk_pin=True,
        options={{"kf_names": ()}},
    ),
    optimizer=OptimizerConfig(name="adam", learning_rate=1e-4),
    n_minibatches_per_epoch=1,
    verbose=False,
)
params, history = train_from_config(cfg)
assert params is not None
assert jnp.isfinite(jnp.asarray(history["loss"][-1]))
leaked = [m for m in BLOCKED if m in sys.modules]
assert leaked == [], f"Addon modules leaked into sys.modules: {{leaked}}"
"""
    )


def test_lazy_exports_still_resolve_when_unblocked():
    """Public re-exports on deqn_jax.api, optimizers, and networks stay intact."""
    _run_py(
        """
import deqn_jax.api as api
from deqn_jax.optimizers import (
    GaussNewton,
    MAOTransform,
    list_optimizers,
    ngd,
    shampoo,
)
from deqn_jax.networks import LSTMPolicy, TransformerPolicy

assert "ngd" in list_optimizers() and "shampoo" in list_optimizers()
assert all(x is not None for x in (GaussNewton, MAOTransform, ngd, shampoo, LSTMPolicy, TransformerPolicy))
for name in api.__all__:
    assert getattr(api, name) is not None, f"api.{name} failed to resolve"
"""
    )
