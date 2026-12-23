"""Tests for unified runtime precision (fp64) and lazy model loading."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"


def _run_py(code: str, extra_env: dict[str, str] | None = None) -> None:
    """Run ``code`` in a fresh Python interpreter pointing at this tree's ``src``."""
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{_SRC_ROOT}{os.pathsep}{existing}" if existing else str(_SRC_ROOT)
    )
    env.setdefault("JAX_PLATFORMS", "cpu")
    if extra_env:
        env.update(extra_env)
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


def test_import_api_is_lazy_no_models_loaded():
    _run_py(
        """
import sys
import deqn_jax.api as api
from deqn_jax.models import _BUILTIN_MODELS

loaded = [
    m for m in sys.modules
    if any(
        m == f"deqn_jax.models.{name}" or m.startswith(f"deqn_jax.models.{name}.")
        for name in _BUILTIN_MODELS
    )
]
assert loaded == [], f"deqn_jax.api eagerly imported model subpackages: {loaded}"
"""
    )


def test_models_have_no_float32_import_bounds():
    _run_py(
        """
import jax
import numpy as np
from deqn_jax.api import list_models, load_model

assert jax.config.read("jax_enable_x64") is False
for name, _desc in list_models():
    spec = load_model(name)
    for field_name, arr in (
        ("policy_lower", spec.policy_lower),
        ("policy_upper", spec.policy_upper),
    ):
        if arr is None:
            continue
        assert isinstance(arr, np.ndarray), (
            f"{name}.{field_name} is {type(arr).__name__}, expected numpy.ndarray"
        )
        assert arr.dtype == np.float64, (
            f"{name}.{field_name} has dtype {arr.dtype}, expected float64"
        )
"""
    )


def test_api_import_before_fp64_disaster_train():
    _run_py(
        """
import jax
import jax.numpy as jnp
from deqn_jax.api import (
    NetworkConfig,
    OptimizerConfig,
    TrainConfig,
    load_model,
    train_from_config,
)

assert jax.config.read("jax_enable_x64") is False

cfg = TrainConfig(
    model="disaster",
    fp64=True,
    episodes=1,
    batch_size=4,
    sim_batch=4,
    episode_length=2,
    mc_samples=1,
    initialize_each_episode=True,
    network=NetworkConfig(
        type="disaster_policy_net",
        hidden_sizes=(8,),
        bk_pin=True,
    ),
    optimizer=OptimizerConfig(name="adam", learning_rate=1e-4),
    verbose=False,
    n_minibatches_per_epoch=1,
)
params, history = train_from_config(cfg)
assert jax.config.read("jax_enable_x64") is True

model = load_model("disaster")
ss_state, ss_policy = model.steady_state_fn(model.constants)
assert ss_state.dtype == jnp.float64
assert ss_policy.dtype == jnp.float64

array_leaves = [
    leaf
    for leaf in jax.tree.leaves(params)
    if hasattr(leaf, "dtype") and jnp.issubdtype(leaf.dtype, jnp.floating)
]
assert array_leaves and all(leaf.dtype == jnp.float64 for leaf in array_leaves)
assert jnp.isfinite(jnp.asarray(history["loss"][-1]))
"""
    )


def test_validate_train_config_has_no_x64_side_effect():
    _run_py(
        """
import jax
from deqn_jax.config import TrainConfig
from deqn_jax.training.validate import (_validate_train_config)

assert jax.config.read("jax_enable_x64") is False
_validate_train_config(TrainConfig(fp64=True))
assert jax.config.read("jax_enable_x64") is False
"""
    )


def test_single_x64_switch_in_src():
    hits: list[Path] = []
    for path in sorted((_SRC_ROOT / "deqn_jax").rglob("*.py")):
        text = path.read_text()
        if "jax_enable_x64" in text and ".update(" in text:
            hits.append(path.relative_to(_REPO_ROOT))
    assert hits == [Path("src/deqn_jax/runtime.py")], (
        f"Expected jax_enable_x64 updates only in src/deqn_jax/runtime.py, found: {hits}"
    )


def test_verify_enables_fp64_before_loading_folder_model(tmp_path: Path):
    folder = tmp_path / "fp64_probe_model"
    folder.mkdir()
    (folder / "train.yaml").write_text("fp64: true\n")
    (folder / "model.py").write_text(
        '''"""Temp folder model that requires x64 at import time."""

import jax
import jax.numpy as jnp
import numpy as np

from deqn_jax.api import ModelSpec

assert jax.config.read("jax_enable_x64") is True, (
    "x64 must be enabled before importing model.py"
)


def _eq(state, policy, next_state, next_policy, c):
    s_star = c["alpha"] * c["beta"]
    return {"euler": policy[:, 0] - s_star}


def _step(state, policy, shock, c):
    y = state[:, 0] ** c["alpha"]
    return (policy[:, 0] * y)[:, None]


def _ss(c):
    s = c["alpha"] * c["beta"]
    k = s ** (1.0 / (1.0 - c["alpha"]))
    return jnp.array([k]), jnp.array([s])


def _init(key, batch_size, c):
    k_ss = _ss(c)[0][0]
    return k_ss * jax.random.uniform(key, (batch_size, 1), minval=0.8, maxval=1.2)


MODEL = ModelSpec(
    name="fp64_probe_model",
    n_states=1,
    n_policies=1,
    n_shocks=0,
    state_names=("k",),
    policy_names=("s",),
    equation_names=("euler",),
    constants={"alpha": 0.36, "beta": 0.96},
    equations_fn=_eq,
    step_fn=_step,
    steady_state_fn=_ss,
    init_state_fn=_init,
    policy_lower=np.array([0.0], dtype=np.float64),
    policy_upper=np.array([1.0], dtype=np.float64),
)
'''
    )
    (folder / "exact.py").write_text(
        """import jax.numpy as jnp


def exact_policy(state, constants):
    return jnp.full((state.shape[0], 1), constants["alpha"] * constants["beta"])
"""
    )

    _run_py(
        f"""
from deqn_jax.cli.verify import _verify_exact

try:
    _verify_exact({str(folder)!r})
except SystemExit as exc:
    assert exc.code == 0, f"Unexpected exit code: {{exc.code}}"
else:
    raise AssertionError("_verify_exact should exit cleanly")
"""
    )


def test_resolve_runtime_sources(tmp_path: Path):
    yaml_true = tmp_path / "true.yaml"
    yaml_false = tmp_path / "false.yaml"
    yaml_true.write_text("fp64: true\n")
    yaml_false.write_text("fp64: false\n")

    _run_py(
        f"""
import jax
import jax.numpy as jnp
from deqn_jax.config import TrainConfig
from deqn_jax.runtime import fp64_from_yaml, resolve_runtime

assert fp64_from_yaml({str(yaml_true)!r}) is True
assert fp64_from_yaml({str(yaml_false)!r}) is False
assert fp64_from_yaml({str(tmp_path / "missing.yaml")!r}) is False

r_false = resolve_runtime(config_path={str(yaml_false)!r})
assert r_false.fp64 is False and r_false.dtype == jnp.float32
assert jax.config.read("jax_enable_x64") is False

r_override = resolve_runtime(TrainConfig(fp64=True), fp64=False)
assert r_override.fp64 is False and r_override.dtype == jnp.float32

r_dict = resolve_runtime({{"fp64": True}})
assert r_dict.fp64 is True and r_dict.dtype == jnp.float64
assert jax.config.read("jax_enable_x64") is True

r_sticky = resolve_runtime(fp64=False)
assert r_sticky.fp64 is True and r_sticky.dtype == jnp.float64
"""
    )


def test_cli_train_set_fp64_yes_enables_x64_before_folder_model_import(tmp_path: Path):
    folder = tmp_path / "fp64_set_yes_model"
    folder.mkdir()
    (folder / "train.yaml").write_text(
        "fp64: false\nepisodes: 1\nbatch_size: 4\nepisode_length: 2\n"
        "mc_samples: 1\nverbose: false\n"
        "network:\n  type: mlp\n  hidden_sizes: [8]\n"
    )
    (folder / "model.py").write_text(
        '''"""Temp folder model that asserts x64 is enabled at import time."""

import jax
import jax.numpy as jnp
import numpy as np

from deqn_jax.api import ModelSpec

assert jax.config.read("jax_enable_x64") is True, (
    "x64 must be enabled before importing model.py"
)


def _eq(state, policy, next_state, next_policy, c):
    s_star = c["alpha"] * c["beta"]
    return {"euler": policy[:, 0] - s_star}


def _step(state, policy, shock, c):
    y = state[:, 0] ** c["alpha"]
    return (policy[:, 0] * y)[:, None]


def _ss(c):
    s = c["alpha"] * c["beta"]
    k = s ** (1.0 / (1.0 - c["alpha"]))
    return jnp.array([k]), jnp.array([s])


def _init(key, batch_size, c):
    k_ss = _ss(c)[0][0]
    return k_ss * jax.random.uniform(key, (batch_size, 1), minval=0.8, maxval=1.2)


MODEL = ModelSpec(
    name="fp64_set_yes_model",
    n_states=1,
    n_policies=1,
    n_shocks=0,
    state_names=("k",),
    policy_names=("s",),
    equation_names=("euler",),
    constants={"alpha": 0.36, "beta": 0.96},
    equations_fn=_eq,
    step_fn=_step,
    steady_state_fn=_ss,
    init_state_fn=_init,
    policy_lower=np.array([0.0], dtype=np.float64),
    policy_upper=np.array([1.0], dtype=np.float64),
)
'''
    )

    for spelling in ("yes", "YES", "True", "true"):
        _run_py(
            f"""
import sys
import jax
from deqn_jax.cli import main

assert jax.config.read("jax_enable_x64") is False
sys.argv = ["deqn-jax", "train", {str(folder)!r}, "--set", "fp64={spelling}", "-n", "1", "-q"]
main()
assert jax.config.read("jax_enable_x64") is True
""",
            extra_env={"JAX_ENABLE_X64": "0"},
        )

    _run_py(
        """
from deqn_jax.runtime import fp64_from_overrides

assert fp64_from_overrides(None) is None
assert fp64_from_overrides(["episodes=10"]) is None
assert fp64_from_overrides(["fp64=yes"]) is True
assert fp64_from_overrides(["fp64=YES"]) is True
assert fp64_from_overrides(["fp64=true"]) is True
assert fp64_from_overrides(["fp64=True"]) is True
assert fp64_from_overrides(["fp64=true", "fp64=no"]) is False
assert fp64_from_overrides(["fp64=false", "fp64=yes"]) is True
"""
    )
