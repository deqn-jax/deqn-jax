"""The disaster model's steady state sits on its own targets.

The Taylor-rule targets ``R_ss`` and ``y_ss`` are derived from the solved
steady state; hardcoded, they once put steady-state inflation at 1.0123
against ``pi_ss = 1.006``.
"""

import importlib
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
import pytest

from deqn_jax.models import load_model
from deqn_jax.models.disaster.steady_state import (
    _cache_key,
    _ss_cache,
    consistent_targets,
    steady_state,
)
from deqn_jax.models.disaster.variables import CONSTANTS, SPEC
from deqn_jax.training.state_init import calibrate_model

_ss_mod = importlib.import_module("deqn_jax.models.disaster.steady_state")


def _ss_inflation(model):
    _, policy = model.steady_state_fn(model.constants)
    return float(policy[SPEC.policy_names.index("pi")])


def test_shipped_targets_are_the_derived_ones():
    targets = consistent_targets(CONSTANTS)
    for name, value in targets.items():
        assert CONSTANTS[name] == pytest.approx(value, rel=1e-10), name


def test_steady_state_inflation_is_on_target():
    model = load_model("disaster")
    # 1e-6, not machine precision: the 1e-8 guards in the residuals' ratio
    # forms leave inflation ~2e-7 off the target.
    assert _ss_inflation(model) == pytest.approx(CONSTANTS["pi_ss"], abs=1e-6)


def test_targets_follow_a_changed_calibration():
    config = SimpleNamespace(constants={"beta": 0.9987}, verbose=False)
    model = calibrate_model(load_model("disaster"), config)
    assert model.constants["R_ss"] != CONSTANTS["R_ss"]
    assert _ss_inflation(model) == pytest.approx(CONSTANTS["pi_ss"], abs=1e-6)


def test_explicit_target_is_kept():
    config = SimpleNamespace(constants={"y_ss": 3.0308}, verbose=False)
    with pytest.warns(UserWarning, match="R_ss.*shipped"):
        model = calibrate_model(load_model("disaster"), config)
    assert model.constants["y_ss"] == 3.0308
    assert model.constants["R_ss"] == CONSTANTS["R_ss"]
    assert _ss_inflation(model) > CONSTANTS["pi_ss"] + 1e-3


def test_no_wage_dispersion_at_the_steady_state():
    """Wages grow with the trend: at the steady state the wage index and
    wage inflation coincide, as the price index and inflation do."""
    model = load_model("disaster")
    state, policy = model.steady_state_fn(model.constants)
    defs = model.definitions_fn(
        jnp.asarray(state), jnp.asarray(policy), model.constants
    )
    np.testing.assert_allclose(float(defs["wage_index_ratio"]), 1.0, atol=1e-6)
    np.testing.assert_allclose(float(defs["K_w_inner"]), 1.0, atol=1e-4)


def test_deflation_pi_ss_reaches_target():
    """Deflationary pi_ss=0.995 has T > R_lb with raw < R_lb and lands on
    the intended 0.995 branch (not the 1.032 high-inflation branch)."""
    config = SimpleNamespace(constants={"pi_ss": 0.995}, verbose=False)
    model = calibrate_model(load_model("disaster"), config)
    assert model.constants["R_ss"] == pytest.approx(0.982339020835, rel=1e-8)
    assert model.constants["y_ss"] == pytest.approx(3.024745567072, rel=1e-6)
    assert _ss_inflation(model) == pytest.approx(0.995, abs=1e-5)


@pytest.mark.parametrize(
    "overrides",
    [
        {"beta": 0.9987},
        {"pi_ss": 1.002, "rho_p": 0.5},
        {"pi_ss": 1.010, "R_lb": 0.5, "R_lb_sharpness": 1e6},
        {"rho_p": 0.0, "beta": 0.995},
        {"pi_ss": 0.995},
    ],
)
def test_targets_across_valid_calibrations(overrides):
    config = SimpleNamespace(constants=overrides, verbose=False)
    model = calibrate_model(load_model("disaster"), config)
    pi_target = model.constants["pi_ss"]
    assert _ss_inflation(model) == pytest.approx(pi_target, rel=2e-4)


def test_consistent_targets_reuses_module_cache():
    c = {**CONSTANTS, "beta": 0.9986}
    # Clear any prior entry for this calibration
    for k in list(_ss_cache):
        if dict(k[1]).get("beta") == 0.9986:
            del _ss_cache[k]

    targets = consistent_targets(c)
    full_c = {**c, **targets}
    assert _cache_key(full_c) in _ss_cache

    with patch.object(
        _ss_mod,
        "_solve_steady_state",
        side_effect=AssertionError("steady_state should reuse cached full solve"),
    ):
        state, policy = steady_state(full_c)
    assert float(policy[SPEC.policy_names.index("pi")]) == pytest.approx(
        c["pi_ss"], abs=1e-6
    )
    assert np.isfinite(np.asarray(state)).all()


@pytest.mark.parametrize(
    "name,bad_val",
    [
        ("pi_ss", float("nan")),
        ("pi_ss", float("inf")),
        ("mu_z_ss", float("nan")),
        ("beta", float("inf")),
        ("R_lb", float("nan")),
        ("R_lb_sharpness", float("inf")),
        ("rho_p", float("nan")),
        ("g_ss", float("nan")),
        ("pi_ss", 0.0),
        ("pi_ss", -1.0),
        ("mu_z_ss", 0.0),
        ("beta", 0.0),
        ("R_lb_sharpness", 0.0),
        ("R_lb_sharpness", -10.0),
        ("rho_p", -0.1),
        ("rho_p", 1.0),
        ("rho_p", 1.5),
    ],
)
def test_consistent_targets_rejects_invalid_inputs(name, bad_val):
    c = {**CONSTANTS, name: bad_val}
    with pytest.raises(ValueError, match=name):
        consistent_targets(c)


def test_consistent_targets_rejects_target_at_or_below_floor():
    T = CONSTANTS["pi_ss"] * CONSTANTS["mu_z_ss"] / CONSTANTS["beta"]
    for R_lb in (T, T + 0.01):
        with pytest.raises(ValueError, match="R_lb"):
            consistent_targets({**CONSTANTS, "R_lb": R_lb})


def test_consistent_targets_rejects_nonpositive_raw_rate():
    # T = 1.1 > R_lb = 1.0, but with sharpness = 1.0, raw = 1.1 + log(1 - exp(-0.1)) < 0
    pi_ss = 1.1 * CONSTANTS["beta"] / CONSTANTS["mu_z_ss"]
    c = {**CONSTANTS, "pi_ss": pi_ss, "R_lb": 1.0, "R_lb_sharpness": 1.0}
    with pytest.raises(ValueError, match="raw"):
        consistent_targets(c)


@pytest.mark.parametrize("bad_field", ["nan_fun", "nan_x", "inf_x", "high_resid"])
def test_solve_raises_and_does_not_cache_on_failure(bad_field):
    c = {**CONSTANTS, "beta": 0.9984123}
    key = _cache_key(c)
    _ss_cache.pop(key, None)

    valid_x = np.array([float(v) for v in steady_state(CONSTANTS)[1]])
    zeros = np.zeros(len(valid_x))
    if bad_field == "nan_fun":
        fake_sol = SimpleNamespace(
            x=valid_x,
            fun=np.array([np.nan] + [0.0] * (len(valid_x) - 1)),
            success=True,
            message="fake converged with nan fun",
        )
    elif bad_field == "nan_x":
        bad_x = valid_x.copy()
        bad_x[0] = np.nan
        fake_sol = SimpleNamespace(
            x=bad_x,
            fun=zeros,
            success=True,
            message="fake converged with nan x",
        )
    elif bad_field == "inf_x":
        bad_x = valid_x.copy()
        bad_x[0] = np.inf
        fake_sol = SimpleNamespace(
            x=bad_x,
            fun=zeros,
            success=True,
            message="fake converged with inf x",
        )
    else:
        fake_sol = SimpleNamespace(
            x=valid_x,
            fun=np.full(len(valid_x), 1e-3),
            success=True,
            message="fake converged with high resid",
        )

    with patch.object(_ss_mod, "root", return_value=fake_sol):
        with pytest.raises(RuntimeError, match="SS solver did not converge"):
            steady_state(c)

    assert key not in _ss_cache


def test_consistent_targets_rejects_wrong_branch_and_does_not_cache():
    c = {**CONSTANTS, "beta": 0.998321}
    base_state, base_policy = steady_state(CONSTANTS)
    base_state = np.asarray(base_state)
    base_policy = np.asarray(base_policy)
    wrong_policy = base_policy.copy()
    wrong_policy[SPEC.policy_names.index("pi")] = 1.032

    # Case 1: target solve lands on another branch
    with patch.object(
        _ss_mod, "_solve_steady_state", return_value=(base_state, wrong_policy)
    ):
        with pytest.raises(RuntimeError, match="another steady state"):
            consistent_targets(c)

    # Case 2: target solve succeeds, full-rule solve lands on another branch
    calls = {"n": 0}
    good_policy = base_policy.copy()
    good_policy[SPEC.policy_names.index("pi")] = c["pi_ss"]

    def fake_solve(cfg):
        calls["n"] += 1
        if calls["n"] == 1:
            return base_state, good_policy
        return base_state, wrong_policy

    before_keys = set(_ss_cache.keys())
    with patch.object(_ss_mod, "_solve_steady_state", side_effect=fake_solve):
        with pytest.raises(RuntimeError, match="another steady state"):
            consistent_targets(c)
    assert set(_ss_cache.keys()) == before_keys


def test_one_target_override_warns_about_the_other():
    cfg_y = SimpleNamespace(constants={"y_ss": 3.0308}, verbose=False)
    with pytest.warns(UserWarning, match=r"R_ss.*shipped"):
        m_y = calibrate_model(load_model("disaster"), cfg_y)
    assert m_y.constants["y_ss"] == 3.0308
    assert m_y.constants["R_ss"] == CONSTANTS["R_ss"]

    cfg_r = SimpleNamespace(constants={"R_ss": 1.012}, verbose=False)
    with pytest.warns(UserWarning, match=r"y_ss.*shipped"):
        m_r = calibrate_model(load_model("disaster"), cfg_r)
    assert m_r.constants["R_ss"] == 1.012
    assert m_r.constants["y_ss"] == CONSTANTS["y_ss"]


def test_both_or_neither_target_override_does_not_warn():
    for overrides in (
        {},
        {"beta": 0.9987},
        {"R_ss": 1.012, "y_ss": 3.02},
    ):
        cfg = SimpleNamespace(constants=overrides, verbose=False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            calibrate_model(load_model("disaster"), cfg)
        target_warns = [w for w in caught if issubclass(w.category, UserWarning)]
        assert not target_warns, f"Unexpected warning for {overrides}: {target_warns}"
