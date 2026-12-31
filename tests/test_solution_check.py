"""The solution check passes a known exact solution and fails a slightly wrong one."""

import shutil
import sys
from pathlib import Path

import jax.numpy as jnp
import pytest

from deqn_jax.evaluate.solution import (
    _return_gate,
    check_solution,
    trains_on_draws,
)
from deqn_jax.models.folder import load_exact_policy, load_model_file

# Brock-Mirman with log utility and full depreciation: savings rate alpha * beta exactly.
RETURNS = "Economy returns after a shift"
FOLDER = Path(__file__).parent / "data" / "model_folder"


@pytest.fixture(scope="module")
def bm():
    model, _ = load_model_file(FOLDER, "model_folder_test")
    return model, load_exact_policy(FOLDER)


def test_exact_solution_is_solved(bm):
    model, exact = bm
    check = check_solution(lambda s: exact(s, model.constants), model, exact)
    assert check.solved
    # The expectation is taken by quadrature, so the exact policy leaves rounding only.
    assert check.errors.mean() < 1e-6
    (returns,) = [g for g in check.gates if g.name == RETURNS]
    assert returns.passed is True


def test_two_percent_off_is_not_solved(bm):
    model, exact = bm
    check = check_solution(lambda s: 1.02 * exact(s, model.constants), model, exact)
    failed = {g.name for g in check.gates if g.passed is False}
    assert not check.solved
    assert failed == {
        "Average error, euler_k",
        "Worst 1% error, euler_k",
        "Matches the exact solution",
    }


def test_a_policy_that_settles_elsewhere_does_not_return(bm):
    """Saving 1.5 times too much converges, but to another capital stock."""
    model, exact = bm
    check = check_solution(lambda s: 1.5 * exact(s, model.constants), model)
    assert RETURNS in {g.name for g in check.gates if g.passed is False}


def test_nan_paths_do_not_count_as_returned(bm):
    model, exact = bm
    ss = model.steady_state_fn(model.constants)[0]

    def breaks_away_from_ss(s):
        far = jnp.abs(s - ss).max(-1, keepdims=True) > 1e-6
        return jnp.where(far, jnp.nan, exact(s, model.constants))

    gate = _return_gate(breaks_away_from_ss, model)
    assert gate.passed is False
    assert gate.value == "0%"


def test_return_is_reported_as_unchecked_without_a_steady_state(bm):
    model, exact = bm
    gate = _return_gate(
        lambda s: exact(s, model.constants), model._replace(steady_state_fn=None)
    )
    assert gate.passed is None
    assert gate.value == "not checked"


def test_region_is_asked_only_of_networks_trained_on_draws(bm):
    model, exact = bm
    # Draws so narrow that every simulated economy leaves them.
    ss = model.steady_state_fn(model.constants)[0]
    narrow = model._replace(init_state_fn=lambda key, n, c: jnp.tile(ss, (n, 1)))
    policy = lambda s: exact(s, model.constants)
    region = "Simulation stays where the network was trained"
    drawn = check_solution(policy, narrow)
    assert region in {g.name for g in drawn.gates if g.passed is False}
    on_paths = check_solution(policy, narrow, trained_on_draws=False)
    assert on_paths.solved
    assert region not in {g.name for g in on_paths.gates}


@pytest.mark.parametrize(
    "config, expected",
    [
        ({"initialize_each_episode": True, "episode_length": 1}, True),
        ({"initialize_each_episode": True, "episode_length": 50}, False),
        ({"episode_length": 100}, False),
        ({}, False),
    ],
)
def test_trains_on_draws(config, expected):
    assert trains_on_draws(config) is expected


@pytest.mark.slow
def test_model_folder_trains_and_verifies(tmp_path, monkeypatch):
    """`deqn-jax train <folder>` then `deqn-jax verify <folder>` solves the classic."""
    from deqn_jax.cli import main

    folder = tmp_path / "bm"
    shutil.copytree(FOLDER, folder)
    monkeypatch.setattr(sys, "argv", ["deqn-jax", "train", str(folder), "-q"])
    main()
    monkeypatch.setattr(sys, "argv", ["deqn-jax", "verify", str(folder)])
    with pytest.raises(SystemExit) as exit_:
        main()
    run = folder / "runs" / "01"
    assert exit_.value.code == 0
    assert (run / "model.py").read_text() == (FOLDER / "model.py").read_text()
    assert (run / "report.html").exists()
