"""A fixed exam for a trained policy, printed as SOLVED or NOT SOLVED.

It simulates one economy for 10,000 periods and asks:

- does the simulation stay finite?
- are the equation errors small, on average and in the worst 1% of periods?
- does the economy stay where the network was trained? (Only for networks trained on
  fresh random states; the others are trained along the economy's own path.)
- pushed away from the steady state and left without shocks, does it come back?
- does the policy match the exact solution, when one is known?

The error at a visited state is averaged over tomorrow's possible shocks. Small errors
alone are not enough: an economy can satisfy its equations at every step and still
drift away for good, which is what the fourth question catches.

SOLVED means that these questions were passed, not that the solution is proved correct.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable, List, Optional

import jax
import jax.numpy as jnp
import numpy as np

from deqn_jax.evaluate.diagnostics import euler_equation_errors
from deqn_jax.evaluate.simulate import reject_sequence_policy
from deqn_jax.training.shocks import has_discrete_chain

MEAN_ERROR_MAX = 1e-3  # mean |error| of each equation on the simulated path
WORST_ERROR_MAX = 1e-2  # 99th percentile of |error|
OUTSIDE_SHARE_MAX = 0.01  # share of simulated periods outside the training region
EXACT_GAP_MAX = 1e-2  # largest relative gap to a known exact policy
NOT_RETURNED_MAX = 0.01  # share of shifted economies that do not come back
RETURN_STARTS = 256
RETURN_DISTANCES = (0.5, 2.0)  # size of the shift, in ergodic standard deviations
RETURN_PERIODS = 1_000
N_PERIODS = 10_000
SEED = 123


@dataclass
class Gate:
    name: str
    passed: Optional[bool]  # None: reported, not gated
    value: str
    meaning: str


@dataclass
class SolutionCheck:
    solved: bool
    gates: List[Gate]
    equation_names: List[str]
    state_names: List[str]
    policy_names: List[str]
    errors: np.ndarray = field(repr=False)  # |residual|, [T, n_equations]
    states: np.ndarray = field(repr=False)  # [T, n_states]
    policies: np.ndarray = field(
        repr=False
    )  # network policy on the path, [T, n_policies]
    exact: Optional[np.ndarray] = field(default=None, repr=False)
    region: Optional[tuple] = field(default=None, repr=False)  # (low, high) per state

    def summary(self) -> dict:
        return {"solved": self.solved, "gates": [asdict(g) for g in self.gates]}


def _pct(x: float) -> str:
    return f"{100 * x:.3g}%"


def trains_on_draws(config: dict) -> bool:
    """Whether a run trains on fresh ``init_state_fn`` states only, never on paths."""
    return bool(config.get("initialize_each_episode")) and (
        config.get("episode_length") == 1
    )


def training_region(model, n: int = 20_000):
    """Per-state (low, high) of the model's training draws, or None."""
    if model.init_state_fn is None:
        return None
    draws = np.asarray(model.init_state_fn(jax.random.PRNGKey(0), n, model.constants))
    return draws.min(axis=0), draws.max(axis=0)


def _return_gate(policy_net: Callable, model) -> Gate:
    """Shift economies away from the steady state and count those that come back.

    Uses the training term's definition (``composite_loss.return_excess``). Reported
    as not checked where the model gives no distance to measure.
    """
    from deqn_jax.training.composite_loss import draw_return_probes, return_excess
    from deqn_jax.training.episode import RolloutBound
    from deqn_jax.training.linearize import linearize_model, linearized_ergodic_moments

    def gate(passed, value, meaning):
        return Gate("Economy returns after a shift", passed, value, meaning)

    if model.steady_state_fn is None or has_discrete_chain(model):
        return gate(
            None,
            "not checked",
            "Needs a steady state and continuous (Gaussian) shocks.",
        )
    try:
        P, Q = linearize_model(model, verbose=False)
        _, cov = linearized_ergodic_moments(model, P, Q, verbose=False)
    except (ValueError, RuntimeError) as err:
        return gate(None, "not checked", f"The model could not be linearized: {err}")
    std = jnp.sqrt(jnp.maximum(jnp.diag(cov), 0.0))
    if not bool(jnp.any(std > 0)):
        return gate(None, "not checked", "No shocks move this economy.")

    center = jnp.asarray(model.steady_state_fn(model.constants)[0])
    metric = RolloutBound(RETURN_DISTANCES[1], center, std)
    chol = jnp.linalg.cholesky(cov + 1e-8 * jnp.eye(cov.shape[0]))
    starts = draw_return_probes(
        jax.random.PRNGKey(SEED), metric, chol, RETURN_STARTS, RETURN_DISTANCES
    )
    excess = return_excess(
        model, lambda s: policy_net(s[None, :])[0], metric, starts, RETURN_PERIODS
    )
    lost = 1.0 - float(jnp.mean(excess == 0))  # NaN counts as lost
    return gate(
        lost <= NOT_RETURNED_MAX,
        _pct(1.0 - lost),
        f"Share of {RETURN_STARTS} economies, started {RETURN_DISTANCES[0]:g} to "
        f"{RETURN_DISTANCES[1]:g} standard deviations from the steady state, that are "
        f"back near it after {RETURN_PERIODS:,} periods without shocks; at least "
        f"{_pct(1 - NOT_RETURNED_MAX)}.",
    )


def check_solution(
    policy_net: Callable,
    model,
    exact_policy: Optional[Callable] = None,
    n_quadrature_points: Optional[int] = None,
    trained_on_draws: bool = True,
) -> SolutionCheck:
    """Run the gates on ``policy_net`` (batched state -> policy).

    Pass ``trained_on_draws=False`` for a network trained on simulated paths: it has
    seen states outside the model's initial draws, so leaving them is no failure.
    """
    reject_sequence_policy(policy_net, "check_solution")
    diag = euler_equation_errors(
        policy_net,
        model,
        n_periods=N_PERIODS,
        seed=SEED,
        n_quadrature_points=n_quadrature_points,
        conditional_expectation=True,
    )
    errors = np.abs(np.asarray(diag["residuals"], dtype=float))
    states = np.asarray(diag["states"], dtype=float)
    policies = np.asarray(policy_net(jnp.asarray(states)), dtype=float)
    names = list(diag["equation_names"])
    finite = bool(np.isfinite(errors).all() and np.isfinite(states).all())
    gates = [
        Gate(
            "Simulation stays finite",
            finite,
            "yes" if finite else "no",
            f"{N_PERIODS:,} simulated periods produce no NaN or infinite values.",
        )
    ]
    region = training_region(model) if trained_on_draws else None
    exact = None
    if finite:
        mean, worst = errors.mean(axis=0), np.quantile(errors, 0.99, axis=0)
        for i, eq in enumerate(names):
            gates.append(
                Gate(
                    f"Average error, {eq}",
                    bool(mean[i] <= MEAN_ERROR_MAX),
                    f"{mean[i]:.2e}",
                    f"Mean |error|; at most {MEAN_ERROR_MAX:g}.",
                )
            )
            gates.append(
                Gate(
                    f"Worst 1% error, {eq}",
                    bool(worst[i] <= WORST_ERROR_MAX),
                    f"{worst[i]:.2e}",
                    f"99th percentile of |error|; at most {WORST_ERROR_MAX:g}.",
                )
            )
        if region is not None:
            low, high = region
            tol = 1e-6 * np.maximum(high - low, 1e-12)
            share = float(
                ((states < low - tol) | (states > high + tol)).any(axis=1).mean()
            )
            gates.append(
                Gate(
                    "Simulation stays where the network was trained",
                    share <= OUTSIDE_SHARE_MAX,
                    _pct(share),
                    f"Share of periods with a state outside the training draws; at most "
                    f"{_pct(OUTSIDE_SHARE_MAX)}. Outside, the network extrapolates.",
                )
            )
        gates.append(_return_gate(policy_net, model))
        if exact_policy is not None:
            exact = np.asarray(
                exact_policy(jnp.asarray(states), model.constants), dtype=float
            )
            gap = float(
                (np.abs(policies - exact) / np.maximum(np.abs(exact), 1e-8)).max()
            )
            gates.append(
                Gate(
                    "Matches the exact solution",
                    gap <= EXACT_GAP_MAX,
                    _pct(gap),
                    f"Largest relative gap to the known solution on the path; at most "
                    f"{_pct(EXACT_GAP_MAX)}.",
                )
            )
        if model.steady_state_fn is not None:
            ss_state, ss_policy = model.steady_state_fn(model.constants)
            at_ss = np.asarray(policy_net(jnp.asarray(ss_state)[None, :]), dtype=float)[
                0
            ]
            ss_policy = np.asarray(ss_policy, dtype=float)
            gap = float(
                np.max(np.abs(at_ss - ss_policy) / np.maximum(np.abs(ss_policy), 1e-8))
            )
            gates.append(
                Gate(
                    "Policy at the steady state",
                    None,
                    _pct(gap),
                    "Gap between the network at the steady state and the steady-state policy; "
                    "with shocks they may differ a little (precaution), so not gated.",
                )
            )
    return SolutionCheck(
        solved=all(g.passed for g in gates if g.passed is not None),
        gates=gates,
        equation_names=names,
        state_names=list(model.state_names),
        policy_names=list(model.policy_names),
        errors=errors,
        states=states,
        policies=policies,
        exact=exact,
        region=region,
    )


def print_solution_check(check: SolutionCheck) -> None:
    print(f"\n{'SOLVED' if check.solved else 'NOT SOLVED'}\n")
    for g in check.gates:
        mark = {True: "pass", False: "FAIL", None: "info"}[g.passed]
        print(f"  {mark:4}  {g.name}: {g.value}")
