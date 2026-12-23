"""Model-provided steady states or same-state equilibrium-residual fitting."""

from typing import Dict, Optional, Tuple

import jax.numpy as jnp
from jax import Array

from deqn_jax.training.warm_start import _lbfgs_minimize
from deqn_jax.types import ModelSpec


def solve_steady_state(
    model: ModelSpec,
    init_state: Optional[Array] = None,
    init_policy: Optional[Array] = None,
    max_iter: int = 1000,
    tol: float = 1e-8,
    verbose: bool = True,
    force_numerical: bool = False,
) -> Tuple[Array, Array]:
    """Delegate to steady_state_fn unless force_numerical; otherwise fit equations_fn(s,p,s,p).

    L-BFGS stops at summed squared residual < tol, or max_iter; returns (s,p)
    without checking convergence. Guesses default to state=1, policy=0.5.
    No step_fn fixed-point, bounds or shock-expectation check: small fitted
    residuals alone do not establish a steady state.
    """
    if model.steady_state_fn is not None and not force_numerical:
        ss_state, ss_policy = model.steady_state_fn(model.constants)
        if verbose:
            print("Using analytical steady state:")
            print(f"  State: {ss_state}")
            print(f"  Policy: {ss_policy}")
        return ss_state, ss_policy
    n_states = model.n_states
    n_policies = model.n_policies

    if init_state is None:
        init_state = jnp.ones(n_states)
    if init_policy is None:
        init_policy = jnp.ones(n_policies) * 0.5

    init_x = jnp.concatenate([init_state, init_policy])

    def residual_fn(x):
        state = x[:n_states][None, :]
        policy = x[n_states:][None, :]

        residuals = model.equations_fn(state, policy, state, policy, model.constants)

        total = 0.0
        for name, r in residuals.items():
            total = total + jnp.sum(r**2)
        return total

    # Keep memory_size explicit: warm-start tuning must not retune this solve.
    x, n_iters, final_residual = _lbfgs_minimize(
        residual_fn, init_x, max_iter=max_iter, tol=tol, memory_size=10
    )

    ss_state = x[:n_states]
    ss_policy = x[n_states:]

    if verbose:
        print(f"Steady state solved: residual={final_residual:.2e}, iters={n_iters}")
        print(f"  State: {ss_state}")
        print(f"  Policy: {ss_policy}")

    return ss_state, ss_policy


def verify_steady_state(
    model: ModelSpec,
    ss_state: Array,
    ss_policy: Array,
    tol: float = 1e-6,
) -> Dict[str, float]:
    """Return equations_fn(s,p,s,p) residuals; warn when any magnitude exceeds tol.

    Does not check step_fn or a shock expectation; not a steady-state certificate.
    """
    state = ss_state[None, :]
    policy = ss_policy[None, :]

    residuals = model.equations_fn(state, policy, state, policy, model.constants)

    result = {}
    all_ok = True
    for name, r in residuals.items():
        val = float(r[0])
        result[name] = val
        if abs(val) > tol:
            all_ok = False

    if not all_ok:
        print("WARNING: Some residuals exceed tolerance!")
        for name, val in result.items():
            status = "OK" if abs(val) < tol else "FAIL"
            print(f"  {name}: {val:.2e} [{status}]")

    return result
