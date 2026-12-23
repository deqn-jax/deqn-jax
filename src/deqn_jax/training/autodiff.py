"""Derive Euler and optional static residuals from scalar period returns."""

from typing import Callable, Iterable, Optional, Sequence

import jax.numpy as jnp

from deqn_jax.training.lagrangian import residuals_from_lagrangian


def euler_from_period_return(
    period_return_fn: Callable,
    step_fn: Callable,
    capital_idx: Optional[int] = None,
    exog_idx: Iterable[int] = (1,),
    n_shocks: int = 1,
    equation_name: Optional[str] = None,
    intratemporal_policy_idx: Iterable[int] = (),
    intratemporal_equation_names: Iterable[str] = (),
    *,
    capital_indices: Optional[Sequence[int]] = None,
    equation_names: Optional[Sequence[str]] = None,
) -> Callable:
    """Adapt period returns to residuals_from_lagrangian with raw Euler residuals.

    Pi(K, K_next, z, policy, constants) is scalar per agent. Single-agent mode
    uses capital_idx (default 0), equation_name (default "euler"); multi-agent
    mode uses capital_indices/equation_names and Pi(..., agent_index=i).
    exog_idx selects the z vector. capital_idx and capital_indices are exclusive.

    euler = -(dPi_t/dK_next + beta * dPi_next/dK), averaged over shocks by loss.
    step_fn rebuilds K_{t+2} at zero shock; next_policy is stop-gradient
    (semi-gradient training). Each endogenous next-state column must be
    shock-independent and enter only its owner's return. Multi-agent Euler
    derivatives use summed returns; optional -dPi/dpolicy[j] FOCs use agent 0
    only, holding K_next fixed. Use the Lagrangian helper for constraints,
    given prices or ratio-form Euler residuals.

    Returns batched equations_fn(state, policy, next_state, next_policy, constants).
    """
    exog_idx = tuple(exog_idx)
    intratemporal_policy_idx = tuple(intratemporal_policy_idx)
    intratemporal_equation_names = tuple(intratemporal_equation_names)

    if capital_indices is not None:
        if capital_idx is not None:
            raise ValueError(
                "Pass either 'capital_idx' (single-agent) or 'capital_indices' "
                "(multi-agent), not both."
            )
        capital_indices = tuple(int(i) for i in capital_indices)
        if equation_names is None:
            raise ValueError(
                "'equation_names' is required when 'capital_indices' is given "
                "(one equation key per agent)."
            )
        equation_names = tuple(equation_names)
        if len(equation_names) != len(capital_indices):
            raise ValueError(
                f"equation_names length ({len(equation_names)}) must equal "
                f"capital_indices length ({len(capital_indices)})"
            )
        is_multi_agent = True
    else:
        if capital_idx is None:
            capital_idx = 0
        if equation_name is None:
            equation_name = "euler"
        capital_indices = (int(capital_idx),)
        equation_names = (equation_name,)
        is_multi_agent = False

    if intratemporal_equation_names and len(intratemporal_equation_names) != len(
        intratemporal_policy_idx
    ):
        raise ValueError(
            f"intratemporal_equation_names length ({len(intratemporal_equation_names)}) "
            f"must equal intratemporal_policy_idx length "
            f"({len(intratemporal_policy_idx)})"
        )
    if not intratemporal_equation_names:
        intratemporal_equation_names = tuple(
            f"intratemporal_j{j}" for j in intratemporal_policy_idx
        )

    exog = jnp.asarray(exog_idx)

    def agent_objective(agents):

        def objective(state, x_next, policy, prices, constants):
            del prices
            z = jnp.take(state, exog)
            if not is_multi_agent:
                cap = capital_indices[0]
                return period_return_fn(state[cap], x_next[0], z, policy, constants)
            return sum(
                period_return_fn(
                    state[capital_indices[i]],
                    x_next[i],
                    z,
                    policy,
                    constants,
                    agent_index=i,
                )
                for i in agents
            )

        return objective

    common = dict(n_shocks=n_shocks, euler_form="raw", stop_next_policy_gradient=True)
    if not is_multi_agent:
        return residuals_from_lagrangian(
            agent_objective((0,)),
            step_fn,
            endogenous=capital_indices,
            euler_names=equation_names,
            static_controls=intratemporal_policy_idx,
            static_names=intratemporal_equation_names,
            **common,
        )

    eulers = residuals_from_lagrangian(
        agent_objective(range(len(capital_indices))),
        step_fn,
        endogenous=capital_indices,
        euler_names=equation_names,
        **common,
    )
    if not intratemporal_policy_idx:
        return eulers
    statics = residuals_from_lagrangian(
        agent_objective((0,)),
        step_fn,
        endogenous=capital_indices[:1],
        euler_names=("_agent0_euler",),
        static_controls=intratemporal_policy_idx,
        static_names=intratemporal_equation_names,
        **common,
    )

    def equations_fn(state, policy, next_state, next_policy, constants):
        out = eulers(state, policy, next_state, next_policy, constants)
        intra = statics(state, policy, next_state, next_policy, constants)
        out.update({n: intra[n] for n in intratemporal_equation_names})
        return out

    return equations_fn
