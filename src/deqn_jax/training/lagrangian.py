"""Batched equilibrium residuals from a scalar period Lagrangian via jax.grad."""

from typing import Callable, Dict, NamedTuple, Optional, Sequence, Union

import jax
import jax.numpy as jnp
from jax import Array

EULER_FORMS = ("ratio", "raw")


class Constraint(NamedTuple):
    """Named equality fn=0 or inequality fn>=0; multiplier is a policy column.

    For maximization, L includes +mu*g; FB(mu, g) enforces nonnegative mu.
    """

    name: str
    fn: Callable
    multiplier: int


def _check_names(names: Sequence[str], n: int, what: str) -> tuple:
    names = tuple(names)
    if len(names) != n:
        raise ValueError(f"{what}: {len(names)} names for {n} entries")
    return names


def _discount_fn(discount: Union[str, float, Callable]) -> Callable:
    """Adapt a constants key, scalar or callable to beta(state, constants)."""
    if callable(discount):
        return discount
    if isinstance(discount, str):
        return lambda state, constants: constants[discount]
    return lambda state, constants: discount


def residuals_from_lagrangian(
    objective: Callable,
    step_fn: Callable,
    endogenous: Sequence[int],
    euler_names: Sequence[str],
    *,
    n_shocks: int,
    prices_fn: Optional[Callable] = None,
    static_controls: Sequence[int] = (),
    static_names: Sequence[str] = (),
    equalities: Sequence[Constraint] = (),
    inequalities: Sequence[Constraint] = (),
    discount: Union[str, float, Callable] = "beta",
    euler_form: str = "ratio",
    stop_next_policy_gradient: bool = False,
) -> Callable:
    """Build batched equations_fn(state, policy, next_state, next_policy, constants).

    Per-sample objective and constraints take (state, x_next, policy, prices,
    constants); x_next selects endogenous state columns. step_fn is batched
    and rebuilds x_{t+2} at zero shock. Endogenous next states must be
    shock-independent. prices_fn supplies given prices/aggregates, held fixed
    inside partial derivatives: summed objectives yield individual FOCs only
    when each control/state enters its owner's terms; cross-agent effects
    must pass through given prices, or this becomes a planner's derivative.

    L = F + sum(lambda*h) + sum(mu*g), for h=0 and g>=0.
    Raw Euler: -(dL_t/dx_next + beta_t * dL_{t+1}/dx).
    Ratio Euler divides by A=-d(F+lambda*h)/dx_next, which must be positive
    on training support: 1-(inequality marginal + beta*E[dL_next/dx])/A.
    The denominator is period-t only, so per-shock averaging estimates Eulers.
    Static residuals are -dL/dpolicy[c], holding x_next fixed; remaining
    residuals are h and Fischer-Burmeister FB(mu,g), in that order.

    discount is a constants key, number or callable at t; a callable may read
    exogenous states, not endogenous ones (future discount derivatives are
    omitted). stop_next_policy_gradient freezes next_policy for semi-gradient
    training; values are unchanged. Default names are foc_p{c} for static FOCs.
    """
    endogenous = tuple(int(j) for j in endogenous)
    if len(set(endogenous)) != len(endogenous):
        raise ValueError(f"endogenous state columns repeat: {endogenous}")
    euler_names = _check_names(euler_names, len(endogenous), "euler_names")
    static_controls = tuple(int(c) for c in static_controls)
    if not static_names:
        static_names = tuple(f"foc_p{c}" for c in static_controls)
    static_names = _check_names(static_names, len(static_controls), "static_names")
    equalities = tuple(equalities)
    inequalities = tuple(inequalities)
    multipliers = {c.multiplier for c in equalities + inequalities}
    if multipliers & set(static_controls):
        raise ValueError("a multiplier column is also listed as a static control")
    names = (
        euler_names + static_names + tuple(c.name for c in equalities + inequalities)
    )
    if len(set(names)) != len(names):
        raise ValueError(f"equation names repeat: {names}")
    if euler_form not in EULER_FORMS:
        raise ValueError(f"euler_form must be one of {EULER_FORMS}, got {euler_form!r}")
    # Local import avoids the models -> Lagrangian -> models cycle.
    from deqn_jax.models._complementarity import fischer_burmeister

    beta_of = _discount_fn(discount)
    endo_idx = jnp.asarray(endogenous)

    def equations_fn(
        state: Array,
        policy: Array,
        next_state: Array,
        next_policy: Array,
        constants: Dict,
    ) -> Dict[str, Array]:
        def terms(constraints, s, xn, p, pr):
            return sum(
                p[k.multiplier] * k.fn(s, xn, p, pr, constants) for k in constraints
            )

        def cost_part(s, xn, p, pr):  # F + lambda.h, which sets the ratio scale
            f = objective(s, xn, p, pr, constants)
            return f + terms(equalities, s, xn, p, pr) if equalities else f

        def lagrangian(s, xn, p, pr):
            f = cost_part(s, xn, p, pr)
            return f + terms(inequalities, s, xn, p, pr) if inequalities else f

        def prices(s, p):
            if prices_fn is None:
                return None
            return jax.vmap(lambda si, pi: prices_fn(si, pi, constants))(s, p)

        def grad(fn, argnum, *args):  # args = (state, x_next, policy, prices)
            return jax.vmap(jax.grad(fn, argnums=argnum))(*args)

        if stop_next_policy_gradient:
            next_policy = jax.lax.stop_gradient(next_policy)
        zero_shock = jnp.zeros((state.shape[0], n_shocks))
        next_next_state = step_fn(next_state, next_policy, zero_shock, constants)
        x_tp1 = jnp.take(next_state, endo_idx, axis=1)
        x_tp2 = jnp.take(next_next_state, endo_idx, axis=1)
        now = (state, x_tp1, policy, prices(state, policy))
        nxt = (next_state, x_tp2, next_policy, prices(next_state, next_policy))

        # Partial dL_t/dx_next and dL_{t+1}/dx, not total policy derivatives.
        dL_now = grad(lagrangian, 1, *now)
        dL_next = grad(lagrangian, 0, *nxt)
        dL_next = jnp.take(dL_next, endo_idx, axis=1)
        if callable(discount):
            beta = jax.vmap(lambda s: beta_of(s, constants))(state)[:, None]
        else:
            beta = beta_of(state, constants)

        raw = -(dL_now + beta * dL_next)
        if euler_form == "ratio":
            d_cost = grad(cost_part, 1, *now) if inequalities else dL_now
            raw = raw / -d_cost
        out: Dict[str, Array] = {name: raw[:, i] for i, name in enumerate(euler_names)}

        if static_controls:
            dL_dp = grad(lagrangian, 2, *now)
            for c, name in zip(static_controls, static_names):
                out[name] = -dL_dp[:, c]

        for is_ineq, constraints in ((False, equalities), (True, inequalities)):
            for k in constraints:
                val = jax.vmap(lambda *a, k=k: k.fn(*a, constants))(*now)
                if is_ineq:
                    val = fischer_burmeister(policy[:, k.multiplier], val)
                out[k.name] = val
        return out

    return equations_fn
