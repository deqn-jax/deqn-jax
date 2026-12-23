"""Steady state computation for Disaster (NK-DSGE) model."""

import math
from typing import Callable, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from scipy.optimize import root

from deqn_jax.models.disaster.equations import Gamma, equations, solve_omega_bar
from deqn_jax.models.disaster.variables import (
    OMEGA_BAR_SS,
    SPEC,
    STEADY_STATE,
)


def _build_ss_state(x: Array, constants: Dict) -> Array:
    """Construct the SS state vector from the 11 policy variables.

    s (marginal cost) and L (leverage) are computed analytically and
    omega_bar (default threshold) by ``solve_omega_bar``; K_p, K_w are
    direct policy outputs. Shared by the
    deterministic and the risky SS solvers — both evaluate the same
    zero-shock accounting identities at a candidate policy vector.
    """
    c = constants
    lambda_z, i, pi, cc, w_tilda, h, F_w, F_p, q, K_p, K_w = x
    mu_z = c["mu_z_ss"]
    k = i / (1.0 - (1.0 - c["delta"]) / mu_z)

    # Marginal cost (analytical, satisfies eq10 exactly). At SS: eps = 1.0
    s = (mu_z * h / k) ** c["alpha"] * w_tilda / (1 - c["alpha"])

    # R_k does NOT depend on omega_bar
    r_k = c["alpha"] * (mu_z * h / k) ** (1 - c["alpha"]) * s
    R_k = ((1 - c["tau_k"]) * r_k + (1 - c["delta"]) * q) / q * pi + c["tau_k"] * c[
        "delta"
    ]

    # At SS: R_lag = R, L_lag = L, but L is unknown.
    # We need y_gdp for the Taylor rule, and y_gdp needs c which needs
    # omega_bar. But at SS the bond Euler pins R directly (lambda_z is
    # constant): R = pi * mu_z / beta.
    R = pi * mu_z / c["beta"]

    # omega_bar from the bank participation constraint (projected Newton,
    # solve_omega_bar). At SS: L_lag = L, R_lag = R, so target = (L-1)/(L*R_k/R).
    # L itself depends on omega_bar (L = q*k/n, n depends on omega_bar), so
    # bootstrap the target from OMEGA_BAR_SS and solve once.
    omega_bar_init = jnp.array(OMEGA_BAR_SS)
    Gamma_val_init = Gamma(omega_bar_init, c["sigma_omega"])
    n_init = (c["gamma_e"] / (pi * mu_z)) * (1.0 - Gamma_val_init) * R_k * q * k + c[
        "w_e"
    ]
    L_init = q * k / (n_init + 1e-8)
    target = (L_init - 1.0) / (L_init * R_k / R + 1e-10)
    omega_bar = solve_omega_bar(target, c["sigma_omega"], c["mu_mon"])

    # Now recompute with solved omega_bar
    Gamma_val = Gamma(omega_bar, c["sigma_omega"])
    n = (c["gamma_e"] / (pi * mu_z)) * (1.0 - Gamma_val) * R_k * q * k + c["w_e"]
    L = q * k / (n + 1e-8)

    return jnp.array([pi, k, cc, q, i, R, w_tilda, L, 1.0, 1.0, c["g_ss"], mu_z, 0.0])


def _resid_tol() -> float:
    """Residual infinity-norm tolerance matching the active JAX precision."""
    return 1e-9 if jax.config.read("jax_enable_x64") else 2e-6


def _pi_rtol() -> float:
    """Relative inflation-target tolerance matching the active JAX precision."""
    return 2e-4 if jax.config.read("jax_enable_x64") else 1e-3


def _solve(
    resid_fn: Callable[[Array], Array],
    x0: np.ndarray,
    constants: Dict,
    tol: float,
    label: str,
    resid_tol: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run scipy ``root`` on a JAX residual with its analytic Jacobian.

    Args:
        resid_fn: JAX residual of the 11 policy unknowns.
        x0: Initial guess for the 11 policies.
        constants: Calibration, used to rebuild the SS state at the solution.
        tol: ``root`` tolerance.
        label: Prefix for error messages.
        resid_tol: Maximum acceptable infinity norm of residuals. Defaults to
            ``1e-9`` under fp64 and ``2e-6`` under fp32.

    Returns:
        ``(ss_state, ss_policy)`` as numpy arrays.

    Raises:
        RuntimeError: If the solution, residuals, or reconstructed state are
            non-finite, or if ``max |residual|`` exceeds ``resid_tol``
            (regardless of ``sol.success``).
    """
    if resid_tol is None:
        resid_tol = _resid_tol()

    jac_fn = jax.jacobian(resid_fn)

    def residuals(x_np):
        return np.array(resid_fn(jnp.array(x_np)))

    def jacobian(x_np):
        return np.array(jac_fn(jnp.array(x_np)))

    sol = root(residuals, x0, jac=jacobian, method="hybr", tol=tol)
    x = np.asarray(sol.x)
    fun = np.asarray(sol.fun)

    if not np.isfinite(x).all() or not np.isfinite(fun).all():
        raise RuntimeError(
            f"{label}: {sol.message}; non-finite solution or residuals (residuals={fun})"
        )

    max_resid = float(np.max(np.abs(fun)))
    if max_resid > resid_tol:
        raise RuntimeError(
            f"{label}: {sol.message}; max |residual|={max_resid:.3e} > {resid_tol:.1e}"
        )

    ss_state = np.array(_build_ss_state(jnp.array(x), constants))
    fresh_fun = residuals(x)
    if not np.isfinite(ss_state).all() or not np.isfinite(fresh_fun).all():
        raise RuntimeError(
            f"{label}: {sol.message}; non-finite state or re-evaluated residuals "
            f"(residuals={fresh_fun})"
        )

    fresh_max = float(np.max(np.abs(fresh_fun)))
    if fresh_max > resid_tol:
        raise RuntimeError(
            f"{label}: {sol.message}; max |residual|={fresh_max:.3e} > {resid_tol:.1e}"
        )

    return ss_state, x


def _solve_steady_state(constants: Dict) -> Tuple[np.ndarray, np.ndarray]:
    """Numerically solve for the deterministic steady state.

    At SS: state = next_state, policy = next_policy, shocks = 0.
    Unknowns: 11 policy variables (s, L, omega_bar computed inside
    ``_build_ss_state``).
    11 equations.
    """
    # Initial guess from hardcoded values, seeding inflation at the
    # calibration's target so deflationary targets stay on the intended branch.
    x0 = np.array([STEADY_STATE[n] for n in SPEC.policy_names], dtype=float)
    x0[SPEC.policy_names.index("pi")] = float(constants["pi_ss"])

    def _resid_jax(x):
        state = _build_ss_state(x, constants)
        r = equations(state, x, state, x, constants)
        return jnp.stack(list(r.values()))

    # NOTE (audit JAX-SILENT-06): tol=1e-14 is only reachable under fp64
    # (config fp64=true / jax_enable_x64). Under the DEFAULT fp32, the JAX
    # residual/Jacobian (via jnp.array above) carry ~1e-7 machine epsilon, so
    # the solve effectively bottoms out near ~1e-7 regardless of this tol --
    # which is plenty, because the network anchored to this SS is also fp32.
    # The 1e-14 becomes meaningful only when x64 is enabled.
    return _solve(
        _resid_jax,
        x0,
        constants,
        tol=1e-14,
        label="SS solver did not converge",
    )


# Caches of solved steady states, keyed by ``_cache_key``: the calibration
# (a caller may pass modified constants, e.g. a different p_disaster /
# theta_disaster) and the precision in force at the call, so an fp64 run
# gets a steady state solved in float64 even when an fp32 solve of the same
# calibration happened earlier in the process. Nothing is solved at import:
# the precision is only known when a run asks.
#
# NOTE: this solver computes the DETERMINISTIC steady state (no disaster
# realizations). For the RISKY steady state under disaster risk, the Euler
# equations need mixture expectations over (1-p) * no-disaster + p * disaster;
# that is ``_solve_risky_steady_state`` below.
_ss_cache: dict = {}


def _cache_key(constants: Dict) -> tuple:
    """Hashable key: x64 flag plus the constants dict, sorted for determinism."""
    return (jax.config.read("jax_enable_x64"), tuple(sorted(constants.items())))


def steady_state(constants: Dict) -> Tuple[Array, Array]:
    """Return (deterministic) steady state for the given calibration.

    Solved at the precision in force at the call and cached per calibration
    and precision, so repeat calls are fast, while a different calibration
    or a switch to x64 triggers a re-solve.
    """
    key = _cache_key(constants)
    if key not in _ss_cache:
        _ss_cache[key] = _solve_steady_state(constants)
    ss_state_np, ss_policy_np = _ss_cache[key]
    return jnp.array(ss_state_np), jnp.array(ss_policy_np)


TARGET_NAMES = ("R_ss", "y_ss")


def consistent_targets(constants: Dict) -> Dict[str, float]:
    """Taylor-rule targets under which the steady state has pi = pi_ss.

    ``R_ss`` and ``y_ss`` are not free parameters: the rule is centred on
    the steady state only when ``R_ss`` is the rate the bond Euler implies
    at target inflation and ``y_ss`` is the output of that steady state.
    Hardcoded, they go stale whenever the model or its calibration moves,
    and the rule then pushes inflation off target (a 0.9% output gap moved
    it from 1.006 to 1.0123).

    ``R_ss`` undoes the lower-bound soft floor, so the floored rate, not
    the raw prescription, equals ``pi_ss*mu_z/beta``. The rule smooths on
    the lagged floored rate, hence the ``rho_p`` exponents.
    ``y_ss`` is read off the steady state solved with the output-gap term
    switched off, which is the steady state the full rule then reproduces.
    """
    c = constants
    pi_ss = float(c["pi_ss"])
    mu_z_ss = float(c["mu_z_ss"])
    beta = float(c["beta"])
    R_lb = float(c.get("R_lb", 1.0))
    sharpness = float(c.get("R_lb_sharpness", 100.0))
    rho_p = float(c["rho_p"])
    g_ss = float(c["g_ss"])

    for name, val in (
        ("pi_ss", pi_ss),
        ("mu_z_ss", mu_z_ss),
        ("beta", beta),
        ("R_lb", R_lb),
        ("R_lb_sharpness", sharpness),
        ("rho_p", rho_p),
        ("g_ss", g_ss),
    ):
        if not math.isfinite(val):
            raise ValueError(f"Constant {name} must be finite, got {name}={val!r}")

    for name, val in (("pi_ss", pi_ss), ("mu_z_ss", mu_z_ss), ("beta", beta)):
        if val <= 0.0:
            raise ValueError(f"Constant {name} must be positive, got {name}={val!r}")

    if sharpness <= 0.0:
        raise ValueError(
            f"Constant R_lb_sharpness must be positive, got R_lb_sharpness={sharpness!r}"
        )
    if not (0.0 <= rho_p < 1.0):
        raise ValueError(f"Constant rho_p must lie in [0, 1), got rho_p={rho_p!r}")

    T = pi_ss * mu_z_ss / beta
    if not math.isfinite(T) or T <= 0.0:
        raise ValueError(
            f"Target rate T=pi_ss*mu_z_ss/beta={T!r} must be finite and positive "
            f"(pi_ss={pi_ss!r}, mu_z_ss={mu_z_ss!r}, beta={beta!r})"
        )
    if T <= R_lb:
        raise ValueError(
            f"Target rate T=pi_ss*mu_z_ss/beta={T!r} must exceed R_lb={R_lb!r} "
            f"(pi_ss={pi_ss!r}, mu_z_ss={mu_z_ss!r}, beta={beta!r})"
        )

    # Raw prescription whose floored value is T (inverse of equations._soft_floor),
    # factored as exp(x) - 1 = exp(x) * (1 - exp(-x)) to avoid overflow at large
    # sharpness, then R_ss from raw = R_ss**(1 - rho_p) * T**rho_p.
    x = sharpness * (T - R_lb)
    if x <= 0.0:
        raise ValueError(
            f"Scaled rate gap R_lb_sharpness*(T - R_lb) underflowed to {x!r} "
            f"(T={T!r}, R_lb={R_lb!r}, R_lb_sharpness={sharpness!r})"
        )
    ell = math.log(-math.expm1(-x)) if x <= math.log(2.0) else math.log1p(-math.exp(-x))
    d = ell / sharpness
    raw = T + d
    if not math.isfinite(raw) or raw <= 0.0:
        raise ValueError(
            f"Raw Taylor rate must be positive, got raw={raw!r} "
            f"(T={T!r}, R_lb={R_lb!r}, R_lb_sharpness={sharpness!r})"
        )

    ratio = d / T
    if ratio <= -1.0:
        raise ValueError(
            f"Raw Taylor rate underflowed relative to T, got raw={raw!r} "
            f"(T={T!r}, R_lb={R_lb!r}, R_lb_sharpness={sharpness!r}, rho_p={rho_p!r})"
        )
    R_ss = T * math.exp(math.log1p(ratio) / (1.0 - rho_p))
    if not math.isfinite(R_ss) or R_ss <= 0.0:
        raise ValueError(
            f"Derived R_ss must be finite and positive, got R_ss={R_ss!r} "
            f"(T={T!r}, raw={raw!r}, rho_p={rho_p!r}, R_lb={R_lb!r}, "
            f"R_lb_sharpness={sharpness!r})"
        )

    names = SPEC.policy_names
    pi_idx = names.index("pi")
    pi_rtol = _pi_rtol()

    _, target_policy = _solve_steady_state({**c, "alpha_y": 0.0, "R_ss": R_ss})
    pi_target_solved = float(target_policy[pi_idx])
    if abs(pi_target_solved - pi_ss) / pi_ss > pi_rtol:
        raise RuntimeError(
            f"Target steady-state solver found another steady state: "
            f"pi={pi_target_solved:.10g} vs pi_ss={pi_ss:.10g} "
            f"(rel error {abs(pi_target_solved - pi_ss) / pi_ss:.2e} > {pi_rtol:.0e})"
        )

    y_ss = float(
        g_ss + target_policy[names.index("c")] + target_policy[names.index("i")]
    )
    if not math.isfinite(y_ss) or y_ss <= 0.0:
        raise RuntimeError(
            f"Target steady-state solver produced invalid output y_ss={y_ss!r}"
        )

    full_constants = {**c, "R_ss": R_ss, "y_ss": y_ss}
    full_key = _cache_key(full_constants)
    if full_key in _ss_cache:
        full_state, full_policy = _ss_cache[full_key]
    else:
        full_state, full_policy = _solve_steady_state(full_constants)

    pi_full = float(full_policy[pi_idx])
    if abs(pi_full - pi_ss) / pi_ss > pi_rtol:
        raise RuntimeError(
            f"Full-rule steady-state solver found another steady state: "
            f"pi={pi_full:.10g} vs pi_ss={pi_ss:.10g} "
            f"(rel error {abs(pi_full - pi_ss) / pi_ss:.2e} > {pi_rtol:.0e})"
        )

    _ss_cache[full_key] = (full_state, full_policy)
    return {"R_ss": R_ss, "y_ss": y_ss}


def init_state(key: Array, batch_size: int, constants: Dict) -> Array:
    ss_state, _ = steady_state(constants)
    noise = jax.random.uniform(key, (batch_size, 13), minval=-0.05, maxval=0.05)
    return ss_state * (1 + noise)


# ---------------------------------------------------------------------------
# Risky steady state
# ---------------------------------------------------------------------------


def _solve_risky_steady_state(constants: Dict) -> Tuple[np.ndarray, np.ndarray]:
    """Numerically solve for the RISKY steady state under disaster risk.

    At the risky SS, agents' expected-period equations hold under the
    disaster mixture:

        (1-p) · eq(s*, π*, step(s*, π*, d=0), π*)
          + p · eq(s*, π*, step(s*, π*, d=1), π*) = 0

    Both next-period policies are taken at π* (locally-flat policy
    approximation). Capital in the disaster branch is scaled by
    exp(-theta_disaster).

    Falls back to the deterministic SS when p_disaster = 0.
    """
    from deqn_jax.models.disaster.dynamics import step as step_fn

    c = constants
    p_disaster = float(c.get("p_disaster", 0.0))

    if p_disaster <= 0.0:
        return _solve_steady_state(constants)

    # Initial guess from deterministic SS
    _, det_policy = _solve_steady_state(constants)
    x0 = np.array(det_policy)

    def _resid_jax(x):
        """Mixture-residual across disaster realizations at the candidate SS."""
        state = _build_ss_state(x, c)
        state_b = state[None, :]
        policy_b = jnp.array(x)[None, :]
        zero_shock = jnp.zeros((1, 5))

        # No-disaster branch: use regular step_fn call (d_disaster defaults to 0)
        next_n = step_fn(state_b, policy_b, zero_shock, c)
        # Disaster branch: d_disaster=1
        next_d = step_fn(state_b, policy_b, zero_shock, c, d_disaster=jnp.array(1.0))

        # Policies at next states: locally-flat approximation → same π*
        r_n = equations(state_b, policy_b, next_n, policy_b, c)
        r_d = equations(state_b, policy_b, next_d, policy_b, c)

        r_n_stacked = jnp.stack([v[0] for v in r_n.values()])
        r_d_stacked = jnp.stack([v[0] for v in r_d.values()])
        return (1.0 - p_disaster) * r_n_stacked + p_disaster * r_d_stacked

    return _solve(
        _resid_jax,
        x0,
        constants,
        tol=1e-12,
        label="Risky SS solver did not fully converge",
    )


_risky_ss_cache: dict = {}


def risky_steady_state(constants: Dict) -> Tuple[Array, Array]:
    """Heuristic anchor for disaster-risk training. NOT the true risky SS.

    Solves the fixed point ``E_d[F(s, π(s), s'(s, d), π(s'(s, d)))] = 0``
    under the simplification that ``π(s'(s, d)) = π(s)`` in BOTH disaster
    realisations -- i.e. next-period policy is treated as locally flat
    around the anchor. The true risky SS would solve the same fixed point
    against the actual nonlinear policy ``π``, which is what training is
    learning, so we cannot evaluate it without circularity. We accept the
    flat-next-policy approximation as a deliberate trade.

    Quantitative effect of the approximation, evaluated against the
    Blanchard-Kahn linear next-policy ``π_lin``: the mixture residual at
    this anchor is ~3e-3 at p=0.02 (negligible) and ~1.5e-2 at p=0.10
    (visibly material). Treat the anchor as a *good initialisation* for
    the network, not as ground truth -- training is what should pull the
    policy onto the actual risky-SS manifold.

    Reduces to the deterministic SS when ``p_disaster = 0``. When
    ``p_disaster > 0`` and ``config.use_risky_steady_state`` is True (the
    default) the disaster ``setup_fn`` swaps this in for
    ``ModelSpec.steady_state_fn`` so the composite-loss anchor and the BK
    linearisation both target it.
    """
    key = _cache_key(constants)
    if key not in _risky_ss_cache:
        _risky_ss_cache[key] = _solve_risky_steady_state(constants)
    ss_state_np, ss_policy_np = _risky_ss_cache[key]
    return jnp.array(ss_state_np), jnp.array(ss_policy_np)
