"""Blanchard-Kahn/QZ policy linearization and linearized ergodic moments."""

import warnings
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from scipy.linalg import ordqz, solve_discrete_lyapunov

from deqn_jax.training.shocks import disaster_branches, neutral_shock
from deqn_jax.types import ModelSpec


def _expected_step(
    model: ModelSpec, state: Array, policy: Array, shock: Array, branches
) -> Array:
    prob0, kw0 = branches[0]
    ns = model.step_fn(state, policy, shock, model.constants, **kw0)
    if len(branches) == 1:
        return ns
    total = prob0 * ns
    for prob, kw in branches[1:]:
        total = total + prob * model.step_fn(
            state, policy, shock, model.constants, **kw
        )
    return total


def linearize_model(
    model: ModelSpec,
    verbose: bool = True,
) -> Tuple[Array, Array]:
    """Return P [policies, states], Q [states, states] around model.steady_state_fn.

    p_hat = P*s_hat and s_hat_next = Q*s_hat. Average the zero-Gaussian-shock
    transition across disaster branches when active. A Blanchard-Kahn root-count
    mismatch warns and continues; returned matrices do not establish determinacy.
    A model with anchor_slope_fn supplies P itself.
    """
    constants = model.constants
    assert model.steady_state_fn is not None, (
        "linearize_model requires a model with steady_state_fn defined"
    )
    ss_state, ss_policy = model.steady_state_fn(constants)

    n_s = model.n_states
    n_p = model.n_policies

    if verbose:
        print(f"Linearizing: {n_s} states, {n_p} policies, {n_s + n_p} total")

    def F_vec(s, p, s_next, p_next):
        res = model.equations_fn(
            s[None, :], p[None, :], s_next[None, :], p_next[None, :], constants
        )
        return jnp.stack([v[0] for v in res.values()])

    branches = disaster_branches(model)

    def G_vec(s, p):
        shock = neutral_shock(model, s[None, :])
        return _expected_step(model, s[None, :], p[None, :], shock, branches)[0]

    if model.anchor_slope_fn is not None:
        P = model.anchor_slope_fn(constants)
        return P, jax.jacobian(lambda s: G_vec(s, ss_policy + P @ (s - ss_state)))(
            ss_state
        )

    F_s = jax.jacobian(F_vec, argnums=0)(ss_state, ss_policy, ss_state, ss_policy)
    F_p = jax.jacobian(F_vec, argnums=1)(ss_state, ss_policy, ss_state, ss_policy)
    F_sn = jax.jacobian(F_vec, argnums=2)(ss_state, ss_policy, ss_state, ss_policy)
    F_pn = jax.jacobian(F_vec, argnums=3)(ss_state, ss_policy, ss_state, ss_policy)

    G_s = jax.jacobian(G_vec, argnums=0)(ss_state, ss_policy)
    G_p = jax.jacobian(G_vec, argnums=1)(ss_state, ss_policy)

    if verbose:
        print(f"  F_s: {F_s.shape}, F_p: {F_p.shape}")
        print(f"  F_sn: {F_sn.shape}, F_pn: {F_pn.shape}")
        print(f"  G_s: {G_s.shape}, G_p: {G_p.shape}")

    # A E[z_next] = B z, z=(s,p).
    # A = [[I, 0], [F_sn, F_pn]]; B = [[G_s, G_p], [-F_s, -F_p]].

    A = np.block(
        [
            [np.eye(n_s), np.zeros((n_s, n_p))],
            [np.array(F_sn), np.array(F_pn)],
        ]
    )
    B = np.block(
        [
            [np.array(G_s), np.array(G_p)],
            [-np.array(F_s), -np.array(F_p)],
        ]
    )

    # ordqz(B,A) sorts stable eigenvalues of A^{-1}B first.
    AA, BB, alpha, beta, Q, Z = ordqz(B, A, output="complex", sort="iuc")

    with np.errstate(divide="ignore", invalid="ignore"):
        eigenvalues = np.where(np.abs(beta) > 1e-15, np.abs(alpha / beta), np.inf)

    n_stable = np.sum(eigenvalues < 1.0)

    if verbose:
        print(f"  Eigenvalues (modulus): {np.sort(eigenvalues)}")
        print(f"  Stable: {n_stable}, Unstable: {len(eigenvalues) - n_stable}")
        print(f"  Expected: {n_s} stable, {n_p} unstable")

    if n_stable != n_s:
        msg = (
            f"Blanchard-Kahn violation: {n_stable} stable eigenvalues, "
            f"expected {n_s}. The model may not have a unique rational "
            f"expectations equilibrium."
        )
        warnings.warn(msg, UserWarning, stacklevel=2)
        if verbose:
            print(f"  WARNING: {msg}")

    # Z = [[Z_11, Z_12], [Z_21, Z_22]]; P = Z_21 @ inv(Z_11).
    Z_11 = Z[:n_s, :n_s]
    Z_21 = Z[n_s:, :n_s]

    P = np.real(Z_21 @ np.linalg.inv(Z_11))

    # Q = G_s + G_p @ P.
    Q_mat = np.array(G_s) + np.array(G_p) @ P

    if verbose:
        Q_eigs = np.abs(np.linalg.eigvals(Q_mat))
        print(f"  Transition eigenvalues: {np.sort(Q_eigs)}")
        print(f"  Max |eig(Q)|: {Q_eigs.max():.6f} (should be < 1)")

        print(f"  Policy rule shape: P [{P.shape[0]}x{P.shape[1]}]")
        print(f"  Max |P|: {np.abs(P).max():.4f}")

    return jnp.array(P), jnp.array(Q_mat)


def compute_ergodic_covariance(
    Q: Array,
    model: ModelSpec,
    verbose: bool = False,
) -> Array:
    """Solve Sigma = Q*Sigma*Q.T + B*B.T for Gaussian unit-variance shocks.

    B is d(expected disaster-branch step)/dshock at SS and zero shock. This
    omits discrete disaster-jump covariance. Caller must ensure stable Q;
    this helper does not validate stability or the resulting covariance.
    """
    constants = model.constants
    assert model.steady_state_fn is not None, (
        "compute_ergodic_covariance requires a model with steady_state_fn"
    )
    ss_state, ss_policy = model.steady_state_fn(constants)

    branches = disaster_branches(model)

    def step_wrt_shock(shock):
        return _expected_step(
            model, ss_state[None, :], ss_policy[None, :], shock[None, :], branches
        )[0]

    zero_shock = jnp.zeros(model.n_shocks)
    B = jax.jacobian(step_wrt_shock)(zero_shock)  # [n_states, n_shocks]

    B_np = np.array(B)
    Q_np = np.array(Q)

    if verbose:
        print(f"  B (shock loading): {B_np.shape}, max |B|: {np.abs(B_np).max():.6f}")

    Sigma = solve_discrete_lyapunov(Q_np, B_np @ B_np.T)

    if verbose:
        print(f"  Ergodic covariance: diag = {np.diag(Sigma)[:5]}...")
        print(f"  Max |Sigma|: {np.abs(Sigma).max():.6f}")

    return jnp.array(Sigma)


def _moment_error(model: ModelSpec, detail: str) -> ValueError:
    return ValueError(f"ergodic moments failed for model '{model.name}': {detail}")


def _ergodic_moments(
    model: ModelSpec,
    P: Array | None = None,
    Q: Array | None = None,
    *,
    verbose: bool = False,
) -> Tuple[Array, Array]:
    if model.steady_state_fn is None:
        raise _moment_error(model, "requires steady_state_fn.")

    raw_p = (model.constants or {}).get("p_disaster", 0.0)
    p = float(raw_p)
    if not np.isfinite(p) or not (0.0 <= p <= 1.0):
        raise _moment_error(
            model, f"invalid p_disaster={raw_p!r} (expected finite value in [0, 1])."
        )
    branches = disaster_branches(model)

    if Q is None:
        P, Q = linearize_model(model, verbose=False)

    Q_np = np.asarray(Q, dtype=np.float64)
    if not np.all(np.isfinite(Q_np)):
        raise _moment_error(model, "linearized transition Q has non-finite entries.")
    q_radius = float(np.max(np.abs(np.linalg.eigvals(Q_np))))
    if not np.isfinite(q_radius) or q_radius >= 1.0:
        raise _moment_error(
            model, f"transition Q has spectral radius {q_radius:.6g} >= 1."
        )

    ss_state, ss_policy = model.steady_state_fn(model.constants)
    if len(branches) == 1:
        mean, sigma = ss_state, compute_ergodic_covariance(Q, model, verbose=verbose)
    else:
        n = model.n_states
        P_arr = jnp.asarray(P)
        x0 = jnp.zeros(n, dtype=ss_state.dtype)
        eps0 = jnp.zeros(model.n_shocks, dtype=ss_state.dtype)

        components = []
        for prob, kwargs in branches:

            def branch_fn(x, eps, _kw=kwargs):
                return (
                    model.step_fn(
                        (ss_state + x)[None, :],
                        (ss_policy + P_arr @ x)[None, :],
                        eps[None, :],
                        model.constants,
                        **_kw,
                    )[0]
                    - ss_state
                )

            a_d = np.asarray(branch_fn(x0, eps0), dtype=np.float64)
            A_d, B_d = jax.jacobian(branch_fn, argnums=(0, 1))(x0, eps0)
            components.append(
                (
                    prob,
                    a_d,
                    np.asarray(A_d, dtype=np.float64),
                    np.asarray(B_d, dtype=np.float64),
                )
            )

        A_bar = sum(q * A for q, _, A, _ in components)
        a_bar = sum(q * a for q, a, _, _ in components)
        m = np.linalg.solve(np.eye(n) - A_bar, a_bar)

        K = sum(q * np.kron(A, A) for q, _, A, _ in components)
        W = sum(
            q * (B @ B.T + np.outer(a + A @ m - m, a + A @ m - m))
            for q, a, A, B in components
        )
        k_radius = (
            float(np.max(np.abs(np.linalg.eigvals(K))))
            if np.all(np.isfinite(K))
            else np.nan
        )
        if not np.isfinite(k_radius) or k_radius >= 1.0:
            raise _moment_error(
                model,
                f"second-moment operator K has spectral radius {k_radius:.6g} >= 1 "
                "(not mean-square stationary).",
            )

        sigma_np = np.linalg.solve(np.eye(n * n) - K, W.reshape(-1)).reshape(n, n)
        sigma_np = 0.5 * (sigma_np + sigma_np.T)
        if verbose:
            print(
                f"  Ergodic covariance (branch-adjusted): diag = {np.diag(sigma_np)[:5]}..."
            )
        mean = jnp.asarray(
            np.asarray(ss_state, dtype=np.float64) + m, dtype=ss_state.dtype
        )
        sigma = jnp.asarray(sigma_np, dtype=ss_state.dtype)

    sigma_np = np.asarray(sigma)
    if not np.all(np.isfinite(sigma_np)):
        raise _moment_error(model, "ergodic covariance has non-finite entries.")
    diag_np = np.diag(sigma_np)
    eps = float(np.finfo(diag_np.dtype).eps)
    neg_tol = max(1e-12, 10.0 * eps) * max(1.0, float(np.max(np.abs(diag_np))))
    neg_idx = np.flatnonzero(diag_np < -neg_tol)
    if len(neg_idx) > 0:
        names = model.state_names or tuple(f"state_{i}" for i in range(model.n_states))
        bad = ", ".join(f"{names[i]}={diag_np[i]:.3e}" for i in neg_idx)
        raise _moment_error(
            model, f"ergodic covariance diagonal is negative beyond rounding ({bad})."
        )
    return mean, sigma


def linearized_ergodic_moments(
    model: ModelSpec,
    P: Array,
    Q: Array,
    verbose: bool = False,
) -> Tuple[Array, Array]:
    """Return stationary (mean, covariance) from branch-specific linearizations.

    Single-branch models keep the Gaussian Lyapunov covariance bit-for-bit and
    steady state as centre; active disasters solve the generalized Lyapunov
    system and reject rho(K) >= 1.
    """
    return _ergodic_moments(model, P, Q, verbose=verbose)


def ergodic_state_moments(model: ModelSpec) -> Tuple[Array, Array]:
    """Return stationary (mean, std) from branch-specific linearized dynamics."""
    mean, sigma = _ergodic_moments(model)
    return mean, jnp.sqrt(jnp.maximum(jnp.diag(sigma), 0.0))


def ergodic_state_std(model: ModelSpec) -> Array:
    """Return sqrt(diag(linearized covariance)) for input scaling and SS resets."""
    _, std = ergodic_state_moments(model)
    return std


def linear_policy_fn(
    P: Array,
    ss_state: Array,
    ss_policy: Array,
) -> callable:
    """Return unbatched s -> ss_policy + P @ (s - ss_state)."""

    def policy_fn(state: Array) -> Array:
        deviation = state - ss_state
        return ss_policy + P @ deviation

    return policy_fn
