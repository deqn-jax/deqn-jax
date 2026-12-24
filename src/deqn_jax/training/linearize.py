"""Blanchard-Kahn/QZ policy linearization and Gaussian Lyapunov covariance."""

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


def ergodic_state_std(model: ModelSpec) -> Array:
    """Return sqrt(diag(linearized covariance)) for input scaling and SS resets.

    Reject missing SS, active disaster risk (jump variance is omitted), unstable
    or nonfinite Q, and nonfinite or materially negative covariance diagonals.
    Roundoff-sized negative variances are clipped to zero.
    """
    if model.steady_state_fn is None:
        raise ValueError(
            f"ergodic_state_std requires model '{model.name}' to define steady_state_fn"
        )

    branches = disaster_branches(model)
    if len(branches) > 1:
        p_disaster = branches[1][0]
        raise ValueError(
            f"ergodic_state_std is invalid for model '{model.name}' with "
            f"p_disaster={p_disaster} > 0: the linearized Lyapunov covariance "
            "omits the discrete disaster jump, so the resulting standard "
            "deviations would be far too small."
        )

    _, Q = linearize_model(model, verbose=False)
    Q_np = np.asarray(Q, dtype=np.float64)
    if not np.all(np.isfinite(Q_np)):
        raise ValueError(
            f"ergodic_state_std failed for model '{model.name}': "
            "linearized transition matrix Q has non-finite entries."
        )
    spectral_radius = float(np.max(np.abs(np.linalg.eigvals(Q_np))))
    if not np.isfinite(spectral_radius) or spectral_radius >= 1.0:
        raise ValueError(
            f"ergodic_state_std failed for model '{model.name}': "
            f"linearized transition matrix Q has spectral radius "
            f"{spectral_radius:.6g} >= 1 (system is not stationary)."
        )

    sigma = compute_ergodic_covariance(Q, model, verbose=False)
    diag = jnp.diag(sigma)
    diag_np = np.asarray(diag)
    if not np.all(np.isfinite(diag_np)):
        raise ValueError(
            f"ergodic_state_std failed for model '{model.name}': "
            f"ergodic covariance diagonal has non-finite entries ({diag_np})."
        )

    max_abs = float(np.max(np.abs(diag_np))) if diag_np.size else 0.0
    eps = float(np.finfo(diag_np.dtype).eps)
    neg_tol = max(1e-12, 10.0 * eps) * max(1.0, max_abs)
    neg_idx = np.flatnonzero(diag_np < -neg_tol)
    if neg_idx.size > 0:
        names = model.state_names or tuple(f"state_{i}" for i in range(model.n_states))
        bad = ", ".join(f"{names[i]}={diag_np[i]:.3e}" for i in neg_idx)
        raise ValueError(
            f"ergodic_state_std failed for model '{model.name}': "
            f"ergodic covariance diagonal is negative beyond rounding "
            f"for state(s) {bad}."
        )

    return jnp.sqrt(jnp.maximum(diag, 0.0))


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
