"""Linearized policy rule via Blanchard-Kahn method.

Computes the first-order approximation to the policy function by:
1. Taking Jacobians of equilibrium equations and state transition at SS
2. Forming the generalized eigenvalue problem A E[z'] = B z
3. QZ decomposition to separate stable/unstable eigenvalues
4. Extracting the linear policy rule p̂ = P ŝ

This gives a STATE-DEPENDENT warm start (unlike constant-SS warm start).
"""

import warnings
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from scipy.linalg import ordqz, solve_discrete_lyapunov

from deqn_jax.types import ModelSpec


def linearize_model(
    model: ModelSpec,
    verbose: bool = True,
) -> Tuple[Array, Array]:
    """Compute linearized policy rule P and transition matrix Q.

    Solves the linear rational expectations system via QZ decomposition.

    The equilibrium: F(s, p, s', p') = 0
    State transition: s' = G(s, p) + H ε

    Linearized: p̂ = P ŝ  (policy rule)
                ŝ' = Q ŝ  (deterministic transition)

    Args:
        model: Model specification with equations_fn, step_fn, steady_state_fn
        verbose: Print diagnostic info

    Returns:
        Tuple of:
            P: Policy rule matrix [n_policies, n_states]
            Q: Transition matrix [n_states, n_states]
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

    # --- Compute Jacobians at steady state ---

    # Equations wrapper: unbatched, returns stacked residual vector
    def F_vec(s, p, s_next, p_next):
        res = model.equations_fn(
            s[None, :], p[None, :], s_next[None, :], p_next[None, :], constants
        )
        return jnp.stack([v[0] for v in res.values()])

    # State transition wrapper: unbatched, zero shock.
    # Disaster-aware: when constants["p_disaster"] > 0, compute
    #   G_expected(s, p) = (1-p)·step(...,d=0) + p·step(...,d=1)
    # so the Jacobians reflect how next-period state moves IN EXPECTATION
    # under the disaster mixture. This matches the law of motion that
    # agents at the risky steady state actually face. Without this, the
    # P matrix is computed as if disasters never happen, even though the
    # SS location already prices them in — an internal inconsistency.
    p_disaster = float(constants.get("p_disaster", 0.0))

    if p_disaster > 0.0:

        def G_vec(s, p):
            shock = jnp.zeros((1, model.n_shocks))
            ns_0 = model.step_fn(
                s[None, :],
                p[None, :],
                shock,
                constants,
                d_disaster=jnp.array(0.0),
            )
            ns_1 = model.step_fn(
                s[None, :],
                p[None, :],
                shock,
                constants,
                d_disaster=jnp.array(1.0),
            )
            ns = (1.0 - p_disaster) * ns_0 + p_disaster * ns_1
            return ns[0]
    else:

        def G_vec(s, p):
            shock = jnp.zeros((1, model.n_shocks))
            ns = model.step_fn(s[None, :], p[None, :], shock, constants)
            return ns[0]

    # F Jacobians: ∂F/∂(s, p, s', p') at SS
    F_s = jax.jacobian(F_vec, argnums=0)(ss_state, ss_policy, ss_state, ss_policy)
    F_p = jax.jacobian(F_vec, argnums=1)(ss_state, ss_policy, ss_state, ss_policy)
    F_sn = jax.jacobian(F_vec, argnums=2)(ss_state, ss_policy, ss_state, ss_policy)
    F_pn = jax.jacobian(F_vec, argnums=3)(ss_state, ss_policy, ss_state, ss_policy)

    # G Jacobians: ∂step/∂(s, p) at SS with shock=0
    G_s = jax.jacobian(G_vec, argnums=0)(ss_state, ss_policy)
    G_p = jax.jacobian(G_vec, argnums=1)(ss_state, ss_policy)

    if verbose:
        print(f"  F_s: {F_s.shape}, F_p: {F_p.shape}")
        print(f"  F_sn: {F_sn.shape}, F_pn: {F_pn.shape}")
        print(f"  G_s: {G_s.shape}, G_p: {G_p.shape}")

    # --- Form generalized eigenvalue problem ---
    # System: A E[z'] = B z  where z = (s, p)
    #
    # A = [[I,    0  ],    B = [[G_s,  G_p ],
    #      [F_sn, F_pn]]        [-F_s, -F_p]]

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

    # --- QZ decomposition ---
    # ordqz(B, A) gives eigenvalues of A^{-1}B, sorted stable first
    AA, BB, alpha, beta, Q, Z = ordqz(B, A, output="complex", sort="iuc")

    # Generalized eigenvalues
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
        # Continue anyway — we'll get the best approximation we can

    # --- Extract policy rule ---
    # Z partitioned: Z = [[Z_11, Z_12], [Z_21, Z_22]]
    # Policy rule: p̂ = Z_21 @ Z_11^{-1} @ ŝ
    Z_11 = Z[:n_s, :n_s]
    Z_21 = Z[n_s:, :n_s]

    P = np.real(Z_21 @ np.linalg.inv(Z_11))

    # Transition: ŝ' = (G_s + G_p @ P) ŝ
    Q_mat = np.array(G_s) + np.array(G_p) @ P

    if verbose:
        # Check: eigenvalues of Q should all be inside unit circle
        Q_eigs = np.abs(np.linalg.eigvals(Q_mat))
        print(f"  Transition eigenvalues: {np.sort(Q_eigs)}")
        print(f"  Max |eig(Q)|: {Q_eigs.max():.6f} (should be < 1)")

        # Check: P @ 0 = 0 (policy deviation is zero at SS)
        print(f"  Policy rule shape: P [{P.shape[0]}x{P.shape[1]}]")
        print(f"  Max |P|: {np.abs(P).max():.4f}")

    return jnp.array(P), jnp.array(Q_mat)


def compute_ergodic_covariance(
    Q: Array,
    model: ModelSpec,
    verbose: bool = False,
) -> Array:
    """Compute ergodic state covariance via discrete Lyapunov equation.

    The linearized dynamics: s' = Q s + B epsilon, epsilon ~ N(0, I).
    The ergodic covariance satisfies: Sigma = Q Sigma Q' + B B'.

    B is the shock loading matrix: d(step)/d(shock) at steady state with zero shock.

    Args:
        Q: Transition matrix [n_states, n_states] from linearize_model
        model: Model specification with step_fn, steady_state_fn
        verbose: Print diagnostic info

    Returns:
        Sigma: Ergodic covariance matrix [n_states, n_states]
    """
    constants = model.constants
    assert model.steady_state_fn is not None, (
        "compute_ergodic_covariance requires a model with steady_state_fn"
    )
    ss_state, ss_policy = model.steady_state_fn(constants)

    # Compute B = d(step)/d(shock) at SS with zero shock.
    # Disaster-aware: use the disaster-mixture-expected step function so
    # the ergodic covariance reflects the actual linearized dynamics.
    p_disaster = float(constants.get("p_disaster", 0.0))

    if p_disaster > 0.0:

        def step_wrt_shock(shock):
            ns_0 = model.step_fn(
                ss_state[None, :],
                ss_policy[None, :],
                shock[None, :],
                constants,
                d_disaster=jnp.array(0.0),
            )[0]
            ns_1 = model.step_fn(
                ss_state[None, :],
                ss_policy[None, :],
                shock[None, :],
                constants,
                d_disaster=jnp.array(1.0),
            )[0]
            return (1.0 - p_disaster) * ns_0 + p_disaster * ns_1
    else:

        def step_wrt_shock(shock):
            return model.step_fn(
                ss_state[None, :], ss_policy[None, :], shock[None, :], constants
            )[0]

    zero_shock = jnp.zeros(model.n_shocks)
    B = jax.jacobian(step_wrt_shock)(zero_shock)  # [n_states, n_shocks]

    B_np = np.array(B)
    Q_np = np.array(Q)

    if verbose:
        print(f"  B (shock loading): {B_np.shape}, max |B|: {np.abs(B_np).max():.6f}")

    # Solve Sigma = Q Sigma Q' + B B'
    Sigma = solve_discrete_lyapunov(Q_np, B_np @ B_np.T)

    if verbose:
        print(f"  Ergodic covariance: diag = {np.diag(Sigma)[:5]}...")
        print(f"  Max |Sigma|: {np.abs(Sigma).max():.6f}")

    return jnp.array(Sigma)


def ergodic_state_std(model: ModelSpec) -> Array:
    """Compute linearized ergodic state standard deviations.

    Solves the first-order Blanchard-Kahn system and its discrete Lyapunov
    equation and returns ``sqrt(diag(Sigma))``. Used by
    ``network.input_scale_mode='ergodic_std'`` and
    ``ss_reset_mode='ergodic_std'``.

    Raises:
        ValueError: Naming ``model.name`` and the reason when
            ``steady_state_fn`` is missing, ``p_disaster > 0`` (the
            Lyapunov covariance omits the discrete disaster jump), the
            linearized transition matrix ``Q`` has spectral radius ``>= 1``
            (or non-finite entries), or the covariance diagonal is
            non-finite or negative beyond floating-point rounding.
    """
    if model.steady_state_fn is None:
        raise ValueError(
            f"ergodic_state_std requires model '{model.name}' to define steady_state_fn"
        )

    p_disaster = float((model.constants or {}).get("p_disaster", 0.0))
    if p_disaster > 0.0:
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
    """Create a linear policy function from the policy rule matrix.

    Args:
        P: Policy rule [n_policies, n_states]
        ss_state: Steady state [n_states]
        ss_policy: Steady state policy [n_policies]

    Returns:
        Function: state [n_states] -> policy [n_policies]
    """

    def policy_fn(state: Array) -> Array:
        deviation = state - ss_state
        return ss_policy + P @ deviation

    return policy_fn
