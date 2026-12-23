"""In-house Kronecker-factored Shampoo optimizer.

For 2D parameters (weight matrices), maintains Kronecker factors:
    L = EMA(G @ G^T),  R = EMA(G^T @ G)
    update = L^{-1/4} @ G @ R^{-1/4}

For 1D parameters (biases), reshapes to [1, n] to avoid data-dependent branching.

``L`` and ``R`` start at zero and accumulate every gradient. Inverse fourth
roots are computed every step during the first ``precond_update_freq`` steps,
then at multiples of that interval, and cached in between. Only ``learning_rate`` and
``precond_update_freq`` are configurable; ``beta`` and ``epsilon`` keep the
defaults of ``shampoo()``.
"""

from typing import Any, NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp
import optax
from jax import Array


class ShampooState(NamedTuple):
    """Statistics and cached roots.

    The cached-root fields change the checkpoint pytree. Older Shampoo states
    cannot be deserialized into this template; reinitialize the optimizer when
    loading their policy parameters.
    """

    count: Array
    L: Any  # pytree of left preconditioners
    R: Any  # pytree of right preconditioners
    L_inv4: Any  # pytree of cached left inverse fourth roots
    R_inv4: Any  # pytree of cached right inverse fourth roots


def _matrix_power_neg_quarter(M: Array, ridge: float = 1e-6) -> Array:
    """Compute M^{-1/4} via eigendecomposition."""
    M = (M + M.T) / 2.0
    eigvals, eigvecs = jnp.linalg.eigh(M)
    # Condition caps 1e3 (fp32) and 1e4 (fp64) bound nullspace amplification;
    # fp32 needs the larger relative ridge to dominate eigensolver roundoff.
    relative = 1e-3 if M.dtype == jnp.float32 else 1e-4
    largest = jnp.maximum(jnp.max(eigvals), 0.0)
    floor = jnp.maximum(ridge, relative * largest)
    eigvals = jnp.maximum(eigvals, floor)
    inv_quarter = (eigvecs * eigvals ** (-0.25)) @ eigvecs.T
    return jnp.where(largest == 0, jnp.eye(M.shape[0], dtype=M.dtype), inv_quarter)


def shampoo(
    learning_rate: float = 1e-3,
    beta: float = 0.9,
    precond_update_freq: int = 10,
    epsilon: float = 1e-12,
) -> optax.GradientTransformation:
    """Kronecker-factored Shampoo optimizer.

    Args:
        learning_rate: Step size
        beta: EMA decay for preconditioner statistics
        precond_update_freq: Refresh every step through this warm-up, then at multiples
        epsilon: Absolute eigenvalue floor, alongside a block-relative floor of
            1e-4 (fp64) or 1e-3 (fp32). Zero-statistic blocks use the raw gradient.

    Returns:
        optax.GradientTransformation
    """

    if precond_update_freq < 1:
        raise ValueError("precond_update_freq must be >= 1")
    if not 0 <= beta < 1:
        raise ValueError("beta must be in [0, 1)")
    if epsilon <= 0:
        raise ValueError("epsilon must be > 0")

    def init_fn(params) -> ShampooState:
        def make_L(p):
            if p.ndim > 2:
                raise ValueError(
                    "Shampoo supports only scalar, vector, and matrix leaves"
                )
            if p.ndim < 2:
                return jnp.eye(1, dtype=p.dtype)
            return jnp.eye(p.shape[0], dtype=p.dtype)

        def make_R(p):
            if p.ndim < 2:
                n = p.shape[0] if p.ndim == 1 else 1
                return jnp.eye(n, dtype=p.dtype)
            return jnp.eye(p.shape[1], dtype=p.dtype)

        L_inv4 = jax.tree.map(make_L, params)
        R_inv4 = jax.tree.map(make_R, params)
        return ShampooState(
            count=jnp.zeros([], dtype=jnp.int32),
            L=jax.tree.map(jnp.zeros_like, L_inv4),
            R=jax.tree.map(jnp.zeros_like, R_inv4),
            L_inv4=L_inv4,
            R_inv4=R_inv4,
        )

    def update_fn(
        updates: Any,
        state: ShampooState,
        params: Optional[Any] = None,
    ) -> Tuple[Any, ShampooState]:
        count = state.count + 1
        refresh_roots = (count <= precond_update_freq) | (
            count % precond_update_freq == 0
        )

        def update_L(g, L_old):
            if g.ndim < 2:
                g_2d = g.reshape(1, -1)
            else:
                g_2d = g
            return beta * L_old + (1.0 - beta) * (g_2d @ g_2d.T)

        def update_R(g, R_old):
            if g.ndim < 2:
                g_2d = g.reshape(1, -1)
            else:
                g_2d = g
            return beta * R_old + (1.0 - beta) * (g_2d.T @ g_2d)

        def precondition(g, L_inv4, R_inv4):
            original_shape = g.shape
            if g.ndim < 2:
                g_2d = g.reshape(1, -1)
            else:
                g_2d = g

            precond = L_inv4 @ g_2d @ R_inv4

            if g.ndim < 2:
                return -learning_rate * precond.reshape(original_shape)
            return -learning_rate * precond

        new_L = jax.tree.map(update_L, updates, state.L)
        new_R = jax.tree.map(update_R, updates, state.R)

        def compute_roots(_):
            root = lambda M: _matrix_power_neg_quarter(M, ridge=epsilon)
            return jax.tree.map(root, new_L), jax.tree.map(root, new_R)

        L_inv4, R_inv4 = jax.lax.cond(
            refresh_roots,
            compute_roots,
            lambda _: (state.L_inv4, state.R_inv4),
            operand=None,
        )
        new_updates = jax.tree.map(precondition, updates, L_inv4, R_inv4)

        return new_updates, ShampooState(
            count=count, L=new_L, R=new_R, L_inv4=L_inv4, R_inv4=R_inv4
        )

    return optax.GradientTransformation(init_fn, update_fn)
