"""Kronecker-factored Shampoo: ``L = EMA(G G^T)``, ``R = EMA(G^T G)``, ``u = -lr * L^{-1/4} G R^{-1/4}``.

0D/1D leaves reshape to ``[1, n]`` (``ndim > 2`` raises). Inverse fourth roots
refresh every step through ``precond_update_freq``, then every multiple, cached in between.
"""

from typing import Any, NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp
import optax
from jax import Array


class ShampooState(NamedTuple):
    """Step count, EMA factors ``L, R``, and cached ``L_inv4, R_inv4``."""

    count: Array
    L: Any
    R: Any
    L_inv4: Any
    R_inv4: Any


def _matrix_power_neg_quarter(M: Array, ridge: float = 1e-6) -> Array:
    """Symmetric ``M^{-1/4}`` via ``eigh``; zero blocks return ``I``."""
    M = (M + M.T) / 2.0
    eigvals, eigvecs = jnp.linalg.eigh(M)
    # Relative ridge (1e-3 fp32, 1e-4 fp64) caps nullspace amplification and eigh roundoff.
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
    """Kronecker-factored Shampoo ``GradientTransformation``; ``OptimizerConfig`` exposes ``learning_rate`` and ``precond_update_freq``."""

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
