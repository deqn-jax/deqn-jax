"""Natural gradient for a fixed-covariance Gaussian POLICY, not residuals.

The dual Cholesky solve is only (batch * outputs) square. At small damping,
Woodbury subtraction can lose the entire answer; a checked residual selects
matrix-free CG using policy JVP/VJP products instead. No P-by-P matrix exists.
"""

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
from jax.scipy.linalg import cho_solve
from jax.scipy.sparse.linalg import cg

from deqn_jax.optimizers._step_common import (
    StepCapabilities,
    finalize_step,
    make_loss_call,
)

CAPABILITIES = StepCapabilities(
    weights=True,
    reweighting=True,
    loss_choice=True,
    composite=True,
    aux_terms=True,
    coverage=True,
    grad_clip=True,
    two_stage=True,
    def_bounds=True,
)


class NGDState(NamedTuple):
    """Versioned state, deliberately unlike the old RMSProp-like ngd tree."""

    policy_metric_version: jax.Array
    count: jax.Array


class NaturalGradient:
    """Construction-time constants; the step factory supplies the policy metric."""

    def __init__(self, learning_rate=1e-3, damping=1e-4):
        if damping <= 0:
            raise ValueError("Policy natural gradient requires damping > 0")
        self.learning_rate = learning_rate
        self.damping = damping

    def init(self, params):
        return NGDState(jnp.array(1, dtype=jnp.int32), jnp.array(0, dtype=jnp.int32))


def ngd(learning_rate=1e-3, damping=1e-4):
    """Build policy NGD; use its own train-step variant, not optax.update."""
    return NaturalGradient(learning_rate, damping)


def policy_direction(policy, theta, gradient, batch, scales, damping):
    """Return -(F + damping I)^-1 gradient for a flat parameter vector.

    ``policy(theta, batch)`` returns [B, m], also for history-window batches.
    Scales are fixed, not differentiated. Only the dual system is materialized.
    """

    def whitened(p):
        return (policy(p, batch) / scales).reshape(-1) / jnp.sqrt(batch.shape[0])

    A = jax.jacrev(whitened)(theta)
    dual = A @ A.T + damping * jnp.eye(A.shape[0], dtype=theta.dtype)
    factor = jnp.linalg.cholesky(dual)
    projected = A.T @ cho_solve((factor, True), A @ gradient)
    remainder = gradient - projected
    candidate = -remainder / damping

    _, push = jax.linearize(whitened, theta)
    pull = jax.linear_transpose(push, theta)

    def matvec(v):
        return pull(push(v))[0] + damping * v

    # Both a posteriori residual and an estimate of subtraction roundoff:
    # a tiny remainder can look valid even when its significant bits are gone.
    tol = 1e-10 if theta.dtype == jnp.float64 else 1e-4
    tiny = jnp.finfo(theta.dtype).tiny
    cancellation = (
        jnp.finfo(theta.dtype).eps
        * (jnp.linalg.norm(gradient) + jnp.linalg.norm(projected))
        / jnp.maximum(jnp.linalg.norm(remainder), tiny)
    )
    residual = jnp.linalg.norm(matvec(candidate) + gradient)
    reliable = (
        jnp.all(jnp.isfinite(candidate))
        & (residual <= tol * jnp.linalg.norm(gradient))
        & (cancellation <= tol)
    )

    def iterative(_):
        # Exact-arithmetic CG needs at most rank(F)+1 iterations; allow extra
        # iterations for roundoff, especially near the policy's null space.
        result, _ = cg(
            matvec,
            -gradient,
            tol=tol * 0.01,
            maxiter=max(100, 2 * min(A.shape) + 20),
        )
        return result

    return jax.lax.cond(reliable, lambda _: candidate, iterative, operand=None)


def make_grad_step_ngd(model, opt, cfg):
    """Differentiate the full configured scalar loss, then use the policy metric.

    The steady-state output magnitudes have a 1e-3 floor (or unit scales
    without a steady state). grad_clip clips g, before solving. Damping is
    constant; there is no existing policy-distance trust-bound config field.
    """
    scales = (
        jnp.maximum(jnp.abs(model.steady_state_fn(model.constants)[1]), 1e-3)
        if model.steady_state_fn is not None
        else jnp.ones(model.n_policies)
    )
    loss_call = make_loss_call(
        model, cfg.mc_samples, cfg.quad_nodes, cfg.quad_weights, cfg.compute_loss_fn
    )
    n_eq = len(model.equation_names) if model.equation_names else 1

    @jax.jit
    def grad_step(state, batch, lr_scale, shock_scale=jnp.array(1.0)):
        loss_key, new_key = jax.random.split(state.key)
        arrays, static = eqx.partition(state.params, eqx.is_inexact_array)
        theta, unravel = ravel_pytree(arrays)

        def policy(p, states):
            return eqx.combine(unravel(p), static)(states)

        def loss_fn(p):
            return loss_call(
                eqx.combine(unravel(p), static),
                batch,
                loss_key,
                weights=state.loss_weights,
                shock_scale=shock_scale,
                target_policy_fn=state.target_params
                if cfg.use_target_network
                else None,
                aux_params=state.aux_params,
            )

        (loss, eq_losses), g = jax.value_and_grad(loss_fn, has_aux=True)(theta)
        grad_norm = jnp.linalg.norm(g)
        if cfg.grad_clip is not None:
            g = g * jnp.minimum(1.0, cfg.grad_clip / jnp.maximum(grad_norm, 1e-30))
        direction = policy_direction(policy, theta, g, batch, scales, opt.damping)
        new_params = eqx.combine(
            unravel(theta + opt.learning_rate * lr_scale * direction), static
        )
        return finalize_step(
            state,
            params=new_params,
            opt_state=NGDState(
                state.opt_state.policy_metric_version, state.opt_state.count + 1
            ),
            key=new_key,
            loss=loss,
            eq_losses=eq_losses,
            grad_norm=grad_norm,
            loss_reweight=cfg.loss_reweight,
            reweight_alpha=cfg.reweight_alpha,
            n_eq=n_eq,
            equation_names=model.equation_names,
        )

    return grad_step
