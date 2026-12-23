"""Natural gradient for a fixed-covariance Gaussian POLICY, not residuals.

The dual Cholesky solve is only (batch * outputs) square. At small damping,
Woodbury subtraction can lose the entire answer; a checked residual selects
Jacobi-preconditioned CG using policy JVP/VJP products instead. Every returned
solve passes a recomputed residual check. No P-by-P matrix exists.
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

    def __init__(self, learning_rate=1e-3, damping=1e-4, policy_radius=None):
        if damping <= 0:
            raise ValueError("Policy natural gradient requires damping > 0")
        self.learning_rate = learning_rate
        self.damping = damping
        self.policy_radius = policy_radius

    def init(self, params):
        return NGDState(jnp.array(1, dtype=jnp.int32), jnp.array(0, dtype=jnp.int32))


def ngd(learning_rate=1e-3, damping=1e-4, policy_radius=None):
    """Build policy NGD; damping is relative to the batch Fisher trace."""
    return NaturalGradient(learning_rate, damping, policy_radius)


def policy_direction(
    policy,
    theta,
    gradient,
    batch,
    scales,
    damping,
    *,
    policy_radius=None,
    step_size=1.0,
):
    """Solve the policy metric with lambda = damping * trace(F).

    ``policy(theta, batch)`` returns [B, m], also for history-window batches.
    Scales are fixed, not differentiated. Zero trace gives plain descent.
    At most eight x10 damping increases rescue unverified CG solves; exhaustion
    returns NaNs for training's rollback, never an unchecked finite direction.
    ``policy_radius`` bounds the predicted scaled policy-level change on this
    batch, not derivatives or cumulative drift.
    """

    def whitened(p):
        return (policy(p, batch) / scales).reshape(-1) / jnp.sqrt(
            jnp.asarray(batch.shape[0], dtype=theta.dtype)
        )

    A = jax.jacrev(whitened)(theta)
    trace = jnp.sum(A**2)

    def solve(_):
        regularizer = damping * trace
        dual = A @ A.T + regularizer * jnp.eye(A.shape[0], dtype=theta.dtype)
        factor = jnp.linalg.cholesky(dual)
        projected = A.T @ cho_solve((factor, True), A @ gradient)
        remainder = gradient - projected
        candidate = -remainder / regularizer

        _, push = jax.linearize(whitened, theta)
        pull = jax.linear_transpose(push, theta)
        tol = 1e-10 if theta.dtype == jnp.float64 else 1e-4
        norm_g = jnp.linalg.norm(gradient)

        def fisher(v):
            return pull(push(v))[0]

        def verified(v, lam):
            # CG's recursive residual may be tiny while this is enormous.
            residual = jnp.linalg.norm(fisher(v) + lam * v + gradient)
            return (
                jnp.all(jnp.isfinite(v))
                & jnp.isfinite(residual)
                & (residual <= 0.1 * tol * norm_g)
            )

        cancellation = (
            jnp.finfo(theta.dtype).eps
            * (norm_g + jnp.linalg.norm(projected))
            / jnp.maximum(jnp.linalg.norm(remainder), jnp.finfo(theta.dtype).tiny)
        )
        reliable = verified(candidate, regularizer) & (cancellation <= tol)

        def iterative(_):
            diagonal = jnp.sum(A**2, axis=0)

            def attempt(carry):
                count, lam, _, _ = carry
                result, _ = cg(
                    lambda v: fisher(v) + lam * v,
                    -gradient,
                    M=lambda v: v / (diagonal + lam),
                    tol=tol * 0.01,
                    maxiter=max(100, 2 * min(A.shape) + 20),
                )
                valid = verified(result, lam)
                return count + 1, lam * 10.0, result, valid

            _, _, result, valid = jax.lax.while_loop(
                lambda carry: (carry[0] < 9) & ~carry[3],
                attempt,
                (0, regularizer, jnp.full_like(gradient, jnp.nan), jnp.array(False)),
            )
            return jnp.where(valid, result, jnp.full_like(result, jnp.nan))

        return jax.lax.cond(reliable, lambda _: candidate, iterative, operand=None)

    direction = jax.lax.cond(trace == 0, lambda _: -gradient, solve, operand=None)
    if policy_radius is not None:
        predicted = jnp.abs(step_size) * jnp.linalg.norm(A @ direction)
        direction = direction * jnp.minimum(
            1.0, policy_radius / jnp.maximum(predicted, jnp.finfo(theta.dtype).tiny)
        )
    return direction


def make_grad_step_ngd(model, opt, cfg):
    """Differentiate the full configured scalar loss, then use the policy metric.

    The steady-state output magnitudes have a 1e-3 floor (or unit scales
    without a steady state). grad_clip clips g before solving. Damping is
    relative to the Fisher trace; policy_radius caps the predicted RMS
    normalized policy-level change, including learning_rate and lr_scale.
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
        step_size = opt.learning_rate * lr_scale
        direction = policy_direction(
            policy,
            theta,
            g,
            batch,
            scales,
            opt.damping,
            policy_radius=opt.policy_radius,
            step_size=step_size,
        )
        new_params = eqx.combine(unravel(theta + step_size * direction), static)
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
