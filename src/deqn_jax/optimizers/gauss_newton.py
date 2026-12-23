"""Gauss-Newton and Levenberg-Marquardt optimizers for JAX.

For DEQN, we minimize L = ||r(θ)||² where r are equilibrium residuals.
Gauss-Newton approximates Hessian as H ≈ J^T J where J = ∂r/∂θ.

Key advantage over first-order methods: quadratic convergence near solution.

This implementation uses JAX autodiff (jacrev/jacfwd) for efficient Jacobian
computation - much faster than finite differences.

Note on optimistix: optimistix's ``LevenbergMarquardt`` and ``GaussNewton``
solvers target *full-convergence* least-squares problems (curve fitting,
SS solving); this codebase does not depend on optimistix (the disaster
steady state uses ``scipy.optimize.root`` and ``solve_omega_bar`` a
hand-rolled projected Newton). They do *not* fit DEQN's
per-minibatch optimizer contract, where each ``update()`` is called
once with a fresh residual function (different minibatch's residuals)
and we want exactly one step. Optimistix's trust-region update is
conservative on first call (init→step counts as ≥1 step internally,
returning y0 with max_steps=1; max_steps=2 takes only a half-step) and
re-initializing per call defeats the purpose. So the classes below
remain hand-rolled.

Usage:
    opt = gauss_newton(learning_rate=1.0)
    state = opt.init(params)

    def residual_fn(p):
        return model.equations(states, p(states), ...)

    params, state = opt.update(residual_fn, params, state)
"""

from typing import Any, Callable, NamedTuple, Tuple

import jax
import jax.flatten_util
import jax.numpy as jnp
from jax import Array


class GaussNewtonState(NamedTuple):
    """State for the Gauss-Newton and Levenberg-Marquardt optimizers.

    ``last_loss`` is a JAX scalar Array at runtime (sum of squared
    residuals from inside the JIT'd update step). ``GaussNewton`` carries its
    configured damping in fp64; fp32 records an explicit relative safety ridge.
    ``LevenbergMarquardt`` normalizes damping to
    its declared positive interval at initialization/restore and adapts it on
    every update.
    """

    count: int  # Iteration count
    damping: float  # Current LM damping
    last_loss: Array  # Previous loss for adaptive damping


class ImplicitGaussNewtonState(NamedTuple):
    """State for matrix-free damped Gauss-Newton.

    ``last_cg_residual`` tracks the final linear-system residual norm from the
    conjugate-gradient solve. It is diagnostic only; schedules and checkpoint
    serialization treat it like the other scalar optimizer-state arrays.
    """

    count: int
    damping: float
    last_loss: Array
    last_cg_residual: Array
    last_cg_iters: Array


def _dense_damping(damping: Array, J: Array) -> Array:
    """Record a 32-ulp relative fp32 ridge; fp64 damping is unchanged."""
    if J.dtype == jnp.float32:
        return jnp.maximum(damping, 32 * jnp.finfo(J.dtype).eps * jnp.sum(J**2))
    return damping


def _dense_gn_delta(J: Array, r: Array, damping: Array) -> Array:
    """Damped normal solve, or the minimum-norm least-squares step at zero damping."""
    n_residuals, n_params = J.shape
    if J.dtype == jnp.float32:
        # Avoid losing a tiny ridge when forming rank-deficient normal equations.
        augmented = jnp.concatenate(
            [
                J,
                jnp.sqrt(jnp.asarray(damping, J.dtype))
                * jnp.eye(n_params, dtype=J.dtype),
            ]
        )
        rhs = jnp.concatenate([-r, jnp.zeros(n_params, dtype=r.dtype)])
        return jnp.linalg.lstsq(augmented, rhs, rcond=None)[0]

    def damped(_):
        if n_residuals < n_params:
            G = J @ J.T + damping * jnp.eye(n_residuals, dtype=J.dtype)
            return -J.T @ jnp.linalg.solve(G, r)
        JtJ = J.T @ J + damping * jnp.eye(n_params, dtype=J.dtype)
        return jnp.linalg.solve(JtJ, -(J.T @ r))

    # An undamped Jacobian may be rank deficient, including all-zero weights.
    # Least squares defines a zero/minimum-norm step without a hidden ridge.
    return jax.lax.cond(
        damping == 0,
        lambda _: jnp.linalg.lstsq(J, -r, rcond=None)[0],
        damped,
        operand=None,
    )


class GaussNewton:
    """Gauss-Newton optimizer for nonlinear least squares."""

    def __init__(
        self,
        learning_rate: float = 1.0,
        damping: float = 0.0,
    ):
        self.learning_rate = learning_rate
        self.damping = damping

    def init(self, params) -> GaussNewtonState:
        # ``count`` must be a JAX scalar from the start; after the first
        # update it becomes one anyway (jnp ops upcast Python ints), and
        # checkpoint round-trip needs the *initial* and *post-update* leaf
        # types to match the saved tree.
        return GaussNewtonState(
            count=jnp.asarray(0, dtype=jnp.int32),
            damping=jnp.asarray(self.damping, dtype=jax.tree.leaves(params)[0].dtype),
            last_loss=jnp.asarray(jnp.inf, dtype=jax.tree.leaves(params)[0].dtype),
        )

    def update(
        self,
        residual_fn: Callable,
        params: Any,
        state: GaussNewtonState,
        lr_scale: Any = 1.0,
    ) -> Tuple[Any, GaussNewtonState]:
        """Perform one GN step.

        Args:
            residual_fn: Function params -> flat residuals [n_residuals]
            params: Current parameters (pytree)
            state: Optimizer state

        Returns:
            Tuple of (new_params, new_state)
        """
        # Flatten params for linear algebra
        flat_params, unflatten = jax.flatten_util.ravel_pytree(params)
        n_params = flat_params.shape[0]

        # Wrap residual_fn to work with flat params
        def flat_residual_fn(flat_p):
            p = unflatten(flat_p)
            r = residual_fn(p)
            return jnp.ravel(r)

        # Compute residuals
        r = flat_residual_fn(flat_params)
        n_residuals = r.shape[0]

        # Compute Jacobian using autodiff
        # Choose forward or reverse mode based on dimensions
        if n_residuals <= n_params:
            J = jax.jacrev(flat_residual_fn)(flat_params)
        else:
            J = jax.jacfwd(flat_residual_fn)(flat_params)

        damping = _dense_damping(state.damping, J)
        delta = _dense_gn_delta(J, r, damping)

        # Match the train_step contract used by the other optimizers: when a
        # schedule is active, self.learning_rate is 1.0 and lr_scale carries
        # the per-step learning rate.
        step_size = self.learning_rate * lr_scale
        new_flat_params = flat_params + step_size * delta
        new_params = unflatten(new_flat_params)

        # Compute new loss (from updated params, not old residuals)
        new_r = flat_residual_fn(new_flat_params)
        new_loss = jnp.sum(new_r**2)

        new_state = GaussNewtonState(
            count=state.count + 1,
            damping=damping,
            last_loss=new_loss,
        )

        return new_params, new_state


class ImplicitGaussNewton:
    """Matrix-free damped Gauss-Newton / natural-gradient optimizer.

    For residual least squares ``0.5 * ||r(theta)||^2`` (``last_loss``
    records ``sum r^2``, as for ``GaussNewton``), the Gauss-Newton
    metric is ``J.T @ J`` where ``J = dr/dtheta``. This class solves

        ``(J.T @ J + damping * I) delta = -J.T @ r``

    In fp32, damping is raised to at least
    ``32 * eps * (||J.T r|| / ||r||)^2`` and the effective value is stored.
    CG stops at nonpositive or numerically unresolved curvature.

    It uses only JVP/VJP products, avoiding storage of the
    dense Fisher/GN matrix and materialization of the full residual Jacobian,
    which is the practical route for DEQN-sized policy networks.
    """

    def __init__(
        self,
        learning_rate: float = 1.0,
        damping: float = 1e-4,
        cg_iters: int = 20,
        cg_tol: float = 1e-6,
    ):
        self.learning_rate = learning_rate
        self.damping = damping
        self.cg_iters = int(cg_iters)
        self.cg_tol = float(cg_tol)

    def init(self, params) -> ImplicitGaussNewtonState:
        return ImplicitGaussNewtonState(
            count=jnp.asarray(0, dtype=jnp.int32),
            damping=jnp.asarray(self.damping, dtype=jax.tree.leaves(params)[0].dtype),
            last_loss=jnp.asarray(jnp.inf, dtype=jax.tree.leaves(params)[0].dtype),
            last_cg_residual=jnp.asarray(
                jnp.inf, dtype=jax.tree.leaves(params)[0].dtype
            ),
            last_cg_iters=jnp.asarray(0, dtype=jnp.int32),
        )

    def update(
        self,
        residual_fn: Callable,
        params: Any,
        state: ImplicitGaussNewtonState,
        lr_scale: Any = 1.0,
    ) -> Tuple[Any, ImplicitGaussNewtonState]:
        flat_params, unflatten = jax.flatten_util.ravel_pytree(params)

        def flat_residual_fn(flat_p):
            p = unflatten(flat_p)
            return jnp.ravel(residual_fn(p))

        # Compute residuals and one reusable VJP closure at the current point.
        r, pullback = jax.vjp(flat_residual_fn, flat_params)
        damping = state.damping
        rhs = -pullback(r)[0]
        if flat_params.dtype == jnp.float32:
            # Explicit fp32 ridge: 32 ulps of curvature seen by the residual.
            # Store the effective value rather than hiding it in matvec.
            rnorm = jnp.linalg.norm(r)
            scale = jnp.linalg.norm(rhs) / jnp.where(rnorm > 0, rnorm, 1.0)
            damping = jnp.maximum(
                damping, 32 * jnp.finfo(flat_params.dtype).eps * scale**2
            )

        def matvec(v):
            _, jv = jax.jvp(flat_residual_fn, (flat_params,), (v,))
            return pullback(jv)[0] + damping * v

        delta, cg_residual, cg_iters = _conjugate_gradient(
            matvec,
            rhs,
            max_iters=self.cg_iters,
            tol=self.cg_tol,
        )

        step_size = self.learning_rate * lr_scale
        new_flat_params = flat_params + step_size * delta
        new_params = unflatten(new_flat_params)

        new_r = flat_residual_fn(new_flat_params)
        new_loss = jnp.sum(new_r**2)

        new_state = ImplicitGaussNewtonState(
            count=state.count + 1,
            damping=damping,
            last_loss=new_loss,
            last_cg_residual=cg_residual,
            last_cg_iters=cg_iters,
        )
        return new_params, new_state


def _conjugate_gradient(
    matvec: Callable[[Array], Array],
    rhs: Array,
    max_iters: int,
    tol: float,
) -> Tuple[Array, Array, Array]:
    """Solve ``A x = rhs`` using matrix-free conjugate gradients.

    The caller is responsible for providing a symmetric positive-definite
    ``matvec``. Damped Gauss-Newton gives that structure when damping > 0.
    """

    x0 = jnp.zeros_like(rhs)
    r0 = rhs
    p0 = r0
    rs0 = jnp.dot(r0, r0)
    threshold = (tol**2) * rs0

    def cond(carry):
        i, _x, _r, _p, rs, active = carry
        return (i < max_iters) & (rs > threshold) & active

    def body(carry):
        i, x, r, p, rs, _active = carry
        Ap = matvec(p)
        denom = jnp.dot(p, Ap)
        # Stop on nonpositive or numerically unresolved curvature.
        resolved = jnp.isfinite(denom) & (
            denom > jnp.finfo(rhs.dtype).eps * jnp.linalg.norm(p) * jnp.linalg.norm(Ap)
        )
        alpha = jnp.where(resolved, rs / jnp.where(resolved, denom, 1.0), 0.0)
        x_new = x + alpha * p
        r_new = r - alpha * Ap
        rs_new = jnp.dot(r_new, r_new)
        beta = rs_new / rs
        p_new = r_new + beta * p
        return i + 1, x_new, r_new, p_new, rs_new, resolved

    init = (jnp.asarray(0, dtype=jnp.int32), x0, r0, p0, rs0, jnp.array(True))
    i, x, _r, _p, rs, _active = jax.lax.while_loop(cond, body, init)
    return x, jnp.sqrt(rs), i


def gauss_newton(
    learning_rate: float = 1.0,
    damping: float = 0.0,
) -> GaussNewton:
    """Create Gauss-Newton optimizer.

    Args:
        learning_rate: Step size multiplier (1.0 = full GN step)
        damping: fp64 fixed damping (0 gives the minimum-norm least-squares
            step). fp32 records a safety floor of 32 eps times the squared
            Frobenius norm of the Jacobian, and uses augmented least squares.

    Returns:
        GaussNewton optimizer instance
    """
    return GaussNewton(learning_rate, damping)


def implicit_gauss_newton(
    learning_rate: float = 1.0,
    damping: float = 1e-4,
    cg_iters: int = 20,
    cg_tol: float = 1e-6,
) -> ImplicitGaussNewton:
    """Create a matrix-free damped Gauss-Newton optimizer.

    fp64 uses the stated damping. fp32 records a relative 32-ulp curvature
    safety ridge when it exceeds the configured value.
    """

    return ImplicitGaussNewton(
        learning_rate=learning_rate,
        damping=damping,
        cg_iters=cg_iters,
        cg_tol=cg_tol,
    )


class LevenbergMarquardt:
    """Levenberg-Marquardt optimizer (adaptive damped Gauss-Newton)."""

    def __init__(
        self,
        learning_rate: float = 1.0,
        initial_damping: float = 1e-3,
        damping_increase: float = 10.0,
        damping_decrease: float = 0.1,
        min_damping: float = 1e-8,
        max_damping: float = 1e8,
    ):
        if not 0 < min_damping <= max_damping:
            raise ValueError("LM requires 0 < min_damping <= max_damping")
        self.learning_rate = learning_rate
        self.initial_damping = initial_damping
        self.damping_increase = damping_increase
        self.damping_decrease = damping_decrease
        self.min_damping = min_damping
        self.max_damping = max_damping

    def init(self, params) -> GaussNewtonState:
        return GaussNewtonState(
            count=jnp.asarray(0, dtype=jnp.int32),
            damping=jnp.clip(
                jnp.asarray(
                    self.initial_damping, dtype=jax.tree.leaves(params)[0].dtype
                ),
                self.min_damping,
                self.max_damping,
            ),
            last_loss=jnp.asarray(jnp.inf, dtype=jax.tree.leaves(params)[0].dtype),
        )

    def update(
        self,
        residual_fn: Callable,
        params: Any,
        state: GaussNewtonState,
        lr_scale: Any = 1.0,
    ) -> Tuple[Any, GaussNewtonState]:
        """Perform one LM step; a zero schedule preserves parameters and state."""
        return jax.lax.cond(
            self.learning_rate * lr_scale == 0,
            lambda _: (params, state),
            lambda _: self._update(residual_fn, params, state, lr_scale),
            operand=None,
        )

    def _update(self, residual_fn, params, state, lr_scale):
        state = state._replace(
            damping=jnp.clip(state.damping, self.min_damping, self.max_damping)
        )
        # Flatten params
        flat_params, unflatten = jax.flatten_util.ravel_pytree(params)
        n_params = flat_params.shape[0]

        def flat_residual_fn(flat_p):
            p = unflatten(flat_p)
            return jnp.ravel(residual_fn(p))

        # Compute residuals and Jacobian
        r = flat_residual_fn(flat_params)
        n_residuals = r.shape[0]
        current_loss = jnp.sum(r**2)

        if n_residuals <= n_params:
            J = jax.jacrev(flat_residual_fn)(flat_params)
        else:
            J = jax.jacfwd(flat_residual_fn)(flat_params)

        effective_min = jnp.minimum(
            self.max_damping, _dense_damping(self.min_damping, J)
        )
        state = state._replace(damping=jnp.maximum(state.damping, effective_min))
        delta = _dense_gn_delta(J, r, state.damping)

        # Match the train_step contract used by the other optimizers: when a
        # schedule is active, self.learning_rate is 1.0 and lr_scale carries
        # the per-step learning rate.
        step_size = self.learning_rate * lr_scale
        new_flat_params = flat_params + step_size * delta
        new_r = flat_residual_fn(new_flat_params)
        new_loss = jnp.sum(new_r**2)

        # Gain ratio for damping adaptation. The step actually taken is
        # step_size * delta, so the predicted reduction must be evaluated for
        # that scaled step: L(x) - L(x + s*d) ~= -2s*(Jd)'r - s^2*(Jd)'(Jd).
        # Using the full-step prediction here (the old bug) made rho ~ 2*s,
        # which at the default lr=1e-3 sat below the 0.25 threshold forever
        # and ratcheted damping to max_damping — LM silently degenerated to
        # frozen steepest descent.
        Jdelta = J @ delta
        predicted = -2 * step_size * (Jdelta.T @ r) - step_size**2 * (Jdelta.T @ Jdelta)
        actual = current_loss - new_loss
        resolved = predicted > 8 * jnp.finfo(r.dtype).eps * current_loss
        rho = jnp.where(resolved, actual / jnp.where(resolved, predicted, 1.0), 0.0)

        # Adapt damping
        new_damping = jnp.where(
            rho > 0.75,
            jnp.maximum(self.min_damping, state.damping * self.damping_decrease),
            jnp.where(
                rho < 0.25,
                jnp.minimum(self.max_damping, state.damping * self.damping_increase),
                state.damping,
            ),
        )

        # LM should only accept steps that improve the actual objective.
        accept = actual > 0.0
        final_params = jnp.where(accept, new_flat_params, flat_params)
        final_loss = jnp.where(accept, new_loss, current_loss)
        reject_damping = jnp.minimum(
            self.max_damping, state.damping * self.damping_increase
        )
        final_damping = jnp.clip(
            jnp.where(accept, new_damping, reject_damping),
            effective_min,
            self.max_damping,
        )

        new_state = GaussNewtonState(
            count=state.count + 1,
            damping=final_damping,
            last_loss=final_loss,
        )

        return unflatten(final_params), new_state


def levenberg_marquardt(
    learning_rate: float = 1.0,
    initial_damping: float = 1e-3,
    damping_increase: float = 10.0,
    damping_decrease: float = 0.1,
    min_damping: float = 1e-8,
    max_damping: float = 1e8,
) -> LevenbergMarquardt:
    """Create Levenberg-Marquardt optimizer (adaptive damped GN).

    Args:
        learning_rate: Step size multiplier
        initial_damping: Starting damping value, clipped to the declared interval
        damping_increase: Factor when step is bad
        damping_decrease: Factor when step is good
        min_damping: Minimum damping after adaptation, also used by the solve.
        max_damping: Maximum damping

    Returns:
        LevenbergMarquardt optimizer instance
    """
    return LevenbergMarquardt(
        learning_rate,
        initial_damping,
        damping_increase,
        damping_decrease,
        min_damping,
        max_damping,
    )


from deqn_jax.optimizers._step_common import StepCapabilities, StepConfig

CAPABILITIES = StepCapabilities(weights=True, two_stage=True)


def _weighted_residual_vector(model, residuals, weights):
    """Flatten residuals so ``r @ r`` is the logged weighted equation MSE."""
    from deqn_jax.training.loss import _equation_order

    order = _equation_order(model, residuals, weights)
    return jnp.concatenate(
        [
            jnp.ravel(residuals[name])
            * jnp.sqrt(
                (1.0 if weights is None else weights[i])
                / (len(order) * residuals[name].size)
            )
            for i, name in enumerate(order)
        ]
    )


def make_grad_step_gn(model, opt: Any, cfg: StepConfig):
    """JIT'd: one Gauss-Newton / Levenberg-Marquardt update on a minibatch."""
    mc_samples, batch_size = cfg.mc_samples, cfg.batch_size
    quad_nodes, quad_weights = cfg.quad_nodes, cfg.quad_weights
    loss_reweight, reweight_alpha = cfg.loss_reweight, cfg.reweight_alpha
    use_target_network, compute_loss_fn = cfg.use_target_network, cfg.compute_loss_fn
    import equinox as eqx
    import optax

    from deqn_jax.optimizers._step_common import finalize_step, make_loss_call
    from deqn_jax.training.loss import expected_residuals

    del batch_size
    n_eq = len(model.equation_names) if model.equation_names else 1
    log_loss_call = make_loss_call(
        model, mc_samples, quad_nodes, quad_weights, compute_loss_fn
    )

    @jax.jit
    def grad_step(
        state,
        batch,
        lr_scale,
        shock_scale=jnp.array(1.0),
    ):
        loss_key, new_key = jax.random.split(state.key)
        target_fn = state.target_params if use_target_network else None

        def residual_fn(params):
            exp_res = expected_residuals(
                model,
                params,
                batch,
                key=loss_key,
                mc_samples=mc_samples,
                shock_scale=shock_scale,
                quad_nodes=quad_nodes,
                quad_weights=quad_weights,
                target_policy_fn=target_fn,
            )
            return _weighted_residual_vector(model, exp_res, state.loss_weights)

        # LOG ONLY: the GN update differentiates the weighted MSE residual
        # vector, so anything the configured loss adds on top —
        # aux terms, aux_params — is reported but never enters the update.
        # training/validate.py rejects composite loss on GN/IGN/LM for
        # exactly this reason.
        loss, eq_losses = log_loss_call(
            state.params,
            batch,
            loss_key,
            weights=state.loss_weights,
            shock_scale=shock_scale,
            target_policy_fn=target_fn,
            aux_params=state.aux_params,
        )

        new_params, new_opt_state = opt.update(
            residual_fn, state.params, state.opt_state, lr_scale=lr_scale
        )

        def scalar_loss(p):
            r = residual_fn(p)
            return jnp.sum(r**2)

        grad_norm = optax.global_norm(
            eqx.filter(jax.grad(scalar_loss)(state.params), eqx.is_array)
        )

        return finalize_step(
            state,
            params=new_params,
            opt_state=new_opt_state,
            key=new_key,
            loss=loss,
            eq_losses=eq_losses,
            grad_norm=grad_norm,
            loss_reweight=loss_reweight,
            reweight_alpha=reweight_alpha,
            n_eq=n_eq,
            equation_names=model.equation_names,
        )

    return grad_step
