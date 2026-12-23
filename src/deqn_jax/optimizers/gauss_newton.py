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
    residuals from inside the JIT'd update step). ``damping`` starts as the
    configured Python float; ``GaussNewton`` carries it unchanged, while
    ``LevenbergMarquardt`` replaces it with an adapted JAX scalar on every
    update.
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
            damping=self.damping,
            last_loss=jnp.asarray(jnp.inf),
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

        # Ensure minimum damping for numerical stability
        damping = jnp.maximum(state.damping, 1e-6)

        # Solve (J^T J + λI) δ = -J^T r
        # When n_residuals < n_params, use dual formulation (Woodbury):
        #   δ = -J^T (J J^T + λI)^{-1} r
        # Solves (n_res, n_res) system instead of (n_params, n_params).
        if n_residuals < n_params:
            G = J @ J.T + damping * jnp.eye(n_residuals)
            v = jnp.linalg.solve(G, r)
            delta = -J.T @ v
        else:
            JtJ = J.T @ J + damping * jnp.eye(n_params)
            delta = jnp.linalg.solve(JtJ, -(J.T @ r))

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
            damping=state.damping,
            last_loss=new_loss,
        )

        return new_params, new_state


class ImplicitGaussNewton:
    """Matrix-free damped Gauss-Newton / natural-gradient optimizer.

    For residual least squares ``0.5 * ||r(theta)||^2`` (``last_loss``
    records ``sum r^2``, as for ``GaussNewton``), the Gauss-Newton
    metric is ``J.T @ J`` where ``J = dr/dtheta``. This class solves

        ``(J.T @ J + damping * I) delta = -J.T @ r``

    with conjugate gradients using only JVP/VJP products. It avoids storing the
    dense Fisher/GN matrix and avoids materializing the full residual Jacobian,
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
            damping=self.damping,
            last_loss=jnp.asarray(jnp.inf),
            last_cg_residual=jnp.asarray(jnp.inf),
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
        damping = jnp.maximum(state.damping, 1e-12)
        rhs = -pullback(r)[0]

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
            damping=state.damping,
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
    threshold = (tol**2) * jnp.maximum(rs0, jnp.asarray(1e-30, dtype=rs0.dtype))

    def cond(carry):
        i, _x, _r, _p, rs = carry
        return jnp.logical_and(i < max_iters, rs > threshold)

    def body(carry):
        i, x, r, p, rs = carry
        Ap = matvec(p)
        denom = jnp.dot(p, Ap)
        alpha = rs / (denom + jnp.asarray(1e-30, dtype=denom.dtype))
        x_new = x + alpha * p
        r_new = r - alpha * Ap
        rs_new = jnp.dot(r_new, r_new)
        beta = rs_new / (rs + jnp.asarray(1e-30, dtype=rs.dtype))
        p_new = r_new + beta * p
        return i + 1, x_new, r_new, p_new, rs_new

    init = (jnp.asarray(0, dtype=jnp.int32), x0, r0, p0, rs0)
    i, x, _r, _p, rs = jax.lax.while_loop(cond, body, init)
    return x, jnp.sqrt(rs), i


def gauss_newton(
    learning_rate: float = 1.0,
    damping: float = 0.0,
) -> GaussNewton:
    """Create Gauss-Newton optimizer.

    Args:
        learning_rate: Step size multiplier (1.0 = full GN step)
        damping: Fixed damping (>0 = LM-style regularization). The update
            floors it at 1e-6, so 0 is not an undamped GN step.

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

    The update floors ``damping`` at 1e-12 (``GaussNewton`` and
    ``LevenbergMarquardt`` floor it at 1e-6).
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
        self.learning_rate = learning_rate
        self.initial_damping = initial_damping
        self.damping_increase = damping_increase
        self.damping_decrease = damping_decrease
        self.min_damping = min_damping
        self.max_damping = max_damping

    def init(self, params) -> GaussNewtonState:
        return GaussNewtonState(
            count=jnp.asarray(0, dtype=jnp.int32),
            damping=self.initial_damping,
            last_loss=jnp.asarray(jnp.inf),
        )

    def update(
        self,
        residual_fn: Callable,
        params: Any,
        state: GaussNewtonState,
        lr_scale: Any = 1.0,
    ) -> Tuple[Any, GaussNewtonState]:
        """Perform one LM step with adaptive damping."""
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

        # Solve with current damping (dual formulation when underdetermined)
        damping = jnp.maximum(state.damping, 1e-6)
        if n_residuals < n_params:
            G = J @ J.T + damping * jnp.eye(n_residuals)
            v = jnp.linalg.solve(G, r)
            delta = -J.T @ v
        else:
            JtJ = J.T @ J + damping * jnp.eye(n_params)
            delta = jnp.linalg.solve(JtJ, -(J.T @ r))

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
        rho = jnp.where(jnp.abs(predicted) > 1e-10, actual / predicted, 1.0)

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
        final_damping = jnp.where(accept, new_damping, reject_damping)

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
        initial_damping: Starting damping value
        damping_increase: Factor when step is bad
        damping_decrease: Factor when step is good
        min_damping: Minimum stored damping. The solve floors damping at
            1e-6, so stored values below that do not change the step.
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

CAPABILITIES = StepCapabilities()


def make_grad_step_gn(model, opt: Any, cfg: StepConfig):
    """JIT'd: one Gauss-Newton / Levenberg-Marquardt update on a minibatch."""
    mc_samples, batch_size = cfg.mc_samples, cfg.batch_size
    quad_nodes, quad_weights = cfg.quad_nodes, cfg.quad_weights
    loss_reweight, reweight_alpha = cfg.loss_reweight, cfg.reweight_alpha
    use_target_network, compute_loss_fn = cfg.use_target_network, cfg.compute_loss_fn
    import equinox as eqx
    import optax

    from deqn_jax.optimizers._step_common import finalize_step, make_loss_call
    from deqn_jax.training.loss import compute_residuals, sample_antithetic_shocks

    n_eq = len(model.equation_names) if model.equation_names else 1
    log_loss_call = make_loss_call(
        model, mc_samples, quad_nodes, quad_weights, compute_loss_fn
    )
    use_quadrature = quad_nodes is not None and quad_weights is not None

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
            if use_quadrature:
                n_nodes = quad_nodes.shape[0]
                shocks = (
                    jnp.broadcast_to(
                        quad_nodes[:, None, :],
                        (n_nodes, batch_size, model.n_shocks),
                    )
                    * shock_scale
                )
                sample_weights = quad_weights
            else:
                shocks = sample_antithetic_shocks(
                    loss_key,
                    mc_samples,
                    batch_size,
                    model.n_shocks,
                    shock_scale,
                )
                n_samples = shocks.shape[0]
                sample_weights = jnp.ones(n_samples) / n_samples

            def sample_residuals(shock):
                return compute_residuals(
                    model, params, batch, shock, target_policy_fn=target_fn
                )

            all_residuals = jax.vmap(sample_residuals)(shocks)
            per_eq = []
            for r in all_residuals.values():
                mean_r = jnp.einsum("s,sb->b", sample_weights, r)
                per_eq.append(mean_r)
            return jnp.concatenate(per_eq)

        # LOG ONLY: the GN update below differentiates residual_fn (the raw
        # residual vector), so anything the configured loss adds on top —
        # aux terms, aux_params — is reported but never enters the update.
        # The state_init validator rejects composite loss on GN/IGN/LM for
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
