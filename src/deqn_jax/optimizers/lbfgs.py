"""L-BFGS grad step via optax with same-batch curvature refresh and scaled line search.

Recomputes the previous-point gradient on the current minibatch (+1 grad/step)
so curvature pairs share one objective; inadequate curvature or failed searches
reset history. Local coordinates absorb ``lr_scale`` so the accepted point is applied.
"""

from typing import Any, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jax import Array

from deqn_jax.optimizers._step_common import (
    StepCapabilities,
    StepConfig,
    finalize_step,
    make_loss_call,
)
from deqn_jax.types import Metrics, ModelSpec, TrainState

CAPABILITIES = StepCapabilities(
    weights=True,
    reweighting=True,
    loss_choice=True,
    composite=True,
    aux_terms=True,
    two_stage=True,
    def_bounds=True,
)


def make_grad_step_lbfgs(model: ModelSpec, opt: Any, cfg: StepConfig):
    """JIT'd: one L-BFGS gradient update on a minibatch (with line search)."""
    n_eq = len(model.equation_names) if model.equation_names else 1
    loss_call = make_loss_call(
        model, cfg.mc_samples, cfg.quad_nodes, cfg.quad_weights, cfg.compute_loss_fn
    )

    @jax.jit
    def grad_step(
        state: TrainState,
        batch: Array,
        lr_scale: Array,
        shock_scale: Array = jnp.array(1.0),
    ) -> Tuple[TrainState, Metrics]:
        loss_key, new_key = jax.random.split(state.key)
        target_fn = state.target_params if cfg.use_target_network else None

        params_arrays = eqx.filter(state.params, eqx.is_array)
        params_static = eqx.filter(state.params, lambda x: not eqx.is_array(x))

        def loss_fn(params):
            loss, eq_losses = loss_call(
                params,
                batch,
                loss_key,
                weights=state.loss_weights,
                shock_scale=shock_scale,
                target_policy_fn=target_fn,
                aux_params=state.aux_params,
            )
            return loss, eq_losses

        (loss, eq_losses), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(
            state.params
        )
        grads_arrays = eqx.filter(grads, eqx.is_array)
        grad_norm = optax.global_norm(grads_arrays)

        def value_fn(p_arrays):
            full_params = eqx.combine(p_arrays, params_static)
            v, _ = loss_call(
                full_params,
                batch,
                loss_key,
                weights=state.loss_weights,
                shock_scale=shock_scale,
                target_policy_fn=target_fn,
                aux_params=state.aux_params,
            )
            return v

        def take_step(_):
            # Replace only curvature.updates on the current minibatch so pairs share one objective.
            curvature = state.opt_state[0]

            def refresh_history(_):
                previous_grad = jax.grad(value_fn)(curvature.params)
                s = optax.tree.sub(params_arrays, curvature.params)
                y = optax.tree.sub(grads_arrays, previous_grad)
                sy = optax.tree.vdot(s, y)
                adequate = jnp.isfinite(sy) & (
                    sy > 1e-10 * optax.global_norm(s) * optax.global_norm(y)
                )
                return jax.lax.cond(
                    adequate,
                    lambda _: (
                        curvature._replace(updates=previous_grad),
                        *state.opt_state[1:],
                    ),
                    lambda _: opt.init(params_arrays),
                    operand=None,
                )

            same_batch_state = jax.lax.cond(
                curvature.count > 0,
                refresh_history,
                lambda _: state.opt_state,
                operand=None,
            )

            def to_actual(candidate):
                return jax.tree.map(
                    lambda p, c: p + lr_scale * (c - p),
                    params_arrays,
                    candidate,
                )

            def scaled_value_fn(candidate):
                return value_fn(to_actual(candidate))

            updates, opt_state = opt.update(
                grads_arrays,
                same_batch_state,
                params_arrays,
                value=loss,
                grad=jax.tree.map(lambda g: lr_scale * g, grads_arrays),
                value_fn=scaled_value_fn,
            )
            candidate = to_actual(optax.apply_updates(params_arrays, updates))
            search = opt_state[-1]
            # Unscale local-coordinate gradient back to parameter coordinates.
            opt_state = (
                *opt_state[:-1],
                search._replace(grad=jax.tree.map(lambda g: g / lr_scale, search.grad)),
            )
            # Accept any strict decrease; zoom's fallback need not satisfy Wolfe curvature.
            accepted = jnp.isfinite(search.value) & (search.value < loss)
            return jax.lax.cond(
                accepted,
                lambda _: (candidate, opt_state),
                lambda _: (params_arrays, opt.init(params_arrays)),
                operand=None,
            )

        # lr_scale == 0 is a strict no-op, preserving curvature/search state.
        new_params_arrays, new_opt_state = jax.lax.cond(
            lr_scale == 0,
            lambda _: (params_arrays, state.opt_state),
            take_step,
            operand=None,
        )
        new_params = eqx.combine(new_params_arrays, state.params)

        return finalize_step(
            state,
            params=new_params,
            opt_state=new_opt_state,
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
