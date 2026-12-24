"""One-shot simultaneous PCGrad (Yu et al. 2020) wrapper for ``STANDARD`` optimizers.

Projects per-equation gradients in one Gram pass ``G - C G`` (exact for 2 tasks;
simultaneous rotation/reweighting for >2). With composite loss, auxiliary terms
stay unprojected via ``grad(total) - mean(C G)`` (requires unit loss weights).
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
from deqn_jax.training.loss import eq_losses_to_array
from deqn_jax.types import Metrics, ModelSpec, TrainState

CAPABILITIES = StepCapabilities(composite=True, grad_clip=True, two_stage=True)


def make_grad_step_pcgrad(model: ModelSpec, opt: Any, cfg: StepConfig):
    """JIT'd: one PCGrad gradient update on an explicit minibatch."""
    n_eq = len(model.equation_names) if model.equation_names else 1
    base_loss_call = make_loss_call(
        model, cfg.mc_samples, cfg.quad_nodes, cfg.quad_weights
    )
    total_loss_call = (
        make_loss_call(
            model,
            cfg.mc_samples,
            cfg.quad_nodes,
            cfg.quad_weights,
            cfg.compute_loss_fn,
        )
        if cfg.compute_loss_fn is not None
        else None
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
        params_arrays, params_static = eqx.partition(state.params, eqx.is_array)

        def base_call(params):
            return base_loss_call(
                params,
                batch,
                loss_key,
                weights=None,
                shock_scale=shock_scale,
                target_policy_fn=target_fn,
            )

        def eq_loss_vector(p_arrays):
            full_params = eqx.combine(p_arrays, params_static)
            loss, eq_losses = base_call(full_params)
            return eq_losses_to_array(eq_losses, model.equation_names), (
                loss,
                eq_losses,
            )

        eq_jac_arrays, (base_loss, base_eq_losses) = jax.jacrev(
            eq_loss_vector, has_aux=True
        )(params_arrays)
        _, unflatten_fn = jax.flatten_util.ravel_pytree(params_arrays)
        flat_eq_grads = jax.vmap(lambda row: jax.flatten_util.ravel_pytree(row)[0])(
            eq_jac_arrays
        )

        # L_inf prescaling avoids fp32 square overflow/underflow; non-finite rows propagate NaN.
        row_finite = jnp.all(jnp.isfinite(flat_eq_grads), axis=1)
        all_finite = jnp.all(row_finite)
        row_max = jnp.max(jnp.abs(flat_eq_grads), axis=1)
        nonzero = row_finite & (row_max > 0.0)
        safe_max = jnp.where(nonzero, row_max, 1.0)
        scaled = jnp.where(nonzero[:, None], flat_eq_grads / safe_max[:, None], 0.0)
        scaled_norm = jnp.sqrt(jnp.sum(scaled**2, axis=1))
        unit_grads = jnp.where(
            nonzero[:, None],
            scaled / jnp.where(nonzero, scaled_norm, 1.0)[:, None],
            0.0,
        )

        cos_gram = unit_grads @ unit_grads.T
        neg_cos = jnp.minimum(cos_gram, 0.0)
        neg_cos = neg_cos.at[jnp.diag_indices(n_eq)].set(0.0)
        # (g_i . g_j / ||g_j||^2) g_j = ||g_i|| (u_i . u_j) u_j
        projection_delta = safe_max[:, None] * (
            scaled_norm[:, None] * (neg_cos @ unit_grads)
        )

        if total_loss_call is None:
            projected = flat_eq_grads - projection_delta
            final_flat_grad = jnp.mean(projected, axis=0)
            loss, eq_losses = base_loss, base_eq_losses
        else:
            # grad(total) - mean(C G) = mean(G - C G) + grad(aux) without a 2nd base grad or cancellation.
            def total_call(params):
                return total_loss_call(
                    params,
                    batch,
                    loss_key,
                    weights=state.loss_weights,
                    shock_scale=shock_scale,
                    target_policy_fn=target_fn,
                    aux_params=state.aux_params,
                )

            (loss, eq_losses), total_grad = eqx.filter_value_and_grad(
                total_call, has_aux=True
            )(state.params)
            total_flat = jax.flatten_util.ravel_pytree(
                eqx.filter(total_grad, eqx.is_array)
            )[0]
            final_flat_grad = total_flat - jnp.mean(projection_delta, axis=0)

        final_flat_grad = jnp.where(all_finite, final_flat_grad, jnp.nan)
        grads_arrays = unflatten_fn(final_flat_grad)

        updates, new_opt_state = opt.update(
            grads_arrays, state.opt_state, params_arrays
        )
        updates = jax.tree.map(lambda u: lr_scale * u, updates)
        new_params_arrays = optax.apply_updates(params_arrays, updates)
        new_params = eqx.combine(new_params_arrays, state.params)

        final_finite = jnp.all(jnp.isfinite(final_flat_grad))
        v_max = jnp.max(jnp.abs(final_flat_grad))
        v_nonzero = final_finite & (v_max > 0.0)
        v_safe = jnp.where(v_nonzero, v_max, 1.0)
        grad_norm = jnp.where(
            final_finite,
            jnp.where(
                v_nonzero,
                v_safe * jnp.sqrt(jnp.sum((final_flat_grad / v_safe) ** 2)),
                0.0,
            ),
            jnp.nan,
        )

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
