"""Standard grad-step factory.

Used for any optimizer registered with ``OptimizerKind.STANDARD``
(``deqn-jax optimizers`` lists them). Builds a JIT'd
``grad_step(state, batch, lr_scale, shock_scale)`` that applies one
optax-style update on an explicit minibatch.

Lives in ``optimizers/`` (rather than ``training/``) so each optimizer
family owns its own grad-step variant — paired with ``mao.py``,
``lbfgs.py``, ``gauss_newton.py``, ``natural_gradient.py``, and ``pcgrad.py``.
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
from deqn_jax.training.reweighting import per_equation_grad_stats
from deqn_jax.types import Metrics, ModelSpec, TrainState

CAPABILITIES = StepCapabilities(
    weights=True,
    reweighting=True,
    lr_annealing=True,
    loss_choice=True,
    composite=True,
    aux_terms=True,
    coverage=True,
    grad_clip=True,
    two_stage=True,
    def_bounds=True,
)


def make_grad_step_standard(model: ModelSpec, opt: Any, cfg: StepConfig):
    """JIT'd: one STANDARD gradient update on an explicit minibatch.

    No rollout is run here; the cycle (``training/cycle.py``) supplies the
    minibatch. The gradient of the configured loss goes through
    ``opt.update``, is scaled by ``lr_scale``, and the step finishes with
    ``finalize_step`` (loss reweighting and Metrics).
    """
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

        params_arrays, params_static = eqx.partition(state.params, eqx.is_array)
        grads_arrays = eqx.filter(grads, eqx.is_array)

        if cfg.loss_reweight == "lr_annealing":

            def eq_loss_vector(p_arrays):
                full_params = eqx.combine(p_arrays, params_static)
                _, eq_l = loss_call(
                    full_params,
                    batch,
                    loss_key,
                    weights=None,
                    shock_scale=shock_scale,
                    target_policy_fn=target_fn,
                    aux_params=state.aux_params,
                )
                return eq_losses_to_array(eq_l, model.equation_names)

            eq_jac = jax.jacrev(eq_loss_vector)(params_arrays)
            eq_grad_stats = per_equation_grad_stats(eq_jac)
        else:
            eq_grad_stats = None

        updates, new_opt_state = opt.update(
            grads_arrays, state.opt_state, params_arrays
        )
        updates = jax.tree.map(lambda u: lr_scale * u, updates)
        new_params_arrays = optax.apply_updates(params_arrays, updates)
        new_params = eqx.combine(new_params_arrays, state.params)
        grad_norm = optax.global_norm(grads_arrays)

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
            eq_grad_stats=eq_grad_stats,
        )

    return grad_step
