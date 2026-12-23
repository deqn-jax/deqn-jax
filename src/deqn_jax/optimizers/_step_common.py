"""Shared pieces, capability declarations, and dispatch for train-step variants.

Every ``make_grad_step_*`` factory builds the same two things: a call into
``compute_loss`` with the construction-time constants (model, mc_samples,
quadrature rule) already bound, and the tail that turns a finished update
into ``(TrainState, Metrics)``. Each variant also declares a
``StepCapabilities`` record so config/model validation reads declarations
instead of branching on optimizer names.

Both helpers are traced inside the variants' ``jax.jit``; they add no
operations of their own, so the XLA graph is unchanged.
"""

import inspect
from typing import Any, Callable, NamedTuple, Optional, Tuple

import jax
from jax import Array

from deqn_jax.optimizers.registry import OptimizerKind
from deqn_jax.training.loss import compute_loss
from deqn_jax.training.reweighting import update_reweighting
from deqn_jax.types import Metrics, ModelSpec, TrainState


class StepCapabilities(NamedTuple):
    """Features a train-step variant genuinely feeds into parameter updates."""

    weights: bool = False
    reweighting: bool = False
    lr_annealing: bool = False
    loss_choice: bool = False
    composite: bool = False
    aux_terms: bool = False
    coverage: bool = False
    grad_clip: bool = False
    two_stage: bool = False
    def_bounds: bool = False


class StepConfig(NamedTuple):
    """Construction-time parameters shared across all grad-step factories."""

    mc_samples: int
    batch_size: int = 0
    quad_nodes: Optional[Array] = None
    quad_weights: Optional[Array] = None
    loss_reweight: str = "none"
    reweight_alpha: float = 0.9
    use_target_network: bool = False
    compute_loss_fn: Optional[Callable] = None
    grad_clip: Optional[float] = None


def step_variant(
    kind: OptimizerKind, gradient_surgery: str = "none"
) -> Tuple[Callable, StepCapabilities]:
    """Return ``(make_grad_step, StepCapabilities)`` for ``(kind, gradient_surgery)``."""
    if gradient_surgery == "pcgrad" and kind == OptimizerKind.STANDARD:
        from deqn_jax.optimizers.pcgrad import CAPABILITIES, make_grad_step_pcgrad

        return make_grad_step_pcgrad, CAPABILITIES
    if kind == OptimizerKind.MAO:
        from deqn_jax.optimizers.mao import CAPABILITIES, make_grad_step_mao

        return make_grad_step_mao, CAPABILITIES
    if kind == OptimizerKind.LBFGS:
        from deqn_jax.optimizers.lbfgs import CAPABILITIES, make_grad_step_lbfgs

        return make_grad_step_lbfgs, CAPABILITIES
    if kind == OptimizerKind.NGD:
        from deqn_jax.optimizers.natural_gradient import (
            CAPABILITIES,
            make_grad_step_ngd,
        )

        return make_grad_step_ngd, CAPABILITIES
    if kind == OptimizerKind.GN:
        from deqn_jax.optimizers.gauss_newton import CAPABILITIES, make_grad_step_gn

        return make_grad_step_gn, CAPABILITIES
    from deqn_jax.optimizers.standard import CAPABILITIES, make_grad_step_standard

    return make_grad_step_standard, CAPABILITIES


def make_loss_call(
    model: ModelSpec,
    mc_samples: int,
    quad_nodes: Optional[Array],
    quad_weights: Optional[Array],
    compute_loss_fn: Optional[Callable] = None,
) -> Callable:
    """Bind the construction-time constants of a ``compute_loss`` call.

    Returns ``loss_call(params, batch, loss_key, *, weights, shock_scale,
    target_policy_fn, aux_params=None) -> (loss, eq_losses)``. Pass
    ``compute_loss_fn=None`` for the base (per-equation MSE) loss and the
    configured composite loss otherwise.

    ``aux_params`` is forwarded only when the wrapped loss declares it, so a
    loss builder that does not know about a second trainable module keeps its
    exact signature. A wrapper that swallows everything into ``**kwargs``
    without naming ``aux_params`` is *opaque*: we cannot tell whether the loss
    it wraps wants the argument, so forwarding is refused loudly rather than
    silently dropping the aux module. (Wrappers should carry
    ``functools.wraps`` so the inner signature shows through and this never
    trips.)
    """
    fn = compute_loss_fn or compute_loss
    sig_params = inspect.signature(fn).parameters
    wants_aux = "aux_params" in sig_params
    opaque = not wants_aux and any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
    )

    def loss_call(
        params: Any,
        batch: Array,
        loss_key: Array,
        *,
        weights: Optional[Array],
        shock_scale: Array,
        target_policy_fn: Optional[Callable],
        aux_params: Any = None,
    ):
        if opaque and aux_params is not None:
            raise ValueError(
                f"Loss function {getattr(fn, '__qualname__', fn)!r} takes "
                "**kwargs and does not name 'aux_params', so it cannot be "
                "told whether the wrapped loss uses it. Give the wrapper a "
                "functools.wraps of the loss it wraps, or an explicit "
                "aux_params parameter."
            )
        return fn(
            model,
            params,
            batch,
            loss_key,
            mc_samples,
            weights=weights,
            shock_scale=shock_scale,
            quad_nodes=quad_nodes,
            quad_weights=quad_weights,
            target_policy_fn=target_policy_fn,
            **({"aux_params": aux_params} if wants_aux else {}),
        )

    return loss_call


def finalize_step(
    state: TrainState,
    *,
    params: Any,
    opt_state: Any,
    key: Array,
    loss: Array,
    eq_losses: Any,
    grad_norm: Array,
    loss_reweight: str,
    reweight_alpha: float,
    n_eq: int,
    equation_names: Tuple[str, ...] = (),
    eq_grad_stats: Optional[Array] = None,
) -> Tuple[TrainState, Metrics]:
    """Advance the loss reweighting, rebuild the state, and build Metrics."""
    if loss_reweight == "relobralo":
        key, rw_key = jax.random.split(key)
    else:
        rw_key = None
    new_weights, new_rw = update_reweighting(
        eq_losses,
        state,
        loss_reweight,
        reweight_alpha,
        n_eq,
        equation_names,
        eq_grad_stats=eq_grad_stats,
        key=rw_key,
    )
    new_state = state._replace(
        params=params,
        opt_state=opt_state,
        key=key,
        step=state.step + 1,
        loss_weights=new_weights,
        reweight_state=new_rw,
    )
    return new_state, Metrics(loss=loss, residuals=eq_losses, grad_norm=grad_norm)
