"""Adaptive per-equation loss reweighting strategies.

Pure functions used inside JIT'd train steps to update ``loss_weights``
on the ``TrainState`` based on per-equation gradient statistics or loss
trajectories.

Strategies:
- ``lr_annealing``: gradient-based balancing (Wang, Teng & Perdikaris 2021,
  Algorithm 1, adapted symmetrically to peer equilibrium equations) —
  computes target weights inversely proportional to each active equation's
  mean absolute gradient ``mean_p |dL_i/dtheta_p|``, normalized to sum to
  ``n_eq``, and updates weights by EMA. Requires per-equation gradient
  statistics (``eq_grad_stats``); refuses to approximate from loss levels
  when they are unavailable.
- ``relobralo``: Relative Loss Balancing with Random Lookback
  (Bischof & Kraus 2021, arXiv:2110.09813, Eq. 11) — softmax of
  scale-invariant per-equation loss ratios with stochastic Bernoulli
  lookback between previous weights and initial-loss ratios.
- anything else (e.g. ``"none"``): pass-through, weights unchanged.

State lives inside ``TrainState.reweight_state`` (``ReweightState``)
without changing its four-leaf pytree: ``running_ema`` stores the
running weights ``lambda(t)`` (initialized to ones), ``prev_losses``
stores ``L(t-1)``, ``init_losses`` stores ``L(0)``, and ``initialized``
tracks whether step 0 has run.

Lives here, not in ``trainer.py``, so the per-optimizer grad-step
modules in ``deqn_jax.optimizers`` can use it without circular imports
through trainer.py.
"""

from typing import Any, Optional, Tuple

import jax
import jax.numpy as jnp
from jax import Array

from deqn_jax.training.loss import eq_losses_to_array
from deqn_jax.types import ReweightState

DEFAULT_RELOBRALO_KEEP_PROB = 0.99
DEFAULT_RELOBRALO_TEMP = 1.0
_RATIO_CAP = 1e6


def per_equation_grad_stats(eq_jac: Any) -> Array:
    """Sum of absolute gradient entries per equation from a ``[n_eq, *shape]`` Jacobian.

    Proportional to ``mean_p |dL_i/dtheta_p|`` (Wang, Teng & Perdikaris 2021);
    the common parameter count cancels in the inverse-ratio normalization.
    """
    leaves = jax.tree.leaves(eq_jac)
    if not leaves:
        raise ValueError("eq_jac must contain at least one array leaf")
    return sum(jnp.abs(leaf).reshape(leaf.shape[0], -1).sum(axis=1) for leaf in leaves)


def _update_weights_lr_annealing(
    eq_loss_arr: Array,
    eq_grad_stats: Array,
    reweight_state: ReweightState,
    alpha: float,
    n_eq: int,
) -> Tuple[Array, ReweightState]:
    """Gradient-based learning rate annealing (Wang, Teng & Perdikaris 2021).

    Computes instantaneous target weights inversely proportional to each
    active equation's mean absolute gradient (sum = ``n_eq``, zero target
    for zero-gradient tasks, retaining previous weights if all stationary),
    then updates the weights by EMA:
    ``lambda(t) = alpha * lambda(t-1) + (1 - alpha) * target(t)``.
    Non-finite gradient statistics propagate NaN rather than masking as zero.
    """
    finite = jnp.all(jnp.isfinite(eq_grad_stats))
    active = eq_grad_stats > 0.0
    small = jnp.min(jnp.where(active, eq_grad_stats, jnp.inf))
    r = jnp.where(active, small / jnp.where(active, eq_grad_stats, 1.0), 0.0)
    target = n_eq * r / jnp.where(r.sum() > 0.0, r.sum(), 1.0)

    old = reweight_state.running_ema
    weights = jnp.where(active.any(), alpha * old + (1.0 - alpha) * target, old)
    weights = jax.lax.stop_gradient(jnp.where(finite, weights, jnp.nan))
    new_rw = reweight_state._replace(
        running_ema=weights,
        prev_losses=eq_loss_arr,
        initialized=jnp.array(True),
    )
    return weights, new_rw


def _update_weights_relobralo(
    eq_loss_arr: Array,
    reweight_state: ReweightState,
    alpha: float,
    n_eq: int,
    *,
    old: Optional[Array] = None,
    key: Array,
    T: float = DEFAULT_RELOBRALO_TEMP,
    keep_prob: float = DEFAULT_RELOBRALO_KEEP_PROB,
) -> Tuple[Array, ReweightState]:
    """ReLoBRaLo (Bischof & Kraus 2021, Eq. 11): relative balancing with random lookback.

    On step 0 (``not initialized``), records ``init_losses = prev_losses = L(0)``
    and keeps uniform unit weights. On step ``t >= 1``:
        b(t, s) = n_eq * softmax(min(L(t) / L(s), 1e6) / T)
        rho     ~ Bernoulli(keep_prob)
        hist    = rho * w(t-1) + (1 - rho) * b(t, 0)
        w(t)    = alpha * hist + (1 - alpha) * b(t, t-1)

    Zero-reference denominators are masked per equation (``0/0 -> 1``,
    revival from zero capped at ``1e6``), preserving exact invariance under
    independent positive rescaling of each equation's loss.
    """
    init = jnp.where(
        reweight_state.initialized, reweight_state.init_losses, eq_loss_arr
    )
    prev = jnp.where(
        reweight_state.initialized, reweight_state.prev_losses, eq_loss_arr
    )
    prev_weights = reweight_state.running_ema if old is None else old

    def _bal(ref: Array) -> Array:
        q = eq_loss_arr / jnp.where(ref > 0.0, ref, 1.0)
        q = jnp.where(ref > 0.0, q, jnp.where(eq_loss_arr == 0.0, 1.0, _RATIO_CAP))
        return n_eq * jax.nn.softmax(jnp.minimum(q, _RATIO_CAP) / T)

    keep = jax.random.bernoulli(key, keep_prob)
    hist = jnp.where(keep, prev_weights, _bal(init))
    updated = alpha * hist + (1.0 - alpha) * _bal(prev)
    weights = jax.lax.stop_gradient(
        jnp.where(reweight_state.initialized, updated, jnp.ones_like(eq_loss_arr))
    )

    new_rw = reweight_state._replace(
        running_ema=weights,
        prev_losses=eq_loss_arr,
        init_losses=init,
        initialized=jnp.array(True),
    )
    return weights, new_rw


def update_reweighting(
    eq_losses,
    state,
    loss_reweight,
    reweight_alpha,
    n_eq,
    equation_names=(),
    *,
    eq_grad_stats: Optional[Array] = None,
    key: Optional[Array] = None,
):
    """Apply adaptive loss reweighting and return ``(new_weights, new_rw)``.

    The weights are positional in ``equation_names`` (``model.equation_names``),
    the order ``compute_loss`` reads ``TrainState.loss_weights`` in.
    """
    if loss_reweight not in ("lr_annealing", "relobralo"):
        return state.loss_weights, state.reweight_state

    eq_loss_arr = eq_losses_to_array(eq_losses, equation_names)

    if loss_reweight == "lr_annealing":
        if eq_grad_stats is None:
            raise ValueError(
                "loss_reweight='lr_annealing' requires per-equation gradient "
                "statistics (eq_grad_stats); this step variant does not supply them."
            )
        return _update_weights_lr_annealing(
            eq_loss_arr,
            eq_grad_stats,
            state.reweight_state,
            reweight_alpha,
            n_eq,
        )

    if key is None:
        raise ValueError(
            "loss_reweight='relobralo' requires an explicit PRNG key for stochastic "
            "lookback."
        )
    return _update_weights_relobralo(
        eq_loss_arr,
        state.reweight_state,
        reweight_alpha,
        n_eq,
        old=state.loss_weights,
        key=key,
    )
