"""Policy-output minibatch moments against Dynare targets.

No gradient through rollout/invariant distributions, nor ergodic certification.
"""

from __future__ import annotations

import functools
from typing import Callable, Dict, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
from jax import Array


def _resolve_target_indices(
    policy_names: Sequence[str],
    target_moments: Dict[str, Dict[str, float]],
    name_aliases: Optional[Dict[str, str]] = None,
) -> Dict[int, Tuple[float, float]]:
    """Map overlapping policy indices to (Dynare mean, std), applying optional name aliases."""
    aliases = name_aliases or {}
    out: Dict[int, Tuple[float, float]] = {}
    for i, pname in enumerate(policy_names):
        dvar = aliases.get(pname, pname)
        if dvar in target_moments:
            entry = target_moments[dvar]
            out[i] = (float(entry["mean"]), float(entry["std"]))
    return out


def _moment_matching_aux_loss(
    states: Array,
    policy_fn: Callable[[Array], Array],
    target_idx_to_moments: Dict[int, Tuple[float, float]],
    mean_weight: float,
    std_weight: float,
    scale_eps: float,
) -> Array:
    """Sum mean_weight*((mean-dm)/max(abs(dm),eps))² plus the analogous std term.

    Use max(target_std, eps) for std scaling. For [B,H,D] inputs, evaluate only
    the last states, so policy_fn must accept plain state vectors.
    """
    if states.ndim == 3:
        flat_states = states[:, -1, :]
    else:
        flat_states = states

    policies = jax.vmap(policy_fn)(flat_states)  # [B, n_policies]

    total = jnp.array(0.0, dtype=policies.dtype)
    for idx, (dm, ds) in target_idx_to_moments.items():
        col = policies[:, idx]
        net_mean = jnp.mean(col)
        net_std = jnp.std(col)
        scale_m = max(abs(dm), scale_eps)
        scale_s = max(ds, scale_eps)
        total = total + mean_weight * ((net_mean - dm) / scale_m) ** 2
        total = total + std_weight * ((net_std - ds) / scale_s) ** 2
    return total


def make_moment_matching_wrapper(
    base_loss_fn: Optional[Callable],
    target_idx_to_moments: Dict[int, Tuple[float, float]],
    weight: float = 0.1,
    mean_weight: float = 1.0,
    std_weight: float = 1.0,
    scale_eps: float = 1.0e-3,
) -> Callable:
    """Add the weighted moment penalty to a compute_loss-compatible base callable.

    aux_moment_match logs that weighted contribution; aux_* excludes it from
    equation reweighting/surgery. With no overlapping targets return base
    unchanged; None selects compute_loss.
    """
    if base_loss_fn is None:
        from deqn_jax.training.loss import compute_loss

        base_loss_fn = compute_loss

    if not target_idx_to_moments:
        return base_loss_fn

    @functools.wraps(base_loss_fn)
    def wrapped(model, params, states, key, *args, **kwargs):
        base_total, eq_losses = base_loss_fn(
            model, params, states, key, *args, **kwargs
        )
        aux = _moment_matching_aux_loss(
            states,
            params,
            target_idx_to_moments,
            mean_weight=mean_weight,
            std_weight=std_weight,
            scale_eps=scale_eps,
        )
        scaled = jnp.asarray(weight, dtype=aux.dtype) * aux
        new_total = base_total + scaled
        new_eq_losses = dict(eq_losses)
        new_eq_losses["aux_moment_match"] = scaled
        return new_total, new_eq_losses

    return wrapped


__all__ = [
    "make_moment_matching_wrapper",
    "_resolve_target_indices",
    "_moment_matching_aux_loss",
]
