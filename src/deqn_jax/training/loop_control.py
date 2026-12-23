"""Python-side optimizer switching, schedules, target updates and recovery controls."""

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from deqn_jax.optimizers.registry import OptimizerKind
from deqn_jax.training.assemble import build_optimizer
from deqn_jax.training.validate import switch_optimizer_config
from deqn_jax.types import TrainState


@dataclass
class _OptimizerRuntime:
    """Mutable optimizer/step/schedule objects kept outside the JIT-traced TrainState."""

    opt: Any
    kind: OptimizerKind
    train_step: Callable
    lr_schedule_fn: Optional[Callable]
    switched: bool = False


@dataclass
class _NanRollback:
    """Recovery counters and snapshot; refreshed at finite periodic checkpoints
    and optimizer switches, consumed by rollback and final save-best fallback.
    """

    enabled: bool
    lr_scale: float = 1.0
    count: int = 0
    max_rollbacks: int = 10
    lr_reduction: float = 0.75
    last_good_state: Optional[TrainState] = None
    last_good_episode: int = 0


@dataclass
class _SaveBestTracker:
    best_loss: float = float("inf")
    best_episode: int = 0
    grace: int = 0


def _params_are_finite(params: Any) -> bool:
    leaves = jax.tree.leaves(eqx.filter(params, eqx.is_array))
    return all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in leaves)


def _maybe_switch_optimizer(
    config,
    n_equations: int,
    build_step: Callable[[Any, OptimizerKind], Callable],
    state: TrainState,
    runtime: _OptimizerRuntime,
    ep_num: int,
    nan: Optional[_NanRollback] = None,
) -> Tuple[TrainState, bool]:
    """At switch_episode, replace optimizer state and cycle; disable the LR schedule.

    Mutate runtime and return (state, did_switch); caller resets early stopping.
    Refresh/clear nan.last_good_state by parameter finiteness so rollback cannot
    restore a pre-switch optimizer layout into the new step.
    """
    if (
        runtime.switched
        or config.switch_optimizer is None
        or config.switch_episode is None
        or ep_num != config.switch_episode
    ):
        return state, False

    switch_cfg = switch_optimizer_config(config)
    new_opt, new_kind = build_optimizer(switch_cfg, n_equations)
    new_opt_state = new_opt.init(eqx.filter(state.params, eqx.is_array))
    state = state._replace(opt_state=new_opt_state, episode=ep_num)

    runtime.opt = new_opt
    runtime.kind = new_kind
    runtime.lr_schedule_fn = None
    runtime.train_step = build_step(new_opt, new_kind)
    runtime.switched = True
    if nan is not None:
        if _params_are_finite(state.params):
            nan.last_good_state = state
            nan.last_good_episode = ep_num
        else:
            nan.last_good_state = None
    if config.verbose:
        print(
            f"  >> Switched to {switch_cfg.name} "
            f"(lr={switch_cfg.learning_rate:.0e}) at episode {ep_num}"
        )
    return state, True


def _episode_lr_scale(
    config,
    lr_schedule_fn: Optional[Callable],
    history: Dict[str, list],
    nan: _NanRollback,
    ep_num: int,
    switched: bool = False,
) -> Tuple[Array, float]:
    """Return (dynamic LR scale, logged LR), including rollback reduction.

    With scheduling, optimizer base LR is 1 and scale is the scheduled LR;
    without it, scale multiplies optimizer LR. Try fn(ep, last_loss), then
    fn(ep) for one-argument optax schedules.
    """
    if lr_schedule_fn is not None:
        last_loss = history["loss"][-1] if history["loss"] else None
        try:
            current_lr = float(lr_schedule_fn(ep_num, last_loss)) * nan.lr_scale
        except TypeError:
            current_lr = float(lr_schedule_fn(ep_num)) * nan.lr_scale
        return jnp.array(current_lr), current_lr
    opt_cfg = switch_optimizer_config(config) if switched else config.optimizer
    current_lr = opt_cfg.learning_rate * nan.lr_scale
    return jnp.array(nan.lr_scale), current_lr


def _episode_shock_scale(config, ep_num: int) -> Array:
    """Multiply the curriculum ramp by shock_mask; return scalar or [n_shocks]."""
    if config.curriculum_episodes > 0 and ep_num < config.curriculum_episodes:
        t = ep_num / config.curriculum_episodes
        scale = config.curriculum_start + (1.0 - config.curriculum_start) * t
    else:
        scale = 1.0
    if config.shock_mask is not None:
        return jnp.array(scale) * jnp.array(config.shock_mask)
    return jnp.array(scale)


def _maybe_update_target(
    config, state: TrainState, ep_num: int, use_target: bool
) -> TrainState:
    if not use_target or ep_num % config.target_update_every != 0:
        return state
    if config.target_tau >= 1.0:
        return state._replace(target_params=state.params)
    tau = config.target_tau
    new_target = jax.tree.map(
        lambda p, t: tau * p + (1 - tau) * t,
        eqx.filter(state.params, eqx.is_array),
        eqx.filter(state.target_params, eqx.is_array),
    )
    return state._replace(target_params=eqx.combine(new_target, state.params))


def _handle_nan(
    config,
    state: TrainState,
    nan: _NanRollback,
    ep_num: int,
    loss_val: float,
) -> Tuple[TrainState, str]:
    """Return (state, rollback|stop|proceed) for nonfinite loss or parameters.

    Mutate recovery counters/LR. Without an eligible snapshot, nonfinite state
    proceeds; exhausting the rollback budget stops training.
    """
    if math.isfinite(loss_val) and _params_are_finite(state.params):
        return state, "proceed"
    if (
        nan.enabled
        and nan.last_good_state is not None
        and nan.count < nan.max_rollbacks
    ):
        nan.count += 1
        nan.lr_scale *= nan.lr_reduction
        if config.verbose:
            effective_lr = config.optimizer.learning_rate * nan.lr_scale
            print(
                f"  >> NaN at episode {ep_num}! "
                f"Rolling back to ep {nan.last_good_episode}, "
                f"reducing LR to {effective_lr:.1e} "
                f"(rollback {nan.count}/{nan.max_rollbacks})"
            )
        return nan.last_good_state._replace(episode=ep_num), "rollback"
    if nan.count >= nan.max_rollbacks:
        if config.verbose:
            print(
                f"  >> NaN at episode {ep_num} after {nan.max_rollbacks} rollbacks. Stopping."
            )
        return state, "stop"
    return state, "proceed"


def _check_early_stop(
    config,
    switched: bool,
    best_loss: float,
    patience: int,
    loss_val: float,
    ep_num: int,
) -> Tuple[float, int, bool]:
    """Update (best_loss, patience, should_break); wait for a configured optimizer switch."""
    active = config.early_stop_patience is not None and (
        switched or config.switch_optimizer is None
    )
    if not active or math.isnan(loss_val):
        return best_loss, patience, False
    if loss_val < best_loss - config.early_stop_min_delta:
        return loss_val, 0, False
    patience += 1
    if patience >= config.early_stop_patience:
        if config.verbose:
            print(
                f"  >> Early stopping at episode {ep_num}: "
                f"no improvement for {config.early_stop_patience} episodes "
                f"(best={best_loss:.2e})"
            )
        return best_loss, patience, True
    return best_loss, patience, False
