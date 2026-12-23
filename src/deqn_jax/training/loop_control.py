"""Per-episode runtime controllers for the DEQN-JAX training loop.

The small, Python-side (non-JIT) controllers that ``_run_training_loop``
orchestrates each episode -- mid-training optimizer switch, LR / curriculum
scaling, target-network update, NaN rollback, and early stop -- plus the three
mutable runtime-state dataclasses they read/write. Kept out of trainer.py so
the orchestrator body reads as the algorithm in order.
"""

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
    """Optimizer state that can be swapped mid-training.

    Mutated in place by ``_maybe_switch_optimizer``; everything else
    reads from it. Lives separately from ``TrainState`` because the
    optimizer object itself, the train_step closure, and the schedule
    function are Python-side (not part of the JIT-traced state).
    """

    opt: Any
    kind: OptimizerKind
    train_step: Callable
    lr_schedule_fn: Optional[Callable]
    switched: bool = False


@dataclass
class _NanRollback:
    """NaN recovery counters + last-known-good snapshot.

    ``last_good_state`` is refreshed at every periodic checkpoint and
    consumed by ``_handle_nan`` (roll-back path) and the end-of-training
    fallback save-best.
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
    """True iff every array leaf of ``params`` contains only finite values."""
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
    """Swap optimizer + train_step at config.switch_episode.

    The new optimizer is built from ``switch_optimizer_config(config)``
    (validated at setup) and the new step by ``build_step(opt, kind)``, the
    constructor of the initial step. Refreshes ``nan.last_good_state`` to the
    post-switch state (if its parameters are finite, else clears it) so a
    subsequent NaN rollback never restores the pre-switch ``opt_state`` into
    the new optimizer's step. Returns ``(state, did_switch)``. Mutates
    ``runtime`` (and ``nan``, when supplied) in place. The caller resets
    early-stop counters when did_switch is True.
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
    state = state._replace(opt_state=new_opt_state)

    runtime.opt = new_opt
    runtime.kind = new_kind
    # Disable schedule after mid-training switch (uses constant LR).
    runtime.lr_schedule_fn = None
    runtime.train_step = build_step(new_opt, new_kind)
    runtime.switched = True
    if nan is not None:
        if _params_are_finite(state.params):
            nan.last_good_state = state
            nan.last_good_episode = ep_num - 1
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
) -> Tuple[Array, float]:
    """Return ``(lr_scale jnp scalar, current_lr float for logging)``.

    With a schedule, ``lr_scale`` is the scheduled LR itself (the optimizer
    was built with LR 1.0): the schedule is called as
    ``fn(ep_num, last_loss)``, falling back to ``fn(ep_num)`` for optax
    schedules that take one argument. Without one, ``lr_scale`` is a pure
    multiplier on the optimizer's own LR. NaN-rollback LR reduction is
    folded in via ``nan.lr_scale`` either way.
    """
    if lr_schedule_fn is not None:
        last_loss = history["loss"][-1] if history["loss"] else None
        try:
            current_lr = float(lr_schedule_fn(ep_num, last_loss)) * nan.lr_scale
        except TypeError:
            # optax schedules accept a single positional arg; fall back.
            current_lr = float(lr_schedule_fn(ep_num)) * nan.lr_scale
        return jnp.array(current_lr), current_lr
    current_lr = config.optimizer.learning_rate * nan.lr_scale
    return jnp.array(nan.lr_scale), current_lr


def _episode_shock_scale(config, ep_num: int) -> Array:
    """Curriculum ramp + per-shock mask, fused into one shock_scale array.

    Returns a scalar when shock_mask is None, otherwise a vector
    [n_shocks]. Broadcasting in loss.py handles either shape.
    """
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
    """Detect non-finite loss or parameters and decide rollback vs stop vs proceed.

    Returns ``(state, action)`` where action is one of
    ``"rollback" | "stop" | "proceed"``. State is the rolled-back snapshot
    on rollback, otherwise unchanged. ``nan`` is mutated in place.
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
        return nan.last_good_state, "rollback"
    if nan.count >= nan.max_rollbacks:
        if config.verbose:
            print(
                f"  >> NaN at episode {ep_num} after {nan.max_rollbacks} rollbacks. Stopping."
            )
        return state, "stop"
    # No checkpoint to roll back to — just proceed (NaN will propagate).
    return state, "proceed"


def _check_early_stop(
    config,
    switched: bool,
    best_loss: float,
    patience: int,
    loss_val: float,
    ep_num: int,
) -> Tuple[float, int, bool]:
    """Update early-stop counters; return ``(best_loss, patience, should_break)``.

    Only active after a configured optimizer switch has fired, or when
    no switch is configured.
    """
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
