"""Optimizer name -> ``(factory, OptimizerKind)`` registry and LR schedule builder."""

from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

import optax


class OptimizerKind(str, Enum):
    """Selects the grad-step variant in ``step_variant``."""

    STANDARD = "standard"
    MAO = "mao"
    LBFGS = "lbfgs"
    GN = "gn"
    NGD = "ngd"


_REGISTRY: Dict[str, Tuple[Callable, OptimizerKind]] = {}


def register_optimizer(
    name: str,
    kind: OptimizerKind = OptimizerKind.STANDARD,
):
    """Register ``fn(config) -> optimizer`` under ``name`` and ``kind``."""

    def decorator(fn: Callable) -> Callable:
        _REGISTRY[name] = (fn, kind)
        return fn

    return decorator


def _build_lr_schedule(config, total_steps: int):
    """Return float LR (``constant``) or optax schedule (``cosine``); counts are episodes."""
    lr = float(config.learning_rate)
    schedule = getattr(config, "lr_schedule", "constant")
    warmup = int(getattr(config, "lr_warmup", 0))
    min_factor = float(getattr(config, "lr_min_factor", 0.0))

    if schedule == "constant":
        return lr

    if schedule == "cosine":
        end_value = lr * min_factor
        if warmup >= total_steps:
            raise ValueError(
                f"optimizer.lr_warmup={warmup} is not shorter than the run "
                f"({total_steps} episodes); the cosine schedule decays over the "
                f"episodes after the warm-up. Set --set optimizer.lr_warmup=<n> "
                f"with n < {total_steps}, or train for more than {warmup} episodes."
            )
        if warmup > 0:
            return optax.warmup_cosine_decay_schedule(
                init_value=0.0,
                peak_value=lr,
                warmup_steps=warmup,
                decay_steps=total_steps,
                end_value=end_value,
            )
        else:
            return optax.cosine_decay_schedule(
                init_value=lr,
                decay_steps=total_steps,
                alpha=min_factor,
            )

    raise ValueError(f"Unknown lr_schedule '{schedule}'. Available: constant, cosine")


def create_optimizer(
    config,
    total_steps: Optional[int] = None,
) -> Tuple[Any, OptimizerKind]:
    """Build ``(optimizer, OptimizerKind)``; chains global-norm clip for ``STANDARD``.

    LR schedules are not baked into optax (breaks XLA fusion, ~5-6x slower);
    scheduled runs use LR=1.0 and scale updates via dynamic ``lr_scale``.
    ``total_steps`` is unused (kept for API compatibility).
    """
    name = config.name
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY.keys()))
        raise ValueError(f"Unknown optimizer '{name}'. Available: {available}")

    factory, kind = _REGISTRY[name]
    opt = factory(config)

    if kind == OptimizerKind.STANDARD and config.grad_clip is not None:
        opt = optax.chain(optax.clip_by_global_norm(config.grad_clip), opt)

    return opt, kind


def list_optimizers() -> List[str]:
    """Sorted registered optimizer names."""
    return sorted(_REGISTRY.keys())


@register_optimizer("adam")
def _adam(config):
    return optax.adam(
        config.learning_rate,
        b1=config.beta1,
        b2=config.beta2,
        eps=config.epsilon,
    )


@register_optimizer("sgd")
def _sgd(config):
    return optax.sgd(config.learning_rate)


@register_optimizer("adamw")
def _adamw(config):
    return optax.adamw(
        config.learning_rate,
        b1=config.beta1,
        b2=config.beta2,
        eps=config.epsilon,
        weight_decay=config.weight_decay,
    )


@register_optimizer("lion")
def _lion(config):
    return optax.lion(
        config.learning_rate,
        b1=config.beta1,
        b2=config.beta2,
        weight_decay=config.weight_decay,
    )


@register_optimizer("muon")
def _muon(config):
    return optax.contrib.muon(
        learning_rate=config.learning_rate,
        ns_steps=config.ns_steps,
    )


@register_optimizer("rmsprop")
def _rmsprop(config):
    return optax.rmsprop(
        learning_rate=config.learning_rate,
        decay=config.decay,
        eps=config.damping,
        eps_in_sqrt=False,
    )


@register_optimizer("ngd", kind=OptimizerKind.NGD)
def _ngd(config):
    from deqn_jax.optimizers.natural_gradient import ngd

    return ngd(
        learning_rate=config.learning_rate,
        damping=config.damping,
        policy_radius=config.policy_radius,
    )


@register_optimizer("shampoo", kind=OptimizerKind.STANDARD)
def _shampoo(config):
    from deqn_jax.optimizers.shampoo import shampoo

    return shampoo(
        learning_rate=config.learning_rate,
        precond_update_freq=config.precond_update_freq,
    )


@register_optimizer("lbfgs", kind=OptimizerKind.LBFGS)
def _lbfgs(config):
    return optax.lbfgs(
        learning_rate=config.learning_rate,
        memory_size=config.memory_size,
    )


@register_optimizer("mao", kind=OptimizerKind.MAO)
def _mao(config):
    from deqn_jax.optimizers.mao import _MAOFactory

    return _MAOFactory(config)


@register_optimizer("gn", kind=OptimizerKind.GN)
def _gn(config):
    from deqn_jax.optimizers.gauss_newton import gauss_newton

    return gauss_newton(
        learning_rate=config.learning_rate,
        damping=config.damping,
    )


@register_optimizer("ign", kind=OptimizerKind.GN)
def _ign(config):
    from deqn_jax.optimizers.gauss_newton import implicit_gauss_newton

    return implicit_gauss_newton(
        learning_rate=config.learning_rate,
        damping=config.damping,
        cg_iters=config.cg_iters,
        cg_tol=config.cg_tol,
    )


@register_optimizer("lm", kind=OptimizerKind.GN)
def _lm(config):
    from deqn_jax.optimizers.gauss_newton import levenberg_marquardt

    return levenberg_marquardt(
        learning_rate=config.learning_rate,
        initial_damping=config.damping,
    )
