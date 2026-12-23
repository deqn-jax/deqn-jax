"""Optimizer registry for DEQN-JAX.

Maps optimizer names to factory functions and optimizer kinds.
The kind determines which train_step variant is used.
"""

from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

import optax


class OptimizerKind(str, Enum):
    """Determines which train_step variant runs."""

    STANDARD = "standard"  # plain optax-style update; `deqn-jax optimizers` lists them
    MAO = "mao"  # per-equation Jacobian
    LBFGS = "lbfgs"  # extra args for line search
    GN = "gn"  # Gauss-Newton / LM (needs residual_fn)
    NGD = "ngd"  # scalar loss gradient, Gaussian policy metric


# Registry: name -> (factory_fn(config) -> optimizer, kind)
_REGISTRY: Dict[str, Tuple[Callable, OptimizerKind]] = {}


def register_optimizer(
    name: str,
    kind: OptimizerKind = OptimizerKind.STANDARD,
):
    """Decorator to register an optimizer factory."""

    def decorator(fn: Callable) -> Callable:
        _REGISTRY[name] = (fn, kind)
        return fn

    return decorator


def _build_lr_schedule(config, total_steps: int):
    """Build an LR schedule from config fields.

    Returns the float learning rate for ``constant`` and a stateless optax
    schedule for ``cosine``. ``train_from_config`` builds a schedule only
    when ``lr_schedule`` is not ``constant``; the training loop then calls
    it once per episode with the episode number
    (``training.loop_control._episode_lr_scale``), so ``total_steps`` and
    ``lr_warmup`` count episodes. A cosine warm-up must be shorter than the
    run: the decay spans the episodes left after it.
    """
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
    """Create optimizer from config.

    LR schedules are NOT applied here — they break XLA kernel fusion
    and cause 5-6x slowdowns. Instead, when a schedule is active the
    optimizer is created once with LR fixed to 1.0 and the per-episode
    scheduled LR is passed into the train step as the dynamic ``lr_scale``
    scalar (updates are multiplied by it). See ``_build_lr_schedule`` for
    computing schedule values and ``training.loop_control._episode_lr_scale``
    for where ``lr_scale`` is computed per episode.

    Args:
        config (OptimizerConfig): config with at least a ``name`` field.
        total_steps: Unused (kept for API compat). Schedule is handled
            by the training loop.

    Returns:
        Tuple of (optimizer, OptimizerKind)
    """
    name = config.name
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY.keys()))
        raise ValueError(f"Unknown optimizer '{name}'. Available: {available}")

    factory, kind = _REGISTRY[name]
    opt = factory(config)

    # Chain grad clip for STANDARD optimizers
    if kind == OptimizerKind.STANDARD and config.grad_clip is not None:
        opt = optax.chain(optax.clip_by_global_norm(config.grad_clip), opt)

    return opt, kind


def list_optimizers() -> List[str]:
    """Return sorted list of registered optimizer names."""
    return sorted(_REGISTRY.keys())


# ---------------------------------------------------------------------------
# Built-in optax registrations
# ---------------------------------------------------------------------------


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
