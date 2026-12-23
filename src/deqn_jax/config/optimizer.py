"""OptimizerConfig: optimizer name + hyperparameters + LR schedule."""

from __future__ import annotations

import math
from typing import ClassVar, Optional

from pydantic import (
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from deqn_jax.config._base import (
    _coerce_float,
    _coerce_int,
    _coerce_optional_float,
    _ConfigBase,
)

# ---------------------------------------------------------------------------
# OptimizerConfig
# ---------------------------------------------------------------------------


class OptimizerConfig(_ConfigBase):
    """Optimizer configuration."""

    model_config = ConfigDict(extra="forbid", coerce_numbers_to_str=False)

    name: str = Field(
        default="adam",
        description="Optimizer name. Options: `adam`, `sgd`, `adamw`, `lion`, `muon`, `ngd`, `rmsprop`, `shampoo`, `lbfgs`, `mao`, `gn`, `ign`, `lm`.",
    )
    learning_rate: float = Field(
        default=1e-3,
        description="Peak learning rate (or constant LR when `lr_schedule='constant'`).",
    )
    grad_clip: Optional[float] = Field(
        default=None,
        description="Global-norm clipping threshold. None disables. Chained before the update for STANDARD optimizers; MAO clips each equation's gradient independently before updating its moments; NGD clips the scalar loss gradient before the metric solve. Logged `grad_norm` reports the unclipped scalar-gradient norm. Rejected for `lbfgs`, `gn`, `ign` and `lm`, whose update paths do not apply it.",
    )
    beta1: float = Field(default=0.9, description="Adam / MAO first-moment decay.")
    beta2: float = Field(default=0.999, description="Adam / MAO second-moment decay.")
    epsilon: float = Field(default=1e-8, description="Adam / MAO numerical floor.")
    damping: float = Field(
        default=1e-4,
        description="NGD: relative damping, lambda = damping * trace(F); try 1e-2 to 1e-1. GN / IGN / LM: absolute damping in weighted-MSE units; LM clips it to [1e-8, 1e8], and in fp32 a solve may raise it to a recorded safety ridge. RMSProp: denominator epsilon.",
    )
    policy_radius: Optional[float] = Field(
        default=None,
        description="NGD only: optional bound on the predicted RMS policy-level change on the batch in steady-state-scale units, including learning_rate and lr_scale. Does not bound policy slopes or cumulative drift.",
    )
    decay: float = Field(
        default=0.999, description="RMSProp squared-gradient EMA decay."
    )
    precond_update_freq: int = Field(
        default=10,
        description="Shampoo: refresh inverse roots every step through this many warm-up steps, then at multiples of this interval. L/R statistics accumulate every gradient; cached roots are reused between refreshes. Relative eigenvalue floors are 1e-4 (fp64) and 1e-3 (fp32), with zero-statistic blocks left unpreconditioned.",
    )
    memory_size: int = Field(default=10, description="L-BFGS history size.")
    ns_steps: int = Field(default=5, description="Muon Newton-Schulz iteration count.")
    cg_iters: int = Field(
        default=20,
        description="Implicit Gauss-Newton conjugate-gradient iteration cap.",
    )
    cg_tol: float = Field(
        default=1e-6,
        description="Implicit Gauss-Newton relative conjugate-gradient residual tolerance.",
    )
    lr_schedule: str = Field(
        default="constant",
        description="LR schedule: `constant` or `cosine`.",
    )
    lr_warmup: int = Field(
        default=0,
        description="With `lr_schedule='cosine'`: episodes of linear warmup from 0 to `learning_rate`, counted inside the schedule's `episodes` horizon. Ignored by `constant`.",
    )
    weight_decay: float = Field(
        default=0.0,
        description="Decoupled weight decay for `adamw` and `lion`. At 0.0, `adamw` is `adam` and `lion` applies no decay. Not read by other optimizers.",
    )
    lr_min_factor: float = Field(
        default=0.0,
        description="Minimum LR as a fraction of peak (cosine floor).",
    )

    VALID_NAMES: ClassVar[frozenset] = frozenset(
        {
            "adam",
            "sgd",
            "adamw",
            "lion",
            "muon",
            "ngd",
            "rmsprop",
            "shampoo",
            "lbfgs",
            "mao",
            "gn",
            "ign",
            "lm",
        }
    )
    VALID_LR_SCHEDULES: ClassVar[frozenset] = frozenset({"constant", "cosine"})

    @field_validator(
        "learning_rate",
        "beta1",
        "beta2",
        "epsilon",
        "damping",
        "decay",
        "cg_tol",
        "lr_min_factor",
        "weight_decay",
        mode="before",
    )
    @classmethod
    def _coerce_float_reject_bool(cls, v, info):
        return _coerce_float(v, f"optimizer.{info.field_name}")

    @field_validator("grad_clip", "policy_radius", mode="before")
    @classmethod
    def _coerce_grad_clip(cls, v, info):
        return _coerce_optional_float(v, f"optimizer.{info.field_name}")

    @field_validator(
        "precond_update_freq",
        "memory_size",
        "ns_steps",
        "cg_iters",
        "lr_warmup",
        mode="before",
    )
    @classmethod
    def _coerce_int_reject_bool(cls, v, info):
        return _coerce_int(v, f"optimizer.{info.field_name}")

    @field_validator("name", mode="before")
    @classmethod
    def _check_name_type(cls, v):
        if not isinstance(v, str):
            raise TypeError(
                f"OptimizerConfig.name: expected str, got {type(v).__name__} ({v!r})"
            )
        return v

    @model_validator(mode="after")
    def _validate_ranges(self):
        if self.name not in self.VALID_NAMES:
            raise ValueError(
                f"Unknown optimizer '{self.name}'. Valid: {sorted(self.VALID_NAMES)}"
            )
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}")
        if self.weight_decay < 0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}")
        if self.grad_clip is not None and self.grad_clip <= 0:
            raise ValueError(f"grad_clip must be > 0, got {self.grad_clip}")
        if self.policy_radius is not None and (
            not math.isfinite(self.policy_radius) or self.policy_radius <= 0
        ):
            raise ValueError(
                f"policy_radius must be finite and > 0, got {self.policy_radius}"
            )
        if not (0 < self.beta1 < 1):
            raise ValueError(f"beta1 must be in (0, 1), got {self.beta1}")
        if not (0 < self.beta2 < 1):
            raise ValueError(f"beta2 must be in (0, 1), got {self.beta2}")
        if self.epsilon <= 0:
            raise ValueError(f"epsilon must be > 0, got {self.epsilon}")
        if self.name in {"gn", "ign", "lm"}:
            if self.damping < 0:
                raise ValueError(
                    f"damping must be >= 0 for {self.name}, got {self.damping}"
                )
        elif self.damping <= 0:
            raise ValueError(f"damping must be > 0, got {self.damping}")
        if not (0 < self.decay < 1):
            raise ValueError(f"decay must be in (0, 1), got {self.decay}")
        if self.precond_update_freq <= 0:
            raise ValueError(
                f"precond_update_freq must be > 0, got {self.precond_update_freq}"
            )
        if self.memory_size <= 0:
            raise ValueError(f"memory_size must be > 0, got {self.memory_size}")
        if self.ns_steps <= 0:
            raise ValueError(f"ns_steps must be > 0, got {self.ns_steps}")
        if self.cg_iters <= 0:
            raise ValueError(f"cg_iters must be > 0, got {self.cg_iters}")
        if self.cg_tol <= 0:
            raise ValueError(f"cg_tol must be > 0, got {self.cg_tol}")
        if self.lr_schedule not in self.VALID_LR_SCHEDULES:
            raise ValueError(
                f"Unknown lr_schedule '{self.lr_schedule}'. "
                f"Valid: {sorted(self.VALID_LR_SCHEDULES)}"
            )
        if self.lr_warmup < 0:
            raise ValueError(f"lr_warmup must be >= 0, got {self.lr_warmup}")
        if not (0 <= self.lr_min_factor <= 1):
            raise ValueError(
                f"lr_min_factor must be in [0, 1], got {self.lr_min_factor}"
            )
        return self
