"""CompositeLossConfig + MomentMatchingConfig."""

from __future__ import annotations

from typing import Tuple

from pydantic import (
    Field,
    field_validator,
    model_validator,
)

from deqn_jax.config._base import (
    _coerce_float,
    _coerce_int,
    _ConfigBase,
)


class CompositeLossConfig(_ConfigBase):
    """Weights and sampling settings for composite-loss auxiliaries.

    Value-anchor and Jacobian-match terms decay with shock_scale, down to
    ``aux_decay_floor``. Return and model-supplied barrier and Newton terms are
    added without this curriculum decay. A zero weight leaves its term out.
    """

    anchor_weight: float = Field(
        default=0.1,
        description="Weight on the anchor loss (mean squared difference π_net(x) - π_lin(x) over the anchor points sampled near SS and the policies).",
    )
    jac_weight: float = Field(
        default=0.01,
        description="Weight on the Jacobian-match loss (mean squared entry of J_net(SS) - P at the steady state).",
    )
    barrier_weight: float = Field(
        default=0.01,
        description="Weight on economic feasibility barriers (net worth, leverage, consumption positivity). Read by the model's `composite_aux_fn`; only the disaster model defines one.",
    )
    newton_weight: float = Field(
        default=0.01,
        description="Weight on Newton-step auxiliary losses (condition number, residual) for kink-approximation stabilization. Read by the model's `composite_aux_fn`; only the disaster model defines one.",
    )
    n_anchor_points: int = Field(
        default=64,
        description="Number of anchor points sampled near SS at setup time (deterministic).",
    )
    anchor_gate: bool = Field(
        default=False,
        description="Kink-aware anchor: down-weight anchor points where the model declares its linearization invalid (requires the model to define `anchor_gate_fn`, e.g. disaster's interest-rate floor). Off = legacy unweighted anchor, bit-identical.",
    )
    return_weight: float = Field(
        default=0.0,
        description="Weight on the return condition: without shocks, a path from distance d must end within max(0.5, d/2) of the steady state after `return_horizon` steps (RMS ergodic standard deviations). Squared log excess, exactly zero for paths that return. 0 = off, bit-identical.",
    )
    return_horizon: int = Field(
        default=200,
        description="Steps a path has to return (gradient flows through all of them).",
    )
    return_n_probes: int = Field(
        default=32,
        description="Starting states of the return condition, redrawn every gradient step.",
    )
    return_sigma: Tuple[float, float] = Field(
        default=(0.5, 3.0),
        description="Range of starting distances for the return condition, in RMS ergodic standard deviations.",
    )
    return_every: int = Field(
        default=1,
        description="Evaluate the return condition on a random one in this many gradient steps (cost control; the logged `aux_return` averages in the skipped zeros).",
    )
    anchor_sigma: float = Field(
        default=1.0,
        description="Scale of the Gaussian spread around SS for anchor-point sampling.",
    )
    leverage_mult: float = Field(
        default=5.0,
        description="Leverage barrier fires when `L > leverage_mult * L_ss`. Higher = more permissive. Read by the disaster model's `composite_aux_fn`.",
    )
    aux_decay_floor: float = Field(
        default=0.2,
        description="Minimum retained weight of anchor+jac auxiliaries as curriculum progresses. Set to 1.0 to keep aux terms fully active throughout.",
    )

    @field_validator(
        "anchor_weight",
        "jac_weight",
        "barrier_weight",
        "newton_weight",
        "anchor_sigma",
        "leverage_mult",
        "aux_decay_floor",
        "return_weight",
        mode="before",
    )
    @classmethod
    def _coerce_float_reject_bool(cls, v, info):
        return _coerce_float(v, f"composite_loss.{info.field_name}")

    @field_validator(
        "n_anchor_points",
        "return_horizon",
        "return_n_probes",
        "return_every",
        mode="before",
    )
    @classmethod
    def _coerce_int_reject_bool(cls, v, info):
        return _coerce_int(v, f"composite_loss.{info.field_name}")

    @model_validator(mode="after")
    def _validate_ranges(self):
        for name in (
            "anchor_weight",
            "jac_weight",
            "barrier_weight",
            "newton_weight",
        ):
            val = getattr(self, name)
            if val < 0:
                raise ValueError(f"{name} must be >= 0, got {val}")
        if self.n_anchor_points <= 0:
            raise ValueError(f"n_anchor_points must be > 0, got {self.n_anchor_points}")
        if self.anchor_sigma <= 0:
            raise ValueError(f"anchor_sigma must be > 0, got {self.anchor_sigma}")
        if self.leverage_mult <= 0:
            raise ValueError(f"leverage_mult must be > 0, got {self.leverage_mult}")
        if not (0 <= self.aux_decay_floor <= 1):
            raise ValueError(
                f"aux_decay_floor must be in [0, 1], got {self.aux_decay_floor}"
            )
        if self.return_weight < 0:
            raise ValueError(f"return_weight must be >= 0, got {self.return_weight}")
        if self.return_weight > 0:
            if self.return_horizon <= 0:
                raise ValueError(
                    f"return_horizon must be > 0, got {self.return_horizon}"
                )
            if self.return_n_probes <= 0:
                raise ValueError(
                    f"return_n_probes must be > 0, got {self.return_n_probes}"
                )
            if self.return_every <= 0:
                raise ValueError(f"return_every must be > 0, got {self.return_every}")
            if not 0 < self.return_sigma[0] <= self.return_sigma[1] < float("inf"):
                raise ValueError(
                    f"return_sigma must satisfy 0 < low <= high < inf, got {self.return_sigma}"
                )
        return self


class MomentMatchingConfig(_ConfigBase):
    """Match minibatch policy moments to Dynare targets, not rollout gradients."""

    enabled: bool = Field(
        default=False,
        description="Master switch. When False, training behaviour is identical to the base loss.",
    )
    weight: float = Field(
        default=0.1,
        description="Multiplier on the aux loss term added to the total loss.",
    )
    mean_weight: float = Field(
        default=1.0,
        description="Within the aux, weight on the squared mean-deviation term.",
    )
    std_weight: float = Field(
        default=1.0,
        description="Within the aux, weight on the squared std-deviation term.",
    )
    dynare_dir: str = Field(
        default="dynare/results",
        description="Directory containing dynare_moments.csv (the target moments).",
    )
    scale_eps: float = Field(
        default=1.0e-3,
        description="Floor on the per-variable scale used for relative comparison; prevents division blowup for variables with near-zero target.",
    )

    @field_validator("weight", "mean_weight", "std_weight", "scale_eps", mode="before")
    @classmethod
    def _coerce_float_reject_bool(cls, v, info):
        return _coerce_float(v, f"moment_matching.{info.field_name}")

    @model_validator(mode="after")
    def _validate_ranges(self):
        if self.weight < 0:
            raise ValueError(f"weight must be >= 0, got {self.weight}")
        if self.mean_weight < 0:
            raise ValueError(f"mean_weight must be >= 0, got {self.mean_weight}")
        if self.std_weight < 0:
            raise ValueError(f"std_weight must be >= 0, got {self.std_weight}")
        if self.scale_eps <= 0:
            raise ValueError(f"scale_eps must be > 0, got {self.scale_eps}")
        return self
