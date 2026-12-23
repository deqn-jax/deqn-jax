"""ReplayBufferConfig: prioritized state-replay buffer settings."""

from __future__ import annotations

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


class ReplayBufferConfig(_ConfigBase):
    """Prioritized replay settings; appended old states retain rare-region signal.

    Sequence policies are rejected at setup (NotImplementedError).
    """

    enabled: bool = Field(
        default=False,
        description="Master switch. When False, the cycle path is byte-identical to no-replay training.",
    )
    capacity: int = Field(
        default=65536,
        description="Number of past states retained in the ring buffer. Memory: capacity × n_states × 4B.",
    )
    mix_ratio: float = Field(
        default=0.5,
        description="Buffered rows appended per trajectory row after warmup (rounded down). 1 doubles the dataset; it does not replace trajectory rows.",
    )
    min_fill_frac: float = Field(
        default=0.25,
        description="Buffer must reach this fraction of capacity before sampling activates. Until then, training uses current trajectory only.",
    )
    priority_alpha: float = Field(
        default=0.6,
        description="PER's α: sampling probability ∝ (priority + eps)^α. α=0 is uniform, α=1 is fully proportional. 0.6 is the original PER default.",
    )
    priority_eps: float = Field(
        default=1.0e-6,
        description="Floor added to priorities before exponentiation. Prevents zero-priority states from being completely starved.",
    )

    @field_validator(
        "mix_ratio",
        "min_fill_frac",
        "priority_alpha",
        "priority_eps",
        mode="before",
    )
    @classmethod
    def _coerce_float_reject_bool(cls, v, info):
        return _coerce_float(v, f"replay_buffer.{info.field_name}")

    @field_validator("capacity", mode="before")
    @classmethod
    def _coerce_int_reject_bool(cls, v, info):
        return _coerce_int(v, f"replay_buffer.{info.field_name}")

    @model_validator(mode="after")
    def _validate_ranges(self):
        if self.capacity <= 0:
            raise ValueError(f"capacity must be > 0, got {self.capacity}")
        if not (0 <= self.mix_ratio <= 1):
            raise ValueError(f"mix_ratio must be in [0, 1], got {self.mix_ratio}")
        if not (0 <= self.min_fill_frac <= 1):
            raise ValueError(
                f"min_fill_frac must be in [0, 1], got {self.min_fill_frac}"
            )
        if self.priority_alpha < 0:
            raise ValueError(f"priority_alpha must be >= 0, got {self.priority_alpha}")
        if self.priority_eps <= 0:
            raise ValueError(f"priority_eps must be > 0, got {self.priority_eps}")
        return self
