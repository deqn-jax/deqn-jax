"""NetworkConfig: policy-network architecture."""

from __future__ import annotations

from importlib import import_module
from typing import Any, ClassVar, Dict, Optional, Tuple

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

# ---------------------------------------------------------------------------
# NetworkConfig
# ---------------------------------------------------------------------------


class NetworkConfig(_ConfigBase):
    """Neural network configuration."""

    VALID_TYPES: ClassVar[frozenset] = frozenset(
        {
            "mlp",
            "lstm",
            "transformer",
            "linear_plus_mlp",
            "disaster_policy_net",
            "rss_market_clearing_net",
        }
    )
    VALID_ACTIVATIONS: ClassVar[frozenset] = frozenset(
        {"tanh", "relu", "gelu", "silu", "softplus"}
    )
    VALID_INITS: ClassVar[frozenset] = frozenset(
        {
            "default",
            "xavier_normal",
            "xavier_uniform",
            "he_normal",
            "he_uniform",
            "lecun_normal",
        }
    )
    VALID_INPUT_SCALE_MODES: ClassVar[frozenset] = frozenset({"ss", "ergodic_std"})

    # The fields each network type reads (``networks.factory.build_policy_net``
    # passes exactly these on). Any other field set away from its default is
    # rejected below: it would not reach the network.
    FIELDS_READ: ClassVar[dict] = {
        "mlp": frozenset(
            {
                "type",
                "hidden_sizes",
                "activation",
                "activations",
                "init",
                "input_scale_mode",
            }
        ),
        "lstm": frozenset({"type", "hidden_sizes", "history_len"}),
        "transformer": frozenset(
            {"type", "hidden_sizes", "history_len", "num_heads", "n_layers"}
        ),
        "linear_plus_mlp": frozenset(
            {
                "type",
                "hidden_sizes",
                "activation",
                "init",
                "init_scale",
                "bk_pin",
                "output_links",
                "input_scale_mode",
            }
        ),
        "rss_market_clearing_net": frozenset({"type", "hidden_sizes"}),
    }
    FIELDS_READ["disaster_policy_net"] = FIELDS_READ["linear_plus_mlp"] | {"options"}

    # Network types that own an ``options`` block, and the class (next to the
    # model, imported on use) that defines and validates it.
    OPTIONS_CLASS: ClassVar[dict] = {
        "disaster_policy_net": (
            "deqn_jax.models.disaster.net_options",
            "DisasterNetOptions",
        ),
    }

    type: str = Field(
        default="mlp",
        description="Network architecture: `mlp` (feedforward), `lstm`, `transformer`, `linear_plus_mlp` (generic residual ansatz), `disaster_policy_net` (residual ansatz + disaster-specific shape priors), or `rss_market_clearing_net` (fixed RSS checkpoint-parity architecture).",
    )
    hidden_sizes: Tuple[int, ...] = Field(
        default=(64, 64),
        description="Hidden layer widths. E.g. `(64, 64)` = two 64-unit hidden layers. `lstm` stacks one cell per entry, `transformer` uses only the first entry as its model width, `rss_market_clearing_net` requires exactly two.",
    )
    activation: str = Field(
        default="tanh",
        description="Per-layer activation: `tanh`, `relu`, `gelu`, `silu`, `softplus`. Read by `mlp`, `linear_plus_mlp` and `disaster_policy_net`.",
    )
    activations: Optional[Tuple[str, ...]] = Field(
        default=None,
        description="Per-layer activations if different per layer. None = use `activation` uniformly. Length = `len(hidden_sizes)`. Read by `mlp` only.",
    )
    init: str = Field(
        default="default",
        description="Weight init scheme: `default` (Equinox default), `xavier_normal`, `xavier_uniform`, `he_normal`, `he_uniform`, `lecun_normal`. Read by `mlp`, `linear_plus_mlp` and `disaster_policy_net`.",
    )
    history_len: int = Field(
        default=1,
        description="History window length for the sequence networks (`lstm`, `transformer`); rejected on other network types. 1 = no history.",
    )
    num_heads: int = Field(
        default=4, description="Transformer: attention heads per layer."
    )
    n_layers: int = Field(
        default=2, description="Transformer: number of transformer blocks."
    )
    init_scale: float = Field(
        default=0.0,
        description="`linear_plus_mlp` and `disaster_policy_net`: init scale of the MLP delta's final layer. 0.0 = policy starts exactly at the linear solution.",
    )
    bk_pin: bool = Field(
        default=False,
        description="Blanchard-Kahn selection by construction for `linear_plus_mlp` and `disaster_policy_net`: subtract the MLP delta's value and tangent at the steady state so pi(s*)=pi* and dpi/ds(s*)=P hold for every parameter value. From the command line: `--set network.bk_pin=true`.",
    )

    options: Dict[str, Any] = Field(
        default_factory=dict,
        description="Options owned by a model-specific network type; rejected on the other types. `disaster_policy_net`: the fields of `DisasterNetOptions` (`kf_names`, `use_zlb_feature`, `zlb_feature_kind`). From the command line: `--set network.options.use_zlb_feature=true`.",
    )

    output_links: Optional[Tuple[str, ...]] = Field(
        default=None,
        description="Per-policy output parameterization for residual networks. Each entry must be 'linear' (additive: π_i = ss_i + BK + MLP) or 'log' (multiplicative: π_i = ss_i·exp(BK_log + MLP), bakes in positivity). Length must equal n_policies. None = use the model's default_output_links (or all-linear if model doesn't specify).",
    )
    input_scale_mode: str = Field(
        default="ss",
        description=(
            "Input normalization scale for `mlp`, `linear_plus_mlp` and "
            "`disaster_policy_net`: `ss` (default: `max(|ss_state|, 0.01)`) or "
            "`ergodic_std` (square-root diagonal of the linearized ergodic state "
            "covariance from `ergodic_state_std`, rejecting zero or near-zero "
            "stds (`<= 1e-6`), so every state enters the MLP at O(1) scale)."
        ),
    )

    @field_validator("output_links", mode="before")
    @classmethod
    def _coerce_output_links(cls, v):
        if v is None:
            return None
        if isinstance(v, list):
            v = tuple(v)
        if not isinstance(v, tuple):
            raise TypeError(
                f"NetworkConfig.output_links: expected list/tuple of str, "
                f"got {type(v).__name__} ({v!r})"
            )
        valid = {"linear", "log"}
        for entry in v:
            if entry not in valid:
                raise ValueError(
                    f"NetworkConfig.output_links: each entry must be 'linear' "
                    f"or 'log', got {entry!r}"
                )
        return v

    @field_validator("hidden_sizes", mode="before")
    @classmethod
    def _coerce_hidden_sizes(cls, v):
        if isinstance(v, list):
            return tuple(v)
        if isinstance(v, str) or isinstance(v, int):
            raise TypeError(
                f"NetworkConfig.hidden_sizes: expected Tuple[int, ...], "
                f"got {type(v).__name__} ({v!r})"
            )
        return v

    @field_validator("activations", mode="before")
    @classmethod
    def _coerce_activations(cls, v):
        if isinstance(v, list):
            return tuple(v)
        return v

    @field_validator("history_len", "num_heads", "n_layers", mode="before")
    @classmethod
    def _coerce_int_reject_bool(cls, v, info):
        return _coerce_int(v, f"network.{info.field_name}")

    @field_validator("init_scale", mode="before")
    @classmethod
    def _coerce_init_scale(cls, v, info):
        return _coerce_float(v, f"network.{info.field_name}")

    @field_validator("bk_pin", mode="before")
    @classmethod
    def _check_bool_type(cls, v, info):
        if not isinstance(v, bool):
            raise TypeError(
                f"NetworkConfig.{info.field_name}: expected bool, got {type(v).__name__} ({v!r})"
            )
        return v

    @field_validator("type", "activation", "init", "input_scale_mode", mode="before")
    @classmethod
    def _check_str_type(cls, v, info):
        if not isinstance(v, str):
            raise TypeError(
                f"NetworkConfig.{info.field_name}: expected str, got {type(v).__name__} ({v!r})"
            )
        return v

    @model_validator(mode="after")
    def _validate_ranges(self):
        if self.type not in self.VALID_TYPES:
            raise ValueError(
                f"Unknown network type '{self.type}'. Valid: {sorted(self.VALID_TYPES)}"
            )
        if self.activation not in self.VALID_ACTIVATIONS:
            raise ValueError(
                f"Unknown activation '{self.activation}'. "
                f"Valid: {sorted(self.VALID_ACTIVATIONS)}"
            )
        if self.init not in self.VALID_INITS:
            raise ValueError(
                f"Unknown init '{self.init}'. Valid: {sorted(self.VALID_INITS)}"
            )
        if self.input_scale_mode not in self.VALID_INPUT_SCALE_MODES:
            raise ValueError(
                f"Unknown input_scale_mode '{self.input_scale_mode}'. "
                f"Valid: {sorted(self.VALID_INPUT_SCALE_MODES)}"
            )
        if not self.hidden_sizes:
            raise ValueError("hidden_sizes must be non-empty")
        if any(s <= 0 for s in self.hidden_sizes):
            raise ValueError(f"All hidden_sizes must be > 0, got {self.hidden_sizes}")
        if self.activations is not None and len(self.activations) != len(
            self.hidden_sizes
        ):
            raise ValueError(
                f"activations length ({len(self.activations)}) must match "
                f"hidden_sizes length ({len(self.hidden_sizes)})"
            )
        if self.history_len < 1:
            raise ValueError(f"history_len must be >= 1, got {self.history_len}")
        if self.num_heads <= 0:
            raise ValueError(f"num_heads must be > 0, got {self.num_heads}")
        if self.n_layers <= 0:
            raise ValueError(f"n_layers must be > 0, got {self.n_layers}")
        if self.type == "transformer":
            hidden_dim = self.hidden_sizes[0]
            if hidden_dim % self.num_heads != 0:
                raise ValueError(
                    f"For transformer, hidden_dim ({hidden_dim}) must be divisible "
                    f"by num_heads ({self.num_heads})"
                )
        read = self.FIELDS_READ[self.type]
        for name, field in type(self).model_fields.items():
            default = field.get_default(call_default_factory=True)
            if name in read or getattr(self, name) == default:
                continue
            readers = sorted(t for t, f in self.FIELDS_READ.items() if name in f)
            raise ValueError(
                f"network.{name} is only read by network.type in {readers}; "
                f"with type='{self.type}' it would be silently ignored. Remove "
                f"the field or switch the network type."
            )
        if self.type in self.OPTIONS_CLASS:
            self.typed_options()
        return self

    def typed_options(self):
        """``options`` validated as the block its network type owns."""
        module, name = self.OPTIONS_CLASS[self.type]
        return getattr(import_module(module), name)(**self.options)
