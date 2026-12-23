"""Options of the disaster policy network (``network.type: disaster_policy_net``).

Set under ``network.options`` in a config; ``NetworkConfig`` validates the
block against this class and ``networks.factory`` passes it to
``create_disaster_policy_net``. What each option does to the forward pass is
described in ``network.py``.
"""

from __future__ import annotations

from typing import Literal, Tuple

from pydantic import Field, field_validator

from deqn_jax.config._base import _ConfigBase


class DisasterNetOptions(_ConfigBase):
    """Disaster-specific shape priors of ``DisasterPolicyNet``."""

    kf_names: Tuple[str, ...] = Field(
        default=("F_p", "K_p", "F_w", "K_w"),
        description="Policy names whose MLP delta is masked to zero (a restriction that holds them linear; not a gauge fix — graph @aleph/deqn #34). Default targets the four CMR Calvo Phillips-curve auxiliaries.",
    )
    use_zlb_feature: bool = Field(
        default=False,
        description="Append `(R_lag - R_lb)` as an extra MLP input feature.",
    )
    zlb_feature_kind: Literal["raw", "kink"] = Field(
        default="raw",
        description="When use_zlb_feature=true: 'raw' = signed distance R_lag - R_lb; 'kink' = max(R_lag - R_lb, 0), PINN-style explicit kink at the floor.",
    )

    @field_validator("kf_names", mode="before")
    @classmethod
    def _coerce_kf_names(cls, v):
        if isinstance(v, list):
            return tuple(v)
        return v

    @field_validator("use_zlb_feature", mode="before")
    @classmethod
    def _check_bool_type(cls, v, info):
        if not isinstance(v, bool):
            raise TypeError(
                f"network.options.{info.field_name}: expected bool, got {type(v).__name__} ({v!r})"
            )
        return v
