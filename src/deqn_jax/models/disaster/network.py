"""Disaster-specific policy network: shape priors layered on ``LinearPlusMLP``.

The generic ``LinearPlusMLP`` in ``networks/linear_plus_mlp.py`` provides
``π = clip(π_BK + δ_θ, lower, upper)``, per-policy ``output_links``, and
``bk_pin`` (selection by construction). ``DisasterPolicyNet`` subclasses it
and overrides only ``_delta_of_state`` to add two disaster-specific priors,
controlled via ``network.options`` (``net_options.DisasterNetOptions``):

1. **K/F restriction** (``kf_names``, ON by default in ``DisasterNetOptions``).
   Zeros the MLP delta at the named policy positions so those outputs stay
   exactly equal to the BK linear policy: the four Calvo recursive aggregates
   ``F_p, K_p, F_w, K_w`` stay linear. This is a restriction that selects a
   basin, not a gauge fix (measured 2026-09-10; graph @aleph/deqn, node #34).

2. **ELB feature augmentation** (``use_zlb_feature`` + ``zlb_feature_kind``).
   Appends ``R_lag - R_lb`` (raw) or ``max(R_lag - R_lb, 0)`` (kink) to
   the MLP's input so the network has explicit access to ELB-regime
   information without needing tanh layers to learn the kink shape.

With both priors off, the forward pass is identical to ``LinearPlusMLP``.
"""

from __future__ import annotations

from typing import Literal, Optional, Sequence

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from deqn_jax.networks.linear_plus_mlp import LinearPlusMLP, anchor_kwargs


def _index_of(names: list, name: str, where: str, flag: str) -> int:
    """Position of ``name`` in the model's ``where`` list; raises naming it."""
    if name not in names:
        raise ValueError(f"{flag}=True requires {name!r} in {where}; got {names}")
    return names.index(name)


def _constants_of(model, flag: str, *names: str) -> list:
    """Calibration constants a prior reads; raises naming every missing one."""
    missing = [n for n in names if n not in model.constants]
    if missing:
        raise ValueError(f"{flag}=True requires model.constants {missing}")
    return [float(model.constants[n]) for n in names]


class DisasterPolicyNet(LinearPlusMLP):
    """LinearPlusMLP augmented with disaster-specific K/F mask and ELB feature."""

    kf_indices: tuple = eqx.field(static=True)
    use_zlb_feature: bool = eqx.field(static=True)
    zlb_feature_kind: str = eqx.field(static=True)
    r_lag_idx: int = eqx.field(static=True)
    r_lb: Optional[float] = eqx.field(static=True)

    def __init__(
        self,
        n_states: int,
        n_policies: int,
        hidden_sizes: Sequence[int],
        activation: str,
        P: Array,
        ss_state: Array,
        ss_policy: Array,
        policy_lower: Optional[Array] = None,
        policy_upper: Optional[Array] = None,
        init: str = "default",
        init_scale: float = 0.01,
        input_shift: Optional[Array] = None,
        input_scale: Optional[Array] = None,
        kf_indices: Sequence[int] = (),
        use_zlb_feature: bool = False,
        bk_pin: bool = False,
        zlb_feature_kind: Literal["raw", "kink"] = "raw",
        r_lag_idx: int = -1,
        r_lb: Optional[float] = None,
        output_links: Optional[Sequence[str]] = None,
        *,
        key: Array,
    ):
        self.use_zlb_feature = bool(use_zlb_feature)
        if zlb_feature_kind not in ("raw", "kink"):
            raise ValueError(
                f"zlb_feature_kind must be 'raw' or 'kink', got {zlb_feature_kind!r}"
            )
        self.zlb_feature_kind = str(zlb_feature_kind)
        self.r_lag_idx = int(r_lag_idx)
        self.r_lb = None if r_lb is None else float(r_lb)
        if self.use_zlb_feature:
            if not (0 <= self.r_lag_idx < n_states):
                raise ValueError(
                    f"use_zlb_feature=True requires valid r_lag_idx, got "
                    f"{self.r_lag_idx} (bound {n_states})"
                )
            if self.r_lb is None:
                raise ValueError("use_zlb_feature=True requires r_lb")

        super().__init__(
            n_states=n_states,
            n_policies=n_policies,
            hidden_sizes=hidden_sizes,
            activation=activation,
            P=P,
            ss_state=ss_state,
            ss_policy=ss_policy,
            output_links=output_links,
            policy_lower=policy_lower,
            policy_upper=policy_upper,
            init=init,
            init_scale=init_scale,
            input_shift=input_shift,
            input_scale=input_scale,
            extra_inputs=1 if self.use_zlb_feature else 0,
            bk_pin=bk_pin,
            key=key,
        )

        self.kf_indices = tuple(int(i) for i in kf_indices)
        for i in self.kf_indices:
            if not (0 <= i < n_policies):
                raise ValueError(
                    f"kf_indices entry {i} out of range for n_policies={n_policies}"
                )

    def _delta_of_state(self, state: Array) -> Array:
        """MLP delta with optional ELB feature and K/F restriction."""
        if self.use_zlb_feature:
            raw_prox = state[self.r_lag_idx] - self.r_lb
            if self.zlb_feature_kind == "kink":
                zlb_prox = jnp.maximum(raw_prox, jnp.asarray(0.0, dtype=raw_prox.dtype))
            else:
                zlb_prox = raw_prox
            mlp_input = jnp.concatenate([state, jnp.array([zlb_prox])])
        else:
            mlp_input = state

        delta = self.mlp(mlp_input)

        if self.kf_indices:
            mask = (
                jnp.ones(delta.shape[0], dtype=delta.dtype)
                .at[jnp.asarray(self.kf_indices)]
                .set(jnp.asarray(0.0, dtype=delta.dtype))
            )
            delta = delta * mask
        return delta


def create_disaster_policy_net(
    model,
    hidden_sizes: Sequence[int] = (128, 128),
    activation: str = "tanh",
    init: str = "default",
    init_scale: float = 0.01,
    input_shift: Optional[Array] = None,
    input_scale: Optional[Array] = None,
    kf_names: Sequence[str] = (),
    use_zlb_feature: bool = False,
    bk_pin: bool = False,
    zlb_feature_kind: Literal["raw", "kink"] = "raw",
    output_links: Optional[Sequence[str]] = None,
    *,
    key: Array,
) -> DisasterPolicyNet:
    """Factory: build DisasterPolicyNet for the disaster model.

    Resolves ``kf_names`` from ``model.policy_names`` and (when
    ``use_zlb_feature=True``) ``R_lag`` from ``model.state_names`` and
    ``R_lb`` from ``model.constants``, raising if any is missing.
    """
    policy_names = list(model.policy_names)
    state_names = list(model.state_names) if model.state_names is not None else []

    kf_indices: tuple = ()
    if kf_names:
        missing = [n for n in kf_names if n not in policy_names]
        if missing:
            raise ValueError(
                f"kf_names {missing!r} not found in model.policy_names "
                f"{policy_names!r}; cannot mask those outputs."
            )
        kf_indices = tuple(policy_names.index(n) for n in kf_names)

    zlb_kw: dict = {}
    if use_zlb_feature:
        flag = "use_zlb_feature"
        zlb_kw["r_lag_idx"] = _index_of(state_names, "R_lag", "state_names", flag)
        (zlb_kw["r_lb"],) = _constants_of(model, flag, "R_lb")

    return DisasterPolicyNet(
        **anchor_kwargs(model, output_links),
        hidden_sizes=hidden_sizes,
        activation=activation,
        init=init,
        init_scale=init_scale,
        input_shift=input_shift,
        input_scale=input_scale,
        kf_indices=kf_indices,
        use_zlb_feature=use_zlb_feature,
        bk_pin=bk_pin,
        zlb_feature_kind=zlb_feature_kind,
        key=key,
        **zlb_kw,
    )


__all__ = ["DisasterPolicyNet", "create_disaster_policy_net"]
