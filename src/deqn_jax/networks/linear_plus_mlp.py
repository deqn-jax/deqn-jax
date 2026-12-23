"""Model-agnostic residual policy: Blanchard-Kahn linear rule + unbounded MLP delta.

Per-policy ``output_links``:
  - ``"linear"``: ``ss_i + P_i @ (s - s*) + delta_i(s)``
  - ``"log"``: ``ss_i * exp((P_i / ss_i) @ (s - s*) + delta_i(s))``

With ``init_scale=0``, initial output equals the BK policy; hard clipping is
applied last. Subclasses override ``_delta_of_state`` (see ``models/disaster/network.py``).
"""

from typing import Optional, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from deqn_jax.networks.common import (
    _apply_hard_clip,
    _apply_output_links,
    _resolve_activation,
    _to_array,
    _to_tuple,
)
from deqn_jax.networks.mlp import MLP

_LINK_CODES = {"linear": 0, "log": 1}


class LinearPlusMLP(eqx.Module):
    """Residual ansatz ``clip(link(ss_policy, P @ (s - ss_state) + delta(s)))``.

    ``P``, ``ss_state``, ``ss_policy`` are static tuples (outside the trainable
    tree). Forward hooks: ``_bk_term``, ``_delta`` (wraps ``_delta_of_state``
    with optional ``bk_pin``), and ``_finish``.
    """

    mlp: MLP
    _P: tuple = eqx.field(static=True)
    _ss_state: tuple = eqx.field(static=True)
    _ss_policy: tuple = eqx.field(static=True)
    output_links: tuple = eqx.field(static=True)
    policy_lower: Optional[tuple] = eqx.field(static=True)
    policy_upper: Optional[tuple] = eqx.field(static=True)
    bk_pin: bool = eqx.field(static=True)

    def __init__(
        self,
        n_states: int,
        n_policies: int,
        hidden_sizes: Sequence[int],
        activation: str,
        P: Array,
        ss_state: Array,
        ss_policy: Array,
        output_links: Optional[Sequence[str]] = None,
        policy_lower: Optional[Array] = None,
        policy_upper: Optional[Array] = None,
        init: str = "default",
        init_scale: float = 0.01,
        input_shift: Optional[Array] = None,
        input_scale: Optional[Array] = None,
        extra_inputs: int = 0,
        bk_pin: bool = False,
        *,
        key: Array,
    ):
        # Subclass extra_inputs are left unscaled (shift=0, scale=1).
        if extra_inputs and input_shift is not None:
            input_shift = jnp.concatenate(
                [jnp.asarray(input_shift), jnp.zeros(extra_inputs)]
            )
        if extra_inputs and input_scale is not None:
            input_scale = jnp.concatenate(
                [jnp.asarray(input_scale), jnp.ones(extra_inputs)]
            )

        act_fn = _resolve_activation(activation)
        self.mlp = MLP(  # pyright: ignore[reportAssignmentType]  # ty: ignore[invalid-assignment]
            in_features=n_states + extra_inputs,
            out_features=n_policies,
            hidden_sizes=hidden_sizes,
            activations=[act_fn] * len(hidden_sizes),
            output_lower=None,
            output_upper=None,
            input_shift=input_shift,
            input_scale=input_scale,
            init=init,
            key=key,
        )

        # Zero final bias and scale weights by init_scale (0 -> exact BK at init).
        last = self.mlp.layers[-1]
        new_last = eqx.tree_at(
            lambda l: (l.weight, l.bias),
            last,
            (last.weight * init_scale, jnp.zeros_like(last.bias)),
        )
        self.mlp = eqx.tree_at(lambda m: m.layers[-1], self.mlp, new_last)

        self._P = tuple(_to_tuple(row) for row in P)
        self._ss_state = _to_tuple(ss_state)
        self._ss_policy = _to_tuple(ss_policy)
        self.policy_lower = _to_tuple(policy_lower)
        self.policy_upper = _to_tuple(policy_upper)
        self.bk_pin = bool(bk_pin)

        if output_links is None:
            self.output_links = (0,) * n_policies
            return
        if len(output_links) != n_policies:
            raise ValueError(
                f"output_links length {len(output_links)} != n_policies {n_policies}"
            )
        try:
            self.output_links = tuple(_LINK_CODES[link] for link in output_links)
        except KeyError as e:
            raise ValueError(
                f"unknown output_link {e.args[0]!r}; valid choices: {list(_LINK_CODES)}"
            ) from None
        bad = [
            i
            for i, code in enumerate(self.output_links)
            if code == 1 and self._ss_policy[i] <= 0.0
        ]
        if bad:
            raise ValueError(
                f"output_link='log' requires ss_policy > 0; non-positive at "
                f"indices {bad} (ss values {[self._ss_policy[i] for i in bad]})"
            )

    @property
    def P(self) -> Array:
        """BK policy slope, per row in its output link's natural space."""
        return _to_array(self._P)

    @property
    def ss_state(self) -> Array:
        return _to_array(self._ss_state)

    @property
    def ss_policy(self) -> Array:
        return _to_array(self._ss_policy)

    def _bk_term(self, state: Array) -> Array:
        """Linear part, per row in its link's natural space (level or log)."""
        return self.P @ (state - self.ss_state)

    def _delta_of_state(self, state: Array) -> Array:
        """Raw MLP delta as a function of state (overridden by subclasses)."""
        return self.mlp(state)

    def _delta(self, state: Array) -> Array:
        """Trainable correction; with ``bk_pin``, subtracts value and tangent at ``ss_state``."""
        delta = self._delta_of_state(state)
        if self.bk_pin:
            ss_state = self.ss_state
            d_ss, d_tan = jax.jvp(
                self._delta_of_state, (ss_state,), (state - ss_state,)
            )
            delta = delta - d_ss - d_tan
        return delta

    def _finish(self, raw: Array, state: Array) -> Array:
        """Map the combined raw policy to the returned one: the hard clip."""
        return _apply_hard_clip(raw, self.policy_lower, self.policy_upper)

    def _forward_single(self, state: Array) -> Array:
        bk_corr = self._bk_term(state)
        delta = self._delta(state)
        raw = _apply_output_links(self.ss_policy, bk_corr, delta, self.output_links)
        return self._finish(raw, state)

    def __call__(self, x: Array) -> Array:
        if x.ndim == 1:
            return self._forward_single(x)
        return jax.vmap(self._forward_single)(x)


def _convert_p_per_link(
    P_level: Array, ss_policy: Array, output_links: Sequence[str]
) -> Array:
    """Scale ``"log"`` rows of ``P_level`` by ``1 / ss_policy``; keep ``"linear"`` rows unchanged."""
    n_pol = P_level.shape[0]
    if len(output_links) != n_pol:
        raise ValueError(
            f"output_links length {len(output_links)} != n_policies {n_pol}"
        )
    is_log = jnp.array([link == "log" for link in output_links], dtype=bool)
    ss = jnp.asarray(ss_policy)
    scale = jnp.where(is_log, 1.0 / (ss + 1e-12), 1.0)
    return jnp.asarray(P_level) * scale[:, None]


def anchor_kwargs(model, output_links: Optional[Sequence[str]]) -> dict:
    """Linearization ``P`` (per-link), steady state, sizes, links, and policy bounds for ``LinearPlusMLP``."""
    from deqn_jax.training.linearize import linearize_model

    if model.steady_state_fn is None:
        raise ValueError(
            "a network anchored at the linear policy requires model.steady_state_fn"
        )
    P, _Q = linearize_model(model, verbose=False)
    ss_state, ss_policy = model.steady_state_fn(model.constants)
    if output_links is not None:
        P = _convert_p_per_link(P, ss_policy, output_links)
    return dict(
        n_states=model.n_states,
        n_policies=model.n_policies,
        P=P,
        ss_state=ss_state,
        ss_policy=ss_policy,
        output_links=output_links,
        policy_lower=model.policy_lower,
        policy_upper=model.policy_upper,
    )


def create_linear_plus_mlp(
    model,
    hidden_sizes: Sequence[int] = (128, 128),
    activation: str = "tanh",
    init: str = "default",
    init_scale: float = 0.01,
    input_shift: Optional[Array] = None,
    input_scale: Optional[Array] = None,
    output_links: Optional[Sequence[str]] = None,
    bk_pin: bool = False,
    *,
    key: Array,
) -> LinearPlusMLP:
    """Build a ``LinearPlusMLP`` anchored to ``model``'s Blanchard-Kahn linearization."""
    return LinearPlusMLP(
        **anchor_kwargs(model, output_links),
        hidden_sizes=hidden_sizes,
        activation=activation,
        init=init,
        init_scale=init_scale,
        input_shift=input_shift,
        input_scale=input_scale,
        bk_pin=bk_pin,
        key=key,
    )
