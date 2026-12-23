"""NamedTuple views over state/policy arrays and declarative ``init_state_fn`` builder."""

from typing import Any, Callable, Dict, NamedTuple, Tuple, Type

import jax.numpy as jnp
from jax import Array


def make_state_type(names: Tuple[str, ...]) -> Type[NamedTuple]:
    """Create a ``State`` NamedTuple type for ``names``."""
    return NamedTuple("State", [(name, Array) for name in names])  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-named-tuple]


def make_policy_type(names: Tuple[str, ...]) -> Type[NamedTuple]:
    """Create a ``Policy`` NamedTuple type for ``names``."""
    return NamedTuple("Policy", [(name, Array) for name in names])  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-named-tuple]


def unpack_array(arr: Array, names: Tuple[str, ...], nt_type: Type) -> NamedTuple:
    """Unpack ``[batch, n_vars]`` or ``[n_vars]`` into ``nt_type``."""
    if arr.ndim == 1:
        return nt_type(*[arr[i] for i in range(len(names))])
    return nt_type(*[arr[:, i] for i in range(len(names))])


class VariableSpec:
    """State/policy name layout with index maps and NamedTuple unpacking."""

    def __init__(
        self,
        state_names: Tuple[str, ...],
        policy_names: Tuple[str, ...],
    ):
        self.state_names = state_names
        self.policy_names = policy_names
        self.n_states = len(state_names)
        self.n_policies = len(policy_names)

        self.StateType = make_state_type(state_names)
        self.PolicyType = make_policy_type(policy_names)

        self.state_idx = {name: i for i, name in enumerate(state_names)}
        self.policy_idx = {name: i for i, name in enumerate(policy_names)}

    # Dynamic NamedTuple fields aren't visible to static checkers; return Any.
    def unpack_state(self, arr: Array) -> Any:
        """Unpack state array ``[batch, n_states]`` or ``[n_states]`` into named fields."""
        return unpack_array(arr, self.state_names, self.StateType)

    def unpack_policy(self, arr: Array) -> Any:
        """Unpack policy array ``[batch, n_policies]`` or ``[n_policies]`` into named fields."""
        return unpack_array(arr, self.policy_names, self.PolicyType)


import jax

_DISTRIBUTION_SAMPLERS: Dict[str, Callable[..., Array]] = {
    "uniform": lambda key, shape, minval=0.0, maxval=1.0: jax.random.uniform(
        key, shape, minval=minval, maxval=maxval
    ),
    "normal": lambda key, shape, mean=0.0, std=1.0, stddev=None: (
        mean + (std if stddev is None else stddev) * jax.random.normal(key, shape)
    ),
    "lognormal": lambda key, shape, mean=0.0, std=1.0: jnp.exp(
        mean + std * jax.random.normal(key, shape)
    ),
    "truncated_normal": lambda key, shape, lower=-2.0, upper=2.0, mean=0.0, std=1.0: (
        mean + std * jax.random.truncated_normal(key, lower, upper, shape)
    ),
    "constant": lambda key, shape, value=0.0: jnp.full(shape, float(value)),
}


def make_init_state_fn(
    state_names: Tuple[str, ...],
    init_specs: Dict[str, Dict[str, Any]],
) -> Callable[..., Array]:
    """Build ``(key, batch_size, constants) -> [batch_size, n_states]`` from per-state ``{"distribution", "kwargs"}`` specs (omitted states default to 0)."""

    for name, spec in init_specs.items():
        if name not in state_names:
            raise ValueError(
                f"init_specs contains unknown state '{name}'. "
                f"Known states: {state_names}"
            )
        dist = spec.get("distribution")
        if dist not in _DISTRIBUTION_SAMPLERS:
            raise ValueError(
                f"Unknown distribution '{dist}' for state '{name}'. "
                f"Available: {sorted(_DISTRIBUTION_SAMPLERS)}"
            )

    def init_state_fn(key, batch_size: int, constants: Dict[str, float]):
        keys = jax.random.split(key, len(state_names))
        columns = []
        for i, name in enumerate(state_names):
            if name in init_specs:
                spec = init_specs[name]
                sampler = _DISTRIBUTION_SAMPLERS[spec["distribution"]]
                kwargs = dict(spec.get("kwargs", {}))
                columns.append(sampler(keys[i], (batch_size,), **kwargs))
            else:
                columns.append(jnp.zeros((batch_size,)))
        return jnp.stack(columns, axis=1)

    return init_state_fn
