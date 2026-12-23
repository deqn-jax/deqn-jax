# Networks

Use `list_networks` from `deqn_jax.api` for architecture names and the
[config reference](../config_reference.md) for settings. Construction is routed
through `src/deqn_jax/networks/factory.py`. Sequence networks are optional
training addons; memoryless evaluation does not support them.

::: deqn_jax.networks.mlp

::: deqn_jax.networks.lstm

::: deqn_jax.networks.transformer

::: deqn_jax.networks.linear_plus_mlp
