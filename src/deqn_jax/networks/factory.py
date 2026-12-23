"""Policy-network factory: sole dispatch from ``NetworkConfig`` to Equinox modules.

``mlp`` and ``linear_plus_mlp`` import eagerly; sequence and model-specific types
load lazily. Each branch reads exactly ``NetworkConfig.FIELDS_READ[net_type]``.
"""

import jax.numpy as jnp
import numpy as np

from deqn_jax.networks.linear_plus_mlp import create_linear_plus_mlp
from deqn_jax.networks.mlp import create_mlp
from deqn_jax.types import ModelSpec


def build_policy_net(model: ModelSpec, net_key, hidden_sizes, network_config):
    """Construct the policy network for ``network_config`` (or a bounded ``xavier_normal`` MLP when ``None``)."""
    activation = "tanh"
    activations = None
    init = "xavier_normal"
    net_type = "mlp"
    history_len = 1
    num_heads = 4
    n_layers = 2
    init_scale = 0.0
    bk_pin = False
    output_links = None
    input_scale_mode = "ss"
    if network_config is not None:
        hidden_sizes = network_config.hidden_sizes
        activation = network_config.activation
        activations = network_config.activations
        init = network_config.init
        net_type = network_config.type
        history_len = network_config.history_len
        num_heads = network_config.num_heads
        n_layers = network_config.n_layers
        init_scale = network_config.init_scale
        bk_pin = network_config.bk_pin
        output_links = network_config.output_links
        input_scale_mode = getattr(network_config, "input_scale_mode", "ss")
    if output_links is None:
        output_links = model.default_output_links

    input_shift = None
    input_scale = None
    if input_scale_mode == "ergodic_std":
        from deqn_jax.training.linearize import ergodic_state_std

        erg_std = ergodic_state_std(model)
        std_np = np.asarray(erg_std)
        near_zero = np.flatnonzero(std_np <= 1e-6)
        if near_zero.size > 0:
            state_names = model.state_names or tuple(
                f"state_{i}" for i in range(model.n_states)
            )
            bad = ", ".join(f"{state_names[i]}={std_np[i]:.3e}" for i in near_zero)
            raise ValueError(
                f"network.input_scale_mode='ergodic_std' cannot normalize model "
                f"'{model.name}': ergodic std is zero or near-zero (<= 1e-6) for "
                f"state(s) {bad}; dividing by a tiny scale would turn the network "
                "into a step function. Use input_scale_mode='ss' instead."
            )

        ss_state, _ = model.steady_state_fn(model.constants)
        input_shift = ss_state
        input_scale = erg_std
    elif model.steady_state_fn is not None:
        ss_state, _ = model.steady_state_fn(model.constants)
        input_shift = ss_state
        input_scale = jnp.maximum(jnp.abs(ss_state), 0.01)

    if net_type == "lstm":
        from deqn_jax.networks.lstm import create_lstm

        policy_net = create_lstm(
            n_states=model.n_states,
            n_policies=model.n_policies,
            hidden_sizes=hidden_sizes,
            history_len=history_len,
            policy_lower=model.policy_lower,
            policy_upper=model.policy_upper,
            input_shift=input_shift,
            input_scale=input_scale,
            key=net_key,
        )
    elif net_type == "transformer":
        from deqn_jax.networks.transformer import create_transformer

        if isinstance(hidden_sizes, int):
            hidden_dim = hidden_sizes
        else:
            if len(hidden_sizes) != 1:
                raise ValueError(
                    "network.type='transformer' takes a single hidden_sizes entry "
                    f"(the model width; depth is controlled by n_layers), got "
                    f"{tuple(hidden_sizes)}"
                )
            hidden_dim = hidden_sizes[0]
        policy_net = create_transformer(
            n_states=model.n_states,
            n_policies=model.n_policies,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            num_heads=num_heads,
            history_len=history_len,
            policy_lower=model.policy_lower,
            policy_upper=model.policy_upper,
            input_shift=input_shift,
            input_scale=input_scale,
            key=net_key,
        )
    elif net_type == "linear_plus_mlp":
        policy_net = create_linear_plus_mlp(
            model=model,
            hidden_sizes=hidden_sizes,
            activation=activation,
            init=init,
            init_scale=init_scale,
            input_shift=input_shift,
            input_scale=input_scale,
            output_links=output_links,
            bk_pin=bk_pin,
            key=net_key,
        )
    elif net_type == "disaster_policy_net":
        from deqn_jax.models.disaster.network import create_disaster_policy_net

        policy_net = create_disaster_policy_net(
            model=model,
            hidden_sizes=hidden_sizes,
            activation=activation,
            init=init,
            init_scale=init_scale,
            input_shift=input_shift,
            input_scale=input_scale,
            bk_pin=bk_pin,
            **network_config.typed_options().model_dump(),
            output_links=output_links,
            key=net_key,
        )
    elif net_type == "rss_market_clearing_net":
        from deqn_jax.networks.rss_net import (
            BASE_HIDDEN_SIZES,
            create_rss_market_clearing_net,
        )

        if len(hidden_sizes) != 2:
            raise ValueError(
                "network.type='rss_market_clearing_net' takes exactly two hidden "
                f"layers (the reference checkpoint uses {BASE_HIDDEN_SIZES}); "
                f"got hidden_sizes={tuple(hidden_sizes)}"
            )
        policy_net = create_rss_market_clearing_net(
            model, base_hidden_sizes=tuple(hidden_sizes), key=net_key
        )
    else:
        policy_net = create_mlp(
            n_states=model.n_states,
            n_policies=model.n_policies,
            hidden_sizes=hidden_sizes,
            activation=activation,
            activations=activations,
            init=init,
            policy_lower=model.policy_lower,
            policy_upper=model.policy_upper,
            input_shift=input_shift,
            input_scale=input_scale,
            key=net_key,
        )

    return policy_net
