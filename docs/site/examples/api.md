# Python API examples

Use DEQN-JAX as a library — useful when you want to script experiments,
plug a custom analysis on top of trained policies, or integrate with
notebook-style workflows.

## Train from a config object

```python
from deqn_jax.api import TrainConfig, train_from_config

config = TrainConfig.from_yaml("configs/brock_mirman.yaml")
config = config.with_overrides({"episodes": 500})

params, history = train_from_config(config)
```

`history` is a dict with two per-episode lists, `"loss"` and `"grad_norm"`
(per-equation losses go to TensorBoard / W&B when configured). `params` is the
trained Equinox policy network.

## Construct a config programmatically

```python
from deqn_jax.api import TrainConfig, NetworkConfig, OptimizerConfig

config = TrainConfig(
    model="brock_mirman",
    episodes=1000,
    network=NetworkConfig(type="mlp", hidden_sizes=(64, 64)),
    optimizer=OptimizerConfig(name="adam", learning_rate=1e-3),
)
```

## Inspect a model spec

```python
from deqn_jax.api import load_model

model = load_model("disaster")
print(model.state_names)
print(model.policy_names)
print(model.equation_names)
ss_state, ss_policy = model.steady_state_fn(model.constants)
```

## Evaluate the policy

```python
from deqn_jax.api import euler_equation_errors, load_model, print_euler_errors

result = euler_equation_errors(
    params, load_model(config.model), conditional_expectation=True
)
print_euler_errors(result)
```

Use the model from the run, including its resolved calibration/setup, when
settings differ from the registered defaults. For saved runs,
`load_policy_from_checkpoint` returns the policy, resolved model and config.
See [API reference](../api/index.md). Memoryless evaluation rejects sequence
policies; residuals retain the units chosen by the model author.
