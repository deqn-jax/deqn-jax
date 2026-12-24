# API reference

Import library entry points from `deqn_jax.api`. These pages render signatures
and docstrings from source; deeper modules are implementation detail.

```python
from deqn_jax.api import TrainConfig, train_from_config

policy_net, history = train_from_config(
    TrainConfig(model="brock_mirman", episodes=1000)
)
```

- [Config](config.md): validated run settings.
- [Types](types.md): model and training-state contracts.
- [Trainer](trainer.md): full runs and custom loops.
- [Loss](loss.md): expected residuals and aggregation.
- [Models](models.md): discovery and registration.
- [Networks](networks.md) and [Optimizers](optimizers.md): construction helpers.

Training returns a policy and history, not the full training state. Diagnostics
measure errors, not a proof of equilibrium selection.

::: deqn_jax.api
    options:
      show_source: false
      members: false
