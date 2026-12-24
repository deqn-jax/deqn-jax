# Model and public API reference

Use `deqn_jax.api` for integrations. Signatures and defaults are rendered from
source in the [API reference](api/index.md), rather than copied here.
Internal module paths may change during the alpha period.

## The user contract: ModelSpec

`ModelSpec` describes dimensions, calibration, equilibrium residuals and state
transitions. Functions must be pure and JAX-compatible. State and policy arrays
use the declared column order; batched residuals have one value per state.

For nonlinear functions of an expectation, provide `inside_fn` and `combine_fn`:
the framework averages inside terms before applying the combination.
Averaging a nonlinear per-shock residual is generally a different equation.

Policy output bounds are separate from soft penalties on derived quantities
(`definition_bounds`) and the optional `state_barrier_fn` callback.
See [Types](api/types.md) for the complete field contract.

## Adding a model

Call `register_model` for a runtime model, or add an in-tree package name to
`_BUILTIN_MODELS` in `src/deqn_jax/models/__init__.py`. The package exports
`MODEL`; its `variables.py` provides `DESCRIPTION`. Built-ins are imported on
first load, not when the registry is imported.

See [Implementing a model](models/implementing.md) for the workflow.

## Configuration schema

[Config reference](config_reference.md) is generated from the Pydantic schema.
[Configuration](getting-started/configuration.md) explains YAML and overrides.
Unknown calibration names are rejected against the selected model's constants.

## Training entry points

`train_from_config` returns the trained policy network and history, not a
`TrainState`. For custom loops, use `create_train_state` and `make_train_step`.
Their current signatures are in [Trainer](api/trainer.md).

## Checkpoints and verification

Keep each checkpoint and its `.eqx.json` record together. Loading reconstructs
from that snapshot's config and checks recorded behavior; mismatches are refused.
This is a compatibility check, not evidence of solution accuracy.
See [checkpointing and resuming](running_experiments.md#checkpointing-and-resuming)
for permitted resume changes.

Check conditional residuals, dynamics and an independent benchmark before
trusting a policy. Low loss neither selects the intended equilibrium nor proves
a global error bound. Memoryless evaluation rejects sequence policies.
