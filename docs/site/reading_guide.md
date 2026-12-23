# Reading guide

Start with [Architecture](architecture.md), then follow the relevant source:

- Configuration and overrides: `src/deqn_jax/config/` and `src/deqn_jax/cli/train.py`.
- Training assembly: `src/deqn_jax/training/assemble.py`; model/config/resume
  checks: `src/deqn_jax/training/validate.py`.
- Outer loop: `src/deqn_jax/training/trainer.py`; rollout/minibatch cycle:
  `src/deqn_jax/training/cycle.py`.
- Expected residuals: `src/deqn_jax/training/loss.py`; shock-process branches:
  `src/deqn_jax/training/shocks.py`.
- Checkpoint reconstruction: `src/deqn_jax/training/checkpointing.py` and
  `src/deqn_jax/training/checkpoint_record.py`.
- Conditional diagnostics: `src/deqn_jax/evaluate/diagnostics.py`.
- Policy construction: `src/deqn_jax/networks/factory.py`.
- Optimizer registry: `src/deqn_jax/optimizers/registry.py`; step capabilities
  and dispatch: `src/deqn_jax/optimizers/_step_common.py`.

Read corresponding tests before changing a contract. In particular,
`tests/test_core_boundary.py` guards optional imports, and
`tests/test_documented_commands.py` checks public commands and imports.
See [API signatures](api/index.md) and [config fields](config_reference.md)
rather than maintaining a second inventory here.
