# Trainer

`train_from_config` returns a policy network and history. `create_train_state`
and `make_train_step` support custom loops. The rollout/minibatch cycle is
shared; step variants differ in how they form updates. Setup checks the
selected variant's declared capabilities.

See [Running experiments](../running_experiments.md) for checkpoint/resume rules.

::: deqn_jax.training.trainer
