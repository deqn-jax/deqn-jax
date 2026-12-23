# Optimizers

Run `deqn-jax optimizers` for the current registry. Factories and step variants
load when selected; package import does not import every addon. Variants declare
supported features in `StepCapabilities`; setup refuses unsupported settings.

See [Adding an optimizer](../optimizers/adding.md).

::: deqn_jax.optimizers.registry

::: deqn_jax.optimizers._step_common.StepCapabilities

::: deqn_jax.optimizers.natural_gradient

::: deqn_jax.optimizers.mao

::: deqn_jax.optimizers.shampoo

::: deqn_jax.optimizers.lbfgs

::: deqn_jax.optimizers.gauss_newton
