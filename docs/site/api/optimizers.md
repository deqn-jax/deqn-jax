# Optimizers

Run `deqn-jax optimizers` for the current registry. Factories and step variants
load when selected; package import does not import every addon. Variants declare
supported features in `StepCapabilities`; setup refuses unsupported settings.

- GN/IGN/LM scale the shared expected residuals so their squared norm equals
  the logged weighted MSE, including two-stage models. Damping is explicit;
  changing the residual normalization changes its effective strength.
- L-BFGS re-evaluates the previous-point gradient on the current minibatch,
  restarting on inadequate curvature. Schedule scaling enters the line-search
  trials, not the accepted step afterward; the accepted length need not be
  proportional to the schedule. Failed searches leave parameters and history unchanged.
- Shampoo accumulates statistics every step and caches inverse roots, refreshed
  on step 1 and multiples of `precond_update_freq`. The cached-root fields change
  its state pytree: old Shampoo checkpoints require a matching old template to
  recover policy parameters, then fresh optimizer state, rather than direct resume.

See [Adding an optimizer](../optimizers/adding.md).

::: deqn_jax.optimizers.registry

::: deqn_jax.optimizers._step_common.StepCapabilities

::: deqn_jax.optimizers.ngd

::: deqn_jax.optimizers.mao

::: deqn_jax.optimizers.shampoo

::: deqn_jax.optimizers.lbfgs

::: deqn_jax.optimizers.gauss_newton
