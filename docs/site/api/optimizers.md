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
  proportional to the schedule. Each history-bearing step costs one extra
  previous-point gradient evaluation. Safe decreasing line-search fallbacks are
  accepted; failed searches preserve parameters and reset history.
- Shampoo accumulates statistics every step, refreshes roots throughout its
  `precond_update_freq`-step warm-up and then at multiples of that interval.
  Relative eigenvalue floors (1e-4 in fp64, 1e-3 in fp32) limit nullspace
  amplification; zero-statistic blocks stay unpreconditioned. Older Shampoo
  training states are refused clearly on resume. `load_policy_from_checkpoint`
  reads only policy leaves, so optimizer-state layout changes do not prevent
  policy-only recovery; the recorded behavioral probe is still checked.

See [Adding an optimizer](../optimizers/adding.md).

::: deqn_jax.optimizers.registry

::: deqn_jax.optimizers._step_common.StepCapabilities

::: deqn_jax.optimizers.natural_gradient

::: deqn_jax.optimizers.mao

::: deqn_jax.optimizers.shampoo

::: deqn_jax.optimizers.lbfgs

::: deqn_jax.optimizers.gauss_newton
