# Optimizers

13 built-in optimizers, dispatched into 5 families at construction time
(before JIT). Each family owns its own grad-step factory in
`optimizers/<family>.py`; the generic step is `make_grad_step_standard`.

| Family | Names | Step shape |
| --- | --- | --- |
| **STANDARD** | `adam`, `muon`, `ngd`, `shampoo` | `jax.grad → opt.update(grads, state, params)` |
| **PCGRAD** | (`gradient_surgery: pcgrad`) | Per-equation grads with conflict projection |
| **MAO** | `mao` | Per-equation Jacobian via `jax.jacrev` → MAO update |
| **LBFGS** | `lbfgs` | Optax LBFGS with line search (needs `value`, `grad`, `value_fn`) |
| **GN** | `gn`, `ign`, `lm` | Gauss-Newton / Levenberg-Marquardt: `Δθ = −(JᵀJ)⁻¹ Jᵀr` |

Registration uses the `@register_optimizer(name, kind)` decorator in
each module; `optimizers/__init__.py` imports every module to trigger
registration. `create_optimizer(config)` looks up the registry and
chains `optax.clip_by_global_norm` for STANDARD optimizers
automatically when `grad_clip` is set.

MAO uses `_MAOFactory` for deferred `n_tasks` resolution (the model's
equation count is known only at `create_train_state` time).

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

Composite loss is rejected with MAO/GN/IGN/LM/LBFGS and PCGrad
(`TrainConfig._validate_ranges` enforces this); on those paths the
optimizer's update doesn't see the auxiliary terms.

For adding a new optimizer, see [Adding an optimizer](../optimizers/adding.md).

::: deqn_jax.optimizers.registry

::: deqn_jax.optimizers.ngd

::: deqn_jax.optimizers.mao

::: deqn_jax.optimizers.shampoo

::: deqn_jax.optimizers.lbfgs

::: deqn_jax.optimizers.gauss_newton
