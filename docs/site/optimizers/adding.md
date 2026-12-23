# Adding an optimizer

1. Create `src/deqn_jax/optimizers/your_opt.py`.
2. Either return an `optax.GradientTransformation`, or implement a custom
   state initializer and a matching grad-step factory (as policy NGD does).
3. Register with `@register_optimizer("name", kind=OptimizerKind.STANDARD)`.
4. Wire built-in factories into `src/deqn_jax/optimizers/registry.py` and the
   accepted names in `src/deqn_jax/config/optimizer.py`; import optional
   implementations inside the selected factory, not at package import time.

```python
import optax
from deqn_jax.optimizers.registry import register_optimizer, OptimizerKind

@register_optimizer("your_opt", kind=OptimizerKind.STANDARD)
def your_opt_factory(config):
    return optax.chain(
        optax.scale_by_adam(),
        optax.scale(-config.learning_rate),
    )
```

## OptimizerKind

PCGrad is gradient surgery on a STANDARD optimizer, not an enum member.

Choose the right kind for your optimizer's signature. Add a new kind
only if you genuinely need a new train-step variant.

| Kind / step | Train-step signature                                            |
|----------|------------------------------------------------------------------|
| STANDARD | `opt.update(grads, opt_state, params)`                          |
| PCGRAD (surgery, not a kind) | per-equation grads → projection → `opt.update(grads, ...)`      |
| MAO      | per-equation Jacobian → `opt.update(eq_jac, opt_state, params)` |
| LBFGS    | `opt.update(grads, opt_state, params, value=v, value_fn=f)`     |
| GN       | residual Jacobian → custom step                                 |
| NGD      | full scalar-loss gradient + Gaussian-policy Fisher → custom step |

See `src/deqn_jax/optimizers/_step_common.py` for step dispatch and
`StepCapabilities`. The factories take a `StepConfig`; declare only features
the update consumes so setup can refuse unsupported options. Training assembly
lives in `src/deqn_jax/training/assemble.py`.
