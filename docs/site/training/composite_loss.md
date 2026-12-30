# Composite loss

The composite loss layers generic priors and model-supplied auxiliary terms on top of the
residual MSE. It exists because the bare residual loss is
**set-identifying** — many policies satisfy it equally well, including
degenerate self-referential fixed points.

## Terms

| Term                | Penalises                                                |
|---------------------|----------------------------------------------------------|
| `aux_anchor`        | $\lVert \pi_{\text{net}}(s) - \pi_{\text{lin}}(s)\rVert^2$ at fixed pre-sampled points near SS |
| `aux_jac`           | $\lVert \partial \pi_{\text{net}}/\partial s\,(s^*) - P\rVert^2$ |
| `aux_barrier_*`     | Model-supplied feasibility penalties (disaster: net worth, leverage, consumption) |
| `aux_newton_*`      | Model-supplied Newton conditioning/residual penalties on the current batch |
| `aux_return`        | Zero-shock paths that do not come back towards the steady state (optional) |

A term with weight zero is left out: it is neither computed nor logged.

The `aux_` prefix is a logging convention. Adaptive reweighting and
per-equation surgery select explicit `model.equation_names`, not a prefix.
PCGrad with composite loss adds the auxiliary gradient unprojected; MAO
rejects composite loss.

## Why anchor

Without it, the network can drift to any point in the residual-loss
zero set. With it, the network is *supervised* toward the linearized
policy near SS, supplying a local prior rather than uniquely identifying
a global equilibrium.

The anchor weight stays active throughout training when
`aux_decay_floor: 1.0`. Lowering it lets the anchor term decay during
the curriculum ramp.

## Configure

```yaml
loss_type: composite
composite_loss:
  anchor_weight: 1.0
  jac_weight: 0.1
  barrier_weight: 0.01
  newton_weight: 0.01
  n_anchor_points: 128
  anchor_sigma: 1.0
  aux_decay_floor: 1.0
```

## Source

`src/deqn_jax/training/composite_loss.py`: one builder per term, listed in
`_build_terms`. Pre-computed linearization
data flows in via `prepare_composite_data(model, P, Q)` once before
training, then is reused inside the JIT-compiled minibatch gradient step. The rollout
has its own JIT boundary; the cycle is composed in Python.
