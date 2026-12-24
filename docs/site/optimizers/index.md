# Optimizers

How DEQN steps the network parameters to drive your equilibrium residuals to zero — the **inner solve** of the projection, in ML clothing. The live registry lists the available methods. **You need one of them.**

!!! tip "The short answer: use `adam`"
    `adam` is the default of the **validated stack** (`adam` + `mlp`/`linear_plus_mlp` + `mse` + antithetic `mc`). Start here, look at the **errREE** distribution on the ergodic path, and only reach into the rest of this page when something concrete breaks. The others are research instruments — a lead when `adam` stalls, **not** a turnkey upgrade.

```mermaid
flowchart TD
    A["adam stalled or looks wrong"] --> B{What broke?}
    B -->|"Residual plateaus,<br/>won't fall near a solution"| C["Newton-style: gn / lm / ign / lbfgs<br/>(the GMM / MLE solvers, on residuals)"]
    B -->|"One loud equation<br/>drowns the others"| D["Multi-equation: mao<br/>or gradient_surgery: pcgrad"]
    B -->|"adam steps fine,<br/>policy is just wrong"| E["Not an optimizer problem —<br/>try network = linear_plus_mlp"]
    style C fill:#e8f4ea
    style D fill:#e8f4ea
```

## The three tiers that matter

<div class="grid cards" markdown>

-   :material-check-decagram:{ .lg .middle } __Validated — reach here first__

    ---

    `adam`. First-order, exercised by the test suite and gallery on working models. **`adam` is the default.**

-   :material-function-variant:{ .lg .middle } __Newton-style — the polish step__

    ---

    `gn`, `lm`, `ign`, `lbfgs`. The **Gauss–Newton / Levenberg–Marquardt / quasi-Newton solvers you know from GMM and MLE estimation**, applied to the equilibrium residuals. Fast local convergence under suitable regularity conditions; reach for them when `adam` plateaus, not before. `lbfgs` also drives the steady-state warm-start. (experimental)

-   :material-scale-balance:{ .lg .middle } __Multi-equation — balance the system__

    ---

    `mao` and the orthogonal `gradient_surgery: pcgrad`. Built for systems like the 11-equation disaster model where one residual swamps the gradient and starves the rest. (experimental)

</div>

!!! warning "Deep-learning optimizers you can ignore: `muon`, `shampoo`"
    These are orthogonalized-update and Kronecker-factored optimizers from the deep-learning literature. They are exposed for completeness and trainer stress-testing — on a typical macro model **you will not need them**, and the decision tree above never routes you here. If `adam` stalls, the fix is almost always a better *network* (`linear_plus_mlp`) or a *Newton-style* solver, not a fancier first-order step rule.

Use any optimizer with one flag:

```bash
deqn-jax train brock_mirman -o lm
# or, from a config:
deqn-jax train --config configs/disaster.yaml --set optimizer.name=mao
```

The canonical list always comes from the live registry — never trust a doc table over it:

```bash
uv run deqn-jax optimizers   # registered optimizers, live
```

## The full registry, one click deeper

??? abstract "All optimizers: name, train-step variant, status, when to use"
    Each name maps to a train-step variant (how gradients are formed before the update), dispatched once at construction, outside JIT. PCGRAD is *gradient surgery*, not a registered optimizer — see below.

    | Optimizer | Variant | Status | When to reach for it |
    |---|---|---|---|
    | `adam` | STANDARD | **validated** | **The default.** Start here; only move if it stalls. |
    | `sgd` | STANDARD | baseline | Plain gradient descent at the configured learning rate. Useful as a reference point for the others. |
    | `adamw` | STANDARD | baseline | Adam with decoupled weight decay set by `optimizer.weight_decay`. At `weight_decay: 0.0` it is `adam`. |
    | `lion` | STANDARD | baseline | Sign-based update with momentum (Chen et al., 2023) and decoupled weight decay set by `optimizer.weight_decay` (0.0 disables decay). Usually needs a smaller learning rate than `adam`. |
    | `gn` | GN | Newton-style *(exp.)* | Dense Gauss–Newton (H&asymp;J&#7488;J). Fast local convergence under suitable regularity conditions — a polish step. The estimation solver you know, on residuals. |
    | `lm` | GN | Newton-style *(exp.)* | Levenberg–Marquardt: damped Gauss–Newton, the robust GN member. |
    | `ign` | GN | Newton-style *(exp.)* | Matrix-free implicit Gauss–Newton: solves `(J&#7488;J + &lambda;I)&delta; = -J&#7488;r` by conjugate gradients on JVP/VJP products — GN without forming the dense Jacobian. |
    | `lbfgs` | LBFGS | Newton-style *(exp.)* | Quasi-Newton with line search; also the **steady-state warm-start engine**. |
    | `mao` | MAO | multi-eq *(exp.)* | **Multi-equation models.** A separate Adam moment per equation, so a loud equation can't drown a quiet one — built for the 11-equation disaster system. With `optimizer.grad_clip`, clips each equation's gradient independently before updating its moments. |
    | `muon` | STANDARD | DL — skip | Newton–Schulz orthogonalized updates. Deep-learning optimizer; you won't need it. |
    | `ngd` | NGD | policy metric *(exp.)* | Natural gradient for the Gaussian policy: measures distance by policy changes on the batch; any configured scalar loss. |
    | `rmsprop` | STANDARD | baseline | Running squared-gradient scaling; the numerical update formerly misnamed `ngd`. |
    | `shampoo` | STANDARD | DL — skip | Kronecker-factored second-order. Deep-learning optimizer; you won't need it. |

    > ML &harr; econ: "optimizer" is just *how you solve for the approximation's coefficients* — the inner solve of a projection method. `adam` is the workhorse; the `gn`/`lm`/`ign`/`lbfgs` family is the Newton-style polish from a deterministic estimation solver.

??? abstract "PCGrad — gradient surgery, orthogonal to the optimizer choice"
    PCGrad is **not** an optimizer; it's a per-equation gradient projection that wraps any STANDARD-variant optimizer:

    ```yaml
    optimizer:
      name: adam
    gradient_surgery: pcgrad
    ```

    Per-equation gradients are computed, conflicting components are projected off each other (exact zero-norm mask), and the projected gradients are averaged across equations to match `compute_loss`'s mean-over-equations scale. Reach for it on multi-equation models where equations pull the policy in competing directions — the same problem `mao` addresses, attacked at the gradient rather than the moment. Currently compatible only with STANDARD-variant optimizers and unit `loss_weights`. (experimental)

`ngd` uses the exact Fisher metric of a Gaussian **policy**, with fixed output scales equal to steady-state policy magnitudes (floored at 1e-3), or one without a steady state. It applies `(F + λ I)⁻¹` to the full configured scalar-loss gradient, including composite terms, coverage, weights and penalties; `learning_rate` scales the result and `grad_clip` clips that gradient before the solve. Damping is **relative**: `λ = damping * trace(F)`; try `damping: 0.01` to `0.1`. A zero metric gives plain gradient descent. The batch-output dual system is solved by Cholesky, with Jacobi-preconditioned, matrix-free CG when cancellation makes that answer unreliable. Every solve is checked against its recomputed true residual; failed CG solves retry with damping multiplied by ten at most eight times, then return nonfinite updates for the trainer's rollback rather than an unverified direction. Optional `policy_radius` bounds the **predicted RMS policy-level change on the batch**, in steady-state-scale units and including `learning_rate` and `lr_scale`; it does **not** bound slopes or cumulative drift, and a nonlinear policy's actual change agrees only to first order. For squared residual loss with a Gaussian model of the **residuals**, natural gradient is Gauss–Newton (`gn`/`ign`/`lm` here); `ngd` instead uses the **policy** metric and works with any scalar loss. Old saved `ngd` optimizer states used RMSProp and cannot be resumed as policy NGD.

On a small Brock–Mirman benchmark, tuned Adam reached about three times lower held-out loss in the same number of episodes.

??? abstract "The train-step variants — why the table has a 'Variant' column"
    The optimizer's variant determines how gradients are formed inside the JIT'd minibatch gradient step (separate from the JIT'd rollout), dispatched once at construction time. PCGRAD is selected by the `gradient_surgery` flag; the others by the optimizer's registered kind.

    - **STANDARD** — `jax.grad` of the scalar loss, then `opt.update`. (`adam`, `sgd`, `adamw`, `lion`, `muon`, `rmsprop`, `shampoo`)
    - **NGD** — full scalar-loss gradient, preconditioned by the batch Gaussian-policy Fisher. (`ngd`)
    - **PCGRAD** — per-equation gradients with conflict projection, then a STANDARD update. (`gradient_surgery: pcgrad`)
    - **MAO** — per-equation Jacobian via `jax.jacrev`, then per-equation moment updates. (`mao`)
    - **LBFGS** — `optax.lbfgs` with line search; needs value, grad, and a value function. (`lbfgs`)
    - **GN** — residual Jacobian `J`, update `= -(J&#7488;J)^{-1} J&#7488;r`. (`gn`, `ign`, `lm`)

    Full plumbing in the [Optimizers API reference](../api/optimizers.md).

---

The validated stack is deliberately small. Everything past `adam` on this page is a research instrument — start with the default, read the errREE distribution on the ergodic path, and let a concrete failure send you to the right cabinet. A low residual is **necessary but not sufficient**: if `adam` steps cleanly and the residual is small but the *policy* is wrong, that is an equilibrium-*selection* problem no optimizer fixes — try `network = linear_plus_mlp` to anchor on the first-order rule. The full swappable toolkit — networks, expectations, losses, diagnostics — lives in the **[Method Zoo](../method-zoo/index.md)**.

