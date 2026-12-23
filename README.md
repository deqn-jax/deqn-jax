# DEQN-JAX

**A global solver for recursive economic equilibria, in JAX.** You write your
model's equilibrium conditions; it returns trained decision rules and
their Euler-equation accuracy — with the kinks your perturbation tools linearize
away left **intact**.

> A JAX/Equinox reimplementation and extension of **Deep Equilibrium Nets**
> (Scheidegger and collaborators). All credit for the original method belongs to
> the upstream authors — full references and provenance under *Credit &amp; provenance* below.

```mermaid
flowchart LR
    subgraph WRITE["You write (your model, native objects)"]
        S["State s = (K, z): capital, productivity, shocks"]
        EQ["Equilibrium conditions:<br/>Euler equations, FOCs, market clearing"]
        TR["Law of motion + shocks:<br/>s' = g(s, pi(s), eps')"]
    end
    subgraph RET["Framework returns"]
        PI["Decision rules pi(s):<br/>consumption, labor, savings, prices"]
        ACC["Accuracy diagnostic:<br/>errREE distribution on the ergodic path"]
    end
    S --> PI
    PI --> EQ
    EQ --> RES["Residuals = conditional expectation<br/>over next-period shock (quadrature or MC)"]
    RES -->|refine pi until residuals vanish| PI
    PI --> TR
    TR --> ERG["Ergodic set:<br/>states the economy actually visits"]
    ERG -->|simulate to draw collocation states| S
    RES -.->|relative Euler errors| ACC
```

### Why reach for it

- **Kinks stay kinked.** ZLB, borrowing limits, irreversible investment enter as Fischer–Burmeister complementarity residuals — solved globally, *not* linearized away at the steady state.
- **No tensor-grid curse.** The policy is a neural network (the role Chebyshev/splines play in a projection method) — many state dimensions stay tractable, with no grid to explode.
- **Composes with Dynare.** A first-order Blanchard–Kahn linearization — computed in-framework, or imported from Dynare — warm-starts and anchors the solve. DEQN extends perturbation; it doesn't ask you to throw it out.
- **Accuracy you'd quote.** Reported as the model-residual distribution on a simulated path. Normalize explicitly for relative Euler errors (errREE); raw FOCs retain their economic units.

> **Two honest limits, stated up front — not in a footnote.**
> **(1) A low residual is necessary, not sufficient.** Like any nonlinear *global* solver, DEQN can settle on the *wrong* equilibrium branch. Nothing here enforces equilibrium **selection**: there is no global analogue of the *local* Blanchard–Kahn saddle-path/determinacy condition. This is a multiplicity/selection gap — **not** a "Blanchard–Kahn" criterion, which is local and linear.
> **(2) No certified error bounds.** Accuracy here is **measured** (the errREE distribution), not a theorem. If a first-order perturbation already answers your question, Dynare is faster and proven — reach for DEQN when it can't (occasionally-binding constraints, a state space too big for a projection tensor grid, or a genuinely global nonlinear rule).

<details>
<summary><b>Where it sits among the methods you already use</b> — diagram</summary>

Same target as perturbation, projection, and time iteration — a decision rule that zeroes the equilibrium residuals. DEQN is the *global* member that scales in the state dimension and keeps the kinks.

```mermaid
flowchart TD
    T["Same target: a decision rule pi(s) that drives the<br/>Euler / FOC / market-clearing residuals to zero"]
    T --> L["Perturbation (Dynare):<br/>LOCAL Taylor expansion at the steady state"]
    T --> P["Projection (Judd):<br/>Chebyshev / splines on a tensor grid (global)"]
    T --> I["Time iteration / PFI:<br/>iterate the policy to a fixed point (global)"]
    T --> D["DEQN -- this framework:<br/>network pi(s), residuals on the simulated ergodic set (global)"]
    D --> N["Network plays the basis-function role; scales to many<br/>state dimensions without a tensor grid; occasionally-binding<br/>constraints via Fischer-Burmeister complementarity<br/>(irreversibility, borrowing limits) without linearizing away the kink"]
    L -.->|linearization warm-starts / anchors DEQN| D
```

</details>

<details>
<summary><b>ML &harr; economics dictionary</b> — every ML word is a numerical-methods idea you know</summary>

| You'll see this ML word | What it is, in your language |
|---|---|
| neural-network policy | a flexible approximation of the decision rule π(s) — the role Chebyshev polynomials or splines play in a projection method |
| loss / training residual | the Euler-equation / FOC / market-clearing error |
| gradient descent / "training" | solving for the approximation's coefficients — the projection / collocation solve |
| epoch / batch / optimizer step | inner iterations of the numerical solver |
| on-policy sampling / minibatch | collocation points drawn by simulating the model (the ergodic set), not a fixed tensor grid |
| expectation over shocks | Gauss-Hermite quadrature, or Monte Carlo with antithetic variates, over next-period shocks |
| occasionally-binding-constraint penalty | Fischer-Burmeister complementarity residual (ZLB, irreversibility, borrowing limits) |
| warm start / anchor | a Blanchard–Kahn (Dynare) linearization used as the initial guess and a supervised prior |
| "deep equilibrium net" | a global, nonlinear, high-dimensional recursive-equilibrium / policy-function solver |
| "converged" / low loss | small relative Euler errors (errREE) on the ergodic path — necessary, but **not** sufficient (the solve can settle on the wrong equilibrium branch) |

</details>

<details>
<summary><b>Credit &amp; provenance</b> — upstream references</summary>

This project is a JAX reimplementation and extension of the Deep Equilibrium Networks methodology developed by Simon Scheidegger and collaborators. Foundational references:

- Azinovic, M., Gaegauf, L., Scheidegger, S. (2022). *Deep Equilibrium Nets.* International Economic Review 63(4), 1471–1525.
- Scheidegger, S., Bilionis, I. (2019). *Machine learning for high-dimensional dynamic stochastic economies.* Journal of Computational Science 33, 68–82.

Upstream reference implementation: <https://github.com/sischei/DeepEquilibriumNets>.

This reimplementation migrates the approach to JAX + Equinox, adds architectural priors (`LinearPlusMLP`) and composite loss terms. All credit for the original method belongs to the upstream authors.

</details>

**Status:** alpha (`v0.2.0`). API may change. Core plumbing is solid — the test suite passes (`make check`; see [Tests](#tests) for how to get the current count), `uv build` produces both wheel and sdist, and all nine CLI subcommands (`train`, `verify`, `list`, `info`, `optimizers`, `irf`, `evaluate`, `check`, `init-config`; `deqn-jax --help`) work. The framework is model-agnostic, not paper-specific. The **validated stack is deliberately small**: Adam + `MLP` (or `LinearPlusMLP`) + MSE residual loss + antithetic-MC (or Gauss-Hermite) expectations. Everything beyond that — second-order optimizers, sequence policies, composite loss — is a research instrument, not a turnkey recommendation.

## What's implemented

`uv run deqn-jax list` prints the registered models. The small Brock–Mirman family is the canonical/teaching tier; the occasionally-binding-constraint examples are the ones that show the sell.

| Component | Status | Notes |
|-----------|--------|-------|
| `brock_mirman` (+ `bm_deterministic`, `bm_labor`, two `*_autodiff` POCs) | stable | The reference tier. Brock–Mirman has state `(k, z)` and policy `sav_rate`; the deterministic and labor variants have their own dimensions. All have analytical SS. The 5-minute smoke test. |
| `bm_labor_constrained` — labor with an upper cap (Fischer–Burmeister) | example | Smallest occasionally-binding demo; the kink stays kinked. See the gallery for measured errREE. |
| `irbc` — 2-country international RBC with irreversibility (Fischer–Burmeister) | example | Global solve of an occasionally-binding investment floor. See the gallery. |
| `olg_lifecycle` — 6-generation life-cycle OLG with borrowing constraints (Fischer–Burmeister, two-stage loss) | example | Borrowing limits as complementarity residuals; `olg_analytic_6` gives a closed-form check. See the gallery. |
| `cdice_bau` — CDICE business-as-usual climate-economy model (Folini, Friedl, Kübler & Scheidegger 2024), multi-model-mean climate | example | Non-stationary: time is a state, exogenous paths are deterministic functions of it. `scripts/cert/cdice_replication.py` compares a trained run with the authors' stored solution. |
| `disaster` — NK-DSGE with financial frictions (+ capital destruction) | experimental | 13 states, 11 policies, numerical SS. The baseline and disaster blocks are implemented; solution accuracy remains under validation. |
| Networks: `MLP`, `LSTMPolicy`, `TransformerPolicy` | varying | MLP is the validated default. Sequence training is experimental; memoryless evaluation refuses sequence networks. |
| Network: `LinearPlusMLP` (residual over the Blanchard–Kahn solution) | stable | Recommended for medium-scale DSGE — `networks/linear_plus_mlp.py`. |
| Optimizers: `adam`, `adamw`, `sgd`, `lion`, `muon`, `ngd`, `rmsprop`, `shampoo`, `mao`, `lbfgs`, `gn`, `ign`, `lm` (`deqn-jax optimizers`) | varying | `adam` is the validated first-order method. Second-order (`gn`/`ign`/`lm`, `shampoo`, `ngd`, `mao`) work but are less tested. |
| Composite loss (anchor + Jacobian + barrier + Newton) | stable | Optional supervised priors toward the linearized policy. |
| Warm start | stable | L-BFGS fit to steady state, or Dynare/Blanchard–Kahn linearization import. |
| Curriculum on shock magnitude | stable | Ramp shocks from small to full over N episodes. |
| Quadrature / MC expectations | stable | Gauss-Hermite nodes, or Monte Carlo with antithetic variates. |
| Checkpointing, TensorBoard, W&B | stable | Resume training from checkpoint (even with a different optimizer) supported. |

## Installation

From a source checkout (alpha is not yet on PyPI):

```bash
git clone <repo>
cd deqn-jax
uv sync
uv pip install -e .            # optional: editable mode for hacking
```

CUDA-enabled install (Linux aarch64 / x86_64, CUDA 12 or 13):

```bash
uv pip install -U "jax[cuda13]"  # or "jax[cuda12]" for CUDA 12
```

Verify:

```bash
uv run deqn-jax check
uv run deqn-jax list
```

## Quick start

Train the 5-minute smoke-test model; `--checkpoint-dir` is what saves the
trained policy for the next two steps:

```bash
uv run deqn-jax train brock_mirman -n 1000 --warm-start \
    --checkpoint-dir checkpoints/brock_mirman
```

Evaluate the checkpoint (its `.eqx.json` record supplies the config; legacy files use a directory config):

```bash
uv run deqn-jax evaluate checkpoints/brock_mirman/checkpoint_best.eqx -n 2000
```

Impulse-response functions (`deqn-jax info brock_mirman` lists the shock names):

```bash
uv run deqn-jax irf checkpoints/brock_mirman/checkpoint_best.eqx --shock eps_z
```

Train the experimental disaster model; its config saves checkpoints to
`checkpoints/disaster/`:

```bash
uv run deqn-jax train --config configs/disaster.yaml
```

## Resuming training

```bash
uv run deqn-jax train --config checkpoints/brock_mirman/config.yaml \
    --resume checkpoints/brock_mirman/checkpoint_best.eqx -n 2000
```

Keep each checkpoint and its `.eqx.json` sidecar together. Loading verifies
recorded calibration, static policy fields and a behavioral probe, refusing
mismatches. This checks compatibility, not solution accuracy. Legacy files
fall back to a config with an unverifiable-policy warning.

Resume permits run-length, optimizer and output/logging changes; it rejects
other changes by name. A changed optimizer configuration resets optimizer state,
not policy weights. Unknown calibration constant names are rejected.
See [the full resume rules](docs/site/running_experiments.md#what-resume-preserves-and-what-it-doesnt).

## Extending the framework

### Adding a new model

1. Create `src/deqn_jax/models/your_model/` with four files:
   - `variables.py` — `VariableSpec`, `CONSTANTS`, steady-state reference values
   - `equations.py` — `equations(state, policy, next_state, next_policy, constants)` returns a dict of residuals. Also `definitions()` for derived quantities.
   - `dynamics.py` — `step(state, policy, shock, constants)` returns next state.
   - `steady_state.py` — `steady_state(constants)` returns `(ss_state, ss_policy)`; analytical or numerical.
2. Build a `ModelSpec` in `__init__.py` pulling those pieces together.
3. Add the package name to `_BUILTIN_MODELS` in `src/deqn_jax/models/__init__.py` and provide `DESCRIPTION` in `variables.py`; built-ins load lazily.
4. Add a test in `tests/test_basic.py` that trains for 20 episodes and checks loss decreases.

See `src/deqn_jax/models/brock_mirman/` for the minimal reference and `src/deqn_jax/models/disaster/` for a full-scale DSGE.

### Adding a new optimizer

1. Create `src/deqn_jax/optimizers/your_opt.py`.
2. Either return an `optax.GradientTransformation` (standard), or implement a custom state initializer and matching grad-step factory.
3. Register with `@register_optimizer("name", kind=OptimizerKind.STANDARD)`.
4. Wire the factory in `src/deqn_jax/optimizers/registry.py` and accepted config names; import optional implementations only when selected.

Six train-step variants are dispatched from `make_train_step`: STANDARD, PCGRAD, MAO, LBFGS, GN, NGD. `OptimizerKind` has five members; PCGrad is gradient surgery on a STANDARD optimizer. Variants declare supported features through `StepCapabilities`.

### Adding a new loss term

Composite-loss auxiliary terms live in `src/deqn_jax/training/composite_loss.py`. Each term takes a policy network + precomputed data and returns a scalar. The `aux_` prefix is a logging convention; adaptive reweighting and per-equation surgery select the explicit `model.equation_names`, not a key prefix.

### Adding a new network

Subclass `eqx.Module`, add a `create_your_net(...)` factory in `src/deqn_jax/networks/your_net.py`, and wire `network.type: "your_net"` into `networks/factory.py` and the accepted types/fields in `config/network.py`.

## Architecture

![DEQN solver training loop](docs/site/figures/deqn_conceptual.svg)

*The conceptual flow: an outer **cycle** runs a **rollout** episode that fills
`trajectory` by evaluating the policy and stepping the model under sampled shocks, then a
**training** phase does epochs × mini-batches of NN forward+backward passes over
the rollout-produced dataset. The last stored rollout state seeds the next cycle unless reinitialized.
Our JAX implementation has two JIT boundaries per cycle: rollout and the
gradient step swept over minibatches; a Python loop composes them.*

```
src/deqn_jax/
  config/                 Pydantic model configs + YAML + CLI overrides (package)
  cli/                    Entry point; one module per subcommand
  types.py                ModelSpec, TrainState, Metrics (NamedTuples)

  models/
    <name>/               Per-model: variables, equations, dynamics, SS
    __init__.py           Model registry

  networks/
    mlp.py                Equinox MLP with output bounding
    lstm.py               Sequence policy (history-dependent)
    transformer.py        Transformer sequence policy
    linear_plus_mlp.py    Residual over Blanchard-Kahn linearization

  optimizers/
    registry.py           @register_optimizer, OptimizerKind, factory
    standard.py / pcgrad.py / mao.py / lbfgs.py / gauss_newton.py / natural_gradient.py / shampoo.py (+ _step_common.py, the shared loss call and finalize step)

  training/
    trainer.py            Main loop (slim orchestrator; 6 train-step variants STANDARD, PCGRAD, MAO, LBFGS, GN, NGD dispatched by make_train_step in assemble.py; validate.py checks contracts)
    loss.py               MC/quadrature expectations, residual MSE
    composite_loss.py     Anchor + Jacobian + barrier + Newton terms
    episode.py            lax.scan trajectory simulation
    linearize.py          Blanchard-Kahn policy rule via QZ decomposition
    warm_start.py         L-BFGS fit to SS or Dynare solution
```

## Design principles

- **Two JIT boundaries per cycle** — one JIT'd rollout plus a JIT'd grad-step swept over minibatches, composed in a thin Python loop; everything runtime-variable is resolved before tracing.
- **Pytree-everywhere** state. `TrainState` is a `NamedTuple`; `jax.jit`, `vmap`, `grad` compose cleanly.
- **Equinox modules** for networks: `eqx.filter(model, eqx.is_array)` separates trainable from static.
- **Optax optimizers** for gradient transformations, with a thin registry on top for DEQN-specific extras (NGD, MAO, GN).
- **Pydantic-validated configs** with YAML + CLI overrides in a single priority chain.

## Tests

```bash
make check                            # the gate CI runs: lint, format check, full pytest
uv run pytest tests/ -q               # the whole suite; the summary line gives the current count
uv run pytest tests/ --collect-only -q | tail -1   # count without running
uv run pytest tests/test_basic.py     # core tests
uv run pytest tests/test_optimizers.py # optimizer + short training tests
```

## License

MIT — see `LICENSE`.
