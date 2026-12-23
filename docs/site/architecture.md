# Architecture

The core turns a model's equilibrium conditions into a trainable policy.
Solid arrows show data flow; the dashed arrow shows dependency direction.

```mermaid
flowchart LR
    M[Models: ModelSpec] --> R[Expected residual]
    R --> L[Loss]
    L --> T[Training loop]
    R --> E[Evaluation]
    A[Addons: in-house optimizers, replay,<br/>coverage, sequence networks] -. depend on .-> C[Core]
```

## Core flow

A `ModelSpec` supplies equations, transitions, calibration and optional hooks.
Built-in models load lazily; runtime precision is resolved before training
loads a model and constructs arrays.

`expected_residuals` in `deqn_jax.training.loss` is the shared expectation
operator. It integrates Gaussian shocks or a discrete chain, includes disaster
branches, and applies a two-stage model's nonlinear combination **after**
averaging its inside terms. It returns a residual per state and equation.

`compute_loss` aggregates these residuals. The default squares each expected
residual, averages over states, then takes the weighted mean over equations.
The training loop assembles a policy, optimizer and `TrainState`, then repeats
a Python-level cycle of JIT-compiled rollouts and minibatch updates.
Schedules, reporting and checkpoints run outside those JIT boundaries.

Evaluation's conditional diagnostics use the same `expected_residuals`, not a
second implementation. Single-draw diagnostics are also available; the result
labels the measure used. Memoryless evaluation refuses sequence networks rather
than silently evaluating a one-step history.

## Dependency boundary

Addons depend on the core, never the reverse as an unconditional import.
In-house optimizers, replay, coverage, composite/moment losses and sequence
networks load only when selected. Step variants declare supported features;
setup rejects options the selected variant cannot use.

`tests/test_core_boundary.py` enforces this with import blockers: core import
and short disaster training must succeed with all addon modules blocked, and
composite training must work with the other addons blocked.

See [the reading guide](reading_guide.md) for source entry points and
[the API reference](api/index.md) for signatures rendered from source.
