# deqn-agent -- paper to trained DEQN policy

!!! warning "Status: alpha (`0.2.0a0`), separate workspace"
    `deqn-agent` is a separate, early-stage workspace **on top of** deqn-jax,
    not a Python automation package shipped inside it. Its current manifest
    pins deqn-jax from Git; the workflow is carried by its repository
    instructions, not a separate `solve-paper` executable.

## Where it sits in the ecosystem

```
  a research paper / a model.py
            |
            v
   +------------------+
   |   deqn-agent     |   instructions: describe -> code -> train -> check -> report
   |   (workspace)    |   an agent follows the workflow; deqn-jax runs the solver
   +------------------+
            |  invokes deqn-jax model-folder commands
            v
   +------------------+
   |     deqn-jax     |   the solver/library: global recursive-equilibrium solver
   |   (the engine)   |   ModelSpec contract, networks, optimizers, training loop
   +------------------+
```

**deqn-jax is the solver.** You hand it a model -- states, equilibrium
conditions, transition law, calibration -- and it trains decision rules and
reports their equation errors. The rest of this site is about that engine.

**deqn-agent is the workflow on top.** It guides an agent through the steps an
experienced user would run by hand: write a model description, confirm economic
assumptions, write a contract-conforming model folder, train, check and report.
The current workflow does not compile a paper deterministically or expose a
second Python runner.

The repositories are separate: deqn-jax has no dependency on deqn-agent.
The workspace uses deqn-jax's model-folder CLI and public model-writing helpers;
the solver remains usable on its own.

## The pipeline

The workflow has five practical stages:

| Stage | What runs | Backed by |
|---|---|---|
| **Validate** | confirm the economic description and check the model's equations and shapes; where an exact policy exists, check it before training | model-folder loading and `deqn-jax verify <model-folder> --exact` |
| **Smoke** | a short training attempt to catch errors; the workspace instructions suggest 200 episodes, not an automatic two-episode gate | `deqn-jax train <model-folder> -n 200` |
| **Train** | a run from the folder's training configuration | `deqn-jax train <model-folder>` |
| **Verify** | fixed equation-error, finiteness, training-region, return-to-steady-state and optional exact-policy gates | `deqn-jax verify <model-folder>` and `check_solution` |
| **Report** | an HTML report with figures and the check's verdict | `deqn_jax.evaluate.report` |

!!! note "What a verdict means (and does not)"
    The verification gates are **threshold checks, not proofs**. They inherit
    deqn-jax's caveat: low residuals are necessary but not sufficient, and
    nothing enforces global equilibrium selection. The return gate rejects a
    policy whose economy does not come back after a small shift; it reads
    "not checked" for models without a steady state or with discrete shocks.
    The current verdict is
    `SOLVED` or `NOT SOLVED`, not the former pass/warn/fail panel.

## Two surfaces

### 1. Deterministic CLI -- model-folder training and verification

For a folder containing a `model.py` and `train.yaml`, the solver commands
need no language model. An optional `exact.py` supplies an independent known
policy; `model.md` records the economics.

```bash
uv run deqn-jax train <model-folder>
uv run deqn-jax verify <model-folder>
```

Training creates a numbered run under the model folder, preserving model files,
history and checkpoints. Verification writes `report.html` and `figures/`.
Its exit code is 0 for solved and 1 for not solved. There is no separate
`solve-paper --from-model` CLI or LLM-specific exit-code range in this workflow.

### 2. Agent-driven path -- the repository instructions

!!! warning "Experimental -- requires an agent harness"
    An agent reads the workspace instructions, transcribes the economic model
    and asks the researcher to confirm assumptions. This is **not** a
    deterministic compiler: the transcription needs independent checking.

The workflow adds model preparation in front of the deterministic solver:

- **Phase 1 -- model preparation.** Write the economic description, disclose
  guesses, obtain confirmation, and implement the model folder.
- **Phase 2 -- training.** Try a short run, then train and verify. If the model
  is not solved, change one thing, record the result and try again.
- **Phase 3 -- report + verdict.** Show the HTML report and state the remaining
  assumptions and limitations.

The researcher can supply prose, equations, LaTeX or a paper. The current
workspace does not define `--from-spec`, `--autonomous`, `--interactive` or
`--silent` command-line modes.

## The skills

The current workflow is carried by repository instructions, not three installed
skills with separate validator/runner/notebook modules:

- **Model preparation** -- describe the economics before writing code; the
  researcher confirms guesses rather than an automated repair loop choosing them.
- **Training and checking** -- use deqn-jax's existing commands and fixed gates,
  not a workspace-specific verification implementation.
- **Retry and record** -- keep a per-model journal. The instructions say to stop
  after five unsuccessful runs and explain what was tried.

!!! note "Budgets are a feature"
    A stopping rule makes failure legible: report the attempted changes and
    the check's numbers rather than looping indefinitely or silently declaring
    success. The current rule is five unsuccessful runs, not separate
    code-generation and escalation budgets.

!!! info "Learning is recorded, not automatic"
    The model journal records each run's change, rationale and results. The
    workspace does not claim an implemented self-improvement service; consulting
    earlier records does not make it one.

## Install & honest limits

The workspace's current manifest uses a pinned Git dependency on deqn-jax, not a
sibling editable checkout. Follow its
[installation instructions](https://github.com/deqn-jax/deqn-agent) for the
current workflow:

```bash
cd deqn-agent
uv sync
```

- **Worked examples** live in that workspace's model folders; this repository's
  commands can be tried with `tests/data/model_folder/`.
- **Model preparation needs an agent harness** in the automated workflow;
  deterministic training and verification do not.
- **Verdicts are thresholds, not proofs** -- see deqn-jax's
  [two honest limits](../index.md).

For the contract your `model.py` must satisfy, see deqn-jax's
[Implementing a model](../models/implementing.md) and the
[public API reference](../REFERENCE.md).
