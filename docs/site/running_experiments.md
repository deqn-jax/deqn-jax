# Running Experiments

Once a model is implemented and training works on a basic config (see [Implementing a model](models/implementing.md)), this doc covers everything *after*: launching runs, persisting checkpoints, resuming, logging to TensorBoard/W&B, comparing runs, and tuning. Anchor-linked so you can jump to the specific operation.

- [CLI quickstart](#cli-quickstart)
- [YAML config patterns](#yaml-config-patterns)
- [Warm start](#warm-start)
- [Checkpointing and resuming](#checkpointing-and-resuming)
- [TensorBoard](#tensorboard)
- [Weights & Biases](#weights-biases)
- [Comparing runs](#comparing-runs)
- [Tuning](#tuning) (outline — fleshed out once enough models are ported to state empirical tradeoffs)

---

## CLI quickstart

```bash
# list what's available
uv run deqn-jax list               # models
uv run deqn-jax optimizers         # optimizers

# train a model — all defaults
uv run deqn-jax train brock_mirman

# train from a YAML config
uv run deqn-jax train --config configs/brock_mirman.yaml

# override anything with --set (dot notation)
uv run deqn-jax train --config configs/brock_mirman.yaml \
    --set optimizer.learning_rate=1e-4 \
    --set episodes=5000

# short sanity-check run
uv run deqn-jax train brock_mirman -n 500 -q

# use fp64 (slower, for tight numerics)
uv run deqn-jax train brock_mirman --fp64

# post-training diagnostics
uv run deqn-jax evaluate <checkpoint.eqx>
uv run deqn-jax irf <checkpoint.eqx> --shock eps_z --horizon 40

# introspection
uv run deqn-jax info brock_mirman   # model details
uv run deqn-jax check                # installation sanity check
uv run deqn-jax init-config          # generate a default YAML
```

### Override precedence

```
--loss-weights  >  --set overrides  >  CLI flags  >  YAML file  >  Pydantic defaults
```

`--loss-weights` is applied after merging, so it outranks `--set`. Dot-notation works for any depth: `--set network.hidden_sizes=128,128`, `--set composite_loss.anchor_weight=0.01`, etc. Repeat `--set` as many times as needed.

---

## YAML config patterns

Top-level `configs/*.yaml` are model entry-point recipes (`default.yaml` is the
default example); `configs/experiments/` contains named comparison arms.
A recipe or arm is not a certificate. See the
[config-family map](https://github.com/deqn-jax/deqn-jax/blob/master/configs/README.md)
for the hypotheses recorded in each family's YAML headers.

Direct training uses the explicit path, for example:

```bash
uv run deqn-jax train --config configs/experiments/irbc_ewm.yaml
```

The DGX sweep launchers instead accept bare arm names and use one shared lookup:
top-level recipe first, then `configs/experiments/`. Check all default container
arms without starting training:

```bash
uv run python scripts/dgx/cert_sweep_container.py --dry-run
```

Minimal YAML for a stochastic model:

```yaml
model: brock_mirman
episodes: 20001
batch_size: 128
episode_length: 1          # 1 = exogenous-rect sampling (with initialize_each_episode: true)
mc_samples: 5
initialize_each_episode: true
n_epochs_per_rollout: 1
n_minibatches_per_epoch: 1

network:
  type: mlp
  hidden_sizes: [50, 50]
  activation: relu
  init: xavier_uniform

optimizer:
  name: adam
  learning_rate: 3.0e-4
  lr_schedule: cosine
  lr_min_factor: 0.1

warm_start: false
log_every: 1000
```

### Sampling patterns

- **Exogenous rect** (`episode_length: 1` + `initialize_each_episode: true`): fresh draws from `init_state_fn`, followed by the configured minibatch updates. The sampler need not be uniform. This can help strongly-attracting systems and closed-form benchmarks; it is not a general requirement for them.
- **Rollout ergodic** (`episode_length: N` + `initialize_each_episode: false`): simulate `N` periods from the last stored rollout state of the preceding cycle and use those as training points. Concentrates training density on the ergodic support — good for accuracy on simulated moments, bad for extrapolation.
- **Hybrid** (`episode_length: N` + `initialize_each_episode: true`): fresh rect start, then `N` rollout steps. Fills out both the rect and the attractor.
- **Minibatch sweep** (`n_epochs_per_rollout > 1`, `n_minibatches_per_epoch > 1`): after simulating, take multiple gradient steps over the same data before re-rolling. Raises sample efficiency; risks overfitting to a single rollout.

The experimental `rollout_max_sigma` setting redraws non-finite or out-of-bound training rollout states near steady state and reports replacements without bounding the next state used in the loss or changing evaluation. If restarts are still frequent in the last tenth of the episodes, training ends with a warning: the policy may be unstable without them even though its loss is small, so simulate it before using it.

### Sim batch vs minibatch batch

`sim_batch` (number of trajectories simulated) and `batch_size` (gradient minibatch size) are independent. Simulate 1024 trajectories, do gradient on chunks of 128: set `sim_batch: 1024, batch_size: 128`. If `sim_batch` is omitted it defaults to `batch_size` (the simple case).

### Composite loss

For models with a known linearization and where you want the auxiliary anchor / Jacobian / barrier / Newton losses:

```yaml
loss_type: composite
composite_loss:
  anchor_weight: 0.01
  jac_weight: 0.01
  barrier_weight: 0.001
  newton_weight: 0.01
  aux_decay_floor: 0.1     # set to 1.0 to keep aux terms fully active
```

See [the config reference](config_reference.md) for fields; implementation
lives in `src/deqn_jax/training/composite_loss.py`.

---

## Warm start

```yaml
warm_start: true
```

Runs a pre-fit of the network to the model's own steady-state policy (the risky steady state when configured, e.g. `disaster` with `use_risky_steady_state: true` and `p_disaster > 0`) before gradient-based training starts. Constant-SS and `warm_start_linearize` fits use up to 100 L-BFGS iterations; `warm_start_dynare` fits the Dynare first-order policy with Adam. Residual architectures skip this extra fit.

**When to use it:**
- Models with a non-trivial `steady_state_fn` where a cold random init wastes the first few hundred gradient steps drifting toward the fixed point.
- High-dimensional models where the unwarmed initial loss is so large it dominates gradient direction for a long time.

**When to skip it:**
- Debugging a freshly ported model — warm start can mask a bug by starting the network at a hand-computed steady state regardless of whether the Euler equation is correct.
- Small/closed-form models where the rect is tiny and the cold init is cheap.

Implementation lives in `src/deqn_jax/training/warm_start.py` — L-BFGS (`optax.lbfgs` on flattened parameters) for steady-state / linearized targets, and Adam (`optax.adam`) for Dynare warm starts.

---

## Checkpointing and resuming

```bash
uv run deqn-jax train brock_mirman --config configs/brock_mirman.yaml \
    --checkpoint-dir runs/brock_mirman --checkpoint-every 1000 --max-checkpoints 5
uv run deqn-jax train --config runs/brock_mirman/config.yaml \
    --resume runs/brock_mirman/checkpoint_best.eqx -n 5000
```

Periodic filenames use zero-padded episode numbers; the best snapshot is
`checkpoint_best.eqx`, with episode/loss in `checkpoint_best.meta`.
Best-loss selection has a grace period and an end-of-run fallback; "best" is
not a solution-quality certificate. Retention prunes periodic snapshots and
their records, not the best snapshot. `config.yaml` is a first-run convenience
copy, not the authoritative record for every later save.

### Checkpoint records and verification

Every saved `.eqx` has a sibling `<filename>.eqx.json`. Keep the pair together.
The JSON contains the **full config at that save**, effective dtype, package
version, resolved model constants, the discrete-chain transition matrix (when
present), bounds/input normalization, and a probe:
16 stored states in the model's initialization region (contracted toward its
steady state), policy outputs, zero-shock next states, and residuals by equation
name. Sequence policies use constant history windows at current and next states.
This checks reconstruction, **not** whether the policy solves the model.

Policy reconstruction uses the sidecar config even if `--config` names another
file; evaluation integration can be explicitly overridden as described below. A second
run's config therefore cannot relabel an earlier checkpoint. Snapshot names still
have their usual overwrite semantics: use separate directories to retain runs
with the same episode numbers or their best snapshots. Writes stage both files
before publishing; a leaf-file digest detects mismatched pairs after interrupted
overwrites. Pruning removes the periodic file and its record together.

The loader re-evaluates the stored states and raises `CheckpointMismatchError`
(also exported from `deqn_jax.api`)
with the differing policy, transition, named equations, or constants and largest
differences. Static bounds/scales are checked too: a zero residual-network
correction can hide a changed input scale in output-only probes.

The per-element test is `abs(current - saved) / max(1, abs(saved)) <= tolerance`:
`1e-9` for fp64, `1e-4` for fp32. The unit floor supplies absolute tolerance near
zero (especially equilibrium residuals), relative tolerance otherwise. These
budgets leave headroom above machine roundoff for CPU/GPU reduction order, fused
operations, nonlinear residuals, and recomputed linearizations; bitwise equality
across backends is not expected. Probe/load matmuls request `highest` precision,
avoiding TF32's reduced mantissa. This is a small numerical compatibility witness,
not a bound for arbitrarily ill-conditioned models or a proof of equivalence
outside the sampled states. Package-version changes alone do not fail the check.

Without a sidecar, loading falls back to the explicit config or sibling
`config.yaml` and warns that the policy **could not be verified**. Old checkpoints
are not retroactively certified. The Python-only diagnostic escape hatch
`load_policy_from_checkpoint(path, allow_mismatch=True)` warns and returns a
policy despite a behavioral mismatch; no package caller uses it. It does not
bypass an incompatible serialized tree or a mismatched file/record pair.

### What resume preserves, and what it doesn't

Resume and evaluation use the same config-to-state builder and verify the same
probe. Full `TrainState` deserialises: params, optimizer state, episode-state
batch, **PRNG key**, counters, loss weights, reweighting statistics, history,
replay buffer, and target params when enabled. The template uses the optimizer
active at the saved episode, including a post-switch best snapshot.

The episode in the record, serialized state, and resume start is the same outer
loop episode. NaN rollback restores parameters and optimizer state without
rewinding that clock; the next retained update is labeled by its outer episode.
A fallback snapshot uses its actual state's episode, not the requested run limit.
`switch_episode: 0` is refused; use `1` to switch at the first episode.
Resume refuses a state/record episode disagreement rather than guessing the
optimizer phase. It also refuses a `training_state_version` newer than this code.
Legacy `network.options.bk_pin` is migrated when loading saved records or when
using `--config` with `--resume`; fresh configs must use `network.bk_pin`.

Allowed changes:
- **Episodes, learning rate, LR schedule, optimizer settings** (including explicit
  optimizer switches). Changed optimizer settings re-initialize optimizer state
  from the loaded params; unchanged settings preserve moments.
- **Logging/checkpoint directories and frequency**, retention, save-best,
  verbosity, and W&B project.

All other changed settings are refused with their dotted names, including every
network option (not just layer sizes), constants, model, precision, batch sizes,
loss weights, seed, and warm-start settings. Such changes could alter the policy
or be silently overwritten by the saved state. For legacy files, compatibility
is checked against `config.yaml`, but the missing-probe warning still applies.
Calibration overrides in `constants:` accept only names declared by the model;
unknown names fail with did-you-mean suggestions.

### Evaluate or IRF from a checkpoint

```bash
uv run deqn-jax evaluate runs/brock_mirman/checkpoint_best.eqx
uv run deqn-jax irf runs/brock_mirman/checkpoint_best.eqx --shock eps_z --horizon 40
```

Evaluation defaults to the **checkpoint record's integration settings**, not
the directory's first `config.yaml` (that file is only a legacy fallback).
`evaluate --config other.yaml` explicitly overrides `expectation_type` and
`n_quadrature_points` supplied in that file and prints the override; it does not
change the recorded policy or model calibration. The Euler table prints the
actual integration rule and total node count, including any fallback: `mc` uses
Gauss–Hermite for evaluation, and oversized Gauss–Hermite grids use monomial
quadrature. Discrete chains use exact enumeration. Market clearing uses single
draws with the same burn-in as the Euler table: `min(500, periods // 5)`.

Both `evaluate` and `irf` register a folder run's frozen
`runs/NN/model.py` beside its `checkpoints/`, so they work in a fresh process
without importing the live model folder. `verify` still checks discrete-chain
runs, but skips the continuous-shock impulse-response figure and explains why
in the report.

The Python diagnostic also offers single-draw rows; its output names the measure.
Residual units come from the model, not an automatic relative-error conversion.
The memoryless diagnostics refuse sequence policies.

---

## TensorBoard

```bash
uv run deqn-jax train brock_mirman \
    --config configs/brock_mirman.yaml \
    --tensorboard runs/brock_mirman_2026_04/tb
```

Logs:
- **Scalars**: total loss, per-equation losses, gradient norm, learning rate, wall-clock episodes/sec.
- **Histograms** (every `log_every` episodes): each variable in `definitions()`, each equation residual, each policy output. This is what lets you diagnose "is the policy going out of bounds" or "is a definition collapsing to zero" without writing plot code.
- **Aux losses**: every entry prefixed `aux_` in the `eq_losses` dict (barrier, anchor, Jacobian, bound penalties) as scalars.

View:

```bash
uvx tensorboard --logdir runs/
```

deqn-jax writes the event files (through `tensorboardX`); the TensorBoard viewer
itself is not a dependency, so `uvx` runs it in a throwaway environment.

The framework's logger lives in `src/deqn_jax/training/metrics.py` (class `TensorBoardLogger`). All scalar/histogram calls go through a shared `MetricLogger` interface so TB, W&B, and the null logger are swappable.

---

## Weights & Biases

W&B is an optional extra: install it once with `uv sync --extra wandb`.

```bash
uv run deqn-jax train brock_mirman \
    --config configs/brock_mirman.yaml \
    --wandb my-deqn-project
```

Logs the same scalar/histogram surface as TensorBoard plus the full resolved config as the W&B run's `config` field (searchable/filterable in the UI).

Combine freely: `--tensorboard runs/.../tb --wandb my-project` writes to both.

Authentication: `wandb login` once; the CLI picks up the token from `~/.netrc`. No env-var plumbing required.

---

## Comparing runs

The `deqn_jax.plots.compare` module reads the text a non-quiet run prints (the
`[episode/total] loss=… | grad=…` line every `log_every` episodes; `-q` silences
it) and overlays runs. Keep that text with `tee`:

```bash
mkdir -p runs
uv run deqn-jax train brock_mirman -n 2000 --set optimizer.learning_rate=3e-4 | tee runs/bm_adam_3e4.log
uv run deqn-jax train brock_mirman -n 2000 --set optimizer.learning_rate=1e-3 | tee runs/bm_adam_1e3.log
```

```python
from deqn_jax.plots.compare import parse_log_single, plot_multi_run_loss

runs = {
    **parse_log_single("runs/bm_adam_3e4.log", "adam-3e-4"),
    **parse_log_single("runs/bm_adam_1e3.log", "adam-1e-3"),
}
plot_multi_run_loss(runs, log_y=True)
```

Each history holds `episodes`, `loss`, `grad_norm` and `best`. A log holding
several runs between `==== <name> starting ====` / `==== <name> finished ====`
marker lines (the sweep scripts write them) goes through `parse_log(path)`,
which returns `{name: history}` for every run in it.

To compare runs whose schedules take different numbers of gradient updates per
cycle, plot the loss against total updates; the run banner prints the
per-cycle number (`… = 100 grad updates/cycle`):

```python
from deqn_jax.plots.compare import plot_schedule_alignment

plot_schedule_alignment({label: (history, 100) for label, history in runs.items()})
```

---

## Tuning

> Sketch only. Will be fleshed out with empirical tradeoffs once more models are ported and cross-model patterns emerge. For now, treat as a menu of knobs.

### Optimizer choice

Baseline Adam is fine for most models. Reach for specialized optimizers when:
- **NGD** — to measure steps by first-order policy changes on the batch rather than coefficient changes; it uses the full configured scalar loss and a Gaussian-policy Fisher metric.
- **MAO** — when gradient conflict across equations is measurable (per-equation gradients point in different directions).
- **Shampoo** — large networks (100k+ params) where Kronecker-factored preconditioning outweighs its per-step cost.
- **L-BFGS / GN / LM** — low-noise regimes near convergence (after Adam has done the bulk of the work).

### LR schedule

- `constant` — debugging only.
- `cosine` — an optional decay schedule for single-phase training (the default is `constant`). `lr_min_factor: 0.1` retains meaningful gradient pressure at the end.

### Reweighting

- `none` — single-equation models.
- `lr_annealing` — a symmetric adaptation of Wang et al. (2021) with no distinguished reference equation and `reweight_alpha` weighing history; balances per-equation mean absolute gradients and requires per-equation Jacobians (STANDARD optimizers only).
- `relobralo` — relative loss balancing with stochastic lookback (Bischof & Kraus, 2021): weight EMA with Bernoulli lookback to initial losses; incompatible with `loss_choice: aio`.

Updated adaptive weights take effect on the next minibatch.

### Batch and sampling

- `batch_size`: start 128; raise if gradient noise dominates late-stage training.
- `mc_samples`: 5 is standard; increase if Euler residuals are dominated by shock variance (check by comparing per-shock std to mean in `definitions`).
- `initialize_each_episode`: true for edge-case robustness, false for simulated-moment accuracy.

### Composite loss

- Toggle on only when a linearization is trusted. A wrong linearization poisons the anchor and Jacobian terms and makes training worse than `mse`.
- `aux_decay_floor: 1.0` keeps anchor/Jacobian curriculum weights active all the way through (no late-stage decay).

### Warm start

See the dedicated section above.

---

## Cross-references

- [Overview](why.md) — positioning / when to use the framework at all.
- [Implementing a model](models/implementing.md) — how to add a new model.
- [Composite loss](training/composite_loss.md) — the composite-loss system in detail.
- `src/deqn_jax/config/` — canonical source for every config field's type, default, and validation (the `config/` package: `TrainConfig` in `train.py`, the nested configs in their own submodules). See [the generated field reference](config_reference.md).
