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
--set overrides  >  CLI flags  >  YAML file  >  dataclass defaults
```

Dot-notation works for any depth: `--set network.hidden_sizes=128,128`, `--set composite_loss.anchor_weight=0.01`, etc. Repeat `--set` as many times as needed.

---

## YAML config patterns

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

- **Exogenous rect** (`episode_length: 1` + `initialize_each_episode: true`): fresh uniform draws from the rect specified by `init_state_fn`, one gradient step, repeat. Required for strongly-attracting systems (deterministic, low-dimensional) and for models with closed-form benchmarks.
- **Rollout ergodic** (`episode_length: N` + `initialize_each_episode: false`): simulate `N` periods from the last cycle's terminal state and use those as training points. Concentrates training density on the ergodic support — good for accuracy on simulated moments, bad for extrapolation.
- **Hybrid** (`episode_length: N` + `initialize_each_episode: true`): fresh rect start, then `N` rollout steps. Fills out both the rect and the attractor.
- **Minibatch sweep** (`n_epochs_per_rollout > 1`, `n_minibatches_per_epoch > 1`): after simulating, take multiple gradient steps over the same data before re-rolling. Raises sample efficiency; risks overfitting to a single rollout.

### Sim batch vs minibatch batch

Post the upstream parity work, `sim_batch` (number of trajectories simulated) and `batch_size` (gradient minibatch size) are independent. Simulate 1024 trajectories, do gradient on chunks of 128: set `sim_batch: 1024, batch_size: 128`. If `sim_batch` is omitted it defaults to `batch_size` (the simple case).

### Composite loss

For models with a known linearization and where you want the auxiliary anchor / Jacobian / barrier / Newton losses:

```yaml
loss_type: composite
composite_loss:
  anchor_weight: 0.01
  jacobian_weight: 0.01
  barrier_weight: 0.001
  newton_weight: 0.01
  aux_decay_floor: 0.1     # set to 1.0 to keep aux terms fully active
```

See `src/deqn_jax/training/composite_loss.py` for the full field list.

---

## Warm start

```yaml
warm_start: true
```

Runs an L-BFGS pre-fit of the network to the deterministic steady-state policy before gradient-based training starts. 10-50 L-BFGS steps; no effect on the main training loop.

**When to use it:**
- Models with a non-trivial `steady_state_fn` where a cold random init wastes the first few hundred gradient steps drifting toward the fixed point.
- High-dimensional models where the unwarmed initial loss is so large it dominates gradient direction for a long time.

**When to skip it:**
- Debugging a freshly ported model — warm start can mask a bug by starting the network at a hand-computed steady state regardless of whether the Euler equation is correct.
- Small/closed-form models where the rect is tiny and the cold init is cheap.

Implementation lives in `src/deqn_jax/training/warm_start.py` — it is a thin wrapper around `optax.lbfgs` with a flat-parameter loop.

---

## Checkpointing and resuming

### Write checkpoints during training

```bash
uv run deqn-jax train brock_mirman \
    --config configs/brock_mirman.yaml \
    --checkpoint-dir runs/brock_mirman_2026_04 \
    --checkpoint-every 1000 \
    --max-checkpoints 5
```

Emits:
- `runs/brock_mirman_2026_04/checkpoint_<episode>.eqx` — periodic
- `runs/brock_mirman_2026_04/checkpoint_best.eqx` — overwritten whenever a new best loss is seen
- `runs/brock_mirman_2026_04/checkpoint_best.meta` — episode + loss for the best
- `runs/brock_mirman_2026_04/config.yaml` — the full resolved config used for the run

`--max-checkpoints N` trims the periodic checkpoints to the most recent N (the best checkpoint is never deleted).

### Resume

```bash
uv run deqn-jax train \
    --config runs/brock_mirman_2026_04/config.yaml \
    --resume runs/brock_mirman_2026_04/checkpoint_20000.eqx \
    --checkpoint-dir runs/brock_mirman_2026_04
```

Reuses the exact config (hence the re-pointing of `--config` to the saved one) and continues from the checkpointed episode. Combine with `-n`/`--episodes` to set a new termination horizon.

### Checkpoint records and verification

Every saved `.eqx` has a sibling `<filename>.eqx.json`. Keep the pair together.
The JSON contains the **full config at that save**, effective dtype, package
version, resolved model constants, bounds/input normalization, and a probe:
16 stored states in the model's initialization region (contracted toward its
steady state), policy outputs, zero-shock next states, and residuals by equation
name. Sequence policies use constant history windows at current and next states.
This checks reconstruction, **not** whether the policy solves the model.

Loading uses the sidecar config even if `--config` names another file. A second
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
A bidirectional CPU/CUDA smoke in the NGC JAX 26.02 container covered MLP,
linear-plus-MLP, pinned disaster and LSTM snapshots in both dtypes. The largest
scaled behavioral discrepancies were about `3.1e-14` (fp64) and `1.1e-5` (fp32,
the disaster policy's rebuilt first-order anchor), below the chosen budgets.
These observations justify headroom for these networks, not a universal bound.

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

No training required:

```bash
uv run deqn-jax evaluate runs/brock_mirman_2026_04/checkpoint_best.eqx
uv run deqn-jax irf runs/brock_mirman_2026_04/checkpoint_best.eqx \
    --shock eps_z --horizon 40 -o runs/brock_mirman_2026_04/irf
```

`irf` writes one CSV per shock into the `-o` directory (default `irf_results`):
`irf_eps_z.csv`, or `irf_eps_z_girf.csv` with `--girf`. Without `--shock` it runs
every shock of the model; `deqn-jax info <model>` lists their names.

Config comes from the checkpoint's `.eqx.json` record. Only legacy files fall
back to sibling `config.yaml` or an explicit `--config`.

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
- **NGD** — when the equilibrium conditions have wildly different scales across equations and Adam's diagonal preconditioner under-corrects.
- **MAO** — when gradient conflict across equations is measurable (per-equation gradients point in different directions).
- **Shampoo** — large networks (100k+ params) where Kronecker-factored preconditioning outweighs its per-step cost.
- **L-BFGS / GN / LM** — low-noise regimes near convergence (after Adam has done the bulk of the work).

### LR schedule

- `constant` — debugging only.
- `cosine` — default for single-phase training. `lr_min_factor: 0.1` retains meaningful gradient pressure at the end.

### Reweighting

- `none` — single-equation models.
- `lr_annealing` — gradient-based balancing (Wang et al., 2021): balances per-equation mean absolute gradients with weight EMA; requires per-equation Jacobians (STANDARD optimizers only).
- `relobralo` — relative loss balancing with stochastic lookback (Bischof & Kraus, 2021): weight EMA with Bernoulli lookback to initial losses; incompatible with `loss_choice: aio`.

### Batch and sampling

- `batch_size`: start 128; raise if gradient noise dominates late-stage training.
- `mc_samples`: 5 is standard; increase if Euler residuals are dominated by shock variance (check by comparing per-shock std to mean in `definitions`).
- `initialize_each_episode`: true for edge-case robustness, false for simulated-moment accuracy.

### Composite loss

- Toggle on only when a linearization is trusted. A wrong linearization poisons the anchor and Jacobian terms and makes training worse than `mse`.
- `aux_decay_floor: 1.0` keeps the curriculum aux terms active all the way through (no late-stage decay).

### Warm start

See the dedicated section above.

---

## Cross-references

- [Overview](why.md) — positioning / when to use the framework at all.
- [Implementing a model](models/implementing.md) — how to add a new model.
- [Composite loss](training/composite_loss.md) — the composite-loss system in detail.
- `src/deqn_jax/config/` — canonical source for every config field's type, default, and validation (the `config/` package: `TrainConfig` in `train.py`, the nested configs in their own submodules). (Until the config reference doc lands, this is the ground truth.)
