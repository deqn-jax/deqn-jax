# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

While the version is `0.x.y` the public API is unstable and may change
in any minor version bump.

## [Unreleased]

### Added

- `check_solution` and `deqn-jax verify` also ask whether the economy returns to the
  steady state after a shift of 0.5 to 2 standard deviations. A policy can now be
  NOT SOLVED with small equation errors.
- `check_solution(..., trained_on_draws=False)`: networks trained on simulated paths are
  no longer failed for leaving the model's initial draws; `verify` reads this from the run.
- Optional `rollout_max_sigma` bounds training rollout continuations and reports replacement counts without changing the residual or evaluation. Training ends with a warning if paths were still running away.
- Optional `composite_loss.return_weight` penalizes zero-shock paths that do not come back towards the steady state within `return_horizon` steps; it is exactly zero for paths that return.
- Checkpoints carry a per-snapshot `.eqx.json` record with their config,
  calibration, precision and a behavioral probe. Loading and resume refuse
  mismatched records or reconstructed behavior; legacy files warn that the
  policy cannot be verified. Keep checkpoint/record pairs together.
- `cdice_bau`: the business-as-usual CDICE model of Folini, Friedl, Kübler and
  Scheidegger, "The Climate in Climate Economics" (REStud 2024), multi-model-mean
  climate, annual step; config `configs/cdice_bau.yaml` and
  `scripts/cert/cdice_replication.py`, which compares a trained checkpoint with
  the reference solution of the authors' replication package.
- Policy outputs may be declared unbounded per output: a lower bound of `-inf`
  in `policy_lower` passes that output through (others keep softplus/sigmoid).
- `deqn_jax.api` exports `residuals_from_lagrangian`, `Constraint` and
  `linearize_model`.
- `euler_equation_errors(..., conditional_expectation=True)`: for Gaussian
  single-stage models each row is the quadrature-weighted mean of the residual
  over next-shock nodes at the visited state instead of the residual at the
  drawn shock (16 Gauss–Hermite nodes for one shock, else 5 per dimension);
  the path still advances on the drawn shock. Default `False` leaves the rows
  unchanged.
- Model folders: `deqn-jax train <folder>` trains a model kept outside the
  package (`model.py`, `train.yaml`, optional `model.md`, `exact.py`) into a new
  `<folder>/runs/NN/`; `deqn-jax verify <folder>` checks the latest run and writes
  `report.html` with figures. Example: `tests/data/model_folder/`.
- `check_solution` (`deqn_jax.evaluate.solution`, in `deqn_jax.api`): a fixed
  verdict on a trained policy: equation errors with the conditional
  expectation, finiteness, staying inside the training draws, and the gap to a
  known exact policy.
- `deqn_jax.plots.solution`: equation-error histograms, policies on the
  simulated path, network against the exact solution, simulated states.
- Ergodic-scale input normalization (`network.input_scale_mode: ergodic_std`
  for `mlp`, `linear_plus_mlp` and `disaster_policy_net`) and steady-state
  seeding/resets (`ss_reset_mode: ergodic_std`, ±1.0 std initial batch and
  ±1.5 std resets), backed by `ergodic_state_std` in
  `deqn_jax.training.linearize`; defaults (`ss`, `relative`) are unchanged.

### Removed

- The closed-loop drift, residual-Sobolev and per-anchor Jacobian loss terms
  (`composite_loss.drift_*`, `res_sobolev_*`, `jac_anchor_weight`) and the four
  `disaster_gated_drift*` / `disaster_gated_rsob*` configs. Saved configs that
  list these fields are still read. Commit `49ac92b` is the last to carry the terms.
- Python 3.10 support: the package requires Python 3.11+ and JAX 0.9.0+.
- The disaster network's three output reparametrizations (`reparam_*` options);
  no shipped config enabled them. A saved run that did is refused on load.
- The unused `ModelSpec.state_bounds` field. Use `definition_bounds` for
  derived quantities or `state_barrier_fn` for a custom state penalty.
- The mechanistic-interpretability tooling of the May study (`active_subspace`,
  its plots, `interp`) and the `deqn-jax active-subspace` command; the study's
  figures stay under `docs/dev/figures/interp/`.
- Dormant research code no shipped configuration used: the `kf_anchored_mlp`
  network and its validation sweep, the `ResMLP` / `MultiHeadMLP` variants
  (`network.multi_head`, `network.skip_connections`), the `mao_kfac`
  optimizer, the `reduce_on_plateau` LR schedule and its
  four `optimizer.lr_reduce_*` fields, the one-shot AIO and anchor diagnostics
  and the second-order sweep. The last commit carrying them is tagged
  `pre-prune-2026-09-15`.
- `deqn_jax.training.state_init` (split into `deqn_jax.training.validate` and
  `deqn_jax.training.assemble`) and `deqn_jax.optimizers.ngd` (replaced by
  `deqn_jax.optimizers.natural_gradient`; the former RMSProp-like update is
  registered as `rmsprop`).

### Changed

- `make_composite_loss` takes a `CompositeLossConfig` instead of one argument per
  setting. Composite terms with weight zero are no longer computed or logged.
- Move experiment arms to `configs/experiments/` and remove duplicate example
  notebooks; the public notebooks live only in `docs/site/gallery/`.
- `save_checkpoint` and `save_best_checkpoint` now require `config` as an
  argument (removing the `config=None` default that always raised) so every
  saved snapshot writes its `.eqx.json` record.
- `ngd` is now a natural gradient in the metric of the policy, for any scalar
  loss, with relative damping and an optional `policy_radius`; the former
  RMSProp-like update is registered as `rmsprop`. Setup refuses `ngd` with
  `gradient_surgery: pcgrad` and `loss_reweight: lr_annealing`. A run saved
  with the old `ngd` cannot be resumed; its policy still loads.
- First-order optimizers and adaptive loss reweighting:
  - PCGrad (`gradient_surgery: pcgrad`) removes the `+1e-8` denominator bias
    with an exact zero-norm mask, averages projected gradients across equations
    on both bare-MSE and composite loss paths, and eliminates redundant
    forward/backward passes.
  - Setup rejects any non-unit `loss_weights` (including uniform non-unit and
    all-zero vectors) on PCGrad and MAO instead of silently ignoring them.
  - `lion` forwards `optimizer.weight_decay` (at default `0.0`, no decay is
    applied; pass `weight_decay: 1e-3` to reproduce optax's previous default).
  - MAO with `optimizer.grad_clip` clips each equation's gradient independently
    by global L2 norm before updating its per-equation moments rather than
    clipping the post-Adam update.
  - `loss_reweight: relobralo` implements Bischof & Kraus (2021) with EMA over
    historical weights, Bernoulli stochastic lookback, and per-equation
    scale-invariant ratios (preserving `TrainState.reweight_state`'s pytree);
    setup rejects `loss_reweight: relobralo` with `loss_choice: aio`.
  - `loss_reweight: lr_annealing` implements gradient-based balancing (Wang,
    Teng & Perdikaris, 2021) over per-equation mean absolute gradients on
    STANDARD optimizers and is rejected at setup for step variants without
    per-equation gradients (including `lbfgs`, `ngd`, `mao`, `gn`, and
    `pcgrad`). Resuming a run saved with the old `lr_annealing` is refused
    because `ReweightState.running_ema` now stores weights rather than loss
    EMAs (`training_state_version`); its policy still loads.
- Resume rejects changes to the saved policy/training state by field name;
  run length, optimizer and output/logging settings may change. Calibration
  overrides reject constant names the model does not declare.
- Built-in models load lazily, after runtime precision is resolved; importing
  the registry no longer constructs every model.
- Memoryless evaluation rejects sequence networks instead of silently scoring
  a shortened history.
- Module layout: `deqn_jax.irf` → `deqn_jax.evaluate.irf` (IRFs) with
  `load_policy_from_checkpoint` in `deqn_jax.training.checkpointing`;
  `deqn_jax.dynare_io` → `deqn_jax.evaluate.dynare_io`; `deqn_jax.metrics` →
  `deqn_jax.training.metrics`; `deqn_jax.cli` is a package with one module per
  subcommand. The public surface `deqn_jax.api` is unchanged.
- `scripts/` is tracked as a whole and organized by purpose: `scripts/cert/`
  (certification probes), `scripts/dgx/` (container sweeps), `scripts/dev/`
  (plots, config reference, module graph). `scripts/local/` is ignored scratch.
- **Checkpoints of the disaster network saved before this release do not
  load.** Its Blanchard–Kahn anchors (`P`, `ss_state`, `ss_policy`) are no
  longer leaves of the parameter tree, so weight decay cannot move them; the
  loader names the mismatch. Retrain to get a loadable checkpoint.
- `tensorboardX` is a core dependency (the `logging` extra is gone): configs
  that set `tensorboard_dir` run on a plain `uv sync`.
- Setup rejects, instead of silently ignoring: bound penalties under PCGrad,
  MAO and Gauss–Newton; `gradient_surgery: pcgrad` on non-STANDARD step
  variants (enforced in `step_variant`, so direct `make_train_step` calls
  refuse it too); `loss_choice: aio` and `shock_mask` on discrete-chain
  models; `barrier_weight > 0` on models without `state_barrier_fn`;
  `switch_episode` / `switch_lr` without `switch_optimizer`;
  `sorted_within_batch` on sequence networks; extra `hidden_sizes` entries
  after the first on `transformer`; a linearized or Dynare warm start on a
  sequence network; an LR warm-up at least as long as the run; an expectation
  type the model's shock process contradicts; a disaster-network prior whose
  state or constant is missing.
- The disaster-only network settings (`kf_names`, `use_zlb_feature`,
  `zlb_feature_kind`) left `NetworkConfig` for `network.options`, a block owned
  by the disaster model (`DisasterNetOptions`). `network.bk_pin` stays a general
  setting and now also works with `linear_plus_mlp`: it fixes the policy's level
  and slope at the steady state to the linear solution. If you followed `master`
  and wrote `network.options.bk_pin` (or `--set network.options.bk_pin=true`),
  move it up to `network.bk_pin` (`--set network.bk_pin=true`);
  `DisasterNetOptions` no longer accepts `bk_pin`. `DisasterPolicyNet` is now
  a subclass of `LinearPlusMLP` instead of a copy of it, and `LinearPlusMLP`
  keeps its linearization anchors outside the parameter tree as well, so
  `linear_plus_mlp` checkpoints saved before this change do not load.
- A `network.*` field the chosen `network.type` does not read is rejected
  when set away from its default (`activations` or `history_len` on a
  residual network, `init` or `activation` on `lstm`/`transformer`, ...); it
  used to be dropped without a word. `NetworkConfig.FIELDS_READ` lists the
  fields per type.
- `deqn-jax evaluate` exits 1 when the simulation produces NaN; `deqn-jax irf`
  refuses a model without a steady state, naming what is missing.

### Fixed

- With `p_disaster > 0` the disaster model is anchored at a risky steady state
  solved together with the slope of the linear policy, with Gaussian and
  disaster risk priced. The previous point held next period's policy flat and
  left equation residuals of 3e-3 at `p_disaster: 0.02`, which `bk_pin` fixed
  into the network. Checkpoints trained at `p_disaster > 0` with the old anchor
  are refused; those without a `.eqx.json` record load with a warning and must
  not be used. `risky_steady_state` is replaced by `risky_anchor`.
- `ergodic_state_std`, `rollout_max_sigma`, and composite-loss anchor clouds
  now support active disaster risk (`p_disaster > 0`) via branch-specific
  linearized moments, centring active-disaster rollout bounds on the mean.
- Sequence training now carries matching current states and history windows
  between cycles and rebuilds reset rows' histories, including whole-batch
  redraws. `ss_reset_mode: ergodic_std` now supports sequence networks.
  Memoryless training trajectories are unchanged.
- Moment matching evaluates sequence policies on full history windows.
- Replay priorities use categorical shocks for discrete-chain models.
- Logged learning rates reflect `switch_lr` after an optimizer switch.
- Conditional equation-error diagnostics integrate disaster-only risk exactly;
  realized-draw diagnostics no longer label these models deterministic.
- GIRF equation residuals remain residuals of the shocked path, not differences
  from baseline residuals. Log comparison plots accept space-padded episode numbers.
- GN/IGN/LM now differentiate the logged weighted MSE, including non-uniform
  equation weights and two-stage models. Damping has matching recorded/solve
  units; LM uses a relative gain test and preserves state at zero learning
  rate. fp32 solves use recorded relative safety damping and stop CG breakdown.
- L-BFGS forms secants on common minibatch data, costing one extra gradient
  evaluation after the first step. Schedule scaling enters the line-search
  trials; safe decreasing fallbacks are accepted and failed searches reset history.
- Shampoo accumulates every gradient and caches relatively regularized roots,
  refreshing each warm-up step before switching to periodic refreshes. Zero
  statistics and rank-deficient fp32 blocks no longer amplify updates catastrophically.
  Its cached-root state is versioned: old Shampoo checkpoints refuse training
  resume clearly, but policy-only loading ignores optimizer/reweighting leaves
  and still verifies the saved behavioral probe.
- AiO rejects undeclared two-stage models and uses the exact residual/disaster
  expectation without Gaussian shocks, including `mc_samples=1`.

- The residual-Sobolev loss differentiates the same expected residual used
  by training and conditional evaluation, including disaster risk. Any
  positive disaster probability retains both branches.
- Disaster model, wage block: wage inflation lacked trend growth
  (`pi_w = pi * w_tilda / w_tilda_lag`, while `w_tilda` is scaled by the
  trend), and non-reoptimised wages were indexed to steady-state growth
  instead of `mu_z**iota_mu * mu_z_ss**(1 - iota_mu)`. Both now follow the
  model's source. The steady state moves (c 1.594 → 1.602, k 27.42 → 27.58);
  every disaster checkpoint trained before this is a solution of the old
  equations.
- Disaster model, Taylor-rule targets: `R_ss` and `y_ss` were hardcoded and
  inconsistent with the model's own steady state, which put steady-state
  inflation at 1.0123 against `pi_ss = 1.006`. They are derived from the
  solved steady state (`consistent_targets`), re-derived when a run changes
  the calibration, and kept as given when a run sets either explicitly
  (setting only one of `R_ss` or `y_ss` warns that the other stays at its
  shipped value). Invalid target inputs raise `ValueError`, and non-finite,
  high-residual, or wrong-branch steady-state solves raise `RuntimeError`
  without poisoning the cache. `configs/disaster_recal.yaml` is removed.
- `fp64: true` gave a float32 steady state and bounds for the disaster model
  when the model was imported before x64 was enabled (Python API; some CLI
  paths), crashing the pinned network. The steady state is solved on first
  use and cached per precision.
- `loss_weights` were matched to equations by position in an alphabetically
  sorted dict, not by name (`irbc`, `cdice_bau`).
- An optimizer switch dropped every optimizer field but name, LR and clip; a
  resume from a finished run returned `None`.
- Documentation examples and `irf` flags that no longer matched the code;
  `tests/test_documented_commands.py` now runs them.
- `load_policy_from_checkpoint` rebuilt the model at the registry calibration,
  ignoring the run's `constants` and the model's setup hook (risky steady
  state); it now returns the run's model. It also reads the episode of
  `checkpoint_best.eqx` from its per-snapshot record (legacy fallback:
  `.meta`), so a best checkpoint saved after an optimizer switch loads, and
  a missing file raises `FileNotFoundError`.
- Adaptive reweighting (`lr_annealing`, `relobralo`) wrote its weights in
  alphabetical order of equation names.
- `--set fp64=true` enabled x64 after the models were imported; the disaster
  simulation bounds were float32 under a late x64 switch.
- `verify` crashed drawing the error histograms of a run with non-finite errors.

## [0.2.0] — 2026-04-17

The disaster block now converges. Between v0.1.0 and v0.2.0 the disaster
model went from "trains only at p=0" to "trains to baseline-level
residuals (~1e-4) across p ∈ [0, 0.1]". The fix was three layered changes:
a disaster-aware Blanchard–Kahn linearization, an effective lower bound
on the Taylor-rule interest rate, and improved checkpoint tracking.

### Added

- **Per-run constants override**: `TrainConfig.constants: Dict[str, float]`
  patches `model.constants` at train-time. Enables calibration sweeps
  from YAML without editing model code.

- **Effective lower bound on R**: smooth-softfloor ELB applied to the
  Taylor-rule output in `models/disaster/equations.py`. Configurable via
  `R_lb` (default 1.0 = 0% nominal, matching the textbook ZLB;
  real-world ELBs can be modestly negative — the SNB held ~−0.75%
  gross-annual for seven years, equivalent to `R_lb ≈ 0.998` quarterly)
  and `R_lb_sharpness` (default 500; SS distortion ~1e-7, negligible).
  Without this bound the Taylor rule is unconstrained and trajectories
  drift arbitrarily far into negative nominal rates, a regime the model
  dynamics aren't designed for — which destabilised disaster training
  in v0.1.0. Exposes `R_taylor` and `R_zlb_binding` in `definitions()`
  for post-hoc diagnostics.

- **Best-checkpoint tracking**: `TrainConfig.save_best_checkpoint`
  (default True) writes `checkpoint_best.eqx` + `checkpoint_best.meta`
  whenever running-min loss improves past a curriculum-aware grace
  period. Shippable artifact is now the best achievable snapshot, not
  the last episode.

- **`use_risky_steady_state` flag** on `TrainConfig` (default True):
  controls the auto-swap to `risky_steady_state` when `p_disaster > 0`.
  Set False to force deterministic SS as anchor for ablations.

- **Sweep configs** for the disaster model across p ∈ {0, 0.001, 0.005,
  0.02, 0.05, 0.1}: `disaster_p{…}_zlb.yaml` (validated stack) plus
  supporting ablation configs (`_detss`, `_riskylin`, `_anchor…`,
  `_kappaonly`, `_cmrlib`).

- **mkdocs-material documentation site** (`docs/site/`, `mkdocs.yml`)
  with getting-started, models, networks, optimizers, training topics,
  and auto-generated API reference via mkdocstrings.

- **Developer reading guide** (`docs/dev/reading_guide.md`):
  code-level narrative following one train step end-to-end; documents
  load-bearing constraints (single JIT boundary, `aux_` prefix, xi_p
  determinacy pinning, log-vs-ratio Jensen fix, target net
  `stop_gradient`, SS caching).

- **Training-step diagram spec** (`docs/dev/figures/training_step_spec.md`):
  structural description for digitising the hand-drawn training-step
  diagram.

### Changed

- **`linearize.py` is disaster-aware**. When `p_disaster > 0`, both
  `G_vec` in `linearize_model` and `step_wrt_shock` in
  `compute_ergodic_covariance` use the disaster-mixture-expected step
  function, so the resulting `P` matrix and ergodic covariance match
  the law of motion that agents at the risky SS actually face. In v0.1.0
  these were computed with `d_disaster=0` regardless, producing an
  internally-inconsistent linearization that caused disaster-run
  divergence. At p=0.02 the expected-Jacobian P differs from the d=0
  P by up to ~3% on the Phillips-block rows.

- **Trainer** auto-swaps `model.steady_state_fn` to
  `disaster.risky_steady_state` when `model.name == "disaster"` and
  `p_disaster > 0` and `use_risky_steady_state` is True. Single entry
  point in `train_from_config`.

- **Stability check in `evaluate.py`** fixed. Two bugs: max-SS-deviation
  divided by max(|ss|, 1e-8), which produced billion-percent values
  for zero-SS states like `m_p`; bound-hit counter treated every policy
  as bound-hitting when the upper bound was infinite. Both corrected.

### Known limits for 0.2.0

- **Tail residuals concentrate at ZLB-binding states**. Typical mean
  Euler-residual is ~1%, but max can reach ~11% at states where the
  ZLB softfloor transitions from non-binding to binding (R_taylor
  near R_lb). This is the known-hard regime of occasionally-binding
  constraints for smooth-network approximations (see OccBin,
  Fernández-Villaverde et al.). Future work: treat ZLB regime-switch
  explicitly.

- **Calibration is the paper's working calibration**, not CMR (2014)'s
  Bayesian posterior modes. In particular κ=2 (vs CMR 10.78), ξ_p=0.6
  (vs 0.74), ξ_w=0.6 (vs 0.81), α_π=1.5 (vs 2.4), λ_w=1.2 (vs 1.05).
  Our calibration is uniformly more volatile/less sticky than CMR's
  estimates. Sweep configs for CMR-calibrated runs are included but
  not validated; a principled sensitivity analysis is v0.3.0 territory.

- **Disaster IRF** (forcing d=1 at a specific period to trace out
  disaster-response dynamics) is not exposed in the CLI. Gaussian IRFs
  work and show textbook responses.

- **Capital-quality-dispersion and capital-immobilization** disaster
  variants remain unimplemented (only capital destruction).

## [0.1.0] — 2026-04-15

### Added

- **Framework foundation**
  - `ModelSpec` — declarative economic model interface (variables, equations, dynamics, steady state).
  - `TrainState`, `Metrics`, `ReweightState` — `NamedTuple` state containers for JAX pytree compatibility.
  - Pydantic v2 configuration system with YAML + CLI overrides and strict validation.
  - CLI: `train`, `list`, `info`, `evaluate`, `irf`, `check`, `init-config`, `optimizers`.

- **Models**
  - `brock_mirman` — canonical RBC smoke test (2 states, 1 policy, analytical SS).
  - `disaster` — CMR NK-DSGE with financial frictions (13 states, 11 policies). Includes optional capital-destruction disaster block.
  - Risky steady state solver for disaster calibrations.

- **Networks**
  - `MLP`, `ResMLP` (Equinox) with sigmoid/softplus output bounding.
  - `LSTMPolicy`, `TransformerPolicy` for history-dependent policies.
  - `LinearPlusMLP` — residual parameterization over the Blanchard–Kahn linearization; architectural prior that structurally prevents convergence to degenerate fixed points on multi-equation models.

- **Training**
  - Single-JIT-boundary train step with 5 dispatched variants (STANDARD, PCGRAD, MAO, LBFGS, GN).
  - Monte Carlo loss with antithetic variates.
  - Gauss–Hermite quadrature for expectations.
  - Composite loss: anchor (supervised match to linear policy) + Jacobian matching at SS + barrier + Newton auxiliary terms.
  - Curriculum learning on shock magnitude (ramp 0→1).
  - Warm start from steady state (L-BFGS) or imported Dynare linearization.
  - Adaptive loss reweighting (`lr_annealing`, `relobralo`).
  - PCGrad gradient surgery for multi-equation conflicts.
  - Target networks (DQN-style) with Polyak averaging.
  - Checkpointing with resume, TensorBoard / W&B logging.

- **Optimizers**
  - Standard: `adam`, `sgd`, `adamw`, `lion`, `muon`.
  - Diagonal Fisher: `ngd`.
  - Kronecker-factored: `shampoo`.
  - Multi-adaptive (per-equation): `mao`, `mao_kfac`.
  - Second-order for least-squares: `gn` (Gauss–Newton), `lm` (Levenberg–Marquardt), `lbfgs`.

- **Evaluation tools**
  - Euler-equation error distribution (log10 residuals along simulated path).
  - Simulated ergodic moments vs. steady state.
  - Impulse response functions (all shocks, all variables).
  - Stability diagnostics.

- **Disaster model plumbing**
  - Mixture-expectation loss: residuals correctly averaged as
    `(1-p) · E[r | no disaster] + p · E[r | disaster]`, preserving the
    arithmetic-mean stochastic fixed point. Default `p_disaster=0`
    preserves baseline behaviour exactly for models that don't implement
    a disaster path.
  - `step_fn` accepts an optional `d_disaster` indicator scaling next-period
    capital by `exp(-θ)`.
  - Risky steady state solver (`risky_steady_state`).

### Known limits for 0.1.0

- `aiyagari` model exists in source but is not registered in the public
  model registry. Treat as internal/experimental.
- Capital-quality-dispersion and capital-immobilization disaster variants
  not yet implemented; only capital-destruction.
- Linearization and warm-start currently target the *deterministic* SS
  even for disaster calibrations. Using `risky_steady_state` as the
  anchoring target is a planned 0.2.0 improvement.
- Second-order optimizers (`gn`, `lm`) have limited smoke coverage on
  the disaster model.
- Per-equation Kronecker-factored `mao_kfac` is not yet integration-tested
  with `LinearPlusMLP` + composite loss.

### Notes

This is a research-framework alpha. The package is designed to support
multiple papers, not a single study. The `disaster` model is a testbed
for ongoing research on NK-DSGE with financial frictions, but the
framework itself is model-agnostic.
