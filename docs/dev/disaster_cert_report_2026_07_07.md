# Disaster certification experiment — night report, 2026-07-06/07

**Question:** does the kink-aware treatment (gated anchor and/or ELB-targeted coverage) give the
disasterless model the certificates irbc earned on 2026-07-06 — closed-loop stability
(ρ(SS) < 1), steady-state level consistency, dying drift, and seed agreement?

**Status:** three of four arms complete; the composed arm was running at the time of writing —
its section is marked and will be updated. Everything below is measured, fp64, with the in-repo
probe (`scripts/disaster_ss_probe.py`); raw checkpoints under `runs/disaster_cert/` on the DGX.

> **Superseded for the current code (2026-11-10).** The checkpoints this report measures were
> trained before the disaster network's Blanchard–Kahn anchors left the parameter tree and before
> the precision fix for the steady state; the current loader refuses them. The numbers below stand
> as the record of the July code. No arm is certified on the current code until it is retrained
> and re-probed at the frozen convention; pictures of the July pinned arm show a policy that is the
> first-order rule plus seed noise, with equation errors no better than the linear rule.
>
> **Model changed (2026-11-11).** Wage inflation gained the trend-growth factor it lacked and
> the Taylor targets `R_ss`, `y_ss` are derived from the solved steady state (inflation at the
> 1.006 target instead of 1.0123). Every number below is a measurement of the old equations
> at the old steady state.

## Design

Four arms × 3 seeds × the full 3000-episode production recipe (`configs/disaster.yaml`
derivatives; GPU container, ~16 min/run, coverage arms ~3× slower):

| arm | config | lever |
|---|---|---|
| baseline | `disaster.yaml` | BK anchor as shipped (teaches the no-floor linearization everywhere) |
| gated | `disaster_gated.yaml` | + `composite_loss.anchor_gate`: anchor muted where the linearized Taylor rate ≤ floor (21/128 anchor points, matching the audit's ~12% floor mass) |
| elbcov | `disaster_elbcov.yaml` | + EWM coverage: stress seeds in the floor region (m_p/R_lag/pi_lag box), rolled 5 steps, repaired; ρ_stress = 0.5 |
| gated+elbcov | `disaster_gated_elbcov.yaml` | both |

Certificates per (arm, seed), all at the final checkpoint: ρ(SS) (spectral radius of the
closed-loop map at SS), max |policy(SS) − policy\*| / |policy\*|, zero-shock drift from SS at
horizons 5–100. Knobs fixed a priori; seeds 0–2 fixed a priori; failures reported.

**Context (the bar):** the model's math is verified clean (2026-07-06 tex audit); the failure
under study is training-side. Pre-experiment baseline at HEAD (1500 eps): ρ ≈ 1.1–1.22, SS
levels off up to 13.8%, worst errors in the monetary block — consistent with the ELB-conflict
hypothesis (the anchor teaches a linearization that is blind to a kink the economy visits ~12%
of quarters).

## FINAL RESULT (consistent protocol) — supersedes the per-arm narratives below

**Protocol correction, and it is the headline.** The per-arm sections below were written live
as runs finished and MIX CHECKPOINT CONVENTIONS: early baseline probes used
`checkpoint_best.eqx`, later arms `checkpoint_003000.eqx`. The table here is the single-command,
single-convention record (final checkpoints, all arms, fp64;
`runs/disaster_cert/probe_final.json`):

| arm (final ckpt, 3 seeds) | ρ(SS) per seed | pass ρ<1 | max SS err per seed |
|---|---|---|---|
| baseline | 1.057 / 1.021 / 1.023 | 0/3 | 1.1% / 2.8% / 0.7% |
| gated | 1.049 / 1.064 / 1.052 | 0/3 | 2.3% / 2.5% / 2.6% |
| elbcov (1 seed) | 1.060 | 0/1 | 7.4% |
| gated+elbcov | 1.064 / 1.148 / 1.293 | 0/3 | 0.9% / 1.3% / 6.2% |
| gated+drift | 1.044 / 1.107 / 1.033 | 0/3 | 1.5% / 2.0% / 1.6% |
| gated+rsob w=1 (day 2) | 1.052 / 1.278 / 1.122 | 0/3 | 1.6% / 34.3% / 2.2% |
| gated+drift+rsob (day 3) | 1.238 / 1.268 / 1.204 | 0/3 | 9.1% / 4.0% / 20.5% |
| gated+rsob w=25 (day 3) | 1.020 / **0.989**† / 1.105 | 1/3† | 2.9% / **49.7%**† / 1.8% |
| gated+pcgrad (day 3) | **0.987** / 1.027 / 1.022 | **1/3** | **0.29%** / 4.1% / 7.0% |

† rsob25 s1's ρ<1 is stability of the WRONG economy: the rest point is displaced 49.7%
(drift@100 converges to the displaced point). It fails the SS-consistency certificate and
does not count as a pass of the stack. pcgrad s0's corrected reading (see "Referee
corrections" below): max learned-block eigenvalue 0.975 — the program's only learned
spectrum inside the unit circle near the truth — converging to a fixed point displaced
0.83% from the true SS. The probe's ρ column has a floor at 0.987 (the mu_ups exogenous
root); values at that floor mean "learned block below the exogenous ceiling," not a
learned 0.987.

**What actually survives, ranked by robustness:**

1. **15/15 runs, five treatments, zero crossings of ρ(SS) < 1.** The ~1.02–1.06 mildly
   unstable attractor is reached by the *baseline itself* at final checkpoints; treatments at
   best match it and at worst (v1 coverage) scatter upward. Selection on this model is not a
   sampling, anchor-placement, or (at this calibration) direct-spectral-pressure problem —
   at minimum it needs a longer drift horizon; possibly it is a genuine conflict between the
   residual objective and the stability certificate.
2. **Checkpoint selection is a larger certificate lever than any loss treatment tried
   tonight.** Best-by-loss checkpoints are systematically certificate-worse than final ones
   (baseline s0: ρ 1.22 at best vs 1.057 at final). `save_best_checkpoint` selects AGAINST
   the certificates. Immediate cheap fix: certificate-aware checkpoint selection (probe ρ and
   SS error at every save; keep the certificate-best).
3. **The drift term moves what it sees** (within-run, convention-immune): drift@20 halved
   (23–27% vs 40–50% gate-only). Its horizon (T=20) sees non-normal transient, not the
   asymptotic radius — successor calibration T=50–100, weight 5, target 0.97.
4. **The π-wall measure-migration is real** (training-log evidence): v1 ELB coverage sent the
   on-policy sampler into a 2500-episode deflationary transient (bound-attractor,
   zombie-paths family), and composed arms inherit elevated seed variance from it.
5. The earlier "gate causally moves ρ 1.22→1.05" claim was a convention artifact (best vs
   final checkpoints). What the gate demonstrably did NOT do is hurt anything; its 21/128
   down-weighting matches the audit's floor mass and its arm is the tightest-variance treated
   row — but the baseline's own final checkpoints land in the same basin.

**The method lesson, self-inflicted and kept:** three hours of live per-arm narrative built a
causal story that one consistent-protocol table dissolved. Certificates need frozen conventions
*before* the experiment — the probe script now defaults to final checkpoints for exactly this
reason.

## Day 2 (07-07 afternoon): the objective indicted, the war measured

The night ended with "the next lever must change what the loss can see." Day 2 sharpened that
into an elimination proof and then a measurement.

**Elimination ladder (why the objective, not the walk):** Huber reweighs the same residual
values — same argmin family, no new selection information. Second-order methods change the
walk, not the map (and the sweep_so precedent already showed no basin escape). μP/init is
eliminated by the strongest evidence we own: `init_scale: 0.0` **starts training AT the
linearized solution** and the optimizer walks *out* to ρ≈1.05 — when you start at the answer
and leave, the objective is indicted, not the starting point.
> **SUPERSEDED 2026-09-02 — see "Warm-start contamination (09-02)" below.** The arms did NOT
> start at the linearized solution: the constant-SS warm start ran on the anchored net and
> moved ρ(SS) to 1.14 before episode 1. The μP/init elimination is retracted; the walk was
> *back toward* the linearization, not out of it.

> The drift and residual-Sobolev terms and their four `disaster_gated_*` configs were
> removed from the code; commit `49ac92b` is the last to carry them.

**Residual-Sobolev, weight 1 (the first "change what the loss sees" arm):** implemented as
`aux_res_sobolev` — directional derivatives of the per-state *expected* residual via JVPs
along fixed ergodic directions; the true policy zeroes E[r] on a neighborhood, impostors keep
values small with finite gradients. The impostor signature is REAL and measured: aux floor
4.7e-3 at the trained basin. But at weight 1.0 it is ~7% of the loss — a regularizer, not a
selector. Certificates above (s0 1.052 = unchanged basin; s1 1.278 with 34% SS displacement;
s2 1.122): 0/3, median ρ *above* the gate-only arm — at this dose the term adds gradient
noise without changing selection. Escalation arm `disaster_gated_rsob25` (weight 25,
8 directions — knobs fixed a priori before these probes) is queued.

**The gradient-conflict diagnostic (the afternoon's headline).** If the ρ≈1.05 basin were a
joint zero of all 11 equations, per-equation gradients there would all be ≈0. Measured at
`disaster_gated_s0/checkpoint_003000` (64 ergodic states, 3-node GH quadrature, fp64):

- total gradient norm **3.6** — the basin is not calm;
- per-equation gradient norms 0.07–1.49 (largest: investment Euler 1.49, wage-Phillips
  recursion 0.96, entrepreneur contract 0.83);
- pairwise cosines: **price-Phillips block vs wage-Phillips block −0.89 to −0.92**
  (eq1×eq3 −0.89, eq2b×eq3 −0.92, eq3×eq4a −0.92), with side conflicts against the bond
  Euler and BGG contract at −0.30 to −0.44.

**The basin is a COMPROMISE POINT, not a solution** — a frozen tug-of-war between the price-
and wage-setting blocks. The scalar MSE sums these opposing pulls to near-zero and calls it
converged. This is the sharpest evidence yet for the night's conclusion: the residual
objective *aggregation* (sum over equations) is what cannot see the difference between truce
and truth.

**Spec-let 6, implemented (commit eec06c5):** per-equation gradient surgery that carries the
certified aux stack. PCGrad with a composite loss now projects only the 11 core equation
gradients against each other (at the base mean-over-equations scale) and adds the exact
auxiliary gradient grad(total) − grad(base) unprojected — anchor, gate, Jacobian, barriers,
Newton, drift, rsob all reach the update. Two exact invariants are unit-tested: with no
conflicts the step equals the plain composite gradient step (delta vs `disaster_gated` is the
surgery alone), and under total conflict only the aux gradient moves. A/B smoke on the real
model shows early transients within the family's normal envelope (baseline control was
*larger*). Arm `disaster_gated_pcgrad` ×3 seeds queued behind rsob25.

**Day-2 queue** (DONE-resumable container relaunch after drift_rsob completes):
`disaster_gated_rsob` s2 → `disaster_gated_drift_rsob` ×3 → `disaster_gated_rsob25` ×3 →
`disaster_gated_pcgrad` ×3. Rows to be appended to the table above at the frozen convention.

**Day-3 addendum (07-09): drift+rsob is additive noise.** The stacked arm (drift T=20 +
rsob w=1, both underdosed) came back 0/3 at ρ = 1.238/1.268/1.204 with SS errors up to 20% —
*worse than either term alone and worse than gate-only*. Two weak selection pressures do not
compose into a strong one; they compose into variance. This sharpens the escalation logic:
the live question is whether a *dominant* dose (rsob25) or a *different aggregation*
(pcgrad surgery) moves the attractor, not whether more mild auxiliaries help. Both arms
launched 07-09 (container log `logs/cert_container_day3.log`).

## Day-3 endgame (07-10): the first crossing — and it's the surgery

> **[Superseded in part by "Referee corrections" below — written before the adversarial
> review. "Fully certified" and "contracts to the true rest point" are retracted there;
> the crossing itself survives in corrected form.]**

27/27 runs, program complete (`runs/disaster_cert/probe_day3.json`). The two escalation arms
answer the night's question — *can anything move the attractor?* — in opposite ways:

1. **`disaster_gated_pcgrad` s0 is the first fully-certified disaster solution in the
   program**: ρ(SS) = 0.987 with the steady state reproduced to 0.29% and drift@100 = 0.82%.
   Two independent certificates (spectral radius at SS; 100-period closed-loop rollout) agree
   the loop contracts to the *true* rest point. For scale: every one of the other 26 runs has
   drift@100 between 49% and 529%. Seeds 1–2 land basin-typical (1.027/1.022) — the surgery
   does not abolish the lottery (it removes the *compromise* pressure, not the multiplicity),
   but it is the only treatment in three days that ever crossed. Mechanism consistency: the
   diagnostic said the basin is a price-vs-wage compromise point (cosines −0.9); removing
   conflicting gradient components is exactly the intervention that should sometimes let the
   optimizer leave — and it did.
2. **`disaster_gated_rsob25` prices the naive stability trade**: its ρ<1 seed (s1, 0.989)
   sits at a rest point displaced 49.7% from the model's SS — the dominant Sobolev dose
   selected a *stable wrong economy*. s0/s2 (1.020/1.105, small SS error) show the dose also
   drags ρ down when it stays home, but not through 1. The derivative signal selects for
   flatness, not for *the truth's* flatness — it needed the anchor to hold the rest point,
   and at weight 25 it overpowers exactly that anchor.

**Program verdict, 27 runs, seven treatments:** selection on this model is an *aggregation*
problem before it is a sampling or dose problem. The only crossing came from changing how the
11 equations' disagreements combine into one direction (PCGrad), precisely as the
compromise-point diagnostic predicted. Immediate next levers, in order of cheapness: (a)
certificate-aware checkpoint selection on the pcgrad arm (s1/s2 may pass mid-training — the
best-vs-final lesson says the walk visits better policies than it keeps); (b) pcgrad × more
seeds (is s0 a 1/3 or a 1/10 event?); (c) pcgrad + rsob at *moderate* weight (surgery removes
the tug-of-war, Sobolev then selects among the survivors — composition, as on irbc).

## Referee corrections (07-10): what the winner actually is

An external adversarial static review (Codex, prompt designed to refute) produced 8 findings.
Two attacked the headline directly; both were **confirmed** by decisive checks the same day,
and both leave a corrected result standing. Checks: full eigendecomposition with an exact
autonomous/learned block split of the closed-loop Jacobian, Newton solve for the learned
fixed point ŝ = T(ŝ), and 1000-period zero-shock rollouts (fp64, final checkpoints).

**Correction 1 — the probe's ρ has a floor at 0.987, and the winner's headline number was
that floor, not a learned quantity.** The closed-loop Jacobian splits exactly into an
autonomous exogenous block — identical across all checkpoints, AR roots
{0.809, **0.98699** (mu_ups × soft-clip derivative), 0.940, 0.146, 0} — and the learned 8×8
endogenous block. The probe reports the max over both, so no run can ever read below 0.987,
and "ρ(SS)=0.987" means only "learned block at or below the ceiling." The corrected metric is
the **max learned-block eigenvalue**:

| checkpoint | max learned |λ| at s* | at ŝ | ŝ displacement | ρ(ŝ) stable? |
|---|---|---|---|---|
| pcgrad s0 | **0.9750** | **0.9754** | **0.83%** (L_lag) | yes |
| baseline s1 (the night's "0.987") | 1.0209 | 1.0248 | 10.2% | no → 529% attractor |
| gated s0 | 1.0492 | 1.0586 | 3.1% | no → 529% attractor |
| rsob25 s1 (by its probe value 0.9893 > floor) | 0.989 (learned) | — | 49.7% | yes (wrong economy) |

The crossing is therefore REAL and learned — 0.975 with genuine margin — and was *masked*,
not manufactured, by the exogenous ceiling. The night table's dismissal of baseline s1's
0.987 as "the exogenous root" is likewise confirmed (its learned block is 1.021).

**Correction 2 — "contracts to the true rest point" is retracted.** The drift trajectory
(which starts exactly at s\*) converges to the *learned* fixed point ŝ: Newton residual
7e-15, displacement **0.827%** from the true SS (worst dim: leverage lag; then q_lag 0.36%),
and the 1000-period rollout lands on ŝ to 7e-14. So pcgrad s0 is **a locally stable economy
0.83% away from the truth** — the rsob25-s1 phenomenon at 60× smaller displacement — not the
true equilibrium. The corrected hierarchy: it is the only run in the program whose learned
dynamics have a stable fixed point anywhere near the truth (baseline/gated fixed points are
3–10% displaced AND unstable; their trajectories escape to the 529% soft-clip attractor).

**Corrected claim, in one sentence:** the surgery arm produced the program's first
*stable-near-truth* solution (learned spectrum 0.975, rest point 0.83% off, policy levels
0.29% off at s\*) — "fully certified true equilibrium" is withdrawn, and closing the last
0.83% is now a concrete, bounded target rather than an existence question.

**Standing (unresolved) findings from the review:** causal attribution to PCGrad remains
unestablished — 1/3 vs 0/24, one-sided Fisher p ≈ 0.11, with Adam/clip norm-confounding
uncontrolled; the referee's demanded controls (preregistered matched seed pairs; a sham
standard arm rescaled to the surgery's realized update norm; LR/clip sweeps) are the required
next experiment before any mechanism claim. The certified calibration is the **disasterless**
one (p_disaster = 0) — as this report's opening says, but the word "disaster solution" must
carry that qualifier everywhere. The operator is the one-shot simultaneous PCGrad variant,
not the paper's sequential procedure (docstring corrected; for >2 tasks it is best read as
data-dependent gradient reweighting).

**Provenance corrections:** 27 DONE markers; 25 runs have final checkpoints — `disaster_elbcov`
s1/s2 carry DONE but no checkpoint files (night-of-07-07 cut/restart casualties) and appear in
no table. "Seven treatments" undercounted: nine arms. The sibling drift range is 130–529%
plus rsob25 s1's 49.7% (which is its displaced rest point, not dying drift). Validator now
rejects pcgrad×composite with non-unit uniform weights (a hole the review found in the
no-conflict equivalence). Certificate definition upgraded for successors: report the max
*learned-block* eigenvalue at ŝ, ‖ŝ − s\*‖, policy levels at s\*, and long-horizon
convergence — the probe script should compute ŝ and the block split natively.

## Risky steady state (07-10): the 0.83% is error, not economics

The last open reading of pcgrad s0's displaced rest point was the charitable one: the network
is trained on the *stochastic* model, whose true zero-shock rest point is the **risky steady
state** — legitimately displaced from the deterministic s\* by precautionary effects the
certainty-equivalent anchor cannot express. Measured (`scripts/disaster_risky_ss.py`):
CRW-style risky SS — rest point under zero realized shocks with equations holding in
expectation over future shocks, first-order (BK) rules for future behavior, 3⁵ Gauss-Hermite
nodes, damped Newton in fp64. The deterministic re-solve of the same system provides the
baseline, isolating pure risk from the machinery floor (soft-clip + linear-future-rule wedge,
≤0.05%/dim).

Result: **the pure Gaussian risky-SS shift at this calibration is ≤0.10% per state**
(L_lag +0.100%, q_lag −0.057%, all else <0.03%; on the policy side the Calvo pricing
recursions K_w/F_w/K_p/F_p carry the largest shifts, +0.02–0.07% — risk bites where the
curvature lives). The network's rest point is displaced **8× more than that in the OPPOSITE
direction** (L_lag −0.827% vs +0.100%; ratios −2 to −11 across endogenous states).

Conclusions: (1) pcgrad s0's 0.83% displacement is genuine approximation error, not a risk
premium — the charitable reading is dead by measurement. (2) The certainty-equivalent anchor
is nearly free at this calibration (the correction it forbids is ~0.1%), so anchoring hard at
s\* is validated. (3) Referencing certificates to the deterministic s\* is justified here.
(4) The reusable artifact is the solver itself: at spec-let 4's real disaster calibration
(p = 1%, θ = 15%) the risky SS should move materially, and the interesting question becomes
whether a DEQN net can capture a disaster premium no linear anchor can express. Scope:
Gaussian risk only (p_disaster = 0), first-order future rules (policy-curvature part of the
true risky SS not captured), 3-node GH per dim.

### Alex's real calibration (07-10): the disaster premium, decomposed

Same solver with the Bernoulli disaster mixture ((1−p)·E[eq | d=0] + p·E[eq | d=1], capital
destruction exp(−θ) in the d=1 branch) at spec-let 4's calibration **p = 1%, θ = 15%**, with a
three-system decomposition so each component is separately identified: machinery floor (p=0,
zero nodes) → +disaster (mixture, zero Gaussian nodes) → +Gaussian (full). Newton residuals
≤4e-15 throughout.

| dim | disaster | gaussian | TOTAL risk shift |
|---|---|---|---|
| leverage L | +0.118% | +0.100% | **+0.217%** |
| capital k, investment i | −0.124% | +0.009% | **−0.115%** |
| consumption c | −0.127% | −0.007% | −0.133% |
| real wage w̃ | −0.124% | −0.013% | −0.137% |
| inflation π / rate R | +0.066% / +0.063% | +0.005% / +0.007% | +0.071% / +0.070% |
| Calvo recursions K_p/K_w/F_p/F_w (policies) | +0.35–0.63% | +0.02–0.07% | **+0.41–0.66%** |
| marginal utility λ_z | +0.119% | +0.006% | +0.125% |

The economics is coherent: disaster risk *taxes capital specifically* (it is what gets
destroyed), so at the risky rest point capital, investment, consumption, wages, and hours sit
LOWER, marginal utility and leverage HIGHER, inflation and the policy rate slightly higher —
a permanent disaster premium concentrated in the Calvo pricing recursions. Dose-response is
linear in θ as expected for p·(1−e^(−θ)): the θ=0.05 run shows ~⅓ of the θ=0.15 disaster
component.

Implications: (1) at the real calibration the risk correction (up to 0.66% in policies) is
the SAME order as the entire pcgrad-s0 error budget — a certainty-equivalent anchor is no
longer nearly-free but materially wrong, so spec-let 4 training should anchor to the risky
SS, not s\*. (2) The model's own flat-next-policy heuristic anchor sits 0.42% from the CRW
point — the future-rules approximation wedge is as large as the shift it approximates, so
the CRW solver (linear rules) should replace the flat heuristic as the anchor target, and an
iterated/higher-order CRW would tighten it further. (3) The sharp research question is now
concrete: train at p=1%/θ=15% and test whether the DEQN policy's rest point lands on the
risky SS (which no certainty-equivalent anchor can express) — certified with the corrected
stack (learned-block spectrum at ŝ, ‖ŝ − s_rss‖).

## Sharpened diagnosis (07-10): aggregation trap, not (yet) equilibrium multiplicity

The maintainer's re-reading of the program's evidence, adopted here because a same-day
measurement confirmed it. The taxonomy: (i) optimization trap — a better joint solution exists but the
walk can't reach it; (ii) **aggregation/identification trap** — ∇L = (2/n)·J_R^T R ≈ 0 with
R ≠ 0 (a least-squares compromise: opposed equation gradients cancel in the scalar mean, and
stability directions lie near the residual operator's null space); (iii) genuine equilibrium
multiplicity — two policies both making ALL equations vanish on the relevant domain, with
different stability. The program's language ("impostor economy", "selection", "stable wrong
economy") borrowed connotations of (iii). The evidence supports (ii).

**The decisive measurement (per-equation E-residuals AT each learned fixed point ŝ, 3-node
GH, fp64 — the check the program had never run):**

| checkpoint | max |E[r]| at s\* | max |E[r]| at its own ŝ | dominant eq at ŝ |
|---|---|---|---|
| pcgrad s0 | 3.8e-3 | **3.8e-3** | investment Euler |
| gated s0 | 1.4e-2 | 2.8e-2 | investment Euler |
| rsob25 s1 | 2.4e-1 | **1.6e-1** | Kw definition / inv. Euler |

Nobody — including the winner — rests at an approximate joint zero. pcgrad s0's rest point
carries a persistent few-×10⁻³ equilibrium violation (largest exactly where the conflict
diagnostic found the largest per-equation gradient); rsob25 s1's "stable wrong economy" is
retracted — with residuals of 0.16 it is a **stable displaced simulator rest point, not an
economy in the model's sense at all**. No second equilibrium has been found anywhere in the
program; the trainer parks at compromise points of the aggregated objective, and the pcgrad
point is simply the best and only stable compromise (5–10× smaller residuals than gate-only).

Specific claim relabelings: (a) `init_scale=0` walking out indicts nothing about
multiplicity — the linear policy is not an exact nonlinear solution, so leaving it is
correct behavior; what remains indicted is the *destination* (ρ>1 compromise points). (b)
The common ρ≈1.05 basin is a robust attractor of the coupled learning dynamics (θ, on-policy
measure, Adam state) — the measured total gradient 3.6 ≠ 0 means it is not even a frozen-
measure stationary point, which strengthens the learning-dynamics (E-stability-style)
reading. (c) The PCGrad crossing shows update geometry changes the reachable compromise —
mechanism-consistent with (ii), not evidence of selection among equilibria.

**Deciding experiments, ranked by cost** (1–2 cheap, 3–4 decisive): (1) frozen common state
grid, per-equation max residuals for all candidates — no policy-chosen evaluation measures;
(2) done above (residuals at ŝ); (3) singular spectrum of J_R on the frozen grid + search
for a direction that moves ρ materially at near-zero residual change — the direct
quantification of underidentification; (4) stringent joint solve (Gauss–Newton on stacked
frozen-grid residuals, or min–max over equations) from both the stable and unstable
checkpoints: distinct joint zeros with different stability = real multiplicity; failure to
reach any joint zero = the identification wedge at network capacity. Remedy fork: under
(ii), the medicine is multi-equation optimization + off-policy identification (surgery,
frozen-grid evaluation — already in the stack); only under (iii) does an explicit selection
condition (BK/jac-anchor/transversality) become *necessary* rather than merely helpful.

### Experiment 4 RESULT (07-10 night, `scripts/gn_polish.py`): the wedge is real, and it's one attractor

Levenberg–Marquardt on the stacked 704-residual vector (64 frozen ergodic-shaped states ×
11 equations, min-norm steps, fp64), from BOTH candidate basins, 40 iterations each:

| start | ‖R‖∞ floor | ρ_learned end | SS err end | ŝ displacement | max E-resid at ŝ |
|---|---|---|---|---|---|
| pcgrad s0 (ρ 0.975, 0.29%) | 1.82e-2 | 1.173 | 6.0% | 11.2% | 7.9e-2 |
| gated s0 (ρ 1.049, 2.9%) | 1.63e-2 | 1.244 | 8.5% | 9.2% | 5.5e-2 |

Three findings. (a) **No joint zero within network capacity near either basin** — both stall
at ‖R‖∞ ≈ 1.7e-2 on the frozen grid; the identification wedge is measured, not conjectured.
(b) **Residual descent monotonically destroys the certificates**: from the stable point,
every accepted step traded stability and SS-truth for residual improvement (ρ 0.975 → 1.17+,
SS err 0.29% → 6%). Stability is not merely invisible to R — it is *negatively priced* along
R's descent directions. (c) **No multiplicity**: the two different basins polish toward the
SAME unstable displaced family (ρ ≈ 1.2, the old best-by-loss neighborhood) — the
least-squares geometry has one preferred attractor and it is not an economy (residuals at its
own rest points: 5–8e-2). Corollary: pcgrad s0's stability was never a residual attractor —
it was held *against* the objective by the anchor. Selection information must be structural.

**The three exits, all launched 07-10 night:** (1) capacity — `disaster_gated_pcgrad_wide`
(256×256) ×3 seeds training, plus a distill-to-256 + re-polish fast lane; (2) constrained
polish — LM on residuals augmented with SS-consistency rows and a smooth spectral-growth
penalty (softplus-sharpened ‖J^K u‖ probes), w=10 a priori, from pcgrad s0; (3) **selection
by construction** — `network.bk_pin` (commit 6adadd8): the DisasterPolicyNet delta's value
and tangent at s\* are subtracted structurally, so π(s\*)=π\* and dπ/ds(s\*)=P hold for every
parameter value; training cannot unlearn BK. Arm `disaster_gated_pcgrad_bkpin` ×3 training.
Early bkpin smoke: gradient norms ~2e-3 at episode 8 vs 1e2–1e8 transients on every other
arm — the pin appears to remove the early wandering entirely.

### Exit results (07-11)

**Exit 2 — constrained polish: the wedge measured from the stability side.** From pcgrad
s0, 40 LM iterations with SS + spectral-growth rows (which start *active*: the K=30 probes
see the non-normal transient, ~9% above the asymptotic ρ): final ρ_learned 0.9274, SS
policy err 0.0866%, **ŝ displacement 0.83% → 0.222%**, E-resid at ŝ 7.2e-3, grid floor
4.27e-2 vs 1.82e-2 unconstrained. Where unconstrained descent sold certificates for
residuals, the constrained geometry improved everything at once for ~20 iterations —
direct corroboration of near-null ρ-moving directions (experiment 3, obtained free). The
price of truth+stability: ~2.3× in grid max-residual.

**Exit 1 — capacity: negative, twice.** (a) Distill-to-256² (72k params) + unconstrained
re-polish: floor 3.5e-2 (no lower), SS err → 24.6%, ŝ → 14.0% — same certificate
destruction at 4× capacity. (b) Trained wide arm: s0 ρ at floor with 4.0% drift@100
(stable-but-displaced), s1/s2 basin/unstable (1.034 / 1.117). **The pathology is the
objective's geometry, not network capacity.**

**Exit 3 — BK pin: the program's result.** First, a loader bug worth its own line: the
checkpoint loader built its template `NetworkConfig` from a hand-picked field subset,
silently dropping `bk_pin` (a STATIC field that changes the forward graph) — the first
probe of the arm returned an *impossible* ρ=8.5 / 476% SS error from a network that pins
π(s\*)=π\* by construction. Impossibility was the diagnostic; fixed in 6baf368 (full-dict
passthrough, the audit's silent-drop class). With the loader fixed, **bkpin s0**:

| certificate | pcgrad s0 (was best) | constrained polish | bkpin s0 |
|---|---|---|---|
| learned-block ρ at ŝ | 0.9754 | 0.9275 | 0.9768 |
| ŝ displacement | 0.827% | 0.222% | **0.0525%** |
| SS policy error | 0.29% | 0.087% | **0 (exact)** |
| max E-resid at ŝ | 3.8e-3 | 7.2e-3 | **5.2e-4** |
| training loss (final) | ~1e-1 | — | **~8e-5** |

The investment Euler — the compromise family's worst violator everywhere else (3.8e-3) —
sits at ~1e-6; the residual's new worst equation is wage-Phillips at 2.8e-4. **For the
first time in the program, the training loss and the certificates agree.** Reading: the
pin removes exactly the degrees of freedom the residual objective was proven (experiment
4) to spend against stability; with nothing to sell, the objective solves the equations.
Structure beats penalties — the week's lesson, now with its existence proof.

Standing qualifiers: one seed reported (s1 training at the same ~8e-5 loss signature, s2
queued); stress-grid/off-path certificate not yet run on this arm; residuals are 5.2e-4,
not zero — still a compromise, an order of magnitude better; the pin certifies behavior
anchored at s\* — off-manifold behavior needs the held-out stress certificate before any
"solved" is uttered. The word remains embargoed until 3/3 seeds + stress grid.

### Certification verdict (07-14): bkpin 3/3 + stress grid — the embargo lifts

Both pre-registered legs of the embargo criterion (above) completed at the frozen
convention (`checkpoint_003000.eqx`, fp64, DGX host CPU):

| certificate | bkpin s0 | bkpin s1 | bkpin s2 |
|---|---|---|---|
| SS policy error | 0 (exact) | 1.2e-14 | 9.0e-15 |
| learned-block ρ at s\* | 0.976851 | 0.976851 | 0.976851 |
| learned-block ρ at ŝ | 0.9768 | 0.976751 | 0.976788 |
| ŝ displacement (max-rel) | 0.0525% | 0.0525% | 0.0525% |
| max \|E[r]\| at ŝ | 5.2e-4 | 4.3e-4 | 6.4e-4 |
| convergence to ŝ @t=1000 | 7e-14 | 8.4e-14 | 3.8e-14 |
| stress grid, max per-eq (E[r])² | 1.50e-3 | 2.11e-3 | 9.8e-4 |

The learned spectrum at s\* is **identical across seeds to six digits** — not luck but
mechanism: the pin fixes the policy's value and tangent at s\* for *all* parameter values,
so the closed-loop linearization is seed-invariant by construction. The seed lottery that
defined every other arm (baseline ρ ∈ {0.99, 1.22, 1.23}) is abolished at the level of the
certificate itself.

Held-out stress grid (ELB corner from `configs/experiments/disaster_gated_elbcov.yaml`: m_p ∈
[−0.03, −0.01], low R_lag, below-target π_lag; 512 points, pinned seed 1234, GH
quadrature, fp64): bkpin max per-eq (E[r])² 0.98–2.1e-3 across seeds (worst eqs:
K_w definition / investment Euler), vs the pcgrad reference 4.9–8.5e-3 with s1/s2
**unstable** (raw ρ 1.027, 1.022). On-measure base grid: bkpin 0.007–0.014 total vs
pcgrad 0.021–0.052. The pinned arm dominates every column with zero instability.

**Verdict: `disaster_gated_pcgrad_bkpin` is certified at the shipped (disasterless,
p_disaster = 0) calibration** — SS-exact by construction, uniquely stable learned
spectrum, one fixed point 0.0525% from s\*, residuals at ŝ ~5e-4, stress-dominant,
3/3 seeds, zero seed variance. The embargo on "solved" is lifted for exactly this claim
and no wider: *the disaster model at the shipped calibration is solved by selection by
construction, per the full certification stack.* Not yet covered by any certificate:
the real calibration (p = 1%, θ = 15%), where the target must be the CRW risky steady
state (§ Risky steady state) — that is the successor program's first experiment.

Receipts: probe `probe_bkpin_s12.json`, stress `stress_bkpin.json` (+ per-eq tables),
learned-block/fixed-point logs `logs/blocks_bkpin_s12.log`, `logs/checks_bkpin_s12.log`,
residuals-at-ŝ via `scripts/gn_polish.py --iters 0` (`logs/resid_shat_bkpin_s{1,2}.log`),
all on the DGX under `~/projects/deqn-jax`. Stress table: `scripts/ewm_stress_table.py`
(headline made model-generic in this push). Training sweep log `logs/cert_container_day4.log`.

### Gain over BK, curvature, and the risky-SS grading (07-14, same day)

Three measurements answering "what does the certified network buy over its own pin's
donor" (`stress_bk_baseline.json`, `logs/curvature_bkpin_s0.log`,
`logs/srss_{shipped,real}_bkpin.log`; linear baseline via
`ewm_stress_table.py --linear-baseline`, added this push):

1. **Gain over BK.** The linearized policy, unclipped, on the same pinned grids:
   stress max (E[r])² 1.64e-2 vs bkpin median 1.50e-3 (**11×**); base-grid total
   3.94e-2 vs 7.67e-3 (**5×**). The linear rule passes the selection legs by
   definition (raw ρ at the exogenous floor) and loses the accuracy legs — the
   division of labor stated by the stack itself.

2. **Curvature is now a measured object.** Under the pin, net − linear has zero value
   and slope at s\*, so it *is* the learned higher-order content. On the base grid its
   magnitude scales with log-log slope **2.26** vs distance from s\* (2.0 = pure
   quadratic): the correction is second-order clean. Magnitudes: medians 0.05–0.5% of
   policy scale; largest heads q (max 7.3%), i (3.9%). The four Calvo recursion heads
   read ~1e-15 — BK-linear **by design** (the K/F gauge mask zeroes their MLP delta;
   `network.py` docstring). Caveat: the stress-grid slope (1.15) is not interpretable —
   the relative-distance metric degenerates on m_p (s\*≈0); base-grid slope is the
   valid one.

3. **Risky-SS grading of the certified policy** (`--ckpt bkpin_s0`). At the shipped
   calibration the network's ŝ column tracks the *machinery* column almost
   state-for-state (k_lag −0.0525% vs −0.0496%, i_lag −0.0524% vs −0.0495%, c_lag
   −0.0237% vs −0.0229%): **the certified 0.0525% displacement is dominated by the
   shared soft-clip/linear-rule machinery floor, not network error.** And the network
   carries only ~0.3 of the Gaussian risky shift (L_lag +0.0298% vs +0.0996%) — the CE
   pin holds it at s\* by construction, suppressing risk economics; harmless at p = 0
   (≤0.1%), and exactly the mechanism that forces the pin retarget at p = 1%. At the
   real calibration (p = 1%, θ = 15%) the totals to hit are: states L_lag +0.217%,
   c_lag −0.133%, k_lag −0.115%; policies K_p +0.66%, K_w +0.64%, F_p +0.56%,
   F_w +0.41% — the p=0-trained policy carries 14–46% of them. That is the measured
   gap spec-let-4 training (risky-anchored, risky-pinned) must close.

### EWM measure experiment (08-28): path-seeded stress does not rescue coverage — it removes recovery

> **Verdict withdrawn 2026-12-25:** these arms did not follow the paper's recipe; see *The coverage
> verdict is withdrawn* at the end.

Context: the 08-27 fidelity audit against the reference EWM implementation found our
coverage port operator-faithful but *measure-divergent* on the stress pool (box-seeded
SS-slice vs the paper's visited-state seeds). Registered prediction before running:
path seeding shrinks or removes the night-1 measure-migration transient, narrowing
"coverage destabilizes on-path-kink models" to "*box* coverage does". Arm
`disaster_gated_elbcov_pathseed` = the gated+elbcov arm with `stress_seed_mode: path`,
identical dose (ρ_stress 0.5, same ELB box, H=5), 3 seeds, host-CPU training (GPU
driver down), frozen convention (`checkpoint_003000`, fp64).

**Result: refuted, and inverted.** Training-loss trajectory (the migration signature is
a ~10⁵ plateau):

| seed | box (original gated_elbcov) | path-seeded |
|---|---|---|
| s0 | clean (8e-2 → 6e-2) | **stuck** (2.5e5 → 3.1e5) |
| s1 | migrated (1.8e5 @1000) → **recovered** (3.4e-2 @2000) | clean (5.7e-2 → 5.7e-2) |
| s2 | stuck (4.7e5 → 6.0e5) | **stuck** (2.7e5 → 3.3e5) |

Box: 1 clean, 1 migrated-and-recovered, 1 stuck. Path: 1 clean, 0 recovered, 2 stuck.
Certificates: path median ρ(SS) 1.215 (1.215/1.063/1.406) vs box 1.148; median max SS
error 8.5% vs 1.3%; 0/3 stable for both (`probe_pathseed.json`). The stuck seeds *are*
the bad certificates.

**Mechanism (hypothesis, consistent with both tables):** box seeds are anchored to the
SS-slice — a fixed reference that pulls the training measure back when the on-policy
path starts drifting into the deflationary π-wall (s1's recovery). Path seeds inherit
the *current* path coordinates, so once the path migrates the stress pool migrates with
it: the coverage measure tracks the pathology instead of resisting it. The reference
implementation's design principle ("never a hypercube") presumes a healthy ergodic path
to seed from; on a model whose kink is *on-path*, the path is the unhealthy object.

**Verdict update:** night-1's "coverage destabilizes on-path-kink models" stands
unnarrowed — it is not a box artifact. The SS-anchored box seeding was, accidentally, a
stabilizer. Composition with the anchor (irbc-style) remains the only coverage recipe
with a certificate on this model family. Receipts: `logs/pathseed_s{0,1,2}_cpu.log`,
`logs/cert_container.log` (box arm), `probe_pathseed.json`; code e27cc0f.

## Results (live per-arm narratives — superseded above, kept for the record)

### Baseline: the lottery, quantified (3/3 complete)

| seed | ρ(SS) | max SS err | drift@100 |
|---|---|---|---|
| 0 | 1.220 | 4.17% | 50% |
| 1 | 0.987 | 2.01% | 15% |
| 2 | 1.225 | 0.88% | 529% |

**1/3 stable; median ρ = 1.22; no two seeds fail the same way.** Seed 1's ρ = 0.987 is the
exogenous ρ_μ_ups root — i.e. an endogenously stable draw — yet its levels are 2% off and it
drifts to a displaced rest point. Seed 2 is near-perfect *at* the SS and violently unstable
*around* it. Levels and stability are separable failures, visible in one table. Additional
recurring observation: `checkpoint_best` (lowest training loss) is consistently *worse* on
certificates than the final checkpoint — training loss is not a certificate, measured again.

### Gated anchor: the lottery closes — on the wrong number (3/3 complete)

| seed | ρ(SS) | max SS err | drift@100 |
|---|---|---|---|
| 0 | 1.049 | 2.26% | 47% |
| 1 | 1.064 | 2.54% | 51% |
| 2 | 1.052 | 2.59% | 50% |

Three findings in one small table:

1. **Causal, matched-seed stability shift**: seed 0 differs from baseline seed 0 by the gate
   alone; ρ moves 1.220 → 1.049. The anchor's floor-region lies were genuinely destabilizing.
2. **Variance collapse**: baseline seeds scatter (1.22 / 0.99 / 1.22); gated seeds agree to two
   decimals — *including* seed 2, whose training had the wildest gradient spikes of the night.
   This is the same lottery-abolition signature the anchor produced on irbc.
3. **The shared basin sits above 1** (ρ ≈ 1.055). Muting the bad teacher makes the outcome
   deterministic but leaves the floor region taught by nobody; the residual loss alone there is
   exactly the self-confirming trap. Determinism without correctness.

### ELB coverage: the training measure chases the policy — then comes back (1 seed)

**Correction over the first draft of this section:** the training loss sat at ~4×10⁵ from
episode 500 through ~2500 and this was initially read as divergence — seeds 1–2 were cut on
that reading (a premature call, on the record: the DONE markers say so). In the final ~500
episodes the run *recovered*: loss 4×10⁵ → 918 → **0.025 — the best final loss of any arm
tonight**. The mid-run diagnosis remains valid and is the night's most instructive result:

- **The stress pool is innocent.** The checkpoint's residuals *on its own stress landings* are
  fine (total 0.017; worst equation 7.6e-2).
- **The landings tell the story:** every rolled landing has `pi_lag` pinned at exactly
  **0.95 — the policy's own lower bound**. Under the coverage-trained policy, rolling five
  steps from any floor-region seed deflates the economy to the π-wall.
- Therefore the 4×10⁵ is the **base pool** — the policy's own on-policy trajectory. Coverage
  taught floor-region behavior; the policy's simulated economy then *migrated to the floor*;
  the on-policy training measure followed it into a deflationary spiral pinned at the π bound.

**This is a known villain in a new costume.** The 2026-06-10 zombie-paths finding was 55/64
training paths absorbed at the soft-clip ceiling; tonight the absorption is at the π lower
bound, with coverage pressure as the driver. General form: **on this model, policy bounds are
attractors of the on-policy training measure** — any training pressure that pushes the policy
toward a bound can drag the sampling distribution with it, and the loss explodes on the
migrated measure. On irbc this could not happen: its kink is off-path, so coverage taught a
region the base measure never followed it into. The disaster model's kink is on-path — the
measure *can* follow. The eventual escape (final 500 episodes) shows the spiral is a long
transient rather than a terminal absorption under this calibration — but 2500 of 3000 episodes
were spent inside it.

**Final certificates (the punchline):** despite the best final loss of the night,

| seed | final loss | ρ(SS) | max SS err | drift@100 |
|---|---|---|---|---|
| 0 | **0.025** | 1.060 | **7.41%** (λ_z +7.4, π −6.2) | 53% |

Best loss, worst treated-arm levels — the most dramatic loss-is-not-a-certificate instance of
the night, in an experiment that had already demonstrated it twice.

### Gated + coverage (composed): s0 shone; s1–2 reopened the lottery (3/3 complete)

| seed | ρ(SS) | max SS err | drift@5 | drift@100 |
|---|---|---|---|---|
| 0 | 1.064 | **0.89%** (λ_z −0.9, i +0.8) | 4.4% | 529% |
| 1 | 1.148 | 1.31% | — | 529% |
| 2 | 1.293 | 6.15% | — | 529% |

**Amendment (seeds 1–2, post-first-draft):** the composed arm does NOT inherit the gate's
variance collapse. With the v1 coverage block on top, seed spread returns
(1.06 / 1.15 / 1.29 vs gate-only 1.049 / 1.052 / 1.064) — the measure-migration transient
interacts with the seed, and s2 lands nearly at baseline-grade instability. s0's headline
("best levels of the night") stands but was partly seed luck. **The gate-only arm remains the
best-behaved treatment of the experiment.**

What survives from the s0-era reading, and what doesn't:

1. **Still true — the gate tames the coverage transient on s0**: same π-wall spiral entry
   (2.7×10⁵ at ep 400), escape by ep 900 vs ~2000 episodes trapped ungated.
2. **Retracted — "the levers compose on levels"**: s0's sub-1% was not reproduced (1.31%,
   6.15% on s1/s2). Levels under composition are seed-dependent.
3. **Revised — the "shared basin ±0.008" was an artifact of which runs had finished**: it
   holds exactly for the gate-only arm (1.049–1.064) and the first seeds of the coverage
   arms, but composed s1/s2 sit at 1.15 and 1.29. The invariant across all **fourteen** runs
   of the experiment is weaker and more important: **no run, under any treatment, has crossed
   ρ(SS) < 1** (sole exception: baseline s1's 0.987 — the exogenous root — which still fails
   the drift certificate). The attractor is never crossed by anchor-placement or sampling
   interventions; where those interventions misbehave (v1 coverage), outcomes scatter *upward*
   only.

## Verdict so far, against the hypothesis

The ELB-conflict mechanism is **half-confirmed, precisely**:

- Confirmed: the anchor's floor-region teaching is causally destabilizing (matched-seed ρ
  1.22 → 1.05) and is a source of the seed lottery (variance collapse when removed).
- Refuted (v1 form; **withdrawn 2026-12-25**, see the end of this report): "just add residual pressure at the floor" — the paper-faithful coverage
  design that worked on irbc's off-path kink destabilizes the *training measure* when the kink
  is on-path (a 2500-episode bound-attractor transient), and even after recovering to the best
  loss of the night, its certificates are the worst of the treated arms.

**The pattern above the arms — now confirmed five times:** every treated run of the night
lands at ρ(SS) = 1.057 ± 0.008 — gated (1.049/1.064/1.052), coverage (1.060), composed
(1.064). The treatments decisively control the outcome's *variance* (lottery abolished), its
*levels* (composed: sub-1%), and its *transients* (gate cuts the π-wall spiral ~4×) — and do
not move the attractor's *location* at all. That is the signature of the loss surface itself
preferring one specific mildly-unstable solution: the disaster-model analogue of irbc's
identification finding, a solution the residual objective barely distinguishes from the true
one. **Conclusion: on this model, selection is not a sampling problem and not an
anchor-placement problem. The next lever must change what the loss can see** — regime-2 anchor
*content* at the floor (true piecewise dynamics as targets, not silence), or preconditioned /
reparametrized residuals (the identification program, spec-let 3). The night's dissection:
variance ← gate; levels ← composition; transient ← gate; attractor location ← none of the
above, by construction of five independent measurements.

## Successor design (spec for the next cycle)

1. **Gentler coverage**: ρ_stress 0.5 → ~0.1; seeds on `m_p` only (pure monetary shock, no
   compound deflation seeds); shorter rollout (H = 2–3); consider freezing the base measure
   (`initialize_each_episode: true`) for coverage arms so the sampler cannot chase the policy.
2. **A true teacher at the floor, not just pressure**: the gate creates a taught-by-nobody
   region; the principled filler is regime-2 *content* — anchor targets from floor-consistent
   dynamics (OccBin-style piecewise local model) rather than residual-only signal. This is the
   full spec-let 1 design the gate approximated.
3. **Bound-attractor guard**: a diagnostic that flags when the trajectory pool's quantiles
   touch policy bounds (the zombie-paths/π-wall family deserves an alarm, not an autopsy).
4. Keep: the certification protocol itself (this table format, 3+ seeds, final checkpoints,
   a-priori knobs) — it resolved three distinct mechanisms in one night.

## Warm-start contamination (09-02)

**Finding.** Every disaster arm in this report has `warm_start: true`, and the trainer's
warm-start skip tested for `network.type == "linear_plus_mlp"` only — the disaster arms use
`disaster_policy_net`. So `warm_start_network(linearize=False)` ran on the BK-anchored net in
every certification run (DGX `logs/cert_container*.log`: "Warm starting from steady state...").
That routine L-BFGS-fits the WHOLE policy to a **constant** SS policy on ±20% uniform states,
which teaches the MLP delta to cancel the Blanchard–Kahn slope.

**Measured (CPU, fp64, shipped recipe: 128×128 tanh, `init_scale: 0`, K/F mask on):**

| net state | raw ρ(SS) | max \|J(s\*) − P\| | max rel dev from π_BK on 1σ ergodic cloud |
|---|---|---|---|
| at init | 0.98699 (exogenous floor; learned block 0.9769) | 0 | 0 |
| after warm start, `bk_pin: false` | **1.1406** | 2.19 | 9–16% per policy (F/K heads 0 by mask) |
| after warm start, `bk_pin: true` | 0.98699 | 0 | 1e-3 (1% cloud) |

Reproduce: build `create_disaster_policy_net(..., init_scale=0.0)`, apply
`warm_start_network(net, model)`, probe ρ and the Jacobian at s\* (test
`tests/test_warm_start_anchored_nets.py` pins the fixed behaviour; the measurement script is
the same three calls).

**What changes.** (a) The 24 non-pin arms (baseline, gated, elbcov, drift, rsob, pcgrad, wide)
started from a policy that was already **unstable at s\*** (ρ 1.14) and 10–16% off the
linearization on the ergodic set; the ~1.02–1.06 basin they reached is therefore where the
anchor + residuals pulled a broken start *back to*, not where the objective walked *out to*.
The "μP/init eliminated" step of the elimination ladder is retracted; "the basin is reached by
the baseline itself" survives only as "reached from a contaminated start". (b) The three
`bk_pin` arms are insulated at first order (value + tangent pinned), perturbed at second order
(1e-3 on the 1% cloud); their measured certificates are on final checkpoints and stand. (c)
Every measured number in this report stands — they are properties of the final checkpoints.
Every *causal* sentence of the form "started at BK and left" is void. (d) irbc arms
(`linear_plus_mlp`, `warm_start: false`) are unaffected.

**Fix.** The skip now detects the anchor structurally (any net carrying `P`/`P_kf`), so
`warm_start: true` is a no-op on every BK-anchored architecture. No retraining was done for
this amendment; the cheap decisive follow-up is the baseline arm ×3 seeds with the fix — if
the basin moves, the whole night-1 table is a warm-start artifact and gets re-run.

## Reproduce

```bash
# training (DGX, NGC container):
LAUNCHER=scripts/cert_sweep_container.py ./scripts/run_sweep_in_container.sh
# certificates:
JAX_ENABLE_X64=1 uv run python scripts/disaster_ss_probe.py \
    --runs-dir runs/disaster_cert --json-out runs/disaster_cert/probe.json
```

Artifacts: `runs/disaster_cert/<arm>_s<seed>/` (checkpoints + config), sweep log
`logs/cert_container.log`. Implementation: gate 5585bf8, configs/probe same commit; baseline
HEAD probe in `runs/disaster_head_probe`.

**Paths (2026-09-15).** The scripts named in this report moved without change of content: `scripts/disaster_ss_probe.py`, `scripts/ewm_stress_table.py`, `scripts/disaster_risky_ss.py`, `scripts/gn_polish.py` → `scripts/cert/`; `scripts/run_sweep_in_container.sh`, `scripts/cert_sweep_container.py`, `scripts/disaster_cert_sweep.sh` → `scripts/dgx/`. The commands above run with the new prefixes; the DGX certification checkout keeps the old ones.

```bash
# the same two commands at the new paths (2026-09-15):
LAUNCHER=scripts/dgx/cert_sweep_container.py ./scripts/dgx/run_sweep_in_container.sh
JAX_ENABLE_X64=1 uv run python scripts/cert/disaster_ss_probe.py \
    --runs-dir runs/disaster_cert --json-out runs/disaster_cert/probe.json
```

**Naming correction (2026-09-17).** The "K/F gauge mask" named in the curvature measurement above is a *restriction*, not a gauge fix: the Calvo recursions are affine with a current-period source term, so a common rescaling of the four auxiliaries is not a symmetry of the equilibrium system — verified numerically at the steady state (definition residuals unchanged, recursion residuals move by −0.035 at ×1.1). The measurement stands; the rationale is withdrawn. Its cost is unmeasured and is the first item of the disaster-network lane (graph @aleph/deqn, #34, #39).

## Unblocked `bk_pin` with ergodic scaling on the corrected model (2026-11-25)

> **Superseded in part (2026-12-23): 2 of 3 seeds, not 3.** Recomputed with
> `scripts/cert/ergodic_residuals.py` (5 shock seeds, up to 10,000 quarters, `fp64`).
> The 300-state numbers below are reproduced exactly. Seeds `0` and `2` hold on long
> paths: own-path RMS 5 to 9 times below the first-order rule, no lower-bound trap.
> Seed `1` enters a state with `i = 0.4`, `R = 1.0` on 5 of 5 paths (first entry between
> quarter 129 and 1275) and never leaves it, with or without shocks; on its own
> 2,000-quarter path it is no better than first order (RMS ratio 0.75 to 1.24). The
> first-order rule and seeds `0`, `2` never enter that state under the same shocks.
> The steady-state probe, the stress table and a 300-state sample all pass seed `1`.

**Model and arm.** Corrected disaster equations (trend growth `mu_z` in `pi_w`, derived Taylor targets, `p_disaster = 0`); `configs/disaster_unblocked_bkpin.yaml` (`bk_pin: true`, `anchor_weight = 0`, `jac_weight = 0`, `kf_names: []`, `network.input_scale_mode: ergodic_std`, `ss_reset_mode: ergodic_std`, `lr = 3e-4` cosine, `3000` episodes, `3^5 = 243` Gauss-Hermite nodes, `fp64`, DGX GB10, seeds `0, 1, 2`).

**Why prior arms stayed linear (diagnostic):** `input_scale = max(|ss|, 0.01)` created a `67.8x` normalized `1σ` input skew (`mu_z` `0.0072` vs `m_p` `0.49`); multiplicative `ss_reset` (`±5%`) threw `mu_z`/`eps` `6–7σ` (`87x` loss jump); and at the trained nonlinear policy `aux_anchor = 3.42e-3` vs `base_loss = 4.57e-7` (`7,500x` ratio), locking `anchor_weight = 1.0` arms onto `π_BK`.

**Certificates (3/3 seeds, `checkpoint_003000.eqx`, `fp64`):**

- **SS & learned-block stability (`disaster_ss_probe.py` + 8×8 split):** `ρ_learned(s*) = 0.97608`, `ρ_learned(ŝ) = 0.97607 / 0.97597 / 0.97598`, raw `ρ = 0.98699` (exogenous floor), `max|dSS| = 0.000%`, `‖ŝ − s*‖ = 0.0546% / 0.0545% / 0.0545%`, `drift@100 = 0.053%` (identical to exact `π_BK`'s `soft_clip_state` floor). Note: with `bk_pin: true`, the steady-state error (`max|dSS|`), raw `ρ(s*)`, and learned-block `ρ(s*)` hold by construction, and `drift@100`, `‖ŝ − s*‖` and `ρ_learned(ŝ)` come out the same as for the first-order rule itself; the substantive evidence is the held-out residuals, stress table, and cross-seed agreement below.
- **Held-out 300-quarter ergodic `GH-243` residuals (`|E[r]|`):** common-state RMS `4.56e-4 / 6.56e-4 / 4.63e-4` vs `3.91e-3` for 1st-order BK (`6.0x–8.6x` lower); far-from-SS `med(max_eq)` `8.90e-4 / 1.39e-3 / 1.04e-3` vs `6.21e-3` (`4.5x–7.0x` lower); own-trajectory RMS `6.84e-4 / 1.28e-3 / 6.85e-4`. Seeds `0` and `2` beat 1st-order BK on `11/11` equations (seed `1` on `10/11`), with median `log10(|E[r]|)` across `s0 / s1 / s2` vs BK: `eq1` `-3.89 / -3.68 / -3.96` vs `-2.97`, `eq2a` `-4.10 / -3.88 / -4.00` vs `-3.25`, `eq2b` `-3.68 / -3.62 / -3.68` vs `-2.78`, `eq3` `-3.99 / -3.71 / -3.97` vs `-3.25`, `eq4a` `-3.80 / -3.59 / -3.64` vs `-2.96`, `eq4b` `-3.51 / -3.48 / -3.50` vs `-2.71`, `eq5` `-3.88 / -3.72 / -3.84` vs `-3.37`, `eq6` `-3.56 / -3.42 / -3.51` vs `-3.12`, `eq7` `-3.26 / -3.09 / -3.25` vs `-2.69`, `eq8` `-3.42 / -3.25 / -3.40` vs `-3.35`, `eq9` `-3.96 / -3.74 / -4.00` vs `-3.22`. Caveats: on the 300-quarter common-shock path, seed `1` enters a deep low-investment episode at the lower bound after about quarter 220 (`i = 0.4`, `R = 1.000`), unexplained.
- **Cross-seed agreement:** nonlinear shift `|π − π_BK|` median `0.69–1.00%` (max `8.11%`); cross-seed gap median `0.23–0.55%`; cosine similarity of `(π_s0 − π_BK)` vs `(π_s1 − π_BK)` = `+0.9394`.
- **Held-out ELB stress grid (`ewm_stress_table.py`, `configs/experiments/disaster_elbcov.yaml`, `(E[r])²` units):** `stress max(all eqs)` `1.905e-5 / 1.430e-5 / 1.306e-4` (median `1.905e-5`) vs `1.229e-2` for `linear_bk`; `base total` `1.143e-3 / 2.698e-3 / 1.697e-3` (median `1.697e-3`) vs `4.288e-2` for `linear_bk`.
- **Falsifier (`bk_pin_slope_only`, freeing `δ(s*)`):** improved `max|E[r(ŝ)]|` on seed `0` (`3.86e-4`) but drifted `12.56%` (`drift@100 = 20.06%`, own RMS `2.64e-1`) on seed `1`; rejected in favor of full `bk_pin`.

## Bounded training rollouts on the unblocked arm (2026-12-24)

> **Superseded in part the same day: 7 of 8 seeds, not "always".** Seeds `4–7` were then
> trained with and without the bound, nothing else changed; see *Paired runs* below.

**Arm.** `configs/experiments/disaster_unblocked_bkpin_bounded.yaml`: the unblocked
`bk_pin` arm plus `rollout_max_sigma: 4.0`, which restarts a training path near the
steady state once it runs beyond 4 RMS ergodic standard deviations. The residual and
the evaluation are unchanged. Corrected equations, `p_disaster = 0`, 3000 episodes,
training seeds `0–3`, `checkpoint_003000.eqx`, `fp64`.

| | s0 | s1 | s2 | s3 | first order |
|---|---|---|---|---|---|
| paths restarted in training | 0 | 581 | 26 | 3 | – |
| low-investment quarters, 5 paths of 10,000 | 0 | 0 | 0 | 0 | 0 |
| own-path RMS over first order's, 2,000 quarters, median [min, max] | 0.161 [0.151, 0.181] | 0.121 [0.100, 0.141] | 0.160 [0.145, 0.177] | 0.136 [0.113, 0.140] | 1 |
| stress grid, max per-equation `(E[r])²` | 1.90e-5 | 5.07e-5 | 9.43e-5 | 1.28e-4 | 1.23e-2 |
| `max abs(E[r])` at the solved rest point | 1.07e-3 | 1.10e-3 | 1.24e-3 | 1.14e-3 | 1.22e-3 |

- **Earned:** the long paths and the stress grid. No run enters the low-investment
  state; own-path errors are 5.5 to 10 times below first order.
- **Not earned:** `ρ(s*) = 0.9870`, `max|dSS| = 0` and `‖ŝ − s*‖ = 0.055%` hold for the
  first-order rule too. At the rest point itself the networks are no more accurate
  than first order, because `bk_pin` fixes the level there.
- **Cause, not proven:** without the bound, seeds `0` and `2` held and seed `1` failed in
  both of its runs. Two failures in four against none in four is weak evidence by count
  alone. The mechanism is visible in seed `1`, whose 581 restarts come in bursts and stop
  after episode 1519.
- **Seeds differ:** the cosine between two seeds' corrections to first order is 0.70 to
  0.98; seed `2` is the outlier.

Reproduce: `scripts/cert/disaster_ss_probe.py`, `scripts/cert/ewm_stress_table.py`
(`--stress-config configs/experiments/disaster_elbcov.yaml --linear-baseline`) and
`scripts/cert/ergodic_residuals.py` on the four checkpoints. The first-order residual at
the rest point comes from the same solve applied to the linear rule.

### Paired runs, seeds `4–7`: the bound helps and is not enough

Own-path RMS over the first-order rule's (2,000 quarters, median of 5 shock seeds,
`ergodic_residuals.py`; below 1 is better than first order):

| seed | without the bound | with the bound | paths restarted in training |
|---|---|---|---|
| 4 | **182, failed** | 0.35 | 88 |
| 5 | **211, failed** | **137, failed** | 81,192 |
| 6 | 0.14 | 0.13 | 1 |
| 7 | **155, failed** | 0.16 | 16 |

- **Rule, fixed before the runs were scored:** a run fails if one of 32 paths of 10,000
  quarters ends beyond 4 RMS ergodic standard deviations, or its own-path error is not
  below first order's. In every failed run 31 or 32 of the 32 paths end out there. In bounded
  seed `4`, 3 of 32 paths cross the line briefly and return.
- **Verdict:** "the bound always holds" is refuted. Pooled with the earlier runs (which
  count seed `1` twice without the bound), 1 failure in 8 with it against 5 in 8 without:
  one-sided Fisher p = 0.059, suggestive and short of the stated threshold.
- **A small loss does not show the failure.** Bounded seed `5` ends at a loss of 1.0e-6, like
  the healthy runs, because runaway paths are restarted before they are scored. Its restarts
  never die out: about 44 per episode over the last 250 episodes. In the healthy runs they
  fall to at most 4 per 250 episodes.
- **The low-investment check misses these failures:** on its 5 paths of 10,000 quarters none reaches `i ≤ 0.42` at `R ≤ 1.001`.
  Judge by the own-path error.

### What bounded seed 5 learned: an explosive solution (2026-12-25)

`scripts/cert/escape_probe.py` on the final checkpoints (512 paths of 600 quarters from the
steady state, `fp64`; distance in RMS ergodic standard deviations).

| | bounded s5 | bounded s4, s6, s7 | first order |
|---|---|---|---|
| paths that leave | 512 of 512, median quarter 35 | 5, 0, 0 of 512 | 0 |
| return without shocks from half / one / two times an ordinary deviation | 77% / 48% / 14% | 100% | 100% |

Residual RMS on the states that seed 5's paths pass on the way out:

| distance | s5 | s4 | s6 | s7 | first order |
|---|---|---|---|---|---|
| 0.5–1 | 7.0e-4 | 6.2e-4 | 5.3e-4 | 5.4e-4 | 3.0e-3 |
| 2–3 | 9.6e-4 | 1.3e-2 | 1.7e-2 | 2.2e-2 | 9.3e-3 |
| 3–4 | 1.5e-3 | 2.1e-2 | 3.5e-2 | 5.8e-2 | 1.4e-2 |
| 4–6 | **5.1e-2** | 3.7e-2 | 6.9e-2 | 1.6e-1 | 2.3e-2 |
| 6–10 | 3.6e-1 | 8.6e-2 | 1.5e-1 | 5.0e-1 | 5.0e-2 |

- **Inside the bound seed 5 is accurate on its own way out.** Its residual stays near 1e-3 up to
  4 standard deviations and is 34 times larger just beyond. The equations hold along a path on
  which consumption rises and investment falls every quarter; the path does not come back.
  That is an explosive solution, which the residual alone does not exclude, not a badly
  fitted stable one. `bk_pin` fixes the slope at the steady state only.
- **It ends in no equilibrium:** without shocks the paths stop at `i = 0.4`, `π = 0.95`, both
  policy bounds, with residuals of order 1.
- **The bound can hide it.** Paths are restarted at 4 standard deviations, so training never
  scores the states where this solution breaks down. The branch is already there at the
  earliest saved checkpoint, episode 1600.
- **The unbounded failures differ.** Free seeds `4`, `5` and `7` have residuals of 2e-2 to
  1e-1 at distance 2–3 on their own way out: they are inaccurate there, not explosive and accurate.
- **Scoring states beyond the bound does not remove the branch** (next section).

`rollout_max_sigma` runs now end with a warning if more than 0.1% of simulated states were
restarted in the last tenth of the episodes (sound seeds: at most 0.0013%; seed 5: 3.4%).

### Scoring states beyond the bound does not repair seed 5 (2026-12-26)

Bounded seed `5` was resumed from episode 1600 to 3000 with and without extra training states:
visited states stretched to 6–10 standard deviations, three exact model steps, only the
landings scored. Final checkpoints, `fp64`; two runs per arm that differ in the random key only.

| extra states' weight | return without shocks from one ordinary deviation | error on first-order paths, first order's = 1 | of 32 paths, still beyond 4 std after 10,000 quarters |
|---|---|---|---|
| none | 44%, 44% | 0.18, 0.18 | 32, 32 |
| 0.01 | 52%, 94% | 0.38, 0.38 | 32, 32 |
| 0.10 | 67%, 77% | 0.70, 0.51 | 32, 32 |

- **Rule, fixed before the runs were scored:** an arm repairs the branch if none of the 32 paths
  ends beyond 4 standard deviations and the own-path error is below first order's. All six runs fail it.
- **The extra states widen the basin and cost accuracy.** More starts return, but with shocks every path
  still leaves, and the error near the steady state is 2 to 4 times that of the run without them.
- **Return shares vary a lot between keys** at weight 0.01, so they rank the weights poorly.
- **A repeat needs another key.** A second launch with the same key gave bit-identical checkpoints
  in all three arms, so it counts as the same run.
- **Not shown:** what the extra states do in a run trained with them from the start. They were added
  after the branch had formed. The sampling mode used here is not part of the package.

### Requiring return repairs seed 5 (2026-12-27)

Same resume of bounded seed `5` from episode 1600 to 3000, now with `composite_loss.return_weight`:
from 32 fresh starts at 0.5–3 standard deviations, a path without shocks must be within
`max(0.5, d/2)` after 200 quarters. The term is exactly zero for paths that return. Final checkpoints,
`fp64`, same rule as above; the runs without the term are those of the previous section.

| weight | random key | of 32 paths, ever beyond 4 std in 10,000 quarters | own-path error, first order's = 1 | error on first-order paths, first order's = 1 | return without shocks from one ordinary deviation |
|---|---|---|---|---|---|
| none | first, second | 32, 32 | over 400 | 0.18, 0.18 | 44%, 44% |
| 0.01 | first | 0 | 0.18 | 0.14 | 100% |
| 0.01 | second | 0 | 0.17 | 0.16 | 100% |
| 1 | first | 0 | 0.16 | 0.20 | 100% |
| 1 | second | 0 | 0.17 | 0.16 | 100% |

- **All four runs pass.** No path goes beyond 2.9 standard deviations at any time, and the error is that
  of sound seeds. The weight makes no visible difference.
- **It acts fast.** In a ten-episode trial the term fell from about 11 to near zero and the restarts from 35
  to at most 1 per episode.
- **The term separates known networks before any training:** about 11 for seed `5`, 0 to 0.012 for bounded
  seeds `4`, `6`, `7`, and 0 for the first-order rule.
- **Limit:** this is one bad policy repaired four times, not four seeds. The next section trains with the
  term from the first episode.

### Trained with the return condition from the start: 8 of 8 seeds hold (2026-12-27)

`configs/experiments/disaster_unblocked_bkpin_return.yaml`: the bounded arm plus `return_weight: 0.01`,
evaluated on a random one in ten gradient steps (`return_every: 10`). Seeds `0–7`, 3000 episodes, final
checkpoints, `fp64`, same rule.

| seed | without either | bound alone | bound and return condition | own-path error, first order's = 1 | stress grid, max per-equation `(E[r])²` | paths restarted in training |
|---|---|---|---|---|---|---|
| 0 | holds | holds | holds | 0.17 | 7.6e-5 | 29 |
| 1 | **fails** (2 of 2 runs) | holds | holds | 0.17 | 5.8e-5 | 56 |
| 2 | holds | holds | holds | 0.16 | 1.2e-4 | 0 |
| 3 | not run | holds | holds | 0.18 | 4.6e-5 | 84 |
| 4 | **fails** | holds | holds | 0.17 | 1.7e-4 | 28 |
| 5 | **fails** | **fails** | holds | 0.16 | 9.4e-5 | 23 |
| 6 | holds | holds | holds | 0.21 | 2.1e-4 | 21 |
| 7 | **fails** | holds | holds | 0.17 | 5.9e-5 | 6,678 |

First order on the stress grid: 1.2e-2. All eight return from every tested distance (0.5 to 3 standard
deviations) without shocks.

- **Verdict:** no run fails. Against 4 of 7 seeds failing with neither safeguard, one-sided Fisher p = 0.026.
  Against the bound alone, 1 of 8, eight seeds cannot show a difference; the evidence there is seed `5`,
  which fails with the bound alone, holds here, and was repaired four times above.
- **Seed `7` passes with a blemish.** One of its 32 paths went out to 17.5 standard deviations for about
  30 quarters in 10,000 and came back, and its training paths kept running away between episodes 1369 and
  2112. The condition is tested without shocks and from at most 3 standard deviations, so it is not a guarantee.
- **Not earned:** `ρ(s*) = 0.9870`, `max|dSS| = 0` and `‖ŝ − s*‖ = 0.055%` hold for the first-order rule too.
  At the rest point itself `max|E[r]|` is 1.0e-3 to 1.8e-3, no better than first order's 1.2e-3.
- **Cost:** about 95 minutes per run with two runs sharing the GPU.
- **Not shown:** anything at `p_disaster > 0`.

### With disasters on: accurate in ordinary times, but rare deep excursions (2026-12-30)

**Correction.** This section first read "8 of 8 seeds hold". That verdict came from one shock key and an error
measured on 640 states, which misses excursions that are rare but have large errors. An independent audit on
fresh shocks (2,000 quarters, 16 paths) found seeds `4` and `7` worse than first order. The check was then
repeated with `scripts/cert/long_paths.py`: five shock keys, 160 paths of 10,000 quarters per seed, states
beyond 4 standard deviations scored separately and weighted by their share of time.

`configs/experiments/disaster_risk_bkpin_return.yaml`: the arm above at the author's calibration,
`p_disaster = 0.01` per quarter and `theta_disaster = 0.15` (a disaster destroys about 14% of capital),
pinned at the risky anchor solved together with the policy slope. Seeds `0–7`, 3000 episodes, final
checkpoints, `fp64`. The rule was fixed before the runs: 32 paths of 10,000 quarters with disasters realized;
a run fails if a path ends beyond 4 standard deviations of the stationary mean or its own-path error is not
below that of first order at the same calibration. First order itself never goes beyond 3.5.

| seed | own-path error, first order's = 1 | stress grid, max per-equation `(E[r])²` | paths ever beyond 4 std | largest distance | paths restarted in training |
|---|---|---|---|---|---|
| 0 | 0.13 | 6.4e-5 | 4 | 4.9 | 19 |
| 1 | 0.12 | 1.6e-4 | 2 | 4.9 | 105 |
| 2 | 0.10 | 3.3e-4 | 0 | 2.8 | 6,418 |
| 3 | 0.11 | 1.3e-4 | 1 | 4.3 | 587 |
| 4 | 0.16 | 7.0e-5 | 8 | **21.5** | 405 |
| 5 | 0.11 | 3.9e-5 | 0 | 3.4 | 422 |
| 6 | 0.15 | 1.3e-4 | 3 | 4.7 | 225 |
| 7 | 0.11 | 3.1e-4 | 1 | 5.1 | 3,489 |

First order: own-path error 9.9e-3, stress grid 1.4e-2.

Those are the original single-key numbers. On five fresh keys, own-path error with first order's = 1:

| seed | error, all keys | keys on which it loses to first order | error within 4 std | paths beyond 6 std, of 160 | largest distance |
|---|---|---|---|---|---|
| 0 | 0.15 | 0 | 0.14 | 0 | 5.9 |
| 1 | 0.25 | 0 | 0.13 | 5 | 21.4 |
| 2 | 0.10 | 0 | 0.10 | 0 | 3.0 |
| 3 | 0.11 | 0 | 0.11 | 0 | 4.7 |
| 4 | **2.19** | 4 of 5 | 0.15 | 28 | 21.9 |
| 5 | 0.12 | 0 | 0.12 | 0 | 4.3 |
| 6 | 0.63 | 1 of 5 | 0.14 | 4 | 21.2 |
| 7 | 0.99 | 2 of 5 | 0.12 | 3 | 21.3 |

- **Verdict:** the arm is not certified at this calibration. Five of eight seeds beat first order on every
  key; seed `4` is worse than first order, and seeds `6` and `7` are on some keys.
- **What holds:** no path of 1,280 ends far out, and within 4 standard deviations all eight are 6 to 10 times
  more accurate than first order.
- **Where it breaks:** seeds `1`, `4`, `6` and `7` each made excursions to about 21 standard deviations. They
  are short (at most 0.18% of the time) and end by themselves, but the equations fail badly on them. First
  order never goes beyond 3.5. The return condition does not test this: its paths start at most 3 standard
  deviations out and run without shocks or disasters.
- **The same check at `p_disaster = 0`** leaves the result above standing: every seed beats first order on
  every key (0.14 to 0.43), and only seed `7` makes excursions (3 of 160 paths, up to 24.7).
- Without shocks or disasters every seed returns from 0.5 to
  3 standard deviations (seed `7`: 99.8% from 3).
- **At the rest point the networks are worse than first order.** `max|E[r]|` there is 2.2e-3 to 2.6e-3, while
  the pinned linear rule leaves round-off. The cause is the pin: with tomorrow's policy replaced by the linear
  rule the residual falls to round-off (seeds `0`, `4`, `7`). The anchor is solved for a linear policy, and
  `bk_pin` keeps its level and slope although the learned curvature changes tomorrow's policy.
- **Not earned:** `ρ(s*) = 0.9870` and `max|dSS| = 0` hold by construction.
- **Not shown:** that the safeguards are needed here (no run without them), or that the solution is close to
  an independent one. Other calibrations were not run.
- **Cost:** about 2 h 20 min per run with two runs sharing the GPU.

### The coverage verdict is withdrawn (2026-12-25)

A check against the paper itself (arXiv:2606.23463) shows that the disaster coverage arms
(`elbcov`, `gated+elbcov`, `pathseed`) did not test its recipe:

- **No divergence guard.** Appendix C.1.1 resets any track with `c < 1e-5` or `k > 50 k_ss` to
  the steady state. Our notes and code omit it, and our tracks stayed at the π bound for up to
  2,500 episodes. This report proposed only an alarm for that case.
- **Other differences.** The arms overwrote two endogenous lags and `m_p` from a fixed box, where the
  paper switches the disaster regime on and displaces capital multiplicatively from path states;
  had no local pool; and trained under `anchor_weight: 1.0`, where the paper adds no penalty.
- **Our own defects.** They ran on the uncorrected wage equations and from the contaminated warm
  start described above.

"Coverage destabilizes on-path-kink models" is therefore untested, not established. The numbers
of those runs stand as records of those configurations.
