# Training recipes and experiments

A recipe is a top-level YAML entry point for a model; `default.yaml` supplies the default example.
The disaster entry points are `disaster.yaml` and `disaster_unblocked_bkpin.yaml` (unblocked BK pin).
An experiment is a named comparison arm in `experiments/`, not an independently certified result.
Headers record the original hypotheses; their historical claims need the current certificate stack.

- `disaster_gated`: kink-aware anchor gating near the rate floor.
- `disaster_elbcov`, `disaster_gated_elbcov*`: ELB-targeted coverage and composition with gating; the path-seeded arm varies stress seeding.
- `disaster_gated_drift*`, `disaster_gated_rsob*`: closed-loop drift, expected-residual derivatives, their composition and stronger Sobolev weight/directions.
- `disaster_gated_pcgrad*`: per-equation conflict surgery, wider capacity and BK level/tangent pinning.
- `disaster_log`, `disaster_noanchor`, `disaster_sqrtw`: multiplicative log outputs, removing the linearization pull, and BK-residual-based equation weights.
- `disaster_pdis`, `disaster_p001`, `disaster_p005`, `disaster_p05`: disaster-risk probability and anchor-displacement comparisons.
- `disaster_risk_bkpin_return`: the author's disaster calibration with the rollout bound and the return condition.
- `disaster_p*_zlb*`: risky steady state with a soft rate floor; ReLU and explicit regime-feature kink probes at p=0.1.
- `irbc_plain`, `irbc_ewm*`: unanchored baseline, coverage alone and coverage composed with BK anchoring.

Sweep launchers take bare arm names and share `uv run python -m deqn_jax.config.paths <arm>` (recipe first, then `experiments/`). Direct CLI training takes the explicit YAML path via `--config`.
