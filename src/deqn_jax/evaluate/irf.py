"""Impulse Response Function (IRF / GIRF) simulation, CSV export, and CLI handler."""

import csv
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import equinox as eqx
import jax
import jax.numpy as jnp
import yaml
from jax import Array

from deqn_jax.training.checkpointing import load_policy_from_checkpoint


def run_irf(
    policy_net: eqx.Module,
    model,
    shock_name: str,
    shock_size: float = 1.0,
    horizon: int = 40,
) -> Dict[str, Any]:
    """Simulate a ``shock_size``-std impulse to ``shock_name`` from steady state over ``horizon`` periods.

    Returns ``{period, <states>, <policies>, <defs>, <equations>, _equation_names}``
    of length ``horizon + 1`` (residuals at ``t=0`` are ``NaN``). Raises
    ``ValueError`` if ``steady_state_fn is None`` and ``NotImplementedError``
    for discrete-chain models.
    """
    if model.steady_state_fn is None:
        raise ValueError(
            f"IRF needs a steady state to start from, and model '{model.name}' "
            "has no closed-form steady state (steady_state_fn is None). "
            "Its ergodic diagnostics (deqn-jax evaluate) start from a simulated "
            "path instead; IRFs from such a start point are not implemented."
        )
    constants = model.constants
    ss_state, ss_policy = model.steady_state_fn(constants)

    if (
        getattr(model, "transition_matrix", None) is not None
        and getattr(model, "z_state_idx", None) is not None
    ):
        raise NotImplementedError(
            "run_irf does not support discrete-chain models (model.transition_matrix "
            "is set). Continuous-shock IRFs do not apply when the shock is a "
            "categorical index. To diagnose impulse responses on a discrete model, "
            "hand-roll a trajectory that forces the desired z-state for one period "
            "and then evolves freely under the chain. A target_z= argument may be "
            "added in a future release."
        )

    state = ss_state[None, :] if ss_state.ndim == 1 else ss_state
    n_shocks = model.n_shocks

    shock_names = (
        list(model.shock_names)
        if model.shock_names
        else [f"shock_{i}" for i in range(n_shocks)]
    )
    if shock_name not in shock_names:
        raise ValueError(f"Unknown shock '{shock_name}'. Choose from: {shock_names}")
    shock_idx = shock_names.index(shock_name)

    results: Dict[str, Any] = {"period": []}

    state_names = list(model.state_names)
    policy_names = list(model.policy_names)
    eq_names = list(model.equation_names) if model.equation_names else []
    for name in state_names + policy_names + eq_names:
        results[name] = []

    has_defs = model.definitions_fn is not None
    def_names: List[str] = []
    if has_defs:
        _probe_defs = model.definitions_fn(state, policy_net(state), constants)  # pyright: ignore[reportCallIssue]  # ty: ignore[call-non-callable]
        def_names = list(_probe_defs.keys())
        for name in def_names:
            results[name] = []

    def record(
        t: int,
        st: Array,
        pol: Array,
        defs: Optional[Dict] = None,
        residuals: Optional[Dict] = None,
    ):
        results["period"].append(t)
        st_flat = st[0] if st.ndim == 2 else st
        pol_flat = pol[0] if pol.ndim == 2 else pol

        for i, name in enumerate(state_names):
            results[name].append(float(st_flat[i]))
        for i, name in enumerate(policy_names):
            results[name].append(float(pol_flat[i]))

        for name in def_names:
            if defs is not None and name in defs:
                v = defs[name]
                v = v[0] if hasattr(v, "ndim") and v.ndim > 0 else v
                results[name].append(float(v))
            else:
                results[name].append(float("nan"))

        for name in eq_names:
            if residuals is not None and name in residuals:
                v = residuals[name]
                v = v[0] if hasattr(v, "ndim") and v.ndim > 0 else v
                results[name].append(float(v))
            else:
                results[name].append(float("nan"))

    policy = policy_net(state)  # pyright: ignore[reportCallIssue]  # ty: ignore[call-non-callable]
    if policy.ndim == 1:
        policy = policy[None, :]

    defs = None
    if has_defs:
        defs = model.definitions_fn(state, policy, constants)

    record(0, state, policy, defs)

    # Apply impulse on the t=0 -> t=1 transition, then roll out t=1..horizon with zero shocks.
    shock = jnp.zeros((1, n_shocks))
    shock = shock.at[0, shock_idx].set(shock_size)
    next_state = model.step_fn(state, policy, shock, constants)
    state = (
        model.clip_state_fn(next_state)
        if model.clip_state_fn is not None
        else next_state
    )

    from deqn_jax.evaluate.simulate import deterministic_rollout

    def step(state, zero_shock, _d):
        policy = policy_net(state)  # pyright: ignore[reportCallIssue]  # ty: ignore[call-non-callable]
        if policy.ndim == 1:
            policy = policy[None, :]

        defs = None
        residuals = None
        if has_defs:
            defs = model.definitions_fn(state, policy, constants)

        next_state = model.step_fn(state, policy, zero_shock, constants)
        next_policy = policy_net(next_state)  # pyright: ignore[reportCallIssue]  # ty: ignore[call-non-callable]
        if next_policy.ndim == 1:
            next_policy = next_policy[None, :]
        if model.equations_fn is not None:
            residuals = model.equations_fn(
                state, policy, next_state, next_policy, constants
            )
        return next_state, state, policy, defs, residuals

    def record_period(i, outputs):
        _next_state, st, pol, defs, residuals = outputs
        record(i + 1, st, pol, defs, residuals)

    deterministic_rollout(model, state, horizon, step, record_period)

    results["_equation_names"] = eq_names
    return results


def run_girf(
    policy_net,
    model,
    shock_name: str,
    shock_size: float = 1.0,
    horizon: int = 40,
) -> Dict[str, List[float]]:
    """Generalized IRF (``shocked - no-shock`` path) to remove drift around a risky SS.

    Return the run_irf schema plus _mode="girf". State, policy and definition
    series are shocked - baseline; equation residuals stay on the shocked path.
    """
    shocked = run_irf(policy_net, model, shock_name, shock_size, horizon)
    baseline = run_irf(policy_net, model, shock_name, 0.0, horizon)

    out: Dict[str, Any] = {"_mode": "girf"}
    equation_names = set(shocked.get("_equation_names", ()))
    for key, series in shocked.items():
        if key == "period" or key.startswith("_") or key in equation_names:
            out[key] = list(series)
            continue
        base = baseline.get(key)
        if base is None or len(base) != len(series):
            out[key] = list(series)
            continue
        out[key] = [s - b for s, b in zip(series, base)]
    return out


def save_irf_csv(results: Dict[str, List[float]], path: str):
    """Write ``results`` to CSV with a trailing numeric ``mode`` column (``0`` IRF, ``1`` GIRF); skips ``_``-prefixed keys."""
    keys = [k for k in results if not k.startswith("_")]
    n_rows = len(results["period"])
    mode_flag = 1 if results.get("_mode") == "girf" else 0

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([*keys, "mode"])
        for i in range(n_rows):
            writer.writerow([*(results[k][i] for k in keys), mode_flag])


def print_irf_summary(results: Dict[str, Any], shock_name: str):
    """Print selected IRF horizons (t = 0, 1, 5, 20, last) and equation residuals."""
    periods = results["period"]
    eq_keys = list(results["_equation_names"])
    var_keys = [
        k
        for k in results
        if k not in ("period",) and k not in eq_keys and not k.startswith("_")
    ]

    print(f"\nIRF: 1σ shock to {shock_name}, {len(periods)} periods")
    print("=" * 70)

    show_t = [0, 1, 5, 20, min(40, periods[-1])]
    show_t = [t for t in show_t if t in periods]
    t_indices = [periods.index(t) for t in show_t]

    header = f"{'Variable':>25s}" + "".join(f"  t={t:>3d}" for t in show_t)
    print(header)
    print("-" * len(header))

    for name in var_keys:
        vals = results[name]
        row = f"{name:>25s}"
        for idx in t_indices:
            row += f"  {vals[idx]:>8.4f}"
        print(row)

    if eq_keys:
        print(f"\n{'Euler residuals':>25s}")
        print("-" * len(header))
        for name in eq_keys:
            vals = results[name]
            valid = [abs(v) for i, v in enumerate(vals) if results["period"][i] > 0]
            if valid:
                row = f"{name:>25s}"
                for idx in t_indices:
                    if results["period"][idx] > 0 and idx < len(vals):
                        row += f"  {vals[idx]:>8.1e}"
                    else:
                        row += f"  {'---':>8s}"
                print(row)


def run_irf_cli(args):
    """CLI handler for 'deqn-jax irf'."""
    from deqn_jax.runtime import resolve_runtime

    ckpt_dir = Path(args.checkpoint).parent
    config_path = args.config or str(ckpt_dir / "config.yaml")
    if Path(config_path).exists():
        with open(config_path) as f:
            cfg = yaml.safe_load(f) or {}
        resolve_runtime(cfg)

    print(f"Loading checkpoint: {args.checkpoint}")
    policy_net, model = load_policy_from_checkpoint(
        args.checkpoint, config_path if Path(config_path).exists() else None
    )
    print(
        f"Model: {model.name}, params: {sum(p.size for p in jax.tree.leaves(policy_net))}"
    )

    if args.shocks:
        shocks = args.shocks
    elif model.shock_names:
        shocks = list(model.shock_names)
    else:
        shocks = [f"shock_{i}" for i in range(model.n_shocks)]
    outdir = args.output or "irf_results"
    os.makedirs(outdir, exist_ok=True)

    use_girf = getattr(args, "girf", False)
    runner = run_girf if use_girf else run_irf
    label = (
        "GIRF (shocked − no-shock baseline)"
        if use_girf
        else "IRF (shocked path, no baseline)"
    )
    print(f"\nMode: {label}")

    for shock_name in shocks:
        print(f"\n{'=' * 70}")
        print(f"Shock: {shock_name} ({args.shock_size}σ)")
        print(f"{'=' * 70}")

        results = runner(
            policy_net,
            model,
            shock_name=shock_name,
            shock_size=args.shock_size,
            horizon=args.horizon,
        )

        basename = f"irf_{shock_name}_girf.csv" if use_girf else f"irf_{shock_name}.csv"
        csv_path = os.path.join(outdir, basename)
        save_irf_csv(results, csv_path)
        print(f"Saved: {csv_path}")

        print_irf_summary(results, shock_name)

    print(f"\nAll {'GIRF' if use_girf else 'IRF'} results saved to {outdir}/")
