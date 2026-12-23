"""evaluate CLI entry point."""

import sys
from pathlib import Path

import jax
import yaml

from deqn_jax.evaluate.diagnostics import (
    euler_equation_errors,
    market_clearing_errors,
    print_euler_errors,
    print_moments,
    simulated_moments,
    stability_check,
)
from deqn_jax.evaluate.dynare import (
    compare_to_dynare_ghx,
    compare_to_dynare_irfs,
    compare_to_dynare_moments,
    print_dynare_comparison,
)
from deqn_jax.training.checkpoint_record import read_checkpoint_config, record_path
from deqn_jax.training.checkpointing import load_policy_from_checkpoint


def run_evaluate_cli(args):
    """CLI handler for 'deqn-jax evaluate'; exits 1 if the simulation produces NaN."""
    from deqn_jax.runtime import resolve_runtime

    ckpt_dir = Path(args.checkpoint).parent
    config_path = args.config or str(ckpt_dir / "config.yaml")
    cfg = {}
    if record_path(args.checkpoint).exists() or Path(config_path).exists():
        cfg, _ = read_checkpoint_config(args.checkpoint, config_path)
    resolve_runtime(cfg)
    # Policy reconstruction stays bound to the record. Only integration settings
    # are explicitly overridable for this evaluation.
    if args.config:
        with open(args.config) as f:
            override = yaml.safe_load(f) or {}
        cfg = {
            **cfg,
            **{
                k: override[k]
                for k in ("expectation_type", "n_quadrature_points")
                if k in override
            },
        }
        print(
            f"Evaluation integration override: {args.config} "
            f"(expectation_type={cfg.get('expectation_type', 'mc')}, "
            f"n_quadrature_points={cfg.get('n_quadrature_points')})"
        )

    print(f"Loading checkpoint: {args.checkpoint}")
    policy_net, model = load_policy_from_checkpoint(
        args.checkpoint, config_path if Path(config_path).exists() else None
    )
    n_params = sum(p.size for p in jax.tree.leaves(policy_net))
    print(f"Model: {model.name}, params: {n_params}")

    label = args.label or Path(args.checkpoint).parent.name
    expectation_kwargs = {
        "expectation_type": cfg.get("expectation_type", "mc"),
        "n_quadrature_points": cfg.get("n_quadrature_points"),
    }

    print("\n[1/4] Stability check...")
    stab = stability_check(policy_net, model, n_periods=args.periods, seed=args.seed)
    print(f"  NaN-free:          {'YES' if stab['nan_free'] else 'NO'}")
    print(f"  Bound-hitting:     {stab['bound_hit_pct']:.1f}% of outputs")
    print(f"  Max SS deviation:  {stab['max_ss_deviation_pct']:.1f}%")
    print(f"  Stable:            {'YES' if stab['stable'] else 'NO'}")

    if not stab["nan_free"]:
        print("\n  FATAL: Simulation produced NaN. Cannot continue evaluation.")
        sys.exit(1)

    burn_in = min(500, max(0, args.periods // 5))
    print(f"\n[2/4] Euler equation errors ({args.periods} periods)...")
    ee_result = euler_equation_errors(
        policy_net,
        model,
        n_periods=args.periods,
        seed=args.seed,
        conditional_expectation=True,
        burn_in=burn_in,
        **expectation_kwargs,
    )
    print_euler_errors(ee_result, label=label)

    print(
        f"[3/4] Market clearing (single draws; burn-in={burn_in}, same as Euler table)..."
    )
    mc = market_clearing_errors(
        policy_net,
        model,
        n_periods=args.periods,
        seed=args.seed,
        burn_in=burn_in,
        **expectation_kwargs,
    )
    if "error" not in mc:
        print(f"  {mc['equation']}:")
        print(
            f"    Mean |error|:  {mc['mean_abs']:.2e} (log10: {mc['mean_log10']:.2f})"
        )
        print(f"    Max  |error|:  {mc['max_abs']:.2e} (log10: {mc['max_log10']:.2f})")

    n_steps = 5 if getattr(args, "dynare_dir", None) else 4
    print(f"\n[4/{n_steps}] Simulated moments...")
    moments = simulated_moments(
        policy_net, model, n_periods=args.periods, seed=args.seed
    )
    print_moments(moments, label=label, n_periods=args.periods)

    if getattr(args, "dynare_dir", None):
        print(f"\n[5/{n_steps}] Dynare comparison...")
        moments_diff = compare_to_dynare_moments(
            policy_net,
            model,
            args.dynare_dir,
            n_periods=args.periods,
            seed=args.seed,
        )
        ghx_diff = compare_to_dynare_ghx(
            policy_net,
            model,
            args.dynare_dir,
            perturb_sigma=getattr(args, "dynare_ghx_perturb", 1.0e-3),
        )
        irf_diff = compare_to_dynare_irfs(
            policy_net,
            model,
            args.dynare_dir,
            horizon=40,
            use_girf=getattr(args, "dynare_irf_girf", False),
        )
        print_dynare_comparison(moments_diff, ghx_diff, irf_diff, label=label)
