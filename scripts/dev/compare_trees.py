#!/usr/bin/env python3
"""Compare short fp64 CPU training runs across two deqn-jax source trees.

Phase-4 refactoring gate: runs the same fixed battery of short training cases
sequentially in two isolated subprocesses (one per source tree, CPU, fp64) and
compares per-episode loss histories and final parameter leaves.

Two comparison modes:
  - ``bit`` (default): exact bit-for-bit equality of every loss entry and the
    SHA-256 hash over every array leaf (shape, dtype, raw bytes).
  - ``tol``: finite values, identical parameter tree shapes/dtypes, and
    relative loss difference ``<= --loss-tol`` and
    ``max|param_a - param_b| <= --param-tol``.

Examples::

    # Self-check (bit-for-bit, must exit 0):
    python scripts/dev/compare_trees.py . .

    # Compare two worktrees with an explicit fp64 tolerance:
    python scripts/dev/compare_trees.py \\
        .worktrees/refactor-core .worktrees/refactor-phase4 \\
        --mode tol --loss-tol 1e-12 --param-tol 1e-12
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

ALL_CASES: Tuple[str, ...] = (
    "brock_mirman",
    "irbc",
    "olg_analytic_6",
    "disaster_unblocked_bkpin",
    "coverage",
    "composite_return",
    "p_disaster",
    "replay",
    "moment_matching",
    "pcgrad",
)


def _platform_key() -> str:
    import jax

    return "|".join(
        [
            platform.system(),
            platform.machine(),
            f"jax{jax.__version__}",
            f"x64={bool(jax.config.read('jax_enable_x64'))}",
        ]
    )


def _leaf_hash(leaves: Sequence[np.ndarray]) -> str:
    h = hashlib.sha256()
    for arr in leaves:
        a = np.ascontiguousarray(arr)
        h.update(str(a.shape).encode())
        h.update(str(a.dtype).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _array_hash(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(a.shape).encode())
    h.update(str(a.dtype).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def _build_case_config(case_name: str, tree_root: Path, moment_dir: Path | None = None):
    from deqn_jax.config import (
        CompositeLossConfig,
        CoverageConfig,
        MomentMatchingConfig,
        NetworkConfig,
        OptimizerConfig,
        ReplayBufferConfig,
        TrainConfig,
    )

    if case_name == "brock_mirman":
        return TrainConfig(
            model="brock_mirman",
            fp64=True,
            episodes=2,
            batch_size=8,
            episode_length=4,
            mc_samples=2,
            seed=0,
            network=NetworkConfig(hidden_sizes=(16,)),
            optimizer=OptimizerConfig(name="adam", learning_rate=1e-3),
            n_minibatches_per_epoch=2,
            verbose=False,
        )

    if case_name == "irbc":
        return TrainConfig(
            model="irbc",
            fp64=True,
            episodes=2,
            batch_size=8,
            episode_length=4,
            expectation_type="monomial",
            seed=1,
            network=NetworkConfig(hidden_sizes=(16,)),
            optimizer=OptimizerConfig(name="adam", learning_rate=1e-3),
            n_minibatches_per_epoch=2,
            verbose=False,
        )

    if case_name == "olg_analytic_6":
        return TrainConfig(
            model="olg_analytic_6",
            fp64=True,
            episodes=2,
            batch_size=8,
            episode_length=4,
            expectation_type="quadrature",
            n_quadrature_points=2,
            seed=2,
            network=NetworkConfig(hidden_sizes=(16,)),
            optimizer=OptimizerConfig(name="adam", learning_rate=1e-3),
            n_minibatches_per_epoch=2,
            verbose=False,
        )

    if case_name == "disaster_unblocked_bkpin":
        # This retained top-level recipe belongs to the tree being measured,
        # not the invoking tree's configs/experiments/ or installed package.
        cfg_path = tree_root / "configs" / "disaster_unblocked_bkpin.yaml"
        cfg = TrainConfig.from_yaml(str(cfg_path))
        return cfg.model_copy(
            update={
                "episodes": 2,
                "batch_size": 8,
                "episode_length": 4,
                "mc_samples": 2,
                "seed": 3,
                "fp64": True,
                "warm_start": False,
                "expectation_type": "monomial",
                "curriculum_episodes": 2,
                "ss_reset_frac": 0.25,
                "n_minibatches_per_epoch": 1,
                "checkpoint_dir": None,
                "tensorboard_dir": None,
                "verbose": False,
                "network": cfg.network.model_copy(update={"hidden_sizes": (16,)}),
                "optimizer": cfg.optimizer.model_copy(update={"lr_warmup": 1}),
            }
        )

    if case_name == "coverage":
        return TrainConfig(
            model="brock_mirman",
            fp64=True,
            episodes=2,
            batch_size=8,
            episode_length=4,
            mc_samples=2,
            seed=4,
            network=NetworkConfig(hidden_sizes=(16,)),
            optimizer=OptimizerConfig(name="adam", learning_rate=1e-3),
            n_minibatches_per_epoch=1,
            coverage=CoverageConfig(
                enabled=True,
                rho_base=1.0,
                rho_stress=0.5,
                rho_local=0.25,
                n_stress=8,
                n_local=8,
                rollout_horizon=2,
                local_sigma=0.02,
                stress_ranges={"k": (0.2, 0.6), "z": (-0.15, -0.05)},
                repair_ranges={"k": (0.05, 5.0), "z": (-0.5, 0.5)},
            ),
            verbose=False,
        )

    if case_name == "composite_return":
        return TrainConfig(
            model="brock_mirman",
            fp64=True,
            episodes=2,
            batch_size=8,
            episode_length=4,
            expectation_type="quadrature",
            n_quadrature_points=3,
            seed=5,
            loss_type="composite",
            composite_loss=CompositeLossConfig(
                anchor_weight=0.1,
                jac_weight=0.01,
                return_weight=0.1,
                return_horizon=10,
            ),
            network=NetworkConfig(hidden_sizes=(16,)),
            optimizer=OptimizerConfig(name="adam", learning_rate=1e-3),
            n_minibatches_per_epoch=1,
            verbose=False,
        )

    if case_name == "p_disaster":
        return TrainConfig(
            model="disaster",
            fp64=True,
            constants={"p_disaster": 0.02, "theta_disaster": 0.05},
            episodes=2,
            batch_size=8,
            episode_length=4,
            mc_samples=2,
            expectation_type="mc",
            seed=6,
            warm_start=False,
            ss_reset_frac=0.0,
            ss_reset_mode="relative",
            network=NetworkConfig(type="mlp", hidden_sizes=(16,)),
            optimizer=OptimizerConfig(name="adam", learning_rate=1e-4),
            n_minibatches_per_epoch=1,
            verbose=False,
        )

    if case_name == "replay":
        return TrainConfig(
            model="brock_mirman",
            fp64=True,
            episodes=3,
            batch_size=8,
            episode_length=4,
            mc_samples=2,
            seed=7,
            replay_buffer=ReplayBufferConfig(
                enabled=True,
                capacity=64,
                min_fill_frac=0.25,
                mix_ratio=0.5,
            ),
            network=NetworkConfig(hidden_sizes=(16,)),
            optimizer=OptimizerConfig(name="adam", learning_rate=1e-3),
            n_minibatches_per_epoch=2,
            verbose=False,
        )

    if case_name == "moment_matching":
        assert moment_dir is not None
        return TrainConfig(
            model="brock_mirman",
            fp64=True,
            episodes=2,
            batch_size=8,
            episode_length=4,
            mc_samples=2,
            seed=8,
            moment_matching=MomentMatchingConfig(
                enabled=True,
                weight=0.1,
                dynare_dir=str(moment_dir),
            ),
            network=NetworkConfig(hidden_sizes=(16,)),
            optimizer=OptimizerConfig(name="adam", learning_rate=1e-3),
            n_minibatches_per_epoch=1,
            verbose=False,
        )

    if case_name == "pcgrad":
        return TrainConfig(
            model="bm_labor",
            fp64=True,
            episodes=2,
            batch_size=8,
            episode_length=4,
            mc_samples=2,
            seed=9,
            gradient_surgery="pcgrad",
            network=NetworkConfig(hidden_sizes=(16,)),
            optimizer=OptimizerConfig(name="adam", learning_rate=1e-3),
            n_minibatches_per_epoch=1,
            verbose=False,
        )

    raise ValueError(f"Unknown case {case_name!r}. Valid: {list(ALL_CASES)}")


def _run_worker(tree_root: Path, cases: Sequence[str], out_path: Path) -> int:
    src_dir = (tree_root / "src").resolve()
    if not (src_dir / "deqn_jax").is_dir():
        raise FileNotFoundError(f"No src/deqn_jax directory under {tree_root}")

    # Guarantee imports resolve from this exact source tree, ahead of any
    # editable install sitting in site-packages.
    sys.path.insert(0, str(src_dir))

    import equinox as eqx
    import jax

    jax.config.update("jax_enable_x64", True)

    import deqn_jax
    from deqn_jax.training.trainer import train_from_config

    loaded_pkg = Path(deqn_jax.__file__).resolve()
    try:
        loaded_pkg.relative_to(src_dir)
    except ValueError as err:
        raise RuntimeError(
            f"Import isolation failed: expected deqn_jax under {src_dir}, "
            f"got {loaded_pkg}"
        ) from err

    payload: Dict[str, np.ndarray] = {
        "__platform__": np.asarray(_platform_key()),
        "__pkg_file__": np.asarray(str(loaded_pkg)),
        "__cases__": np.asarray(list(cases)),
    }

    with tempfile.TemporaryDirectory(prefix="deqn_compare_moments_") as mdir:
        moment_dir = Path(mdir)
        (moment_dir / "dynare_moments.csv").write_text(
            "variable,mean,std\nsav_rate,0.3564,0.01\n"
        )
        for case_name in cases:
            t0 = time.perf_counter()
            cfg = _build_case_config(case_name, tree_root, moment_dir=moment_dir)
            params, history = train_from_config(cfg)
            elapsed = time.perf_counter() - t0

            losses = np.asarray(history["loss"], dtype=np.float64)
            leaves = [
                np.ascontiguousarray(np.asarray(leaf))
                for leaf in jax.tree.leaves(eqx.filter(params, eqx.is_array))
            ]

            payload[f"{case_name}__losses"] = losses
            payload[f"{case_name}__loss_hash"] = np.asarray(_array_hash(losses))
            payload[f"{case_name}__param_hash"] = np.asarray(_leaf_hash(leaves))
            payload[f"{case_name}__n_leaves"] = np.asarray(len(leaves), dtype=np.int64)
            payload[f"{case_name}__elapsed_s"] = np.asarray(elapsed, dtype=np.float64)
            for i, leaf in enumerate(leaves):
                payload[f"{case_name}__leaf_{i}"] = leaf

    np.savez(out_path, **payload)
    return 0


def _invoke_worker(
    python_exe: str,
    tree_root: Path,
    cases: Sequence[str],
    out_path: Path,
) -> None:
    src_dir = (tree_root / "src").resolve()
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing}" if existing else str(src_dir)
    env["JAX_PLATFORMS"] = "cpu"
    env["JAX_ENABLE_X64"] = "1"

    cmd = [
        python_exe,
        str(Path(__file__).resolve()),
        "--_worker",
        str(tree_root.resolve()),
        "--_out",
        str(out_path),
        "--_cases",
        ",".join(cases),
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(tree_root.resolve()),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Worker failed for tree {tree_root} (exit {proc.returncode}).\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def _compare_case(
    case_name: str,
    data_a,
    data_b,
    mode: str,
    loss_tol: float,
    param_tol: float,
) -> Dict[str, object]:
    losses_a = np.asarray(data_a[f"{case_name}__losses"], dtype=np.float64)
    losses_b = np.asarray(data_b[f"{case_name}__losses"], dtype=np.float64)
    loss_hash_a = str(data_a[f"{case_name}__loss_hash"])
    loss_hash_b = str(data_b[f"{case_name}__loss_hash"])
    param_hash_a = str(data_a[f"{case_name}__param_hash"])
    param_hash_b = str(data_b[f"{case_name}__param_hash"])
    n_leaves_a = int(data_a[f"{case_name}__n_leaves"])
    n_leaves_b = int(data_b[f"{case_name}__n_leaves"])
    time_a = float(data_a[f"{case_name}__elapsed_s"])
    time_b = float(data_b[f"{case_name}__elapsed_s"])

    reasons: List[str] = []
    if losses_a.size == 0 or losses_b.size == 0:
        reasons.append("empty loss history")
    if not (np.all(np.isfinite(losses_a)) and np.all(np.isfinite(losses_b))):
        reasons.append("non-finite loss")

    if losses_a.shape != losses_b.shape:
        max_loss_diff = float("inf")
        reasons.append(f"loss length mismatch ({losses_a.shape} vs {losses_b.shape})")
    else:
        # Relative: the disaster loss is ~1e-6, so an absolute 1e-12 would be loose
        scale = np.maximum(np.abs(losses_a), np.abs(losses_b))
        gap = np.abs(losses_a - losses_b)
        max_loss_diff = float(np.max(np.where(gap == 0.0, 0.0, gap / scale)))

    loss_bit_equal = (
        loss_hash_a == loss_hash_b
        and losses_a.shape == losses_b.shape
        and bool(np.array_equal(losses_a, losses_b))
    )

    if n_leaves_a != n_leaves_b:
        max_param_diff = float("inf")
        reasons.append(f"leaf count mismatch ({n_leaves_a} vs {n_leaves_b})")
    else:
        max_param_diff = 0.0
        for i in range(n_leaves_a):
            la = np.asarray(data_a[f"{case_name}__leaf_{i}"])
            lb = np.asarray(data_b[f"{case_name}__leaf_{i}"])
            if la.shape != lb.shape or la.dtype != lb.dtype:
                max_param_diff = float("inf")
                reasons.append(
                    f"leaf {i} shape/dtype mismatch "
                    f"({la.shape}/{la.dtype} vs {lb.shape}/{lb.dtype})"
                )
                break
            if not (np.all(np.isfinite(la)) and np.all(np.isfinite(lb))):
                max_param_diff = float("inf")
                reasons.append(f"leaf {i} non-finite")
                break
            diff = float(np.max(np.abs(la - lb))) if la.size else 0.0
            if diff > max_param_diff:
                max_param_diff = diff

    param_bit_equal = param_hash_a == param_hash_b
    bit_equal = loss_bit_equal and param_bit_equal and not reasons

    if mode == "bit":
        if not loss_bit_equal:
            reasons.append(f"loss bit mismatch (max rel dLoss={max_loss_diff:.3e})")
        if not param_bit_equal:
            reasons.append(f"param hash mismatch (max|dParam|={max_param_diff:.3e})")
        passed = bit_equal
    else:
        if max_loss_diff > loss_tol:
            reasons.append(f"max rel dLoss={max_loss_diff:.3e} > {loss_tol:.1e}")
        if max_param_diff > param_tol:
            reasons.append(f"max|dParam|={max_param_diff:.3e} > {param_tol:.1e}")
        passed = not reasons

    return {
        "case": case_name,
        "passed": passed,
        "bit_equal": bit_equal,
        "loss_bit_equal": loss_bit_equal,
        "param_bit_equal": param_bit_equal,
        "max_loss_diff": max_loss_diff,
        "max_param_diff": max_param_diff,
        "final_loss_a": float(losses_a[-1]) if losses_a.size else float("nan"),
        "final_loss_b": float(losses_b[-1]) if losses_b.size else float("nan"),
        "param_hash_a": param_hash_a,
        "param_hash_b": param_hash_b,
        "elapsed_a_s": time_a,
        "elapsed_b_s": time_b,
        "reasons": reasons,
    }


def _parse_cases(raw: str | None) -> List[str]:
    if not raw:
        return list(ALL_CASES)
    chosen = [c.strip() for c in raw.split(",") if c.strip()]
    unknown = [c for c in chosen if c not in ALL_CASES]
    if unknown:
        raise SystemExit(f"Unknown case(s): {unknown}. Valid: {list(ALL_CASES)}")
    return chosen


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare short fp64 CPU training runs across two deqn-jax trees."
    )
    parser.add_argument("tree_a", nargs="?", type=Path, help="First source tree root")
    parser.add_argument("tree_b", nargs="?", type=Path, help="Second source tree root")
    parser.add_argument(
        "--cases",
        type=str,
        default=None,
        help=f"Comma-separated subset of cases (default: all {len(ALL_CASES)})",
    )
    parser.add_argument(
        "--mode",
        choices=("bit", "tol"),
        default="bit",
        help="Comparison gate: 'bit' (exact bit-for-bit, default) or 'tol'",
    )
    parser.add_argument(
        "--loss-tol",
        type=float,
        default=1e-12,
        help="Max relative loss diff allowed in --mode tol (default: 1e-12)",
    )
    parser.add_argument(
        "--param-tol",
        type=float,
        default=1e-12,
        help="Max abs param leaf diff allowed in --mode tol (default: 1e-12)",
    )
    parser.add_argument(
        "--python",
        type=str,
        default=sys.executable,
        help="Python executable for the isolated tree workers (default: current)",
    )
    parser.add_argument(
        "--json",
        dest="json_path",
        type=Path,
        default=None,
        help="Optional path to write the full comparison JSON report",
    )
    parser.add_argument(
        "--list-cases",
        action="store_true",
        help="Print available case names and exit",
    )
    # Internal single-tree worker flags (keeps the tool self-contained in one file).
    parser.add_argument("--_worker", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_out", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_cases", type=str, default=None, help=argparse.SUPPRESS)

    args = parser.parse_args(argv)

    if args._worker is not None:
        assert args._out is not None
        return _run_worker(args._worker, _parse_cases(args._cases), args._out)

    if args.list_cases:
        for name in ALL_CASES:
            print(name)
        return 0

    if args.tree_a is None or args.tree_b is None:
        parser.error("tree_a and tree_b are required (or pass --list-cases)")

    tree_a = args.tree_a.resolve()
    tree_b = args.tree_b.resolve()
    cases = _parse_cases(args.cases)

    t_total = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="deqn_compare_trees_") as tmp_dir:
        out_a = Path(tmp_dir) / "tree_a.npz"
        out_b = Path(tmp_dir) / "tree_b.npz"

        # Strictly sequential: one worker process at a time.
        _invoke_worker(args.python, tree_a, cases, out_a)
        _invoke_worker(args.python, tree_b, cases, out_b)

        data_a = np.load(out_a, allow_pickle=False)
        data_b = np.load(out_b, allow_pickle=False)
        plat_a = str(data_a["__platform__"])
        plat_b = str(data_b["__platform__"])
        pkg_a = str(data_a["__pkg_file__"])
        pkg_b = str(data_b["__pkg_file__"])

        results = [
            _compare_case(
                name,
                data_a,
                data_b,
                mode=args.mode,
                loss_tol=args.loss_tol,
                param_tol=args.param_tol,
            )
            for name in cases
        ]

    total_s = time.perf_counter() - t_total

    print(f"Tree A:   {tree_a} ({pkg_a})")
    print(f"Tree B:   {tree_b} ({pkg_b})")
    print(f"Platform: A={plat_a} | B={plat_b}")
    if args.mode == "bit":
        print("Gate:     bit-for-bit (exact loss + SHA-256 param hash)")
    else:
        print(
            f"Gate:     tolerance (loss_tol={args.loss_tol:.1e}, "
            f"param_tol={args.param_tol:.1e})"
        )
    print()

    hdr = (
        f"{'case':26s} {'status':6s} {'bit':5s} {'rel dLoss':>11s} "
        f"{'max|dParam|':>11s} {'hash_a':12s} {'hash_b':12s} {'time(s)':>11s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        bit_str = "yes" if r["bit_equal"] else "no"
        t_str = f"{r['elapsed_a_s']:.1f}/{r['elapsed_b_s']:.1f}"
        print(
            f"{r['case']:26s} {status:6s} {bit_str:5s} "
            f"{r['max_loss_diff']:11.3e} {r['max_param_diff']:11.3e} "
            f"{r['param_hash_a'][:12]:12s} {r['param_hash_b'][:12]:12s} {t_str:>11s}"
        )
        if r["reasons"]:
            print(f"  -> {'; '.join(r['reasons'])}")

    n_pass = sum(1 for r in results if r["passed"])
    print(f"\nSummary: {n_pass}/{len(results)} passed in {total_s:.1f}s")

    if args.json_path is not None:
        report = {
            "tree_a": str(tree_a),
            "tree_b": str(tree_b),
            "pkg_a": pkg_a,
            "pkg_b": pkg_b,
            "platform_a": plat_a,
            "platform_b": plat_b,
            "mode": args.mode,
            "loss_tol": args.loss_tol,
            "param_tol": args.param_tol,
            "total_elapsed_s": total_s,
            "all_passed": n_pass == len(results),
            "results": results,
        }
        args.json_path.write_text(json.dumps(report, indent=2) + "\n")

    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
