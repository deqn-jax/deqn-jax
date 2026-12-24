"""Disaster certification sweep — NGC-container launcher (GPU).

The arms below x 3 seeds, as a python launcher for
scripts/dgx/run_sweep_in_container.sh (in-process, no uv/console scripts
needed inside the container):

  LAUNCHER=scripts/dgx/cert_sweep_container.py ./scripts/dgx/run_sweep_in_container.sh

Arm names given as arguments restrict the sweep to those arms:

  LAUNCHER=... ./scripts/dgx/run_sweep_in_container.sh disaster disaster_gated_pcgrad_bkpin

Resumable: a tag is skipped iff its DONE marker exists (checkpoint_best.eqx
alone is not enough — fallback saves write it mid-run).
"""

import argparse
from pathlib import Path

from deqn_jax.config import TrainConfig
from deqn_jax.config.paths import config_path
from deqn_jax.training.trainer import train_from_config

ARMS = [
    "disaster",
    "disaster_gated",
    "disaster_elbcov",
    "disaster_gated_elbcov",
    "disaster_gated_drift",
    "disaster_gated_rsob",
    "disaster_gated_drift_rsob",
    "disaster_gated_rsob25",  # escalation: rsob as leading term (w=25, 8 dirs)
    "disaster_gated_pcgrad",  # spec-let 6: per-equation conflict surgery
    "disaster_gated_pcgrad_wide",  # exit 1: capacity 128->256 under surgery
    "disaster_gated_pcgrad_bkpin",  # exit 3: BK selection by construction
    "disaster_gated_elbcov_pathseed",  # EWM audit: paper's path-seeded stress measure
]
SEEDS = [0, 1, 2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "arms", nargs="*", help="Arm names from configs/ or configs/experiments/"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Resolve arms without training"
    )
    args = parser.parse_args()
    arms = args.arms or ARMS
    # Resolve every arm before starting any run: a typo must not launch a partial sweep.
    paths = [(arm, config_path(arm)) for arm in arms]
    if args.dry_run:
        for arm, path in paths:
            print(f"{arm}: {path}")
        return
    for arm, path in paths:
        for seed in SEEDS:
            tag = f"{arm}_s{seed}"
            outdir = Path("runs/disaster_cert") / tag
            if (outdir / "DONE").exists():
                print(f"=== {tag} already done, skipping ===", flush=True)
                continue
            print(f"=== {tag} start ===", flush=True)
            cfg = TrainConfig.from_yaml(path).with_overrides(
                {
                    "seed": seed,
                    "checkpoint_dir": str(outdir),
                    "checkpoint_every": 1000,
                    "tensorboard_dir": f"runs/disaster_cert/{tag}_tb",
                    "verbose": True,
                }
            )
            train_from_config(cfg)
            (outdir / "DONE").write_text("ok\n")
            print(f"=== {tag} done ===", flush=True)
    print("CERT SWEEP COMPLETE", flush=True)


if __name__ == "__main__":
    main()
