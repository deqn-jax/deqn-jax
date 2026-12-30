"""Do trained policies stay near the steady state on long paths with fresh shocks?

For each checkpoint and shock key: 32 paths of 10,000 periods, disasters realized,
against the first-order rule on the same shocks. Distance is measured from the
stationary mean in RMS ergodic standard deviations. Error is the own-path residual RMS,
first order's = 1. States beyond --limit are scored separately and weighted by their
share of time: a plain subsample usually misses a rare excursion, whose error is large.

    JAX_ENABLE_X64=1 uv run python scripts/cert/long_paths.py \
        runs/risk8/s0/checkpoint_003000.eqx runs/risk8/s4/checkpoint_003000.eqx
"""

import argparse

import jax
import jax.numpy as jnp
import numpy as np

from deqn_jax.networks.common import _apply_hard_clip
from deqn_jax.training.checkpointing import load_policy_from_checkpoint
from deqn_jax.training.episode import RolloutBound, run_episode
from deqn_jax.training.linearize import ergodic_state_moments, linearize_model
from deqn_jax.training.loss import build_quadrature, expected_residuals

BURN_IN = 200
SAMPLE = 960
CHUNK = 160


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("checkpoints", nargs="+", help="runs of one calibration")
    parser.add_argument("--keys", default="1001,1002,1003,1004,777777")
    parser.add_argument("--paths", type=int, default=32)
    parser.add_argument("--periods", type=int, default=10_000)
    parser.add_argument("--limit", type=float, default=4.0)
    args = parser.parse_args()
    if not jax.config.jax_enable_x64:  # pyright: ignore[reportAttributeAccessIssue]
        parser.error("set JAX_ENABLE_X64=1")

    rules, constants = {}, None
    for path in args.checkpoints:
        rules[path], model = load_policy_from_checkpoint(path)
        if constants not in (None, model.constants):
            parser.error("the checkpoints have different calibrations")
        constants = model.constants
    ss, policy_ss = model.steady_state_fn(model.constants)
    P, _ = linearize_model(model, verbose=False)
    metric = RolloutBound(args.limit, *ergodic_state_moments(model))
    first_order = lambda s: _apply_hard_clip(
        policy_ss + (s - ss) @ P.T, model.policy_lower, model.policy_upper
    )
    quad = build_quadrature("quadrature", model.n_shocks, 3)
    assert quad is not None
    nodes, weights = map(jnp.asarray, quad)
    rng = np.random.default_rng(0)

    def score(rule):
        """Per key: distances [periods, paths] and (share, near, far) mean squares."""

        @jax.jit
        def squares(states):
            r = expected_residuals(
                model, rule, states, quad_nodes=nodes, quad_weights=weights
            )
            return jnp.mean(jnp.stack(list(r.values())) ** 2, axis=0)

        def mean_square(states):
            if len(states) == 0:
                return 0.0
            pick = rng.choice(len(states), SAMPLE, replace=len(states) < SAMPLE)
            parts = [
                squares(states[pick[i : i + CHUNK]]) for i in range(0, SAMPLE, CHUNK)
            ]
            return float(np.mean(parts))

        for key in map(int, args.keys.split(",")):
            start = jnp.broadcast_to(ss, (args.paths, model.n_states))
            paths = run_episode(
                model, rule, start, jax.random.PRNGKey(key), args.periods
            )[0]
            dist = np.asarray(jnp.sqrt(metric.mean_square(paths)))
            states = paths[BURN_IN:].reshape(-1, model.n_states)
            far = dist[BURN_IN:].reshape(-1) > args.limit
            near_sq, far_sq = mean_square(states[~far]), mean_square(states[far])
            share = far.mean()
            yield dist, share, np.sqrt((1 - share) * near_sq + share * far_sq), near_sq

    reference = [(total, near) for _, _, total, near in score(first_order)]
    for path, rule in rules.items():
        rows = list(score(rule))
        ratios = [total / ref for (_, _, total, _), (ref, _) in zip(rows, reference)]
        near = [np.sqrt(sq) / ref for (_, _, _, sq), (ref, _) in zip(rows, reference)]
        dist = np.concatenate([row[0] for row in rows], axis=1)
        print(
            f"{path}\n"
            f"  end beyond {args.limit:g}: {(dist[-1] > args.limit).sum()}/{dist.shape[1]}"
            f" | ever: {(dist > args.limit).any(0).sum()}"
            f" | beyond 6: {(dist > 6).any(0).sum()}"
            f" | largest {dist.max():.1f}"
            f" | share of time {np.mean([row[1] for row in rows]):.4%}\n"
            f"  error by key {', '.join(f'{r:.2f}' for r in ratios)}"
            f" | all keys {np.sqrt(np.mean(np.square(ratios))):.2f}"
            f" | within the limit {np.mean(near):.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
