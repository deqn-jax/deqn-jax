"""Does a policy return to the steady state, and does it know when it does not?

Three tables per checkpoint, against the first-order rule:
  1. without shocks, the share of starting points that return, by distance;
  2. with shocks, how many paths leave (RMS distance above --limit) and when;
  3. residual RMS along the leaving paths, by distance.
A policy that leaves while its residual stays small has learned an explosive
solution: the equations hold along the path, but the path does not come back.

    JAX_ENABLE_X64=1 uv run python scripts/cert/escape_probe.py \
        runs/pairs/bounded_s5/checkpoint_003000.eqx runs/pairs/bounded_s6/checkpoint_003000.eqx
"""

import argparse

import jax
import jax.numpy as jnp
import numpy as np

from deqn_jax.networks.common import _apply_hard_clip
from deqn_jax.training.checkpointing import load_policy_from_checkpoint
from deqn_jax.training.episode import run_episode
from deqn_jax.training.linearize import ergodic_state_std, linearize_model
from deqn_jax.training.loss import build_quadrature, expected_residuals

STRETCH = (0.1, 0.25, 0.5, 1.0, 2.0)
BINS = (0, 0.5, 1, 1.5, 2, 3, 4, 6, 10, 20)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--limit", type=float, default=4.0)
    parser.add_argument("--paths", type=int, default=512)
    parser.add_argument("--quarters", type=int, default=600)
    args = parser.parse_args()
    if not jax.config.jax_enable_x64:  # pyright: ignore[reportAttributeAccessIssue]
        parser.error("set JAX_ENABLE_X64=1")

    rules = {}
    for path in args.checkpoints:
        rules[path], model = load_policy_from_checkpoint(path)
    ss, policy_ss = model.steady_state_fn(model.constants)
    P, _ = linearize_model(model, verbose=False)
    std = ergodic_state_std(model)
    rules["first order"] = lambda s: _apply_hard_clip(
        policy_ss + (s - ss) @ P.T, model.policy_lower, model.policy_upper
    )
    quad = build_quadrature("quadrature", model.n_shocks, 3)
    assert quad is not None
    nodes, weights = map(jnp.asarray, quad)

    def distance(states):
        return np.asarray(jnp.sqrt(jnp.mean(((states - ss) / std) ** 2, -1)))

    def residual_rms(rule, states):
        chunks = [
            expected_residuals(
                model, rule, states[i : i + 256], quad_nodes=nodes, quad_weights=weights
            )
            for i in range(0, len(states), 256)
        ]
        squares = [np.asarray(v) ** 2 for chunk in chunks for v in chunk.values()]
        return float(np.sqrt(np.concatenate(squares).mean()))

    def simulate(rule, start, quarters, key, shock_scale=1.0):
        return run_episode(
            model, rule, start, jax.random.PRNGKey(key), quarters, shock_scale
        )

    center = jnp.broadcast_to(ss, (args.paths, model.n_states))
    ergodic = simulate(rules["first order"], center[:64], 600, 5)[0][200::50]
    ergodic = ergodic.reshape(-1, model.n_states)
    rng = np.random.default_rng(0)

    for name, rule in rules.items():
        print(f"\n== {name}")
        shares = []
        for stretch in STRETCH:
            start = ss + stretch * (ergodic - ss)
            end = simulate(rule, start, args.quarters, 0, shock_scale=0.0)[1]
            shares.append(f"x{stretch}: {np.mean(distance(end) < 0.5):.2f}")
        print("returns without shocks, ergodic starts stretched by", ", ".join(shares))

        paths = simulate(rule, center, args.quarters, 3)[0]
        dist = distance(paths)
        left = (dist > args.limit).any(0)
        first = (dist > args.limit).argmax(0)
        when = f", median quarter {np.median(first[left]):.0f}" if left.any() else ""
        print(f"with shocks: {left.sum()}/{args.paths} paths leave{when}")
        if not left.any():
            continue

        # Each leaving path up to 30 quarters past the exit.
        leaving = left & (np.arange(len(dist))[:, None] <= first + 30)
        for low, high in zip(BINS, BINS[1:]):
            t, j = np.nonzero(leaving & (dist >= low) & (dist < high))
            if len(t) < 20:
                continue
            pick = rng.choice(len(t), min(1024, len(t)), replace=False)
            states = paths[t[pick], j[pick]]
            print(
                f"  distance {low}-{high} ({len(t)} states):",
                ", ".join(
                    f"{n} {residual_rms(r, states):.1e}" for n, r in rules.items()
                ),
            )


if __name__ == "__main__":
    main()
