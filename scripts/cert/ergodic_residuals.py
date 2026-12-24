"""Matched-shock disaster residual certificate (graph @aleph/deqn, node #84).

Conditional magnitudes are sqrt(per-state MSE) from compute_loss, not
single-shock errors or E[|r|]. No loss weights, barriers or auxiliary terms
enter the tables. Pooled RMS gives every equation and source path equal weight;
its units are the model's native residual units (mixed across equations).
Correction distances instead use fractions of each policy's SS level.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
import shlex
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from deqn_jax.evaluate.simulate import eval_rollout
from deqn_jax.networks.common import _apply_hard_clip
from deqn_jax.training.checkpointing import load_policy_from_checkpoint
from deqn_jax.training.linearize import linearize_model
from deqn_jax.training.loss import compute_loss, gauss_hermite_nd


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expected_magnitudes(model, policy, points, batch_size, shock_scale=1.0):
    """Call the package expectation on singleton batches; retain each state."""
    nodes, weights = map(jnp.asarray, gauss_hermite_nd(points, model.n_shocks))
    names = model.equation_names

    @jax.jit
    def evaluate(states):
        def one(state):
            _, losses = compute_loss(
                model,
                policy,
                state[None, :],
                jax.random.PRNGKey(0),
                quad_nodes=nodes,
                quad_weights=weights,
                shock_scale=shock_scale,
            )
            return jnp.sqrt(jnp.stack([losses[n] for n in names]))

        return jax.vmap(one)(states)

    def batched(states):
        if len(states) == 0:
            return np.empty((0, len(names)))
        result = []
        for start in range(0, len(states), batch_size):
            batch = np.asarray(states[start : start + batch_size])
            n = len(batch)
            batch = np.pad(batch, ((0, batch_size - n), (0, 0)), mode="edge")
            result.append(np.asarray(evaluate(jnp.asarray(batch)))[:n])
        result = np.concatenate(result)
        if not np.isfinite(result).all():
            raise ValueError(
                "Non-finite conditional residual: refusing a success table"
            )
        return result

    return batched


def summarize(values, names):
    if not len(values):
        return None
    return {
        "n_states": len(values),
        "rms": float(np.sqrt(np.mean(values**2))),
        "per_equation": {
            name: {
                "mse": float(np.mean(values[:, i] ** 2)),
                "rms": float(np.sqrt(np.mean(values[:, i] ** 2))),
                "mean_abs": float(np.mean(values[:, i])),
                "max_abs": float(np.max(values[:, i])),
            }
            for i, name in enumerate(names)
        },
        "median_max_equation": float(np.median(np.max(values, axis=1))),
        "max_abs": float(np.max(values)),
    }


def comparison(network, bk, names):
    a, b = summarize(network, names), summarize(bk, names)
    ae, be = a["per_equation"], b["per_equation"]
    return {
        "network": a,
        "bk": b,
        "ratio_network_bk": a["rms"] / b["rms"],
        "equations_won": sum(ae[n]["mse"] < be[n]["mse"] for n in names),
        "equation_mse_difference": {n: ae[n]["mse"] - be[n]["mse"] for n in names},
    }


def simulate(model, policy, seed, length):
    """The package rollout owns shock draws, state clips, and PRNG ordering."""
    ss, _ = model.steady_state_fn(model.constants)

    @jax.jit
    def step(state, shock, disaster):
        p = policy(state)
        kwargs = {} if disaster is None else {"d_disaster": disaster}
        nxt = model.step_fn(state, p, shock, model.constants, **kwargs)
        rate = model.definitions_fn(state, p, model.constants)["R"]
        return nxt, state[0], p[0], rate[0], shock[0]

    records = []

    def record(_t, outputs):
        records.append(tuple(np.asarray(x) for x in outputs[1:]))
        return False

    eval_rollout(
        model, jnp.asarray(ss)[None, :], jax.random.PRNGKey(seed), length, step, record
    )
    states, policies, rates, shocks = map(np.stack, zip(*records))
    if not all(np.isfinite(a).all() for a in (states, policies, rates, shocks)):
        raise ValueError("Non-finite simulated path")
    return dict(states=states, policies=policies, rates=rates, shocks=shocks)


def runs(mask):
    """Half-open runs, including left/right censored runs."""
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def episodes(path, burn, args, i_index, i_ss, residual, names):
    investment, rate = path["policies"][:, i_index], path["rates"]
    low_i, low_r = investment <= args.low_i, rate <= args.low_rate
    low = low_i & low_r
    recovered = (investment >= 0.9 * i_ss) & (rate > args.low_rate + 0.001)
    out = []
    for start, end in runs(low):
        recovery = next(
            (t for t in range(end, len(low) - 4) if recovered[t : t + 5].all()), None
        )
        out.append(
            {
                "start_quarter": int(start),
                "end_exclusive": int(end),
                "duration": int(end - start),
                "left_censored": bool(start == 0),
                "right_censored": bool(end == len(low)),
                "recovery_quarter": recovery,
                "min_i": float(investment[start:end].min()),
                "min_R": float(rate[start:end].min()),
                "residuals_gh3": summarize(residual(path["states"][start:end]), names),
            }
        )
    exposure = len(low) - burn
    return {
        "events": out,
        "post_burn_quarters": exposure,
        "post_burn_low_quarters": int(low[burn:].sum()),
        "post_burn_i_only_quarters": int(low_i[burn:].sum()),
        "post_burn_rate_only_quarters": int(low_r[burn:].sum()),
        "post_burn_entries": sum(burn <= e["start_quarter"] < len(low) for e in out),
        "entries_per_1000": 1000
        * sum(e["start_quarter"] >= burn for e in out)
        / exposure,
        "in_episode_at_burn": bool(low[burn]),
    }


def direction_stats(corrections, labels, threshold):
    rows = []
    for a, b in itertools.combinations(range(len(labels)), 2):
        x, y = corrections[a], corrections[b]
        nx, ny = np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1)
        mask = (nx / np.sqrt(x.shape[1]) > threshold) & (
            ny / np.sqrt(x.shape[1]) > threshold
        )
        x, y, nx, ny = x[mask], y[mask], nx[mask], ny[mask]
        row = {"a": labels[a], "b": labels[b], "n": len(x), "n_total": len(mask)}
        if len(x):
            row.update(
                cosine=float(np.sum(x * y) / np.sqrt(np.sum(x * x) * np.sum(y * y))),
                median_state_cosine=float(np.median(np.sum(x * y, axis=1) / (nx * ny))),
                median_distance=float(
                    np.median(np.sqrt(np.mean((x - y) ** 2, axis=1)))
                ),
                median_correction_a=float(np.median(nx / np.sqrt(x.shape[1]))),
                median_correction_b=float(np.median(ny / np.sqrt(x.shape[1]))),
            )
        rows.append(row)
    return rows


def print_tables(result):
    rows = result["comparisons"]
    print(
        "\n| checkpoint | quarters | states | network RMS | BK RMS | ratio N/B median [min,max] | wins / 11 |"
    )
    print("|---|---:|---|---:|---:|---|---|")
    for label, length, source in itertools.product(
        result["labels"][1:], result["lengths"], ("bk", "network", "pooled", "own")
    ):
        group = [
            r
            for r in rows
            if (r["checkpoint"], r["length"], r["source"]) == (label, length, source)
        ]
        rat = [r["ratio_network_bk"] for r in group]
        wins = [r["equations_won"] for r in group]
        print(
            f"| {label} | {length} | {source} | {np.median([r['network']['rms'] for r in group]):.4e} | {np.median([r['bk']['rms'] for r in group]):.4e} | {np.median(rat):.3f} [{min(rat):.3f},{max(rat):.3f}] | {min(wins)}–{max(wins)} |"
        )
    print(
        "\n| checkpoint | equation | pooled long-path network RMS | BK RMS | N-B MSE |"
    )
    print("|---|---|---:|---:|---:|")
    for row in result["equation_totals"]:
        for name, val in row["network"]["per_equation"].items():
            bk = row["bk"]["per_equation"][name]
            print(
                f"| {row['checkpoint']} | {name} | {val['rms']:.4e} | {bk['rms']:.4e} | {val['mse'] - bk['mse']:+.4e} |"
            )
    print("\n| checkpoint | GH5/GH3 RMS median [min,max] | RMS change / N-B gap max |")
    print("|---|---|---:|")
    for label in result["labels"][1:]:
        group = [r for r in result["quadrature"] if r["checkpoint"] == label]
        ratios = [
            r["gh5"][p]["rms"] / r["gh3"][p]["rms"]
            for r in group
            for p in ("network", "bk")
        ]
        errors = [r["max_rms_change_over_gap"] for r in group]
        print(
            f"| {label} | {np.median(ratios):.6f} [{min(ratios):.6f},{max(ratios):.6f}] | {max(errors):.4e} |"
        )
    print(
        "\n| corrections | retained states | pooled cosine | median cosine | median distance (% SS RMS) |"
    )
    print("|---|---:|---:|---:|---:|")
    for r in result["directions_pooled"]:
        if r["n"]:
            print(
                f"| {r['a']} / {r['b']} | {r['n']} / {r['n_total']} | {r['cosine']:+.5f} | {r['median_state_cosine']:+.5f} | {100 * r['median_distance']:.4f} |"
            )
    print(
        "\n| policy | simulation seed | episodes / 1000 | low quarters | longest episode |"
    )
    print("|---|---:|---:|---:|---:|")
    for r in result["episodes"]:
        longest = max((e["duration"] for e in r["events"]), default=0)
        print(
            f"| {r['policy']} | {r['simulation_seed']} | {r['entries_per_1000']:.3f} | {r['post_burn_low_quarters']} | {longest} |"
        )
    print(
        "\n| policy | sim seed | episode [start,end) | duration | recovery | inside RMS | max residual |"
    )
    print("|---|---:|---|---:|---|---:|---:|")
    for r in result["episodes"]:
        if r["policy"] != "bk":
            for e in r["events"]:
                v = e["residuals_gh3"]
                print(
                    f"| {r['policy']} | {r['simulation_seed']} | [{e['start_quarter']},{e['end_exclusive']}) | {e['duration']} | {e['recovery_quarter']} | {v['rms']:.4e} | {v['max_abs']:.4e} |"
                )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoints", nargs="+", type=Path)
    ap.add_argument("--path-lengths", default="300,2000")
    ap.add_argument("--burn-in", type=int, default=200)
    ap.add_argument(
        "--seeds", default="0,1,2,3,4", help="simulation seeds, not training seeds"
    )
    ap.add_argument(
        "--long-path", type=int, default=10000, help="post-burn episode exposure"
    )
    ap.add_argument(
        "--quad-subsample",
        type=int,
        default=64,
        help="equally spaced states per source and length",
    )
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--low-i", type=float, default=0.42)
    ap.add_argument("--low-rate", type=float, default=1.001)
    ap.add_argument(
        "--correction-threshold",
        type=float,
        default=1e-4,
        help="RMS fraction of SS, both corrections must exceed it",
    )
    args = ap.parse_args()
    lengths = sorted(set(map(int, args.path_lengths.split(","))))
    seeds = list(map(int, args.seeds.split(",")))
    if (
        min(lengths) <= 0
        or args.burn_in < 0
        or args.long_path < max(lengths)
        or args.quad_subsample < 1
        or args.batch_size < 1
    ):
        ap.error(
            "positive lengths/batches required; long path must cover every path length"
        )
    if len(seeds) != len(set(seeds)) or len(args.checkpoints) < 2:
        ap.error(
            "provide distinct simulation seeds and at least two checkpoints (training seeds 0,1,... in order)"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if (args.output_dir / "ergodic_residuals.json").exists():
        ap.error("output exists: choose a fresh output directory")
    loaded = [load_policy_from_checkpoint(str(p)) for p in args.checkpoints]
    networks = [net for net, _ in loaded]
    model = loaded[0][1]
    if (
        model.name != "disaster"
        or model.n_shocks != 5
        or len(model.equation_names) != 11
    ):
        ap.error("this certificate requires disaster's 5 shocks and 11 equations")
    for _, other in loaded[1:]:
        if other.constants != model.constants or other.state_names != model.state_names:
            ap.error("checkpoint models/calibrations differ")
    ss, ss_policy = map(jnp.asarray, model.steady_state_fn(model.constants))
    P = jnp.asarray(linearize_model(model, verbose=False)[0])

    def bk(states):
        return _apply_hard_clip(
            ss_policy + (states - ss) @ P.T, model.policy_lower, model.policy_upper
        )

    # Verify the baseline is the network's actual level-space BK term.
    for net in networks:
        if not np.allclose(P, np.asarray(net.P), rtol=1e-10, atol=1e-12) or any(
            net.output_links
        ):
            raise ValueError("network does not share the exact additive BK rule")
    policies = [jax.jit(bk)] + [
        jax.jit(lambda states, net=net: net(states)) for net in networks
    ]
    labels = ["bk"] + [f"network_s{i}" for i in range(len(networks))]
    names = model.equation_names
    ev3 = [expected_magnitudes(model, p, 3, args.batch_size) for p in policies]
    ev5 = [expected_magnitudes(model, p, 5, min(4, args.batch_size)) for p in policies]
    c_index = model.policy_names.index("c")

    def perturbed(states):
        return _apply_hard_clip(
            bk(states).at[:, c_index].multiply(1.05),
            model.policy_lower,
            model.policy_upper,
        )

    deterministic = expected_magnitudes(model, policies[0], 3, 1, shock_scale=0)(
        np.asarray(ss)[None, :]
    )
    controls = {
        "bk_ss_zero_shocks": summarize(deterministic, names),
        "bk_ss_gh3": summarize(ev3[0](np.asarray(ss)[None, :]), names),
        "perturbed_ss_gh3": summarize(
            expected_magnitudes(model, perturbed, 3, 1)(np.asarray(ss)[None, :]), names
        ),
        "perturbation": "consumption increased by 5 percent at every state, then policy-clipped",
        "ss_note": "BK solves deterministic SS, not stochastic nonlinear expectations; step soft clipping also leaves a small deterministic floor",
    }
    controls["passed"] = bool(
        controls["bk_ss_zero_shocks"]["rms"] < 1e-4
        and controls["perturbed_ss_gh3"]["rms"] > 10 * controls["bk_ss_gh3"]["rms"]
    )
    print("CONTROLS", json.dumps(controls), flush=True)
    if not controls["passed"]:
        raise ValueError("Control failed")
    result = {
        "command": shlex.join(["uv", "run", "python", *sys.argv]),
        "environment": {
            "python": platform.python_version(),
            "jax": jax.__version__,
            "backend": jax.default_backend(),
            "x64": jax.config.x64_enabled,
        },
        "checkpoints": [
            {
                "path": str(p.resolve()),
                "sha256": sha256(p),
                "config_sha256": sha256(p.with_name("config.yaml")),
            }
            for p in args.checkpoints
        ],
        "script_sha256": sha256(__file__),
        "labels": labels,
        "lengths": lengths,
        "seeds": seeds,
        "settings": {
            k: str(v) if isinstance(v, Path) else v
            for k, v in vars(args).items()
            if k != "checkpoints"
        },
        "units": {
            "residual": "native equation units; RMS=sqrt(mean_states,equations E[r|s]^2), no auxiliary penalties",
            "correction": "(policy-BK)/abs(SS policy), equal weight per policy coordinate and source path",
            "pooled": "equal numbers of BK-path and this network-path states; own compares different state distributions",
            "quadrature": "GH3=243 and GH5=3125 standard-normal nodes; disaster mixture handled by package loss",
            "episodes": "i<=low_i AND R<=low_rate; quarters zero-based from SS before burn; recovery=5 consecutive quarters i>=90% SS and R>low_rate+0.001",
        },
        "controls": controls,
        "comparisons": [],
        "quadrature": [],
        "episodes": [],
        "directions": [],
    }
    arrays, pooled_corrections = {}, []
    total_net, total_bk = [[] for _ in networks], [[] for _ in networks]
    n = max(lengths)
    i_index = model.policy_names.index("i")
    for seed in seeds:
        print(
            f"Simulation seed {seed}: {args.long_path} quarters + burn {args.burn_in}",
            flush=True,
        )
        paths = [
            simulate(model, p, seed, args.long_path + args.burn_in) for p in policies
        ]
        for path in paths[1:]:
            np.testing.assert_array_equal(paths[0]["shocks"], path["shocks"])
        states = [p["states"][args.burn_in : args.burn_in + n] for p in paths]
        # Cache each required policy/source pairing once for both horizons.
        errors = {(0, s): ev3[0](x) for s, x in enumerate(states)}
        for k in range(1, len(policies)):
            for s in (0, k):
                errors[k, s] = ev3[k](states[s])
        for k in range(1, len(policies)):
            total_net[k - 1].append(np.concatenate([errors[k, 0], errors[k, k]]))
            total_bk[k - 1].append(np.concatenate([errors[0, 0], errors[0, k]]))
            for length in lengths:
                variants = {
                    "bk": (errors[k, 0][:length], errors[0, 0][:length]),
                    "network": (errors[k, k][:length], errors[0, k][:length]),
                    "pooled": (
                        np.concatenate([errors[k, 0][:length], errors[k, k][:length]]),
                        np.concatenate([errors[0, 0][:length], errors[0, k][:length]]),
                    ),
                    "own": (errors[k, k][:length], errors[0, 0][:length]),
                }
                for source, (a, b) in variants.items():
                    result["comparisons"].append(
                        dict(
                            checkpoint=labels[k],
                            simulation_seed=seed,
                            length=length,
                            source=source,
                            **comparison(a, b, names),
                        )
                    )
                idx = np.unique(
                    np.linspace(
                        0, length - 1, min(length, args.quad_subsample), dtype=int
                    )
                )
                for source, network_sources, bk_sources in (
                    ("bk", (0,), (0,)),
                    ("network", (k,), (k,)),
                    ("pooled", (0, k), (0, k)),
                    ("own", (k,), (0,)),
                ):
                    network_grid = np.concatenate(
                        [states[s][idx] for s in network_sources]
                    )
                    bk_grid = np.concatenate([states[s][idx] for s in bk_sources])
                    a3 = np.concatenate([errors[k, s][idx] for s in network_sources])
                    b3 = np.concatenate([errors[0, s][idx] for s in bk_sources])
                    a5, b5 = ev5[k](network_grid), ev5[0](bk_grid)
                    r3, r5 = comparison(a3, b3, names), comparison(a5, b5, names)
                    gap = abs(r5["bk"]["rms"] - r5["network"]["rms"])
                    result["quadrature"].append(
                        dict(
                            checkpoint=labels[k],
                            simulation_seed=seed,
                            length=length,
                            source=source,
                            indices=idx.tolist(),
                            gh3=r3,
                            gh5=r5,
                            max_abs_magnitude_change=float(
                                max(np.max(np.abs(a5 - a3)), np.max(np.abs(b5 - b3)))
                            ),
                            max_rms_change_over_gap=max(
                                abs(r5[p]["rms"] - r3[p]["rms"])
                                for p in ("network", "bk")
                            )
                            / max(gap, 1e-30),
                        )
                    )
        common = np.concatenate(states)
        base = np.asarray(policies[0](jnp.asarray(common)))
        corrections = np.stack(
            [
                (np.asarray(p(jnp.asarray(common))) - base)
                / np.abs(np.asarray(ss_policy))
                for p in policies[1:]
            ]
        )
        pooled_corrections.append(corrections)
        result["directions"].append(
            dict(
                simulation_seed=seed,
                rows=direction_stats(
                    corrections, labels[1:], args.correction_threshold
                ),
            )
        )
        for k, path in enumerate(paths):
            events = episodes(
                path,
                args.burn_in,
                args,
                i_index,
                float(ss_policy[i_index]),
                ev3[k],
                names,
            )
            result["episodes"].append(
                dict(policy=labels[k], simulation_seed=seed, **events)
            )
            for key, value in path.items():
                arrays[f"sim{seed}_{labels[k]}_{key}"] = value
        for (k, s), value in errors.items():
            arrays[f"sim{seed}_residual_gh3_policy{k}_source{s}"] = value
        print(
            f"Simulation seed {seed}: residuals, GH5 and episodes complete", flush=True
        )
    result["equation_totals"] = [
        dict(
            checkpoint=labels[k + 1],
            **comparison(
                np.concatenate(total_net[k]), np.concatenate(total_bk[k]), names
            ),
        )
        for k in range(len(networks))
    ]
    result["directions_pooled"] = direction_stats(
        np.concatenate(pooled_corrections, axis=1),
        labels[1:],
        args.correction_threshold,
    )
    result["episode_common_windows"] = []
    for row in result["episodes"]:
        if row["policy"] == "bk":
            continue
        seed = row["simulation_seed"]
        for event in row["events"]:
            start, end = event["start_quarter"], event["end_exclusive"]
            others = {}
            for label in labels:
                inv = arrays[f"sim{seed}_{label}_policies"][start:end, i_index]
                rate = arrays[f"sim{seed}_{label}_rates"][start:end]
                others[label] = dict(
                    low_quarters=int(
                        np.sum((inv <= args.low_i) & (rate <= args.low_rate))
                    ),
                    min_i=float(inv.min()),
                    min_R=float(rate.min()),
                )
            result["episode_common_windows"].append(
                dict(
                    policy=row["policy"],
                    simulation_seed=seed,
                    start=start,
                    end=end,
                    policies=others,
                )
            )
    np.savez_compressed(args.output_dir / "paths_and_residuals.npz", **arrays)
    result["raw_arrays"] = (
        "paths_and_residuals.npz (residual arrays start at burn-in; paths start at SS)"
    )
    with (args.output_dir / "ergodic_residuals.json").open("w") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print_tables(result)
    print(f"\nwrote {args.output_dir / 'ergodic_residuals.json'}", flush=True)


if __name__ == "__main__":
    main()
