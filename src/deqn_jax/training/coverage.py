"""Coverage-only residual pools; no learned continuation surrogate.

Scheidegger & Schaab, Equilibrium World Models (2026), arXiv:2606.23463.
"""

from __future__ import annotations

from typing import Callable, Optional

import jax
import jax.numpy as jnp
from jax import Array

from deqn_jax.training.episode import run_episode
from deqn_jax.types import ModelSpec


def sample_stress_seeds(
    key: Array,
    n: int,
    n_states: int,
    ss_state: Array,
    stress_idx: Array,
    lows: Array,
    highs: Array,
) -> Array:
    """Draw [n, states] box seeds: non-stressed coordinates stay at SS, not joint draws."""
    seeds = jnp.broadcast_to(ss_state, (n, n_states))
    u = jax.random.uniform(key, (n, stress_idx.shape[0]), minval=lows, maxval=highs)
    return seeds.at[:, stress_idx].set(u)


def sample_stress_seeds_from_path(
    key: Array,
    n: int,
    batch_states: Array,
    stress_idx: Array,
    lows: Array,
    highs: Array,
) -> Array:
    """Resample visited states, overriding only stress coordinates with uniform draws."""
    k_idx, k_u = jax.random.split(key)
    idx = jax.random.randint(k_idx, (n,), 0, batch_states.shape[0])
    seeds = batch_states[idx]
    u = jax.random.uniform(k_u, (n, stress_idx.shape[0]), minval=lows, maxval=highs)
    return jax.lax.stop_gradient(seeds.at[:, stress_idx].set(u))


def roll_states(
    model: ModelSpec,
    policy_fn: Callable[[Array], Array],
    seeds: Array,
    key: Array,
    horizon: int,
    shock_scale=1.0,
    lo: Optional[Array] = None,
    hi: Optional[Array] = None,
    include_seed: bool = False,
) -> Array:
    """Roll seeds; return stopped-gradient landings [(H+include_seed)*n, states].

    run_episode stores pre-transition states, so landings are trajectory[1:]
    plus final_state (s_1..s_H). include_seed adds s_0 for path-seeded coverage;
    box mode excludes its unrealistic SS-slice seed. Clip the returned pool
    to [lo, hi], not intermediate transitions. Quadrature governs loss, not rollout.
    """
    trajectory, final_state = run_episode(
        model, policy_fn, seeds, key, episode_length=horizon, shock_scale=shock_scale
    )
    start = 0 if include_seed else 1
    landings = jnp.concatenate([trajectory[start:], final_state[None]], axis=0)
    landings = landings.reshape(-1, model.n_states)
    if lo is not None:
        landings = jnp.clip(landings, lo, hi)
    return jax.lax.stop_gradient(landings)


def make_local_pool(
    states: Array,
    key: Array,
    n: int,
    sigma: float,
    lo: Optional[Array] = None,
    hi: Optional[Array] = None,
) -> Array:
    """Resample n states, add N(0, sigma²) noise in state units, optionally clip, stop gradient."""
    k_idx, k_noise = jax.random.split(key)
    idx = jax.random.randint(k_idx, (n,), 0, states.shape[0])
    base = states[idx]
    noise = jax.random.normal(k_noise, base.shape) * sigma
    out = base + noise
    if lo is not None:
        out = jnp.clip(out, lo, hi)
    return jax.lax.stop_gradient(out)


def make_coverage_loss(
    base_compute_loss: Callable,
    model: ModelSpec,
    cfg,
) -> Callable:
    """Normalize residual loss over included base/stress/local pools.

    Accepts compute_loss arguments except barrier_weight; expectation kwargs
    reach every pool. Generated pools are repaired and stop-gradient'd; base
    states pass through. Zero-weight stress/local pools are skipped at build
    time, but base loss is always evaluated, even at rho_base=0. MC keys are
    split even with only base enabled: same objective, not bit-identical samples.
    Equation entries describe base only; aux_cov_* log evaluated pool totals.
    """
    ss_state, _ = model.steady_state_fn(model.constants)
    ss_state = jnp.asarray(ss_state)
    n_states = model.n_states
    name_to_idx = {n: i for i, n in enumerate(model.state_names)}

    use_stress = cfg.rho_stress > 0 and cfg.n_stress > 0
    use_local = cfg.rho_local > 0 and cfg.n_local > 0

    if use_stress:
        names = list(cfg.stress_ranges.keys())
        stress_idx = jnp.array([name_to_idx[n] for n in names], dtype=jnp.int32)
        lows = jnp.array([cfg.stress_ranges[n][0] for n in names])
        highs = jnp.array([cfg.stress_ranges[n][1] for n in names])

    # Unspecified repair coordinates stay unbounded.
    if cfg.repair_ranges:
        lo = jnp.full(n_states, -jnp.inf)
        hi = jnp.full(n_states, jnp.inf)
        for nme, rng in cfg.repair_ranges.items():
            i = name_to_idx[nme]
            lo = lo.at[i].set(rng[0])
            hi = hi.at[i].set(rng[1])
    else:
        lo = hi = None

    norm = cfg.rho_base
    norm += cfg.rho_stress if use_stress else 0.0
    norm += cfg.rho_local if use_local else 0.0
    w_base = cfg.rho_base / norm
    w_stress = (cfg.rho_stress / norm) if use_stress else 0.0
    w_local = (cfg.rho_local / norm) if use_local else 0.0

    n_stress = int(cfg.n_stress)
    n_local = int(cfg.n_local)
    horizon = int(cfg.rollout_horizon)
    local_sigma = float(cfg.local_sigma)
    path_seeded = getattr(cfg, "stress_seed_mode", "box") == "path"

    def coverage_loss_fn(
        model_,
        policy_fn,
        states,
        key,
        mc_samples: int = 5,
        weights=None,
        shock_scale=1.0,
        quad_nodes=None,
        quad_weights=None,
        target_policy_fn=None,
        loss_choice: str = "mse",
        huber_delta: float = 1.0,
    ):
        # Independent MC keys avoid correlated gradient noise across mixture pools.
        (
            k_base,
            k_stress_loss,
            k_local_loss,
            k_seed,
            k_roll,
            k_local,
        ) = jax.random.split(key, 6)

        def _loss(pool_states, k):
            return base_compute_loss(
                model_,
                policy_fn,
                pool_states,
                k,
                mc_samples,
                weights=weights,
                shock_scale=shock_scale,
                quad_nodes=quad_nodes,
                quad_weights=quad_weights,
                target_policy_fn=target_policy_fn,
                loss_choice=loss_choice,
                huber_delta=huber_delta,
            )

        l_base, eq = _loss(states, k_base)
        total = w_base * l_base
        eq["aux_cov_base"] = l_base

        if use_stress:
            if path_seeded:
                seeds = sample_stress_seeds_from_path(
                    k_seed, n_stress, states, stress_idx, lows, highs
                )
            else:
                seeds = sample_stress_seeds(
                    k_seed, n_stress, n_states, ss_state, stress_idx, lows, highs
                )
            stress = roll_states(
                model_,
                policy_fn,
                seeds,
                k_roll,
                horizon,
                shock_scale,
                lo,
                hi,
                include_seed=path_seeded,
            )
            l_stress, _ = _loss(stress, k_stress_loss)
            total = total + w_stress * l_stress
            eq["aux_cov_stress"] = l_stress

        if use_local:
            local = make_local_pool(states, k_local, n_local, local_sigma, lo, hi)
            l_local, _ = _loss(local, k_local_loss)
            total = total + w_local * l_local
            eq["aux_cov_local"] = l_local

        return total, eq

    return coverage_loss_fn
