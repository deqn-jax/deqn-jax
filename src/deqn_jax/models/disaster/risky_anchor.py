"""Risky steady state of the disaster model, solved jointly with the policy's slope.

The point (s, y) and slope P of the affine policy y + P (s' - s) satisfy

    T(s, y; no shock, no disaster) = s
    E[F(s, y, s', y + P (s' - s))] = 0
    d/ds of that expectation along the policy = 0

with E over the Gaussian shocks and the disaster branch. Agents price every shock,
none is realized. Continued by Newton from the deterministic Blanchard-Kahn solution.
"""

from typing import Dict, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from deqn_jax.models.disaster.dynamics import step
from deqn_jax.models.disaster.equations import equations
from deqn_jax.models.disaster.variables import (
    N_SHOCKS,
    POLICY_LOWER,
    POLICY_UPPER,
    SPEC,
)

_N_S, _N_P = SPEC.n_states, SPEC.n_policies
_TOL = 1e-10
_MIN_STEP = 1e-3
# Quadrature nodes differentiated together; bounds peak memory below 1 GB.
_NODE_BATCH = 9

_anchor_cache: dict = {}


def _unpack(x: Array) -> Tuple[Array, Array, Array]:
    return x[:_N_S], x[_N_S : _N_S + _N_P], x[_N_S + _N_P :].reshape(_N_P, _N_S)


def _system(
    x: Array, scale: Array, p: Array, nodes: Array, weights: Array, constants: Dict
) -> Array:
    """Stacked residual of the 167 unknowns (s, y, P) at Gaussian scale and disaster probability."""
    s, y, P = _unpack(x)

    def at_node(shock: Array) -> Tuple[Array, Array]:
        def residual(u: Array) -> Tuple[Array, Array]:
            state, policy = (s + u)[None], (y + P @ u)[None]
            total = jnp.zeros(_N_P)
            for prob, disaster in ((1.0 - p, 0.0), (p, 1.0)):
                nxt = step(state, policy, shock[None], constants, d_disaster=disaster)
                nxt_policy = y + (nxt - s) @ P.T
                eqs = equations(state, policy, nxt, nxt_policy, constants)
                total = total + prob * jnp.stack([v[0] for v in eqs.values()])
            return total, total

        slope, level = jax.jacfwd(residual, has_aux=True)(jnp.zeros(_N_S))
        return level, slope

    levels, slopes = jax.lax.map(at_node, scale * nodes, batch_size=_NODE_BATCH)
    rest = step(s[None], y[None], jnp.zeros((1, N_SHOCKS)), constants)[0] - s
    return jnp.concatenate(
        [rest, weights @ levels, jnp.tensordot(weights, slopes, axes=1).ravel()]
    )


def _solve(constants: Dict, shock_mask: Sequence[float]) -> Tuple[np.ndarray, ...]:
    from deqn_jax.models.disaster import MODEL
    from deqn_jax.models.disaster.steady_state import _solve_steady_state
    from deqn_jax.training.linearize import linearize_model
    from deqn_jax.training.loss import gauss_hermite_nd

    p_target = float(constants["p_disaster"])
    label = (
        f"Risky steady state at p_disaster={p_target:g}, "
        f"theta_disaster={float(constants.get('theta_disaster', 0.0)):g}"
    )
    s0, y0 = map(jnp.asarray, _solve_steady_state(constants))
    riskless = MODEL._replace(
        constants={**constants, "p_disaster": 0.0},
        steady_state_fn=lambda _c: (s0, y0),
    )
    P0, _ = linearize_model(riskless, verbose=False)

    nodes, weights = gauss_hermite_nd(3, N_SHOCKS)
    nodes = jnp.asarray(nodes) * jnp.asarray(shock_mask)
    weights = jnp.asarray(weights)
    if not np.any(shock_mask):
        nodes, weights = nodes[:1], jnp.ones(1)

    @jax.jit
    def residual(x, scale, p):
        return _system(x, scale, p, nodes, weights, constants)

    jacobian = jax.jit(jax.jacfwd(residual))

    def newton(x, scale, p):
        r = np.asarray(residual(x, scale, p))
        for _ in range(20):
            if np.max(np.abs(r)) < _TOL:
                return x
            try:
                dx = np.linalg.solve(np.asarray(jacobian(x, scale, p)), -r)
            except np.linalg.LinAlgError:
                return None
            for halving in range(12):
                trial = x + 0.5**halving * dx
                r_trial = np.asarray(residual(trial, scale, p))
                if np.linalg.norm(r_trial) < np.linalg.norm(r):
                    break
            else:
                return None
            x, r = trial, r_trial
        return None

    def follow(x, path):
        """Continue a solution from path(0) to path(1), halving the step on failure."""
        done, size = 0.0, 1.0
        while done < 1.0:
            target = min(done + size, 1.0)
            solved = newton(x, *path(target))
            if solved is None:
                size /= 2
                if size < _MIN_STEP:
                    scale, p = path(done)
                    raise RuntimeError(
                        f"{label}: continuation stopped at p_disaster={p:.5g}, "
                        f"Gaussian shock scale {scale:.3g}"
                    )
            else:
                x, done = solved, target
        return x

    x = np.concatenate([s0, y0, np.asarray(P0).ravel()])
    x = newton(x, 0.0, 0.0)
    if x is None:
        raise RuntimeError(f"{label}: no solution without risk")
    # Gaussian risk first: without it the branch folds back before p_disaster = 0.09.
    x = follow(x, lambda t: (t, 0.0))
    x = follow(x, lambda t: (1.0, t * p_target))

    s, y, P = _unpack(jnp.asarray(x))
    if np.any(y <= POLICY_LOWER) or np.any(y >= POLICY_UPPER):
        raise RuntimeError(f"{label}: a policy lies on its bound (policies={y})")

    def closed_loop(u):
        return step(
            (s + u)[None], (y + P @ u)[None], jnp.zeros((1, N_SHOCKS)), constants
        )[0]

    Q = np.asarray(jax.jacfwd(closed_loop)(jnp.zeros(_N_S)))
    radius = np.max(np.abs(np.linalg.eigvals(Q)))
    if not radius < 1.0:
        raise RuntimeError(f"{label}: unstable, spectral radius {radius:.6g}")
    return np.asarray(s), np.asarray(y), np.asarray(P)


def risky_anchor(
    constants: Dict, shock_mask: Optional[Sequence[float]] = None
) -> Tuple[Array, Array, Array]:
    """Cached (ss_state, ss_policy, P) at the risky steady state; solved in fp64.

    ``shock_mask`` scales the Gaussian shocks agents expect, as in the run's config.
    Raises RuntimeError if the solution cannot be continued to the calibration.
    Gaussian shocks are priced at any ``p_disaster``, so the point does not tend to
    the deterministic steady state as ``p_disaster`` goes to 0.
    """
    mask = tuple(float(m) for m in shock_mask) if shock_mask else (1.0,) * N_SHOCKS
    key = (mask, tuple(sorted(constants.items())))
    if key not in _anchor_cache:
        with jax.enable_x64(True):
            _anchor_cache[key] = _solve(constants, mask)
    s, y, P = _anchor_cache[key]
    return jnp.asarray(s), jnp.asarray(y), jnp.asarray(P)
