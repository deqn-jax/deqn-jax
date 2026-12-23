"""Expected equilibrium residuals and DEQN loss computation.

The central object of DEQN is the per-state expected residual over next-period
shocks:

    E_ε[ r(s, π(s), s', π(s')) ]

``expected_residuals`` is the single owner of that expectation across training
loss, residual-Sobolev, Gauss-Newton and evaluation diagnostics. It composes a
per-sample part (``sample_residuals``) and an averaging part
(``average_residuals``) so the all-in-one (AiO) estimator can share the same
primitives across two independent shock groups.

Expectation methods:
- **MC**: Antithetic variates (pair each ε with -ε for variance reduction)
- **Quadrature**: Gauss-Hermite tensor-product or degree-3 monomial nodes
- **Discrete chain**: exact enumeration of next-period states, for a model
  that sets ``transition_matrix`` and ``z_state_idx``
  (``check_expectation_matches_model`` resolves the configured rule against
  the model before tracing)

Residual aggregation uses (E[r])² (average THEN square):
- Correct loss for E[r]=0 equilibrium conditions
- Robust to outlier residuals (averages first, tames singularities)
- With quadrature weights: weighted mean then square
"""

import math
from functools import lru_cache
from typing import Any, Callable, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from deqn_jax.training.shocks import disaster_branches, has_discrete_chain
from deqn_jax.types import ModelSpec

GAUSS_HERMITE_EXPECTATION_TYPES = frozenset({"quadrature", "gh", "gauss_hermite"})
QUADRATURE_EXPECTATION_TYPES = GAUSS_HERMITE_EXPECTATION_TYPES | {"monomial"}

# ---------------------------------------------------------------------------
# Shock sampling: Monte Carlo
# ---------------------------------------------------------------------------


def sample_antithetic_shocks(
    key: Array,
    n_samples: int,
    batch_size: int,
    shock_dim: int,
    shock_scale: float | Array = 1.0,
) -> Array:
    """Generate Monte Carlo shocks with antithetic variates.

    Antithetic sampling pairs each shock ε with -ε, reducing variance
    for symmetric distributions (like standard normal).

    Args:
        key: JAX PRNG key
        n_samples: Number of MC samples; an odd count adds one unpaired draw
        batch_size: Batch size
        shock_dim: Dimension of shock vector
        shock_scale: Curriculum scaling for shocks (0→1 ramp)

    Returns:
        Shocks array [n_samples, batch_size, shock_dim]
    """
    if n_samples <= 0 or shock_dim <= 0:
        return jnp.zeros((1, batch_size, shock_dim))

    half = n_samples // 2
    # Split up front so `base` and the odd "extra" sample draw from independent
    # subkeys, never the parent key (audit JAX-SILENT-07). Previously `base`
    # used the parent key and `extra` used a split-child of it; JAX's PRNG
    # independence guarantee is between split children, not parent-vs-child.
    base_key, extra_key = jax.random.split(key)
    base = jax.random.normal(base_key, (half, batch_size, shock_dim))

    # Pair each shock with its antithetic twin
    shocks = jnp.concatenate([base, -base], axis=0)

    # Handle odd n_samples
    if n_samples % 2 == 1:
        extra = jax.random.normal(extra_key, (1, batch_size, shock_dim))
        shocks = jnp.concatenate([shocks, extra], axis=0)

    return shocks * shock_scale


# ---------------------------------------------------------------------------
# Shock sampling: deterministic quadrature
# ---------------------------------------------------------------------------


@lru_cache(maxsize=16)
def _hermgauss_1d(n_points: int):
    """Cached 1D Gauss-Hermite nodes/weights for exp(-x²)."""
    return np.polynomial.hermite.hermgauss(n_points)


def gauss_hermite_nd(
    n_points: int,
    dim: int,
    max_points: int = 4096,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Tensor-product Gauss-Hermite nodes/weights for standard normal.

    Transforms from Hermite basis (weight exp(-x²)) to standard normal:
    - Nodes: x' = sqrt(2) * x
    - Weights: w' = w / sqrt(π)

    Args:
        n_points: Quadrature points per dimension
        dim: Number of shock dimensions
        max_points: Safety cap on total grid points

    Returns:
        Tuple of (nodes [n_nodes, dim], weights [n_nodes]), or None if too many.
    """
    if dim <= 0 or n_points <= 0:
        return None

    n_nodes = n_points**dim
    if n_nodes > max_points:
        return None

    x, w = _hermgauss_1d(n_points)
    # Convert to standard normal: x' = sqrt(2)*x, w' = w/sqrt(pi)
    x = x * math.sqrt(2.0)
    w = w / math.sqrt(math.pi)

    if dim == 1:
        return x.reshape(-1, 1), w

    # Tensor product grid
    grids = np.array(np.meshgrid(*([x] * dim), indexing="ij"))
    nodes = grids.reshape(dim, -1).T  # [n_nodes, dim]
    w_grids = np.array(np.meshgrid(*([w] * dim), indexing="ij"))
    weights = np.prod(w_grids, axis=0).reshape(-1)  # [n_nodes]

    return nodes, weights


def monomial_nd(dim: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Fully symmetric degree-3 cubature rule for a standard normal.

    The ``2 * dim`` nodes are ``+/- sqrt(dim) * e_i``, each with weight
    ``1 / (2 * dim)``.  Consequently the rule integrates constants, all odd
    monomials through degree three, and the standard-normal covariance
    exactly.  Its node count grows linearly rather than exponentially, making
    it the practical deterministic rule when ``dim > 6``.

    Equivalently, the radius is ``sqrt(dim / 2)`` in the Hermite basis before
    applying the usual ``sqrt(2)`` conversion to standard-normal coordinates.
    The RSS reference instead used ``+/- sqrt(dim / 2) * sigma_i * e_i``
    directly in shock coordinates, giving a half-variance operator; checkpoint
    parity is therefore approximate for its expectation-bearing equations under
    this mathematically correct rule.

    Args:
        dim: Number of independent standard-normal shocks.

    Returns:
        Tuple of ``(nodes [2 * dim, dim], weights [2 * dim])``, or ``None``
        when ``dim`` is not positive.
    """
    if dim <= 0:
        return None

    radius = math.sqrt(float(dim))
    eye = np.eye(dim)
    nodes = np.concatenate((radius * eye, -radius * eye), axis=0)
    weights = np.full(2 * dim, 1.0 / (2.0 * dim))
    return nodes, weights


def build_quadrature(
    expectation_type: str,
    n_shocks: int,
    n_points: int,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Build the deterministic shock rule selected by a training config.

    ``None`` means that the selected rule is stochastic Monte Carlo or an exact
    discrete chain, or that a deterministic grid exceeds its safety limit.
    """
    if expectation_type in GAUSS_HERMITE_EXPECTATION_TYPES:
        return gauss_hermite_nd(n_points, n_shocks)
    if expectation_type == "monomial":
        return monomial_nd(n_shocks)
    if expectation_type in {"mc", "discrete"}:
        return None
    raise ValueError(f"Unknown expectation_type {expectation_type!r}")


def check_expectation_matches_model(expectation_type: str, model: ModelSpec) -> str:
    """Resolve a configured ``expectation_type`` against the model it trains.

    A model with a discrete shock chain is integrated by exact enumeration
    over the chain, and a chain-free model never is. Returns the rule that
    will run: ``'discrete'`` for a chain model configured ``'discrete'`` or
    left at the default ``'mc'`` (Monte Carlo is not implemented for a
    chain), otherwise ``expectation_type`` unchanged. Raises when the model
    cannot honour the configured rule: a deterministic Gaussian rule on a
    chain model, or ``'discrete'`` on a chain-free model.
    """
    if has_discrete_chain(model):
        if expectation_type in {"mc", "discrete"}:
            return "discrete"
        raise ValueError(
            f"expectation_type={expectation_type!r} cannot be honoured by model "
            f"{model.name!r}: it carries a discrete shock chain "
            "(transition_matrix, z_state_idx), whose expectation is exact "
            "enumeration over the chain. Use expectation_type='discrete'."
        )
    if expectation_type == "discrete":
        raise ValueError(
            f"expectation_type='discrete' cannot be honoured by model "
            f"{model.name!r}: it has no discrete shock chain (transition_matrix "
            "and z_state_idx unset). Use 'mc', 'gauss_hermite' or 'monomial'."
        )
    return expectation_type


# ---------------------------------------------------------------------------
# Residual computation & expected residuals
# ---------------------------------------------------------------------------


def compute_residuals(
    model: ModelSpec,
    policy_fn: Callable[[Array], Array],
    train_batch: Array,
    shock: Array,
    target_policy_fn: Optional[Callable[[Array], Array]] = None,
    residual_fn: Optional[Callable[..., Dict[str, Array]]] = None,
) -> Dict[str, Array]:
    """Compute equilibrium equation residuals for a single shock realization.

    Handles both MLP [B, D] and sequence [B, H, D] inputs:
    - For [B, D]: standard MLP path, policy_fn(states)
    - For [B, H, D]: extract current state from last timestep,
      compute next_state, shift history window for next_policy

    The ndim check resolves at JAX trace time (no runtime branching).
    Raises if a sequence policy (carrying ``history_len``) is called on 2D
    states instead of 3D history windows.

    If target_policy_fn is provided (target network mode), next_policy is
    computed from the frozen target network with stop_gradient.
    """
    if train_batch.ndim != 3 and (
        hasattr(policy_fn, "history_len")
        or (target_policy_fn is not None and hasattr(target_policy_fn, "history_len"))
    ):
        raise ValueError(
            "sequence policy requires 3D history windows [batch, history_len, n_states], "
            f"got states with shape {train_batch.shape}"
        )

    next_fn = target_policy_fn if target_policy_fn is not None else policy_fn
    resid_fn = residual_fn if residual_fn is not None else model.equations_fn
    branches = disaster_branches(model)

    def _branch(step_kwargs: Dict[str, Any]) -> Dict[str, Array]:
        if train_batch.ndim == 3:
            states_local = train_batch[:, -1, :]
            policy_local = policy_fn(train_batch)
            next_state_local = model.step_fn(
                states_local,
                policy_local,
                shock,
                model.constants,
                **step_kwargs,
            )
            next_batch_local = jnp.concatenate(
                [train_batch[:, 1:, :], next_state_local[:, None, :]], axis=1
            )
            next_policy_local = next_fn(next_batch_local)
        else:
            states_local = train_batch
            policy_local = policy_fn(states_local)
            next_state_local = model.step_fn(
                states_local,
                policy_local,
                shock,
                model.constants,
                **step_kwargs,
            )
            next_policy_local = next_fn(next_state_local)
        if target_policy_fn is not None:
            next_policy_local = jax.lax.stop_gradient(next_policy_local)
        return resid_fn(
            states_local,
            policy_local,
            next_state_local,
            next_policy_local,
            model.constants,
        )

    prob0, kw0 = branches[0]
    r0 = _branch(kw0)
    if len(branches) == 1:
        return r0

    out = {k: prob0 * v for k, v in r0.items()}
    for prob, kw in branches[1:]:
        r = _branch(kw)
        out = {k: out[k] + prob * r[k] for k in out}
    return out


def _integration_shocks_and_weights(
    model: ModelSpec,
    states: Array,
    *,
    expectation_type: Optional[str] = None,
    key: Optional[Array] = None,
    mc_samples: int = 5,
    shock_scale: float | Array = 1.0,
    quad_nodes: Optional[Array] = None,
    quad_weights: Optional[Array] = None,
    n_quadrature_points: int = 3,
) -> Tuple[Array, Array]:
    """Build ``(shocks, sample_weights [n_samples, batch])`` for an integration rule."""
    if (quad_nodes is None) != (quad_weights is None):
        raise ValueError("quad_nodes and quad_weights must be passed together")

    batch_size = states.shape[0]
    use_discrete = has_discrete_chain(model)

    if expectation_type is not None:
        resolved = check_expectation_matches_model(expectation_type, model)
        if resolved in QUADRATURE_EXPECTATION_TYPES and quad_nodes is None:
            if model.n_shocks == 0:
                return jnp.zeros((1, batch_size, 0)), jnp.ones((1, batch_size))
            quad = build_quadrature(resolved, model.n_shocks, n_quadrature_points)
            if quad is None:
                raise ValueError(
                    f"Quadrature rule {resolved!r} with "
                    f"n_quadrature_points={n_quadrature_points} exceeds its safety "
                    f"cap for model {model.name!r} (n_shocks={model.n_shocks})."
                )
            quad_nodes, quad_weights = jnp.asarray(quad[0]), jnp.asarray(quad[1])
        elif resolved == "mc" and quad_nodes is not None:
            raise ValueError(
                "expectation_type='mc' cannot be combined with quad_nodes/quad_weights"
            )

    use_quadrature = quad_nodes is not None and quad_weights is not None
    if use_discrete and use_quadrature:
        raise ValueError(
            f"model {model.name!r} carries a discrete shock chain, whose "
            "expectation is exact enumeration (expectation_type='discrete'); "
            "it cannot be integrated with the quadrature nodes passed here."
        )

    if use_discrete:
        Π = jnp.asarray(model.transition_matrix)
        K = Π.shape[0]
        cur = states[:, -1, :] if states.ndim == 3 else states
        current_z = cur[:, int(model.z_state_idx)].astype(jnp.int32)  # [batch]
        shocks = jnp.broadcast_to(
            jnp.arange(K, dtype=jnp.int32)[:, None], (K, batch_size)
        )
        sample_weights = Π[current_z, :].T  # [K, batch]
    elif use_quadrature:
        n_nodes = quad_nodes.shape[0]
        shocks = (
            jnp.broadcast_to(
                quad_nodes[:, None, :],
                (n_nodes, batch_size, model.n_shocks),
            )
            * shock_scale
        )
        sample_weights = jnp.broadcast_to(quad_weights[:, None], (n_nodes, batch_size))
    else:
        if model.n_shocks > 0 and key is None:
            raise ValueError("key is required for Monte Carlo expectations")
        shocks = sample_antithetic_shocks(
            key,
            mc_samples,
            batch_size,
            model.n_shocks,
            shock_scale,
        )
        n_samples = shocks.shape[0]
        sample_weights = jnp.broadcast_to(
            (jnp.ones(n_samples) / n_samples)[:, None], (n_samples, batch_size)
        )

    return shocks, sample_weights


def sample_residuals(
    model: ModelSpec,
    policy_fn: Callable[[Array], Array],
    states: Array,
    shocks: Array,
    target_policy_fn: Optional[Callable[[Array], Array]] = None,
) -> Dict[str, Array]:
    """Per-shock residuals (or two-stage ``inside_fn`` terms) vmapped over ``shocks``.

    Returns a dict mapping each equation (or inside term) name to an array of
    shape ``[n_samples, batch]``. Disaster mixtures are already averaged across
    branches inside ``compute_residuals``.
    """
    sample_fn = model.inside_fn if model.combine_fn is not None else None

    def compute_sample_residuals(shock):
        return compute_residuals(
            model,
            policy_fn,
            states,
            shock,
            target_policy_fn=target_policy_fn,
            residual_fn=sample_fn,
        )

    return jax.vmap(compute_sample_residuals)(shocks)


def average_residuals(
    model: ModelSpec,
    policy_fn: Callable[[Array], Array],
    states: Array,
    sample_values: Dict[str, Array],
    sample_weights: Optional[Array] = None,
    *,
    policy: Optional[Array] = None,
) -> Dict[str, Array]:
    """Average per-shock values into per-state expected residuals by equation name.

    When ``sample_weights`` is ``None``, takes an unweighted mean along axis 0
    (used by the all-in-one estimator for each independent shock group). For
    two-stage models (``combine_fn`` set), averages the ``inside_fn`` values
    first and then applies ``combine_fn``.
    """
    if sample_weights is None:
        expectations = {k: jnp.mean(v, axis=0) for k, v in sample_values.items()}
    else:
        expectations = {
            k: jnp.einsum("sb,sb->b", sample_weights, v)
            for k, v in sample_values.items()
        }
    if model.combine_fn is not None:
        cur_states = states[:, -1, :] if states.ndim == 3 else states
        pol = policy_fn(states) if policy is None else policy
        return model.combine_fn(cur_states, pol, expectations, model.constants)
    return expectations


def expected_residuals(
    model: ModelSpec,
    policy_fn: Callable[[Array], Array],
    states: Array,
    expectation_type: Optional[str] = None,
    *,
    key: Optional[Array] = None,
    mc_samples: int = 5,
    shock_scale: float | Array = 1.0,
    quad_nodes: Optional[Array] = None,
    quad_weights: Optional[Array] = None,
    n_quadrature_points: int = 3,
    target_policy_fn: Optional[Callable[[Array], Array]] = None,
) -> Dict[str, Array]:
    """Per-state expected equilibrium residual by equation name.

    Handles every model kind (single-stage, two-stage ``inside_fn``/
    ``combine_fn``, discrete Markov chain, disaster mixture) under MC,
    Gauss-Hermite quadrature, monomial cubature or exact discrete integration.
    Callers inside JIT may pass pre-built ``quad_nodes``/``quad_weights``;
    direct callers may pass ``expectation_type`` (``'mc'``, ``'quadrature'``/
    ``'gh'``/``'gauss_hermite'``, ``'monomial'``, ``'discrete'``).
    """
    shocks, sample_weights = _integration_shocks_and_weights(
        model,
        states,
        expectation_type=expectation_type,
        key=key,
        mc_samples=mc_samples,
        shock_scale=shock_scale,
        quad_nodes=quad_nodes,
        quad_weights=quad_weights,
        n_quadrature_points=n_quadrature_points,
    )
    all_samples = sample_residuals(
        model, policy_fn, states, shocks, target_policy_fn=target_policy_fn
    )
    return average_residuals(
        model, policy_fn, states, all_samples, sample_weights=sample_weights
    )


# ---------------------------------------------------------------------------
# Loss computation (unified MC + quadrature)
# ---------------------------------------------------------------------------


def huber(x: Array, delta: float) -> Array:
    """Huber function: quadratic near 0, linear beyond |x| = delta.

    ``huber(x, δ) = 0.5·x²`` for ``|x| ≤ δ``
    ``huber(x, δ) = δ·(|x| - 0.5·δ)`` for ``|x| > δ``

    Matches DEQN_MAO's Huber_loss convention. Gradient saturates at
    ±δ for large residuals, which limits the influence of outlier
    batch elements on parameter updates — useful when a few ZLB-binding
    or extreme-shock states produce residuals ≫ typical.
    """
    abs_x = jnp.abs(x)
    return jnp.where(
        abs_x <= delta,
        0.5 * x**2,
        delta * (abs_x - 0.5 * delta),
    )


def _equation_order(
    model: ModelSpec, residuals: Dict[str, Array], weights: Optional[Array]
) -> Tuple[str, ...]:
    """Order in which per-equation losses are weighted, summed and returned.

    ``weights`` (the config's ``loss_weights``, the reweighted
    ``TrainState.loss_weights``) is positional in ``model.equation_names``.
    The residual dicts arrive in another order: vmapped dicts come back
    with sorted keys, a ``combine_fn`` returns its own insertion order. So
    the terms are lined up by name; a model without ``equation_names`` keeps
    the residual order. Raises when the residual names and
    ``equation_names`` differ, or when ``weights`` has the wrong length.
    """
    declared = tuple(model.equation_names)
    if not declared:
        order = tuple(residuals)
    elif set(residuals) != set(declared):
        unknown = sorted(set(residuals) - set(declared))
        missing = sorted(set(declared) - set(residuals))
        raise ValueError(
            f"model {model.name!r} returns residuals {unknown} not in its "
            f"equation_names {declared} (missing: {missing})."
        )
    else:
        order = declared
    if weights is not None and jnp.shape(weights)[0] != len(order):
        raise ValueError(
            f"{jnp.shape(weights)[0]} loss weights for {len(order)} equations "
            f"{order} of model {model.name!r}."
        )
    return order


def _aggregate_equations(
    model: ModelSpec,
    terms: Dict[str, Any],
    weights: Optional[Array],
    eq_loss_fn: Callable[[Any], Array],
) -> Tuple[Array, Dict[str, Array]]:
    """Per-equation losses and their weighted mean over equations.

    ``eq_loss_fn`` maps one equation's term to its scalar loss; it runs
    inside the loop, one equation at a time, so every expectation path
    traces the same op sequence. Cross-equation aggregation is the mean over
    equations (DEQN-MAO convention): the loss magnitude is decoupled from
    equation count so one LR transfers across model sizes.
    """
    order = _equation_order(model, terms, weights)
    eq_losses = {}
    total_loss = 0.0
    for i, eq_name in enumerate(order):
        eq_loss = eq_loss_fn(terms[eq_name])
        eq_losses[eq_name] = eq_loss
        w = 1.0 if weights is None else weights[i]
        total_loss = total_loss + w * eq_loss
    n_eq = len(order)
    if n_eq > 1:
        total_loss = total_loss / n_eq
    return total_loss, eq_losses


def compute_loss(
    model: ModelSpec,
    policy_fn: Callable[[Array], Array],
    states: Array,
    key: Array,
    mc_samples: int = 5,
    weights: Optional[Array] = None,
    shock_scale: float | Array = 1.0,
    quad_nodes: Optional[Array] = None,
    quad_weights: Optional[Array] = None,
    barrier_weight: float | Array = 0.0,
    target_policy_fn: Optional[Callable[[Array], Array]] = None,
    loss_choice: str = "mse",
    huber_delta: float | Array = 1.0,
) -> Tuple[Array, Dict[str, Array]]:
    """Compute DEQN loss with MC or quadrature expectations.

    Aggregation: (E[r])², the squared weighted mean residual per batch
    element. This is the correct loss for E[r]=0 equilibrium conditions and
    is robust to outlier residuals (averages first, then squares).
    ``loss_choice='huber'`` applies the Huber function to the mean residual
    instead of squaring it; ``loss_choice='aio'`` takes the product of the
    means of two independent shock groups. The total is the weighted sum of
    the per-equation losses divided by the number of equations, plus the
    undivided state-barrier and bound penalties; the returned per-equation
    losses are unweighted and come in ``model.equation_names`` order.

    For MC:        shocks ~ N(0, shock_scale²), uniform weights 1/N
    For quadrature: shocks = nodes * shock_scale, deterministic rule weights

    Handles both MLP [batch, n_states] and sequence [batch, H, n_states] inputs
    transparently (dispatched inside compute_residuals via ndim check).
    """
    batch_size = states.shape[0]
    use_quadrature = quad_nodes is not None and quad_weights is not None
    use_discrete = has_discrete_chain(model)
    if use_discrete and use_quadrature:
        raise ValueError(
            f"model {model.name!r} carries a discrete shock chain, whose "
            "expectation is exact enumeration (expectation_type='discrete'); "
            "it cannot be integrated with the quadrature nodes passed here."
        )

    use_aio = loss_choice == "aio"
    if use_aio and (use_quadrature or use_discrete):
        raise ValueError(
            "loss_choice='aio' requires Monte Carlo expectations; the "
            "quadrature/discrete paths are exact and have no MC bias for "
            "aio to remove. Use expectation_type='mc' or loss_choice='mse'."
        )
    if use_aio and mc_samples < 2:
        raise ValueError(
            "loss_choice='aio' needs mc_samples >= 2 to form two "
            f"independent shock groups, got {mc_samples}."
        )

    def _residual_loss(mean_residual):
        if loss_choice == "huber":
            return jnp.mean(huber(mean_residual, huber_delta))
        return jnp.mean(mean_residual**2)

    if use_aio:
        # Two INDEPENDENT antithetic groups: E[rbar_1 * rbar_2] = (E[r])^2.
        key1, key2 = jax.random.split(key)
        n2 = mc_samples // 2
        n1 = mc_samples - n2
        shocks = jnp.concatenate(
            [
                sample_antithetic_shocks(
                    key1, n1, batch_size, model.n_shocks, shock_scale
                ),
                sample_antithetic_shocks(
                    key2, n2, batch_size, model.n_shocks, shock_scale
                ),
            ],
            axis=0,
        )
        all_samples = sample_residuals(
            model, policy_fn, states, shocks, target_policy_fn=target_policy_fn
        )
        pol = policy_fn(states) if model.combine_fn is not None else None
        r1 = average_residuals(
            model,
            policy_fn,
            states,
            {k: v[:n1] for k, v in all_samples.items()},
            policy=pol,
        )
        r2 = average_residuals(
            model,
            policy_fn,
            states,
            {k: v[n1:] for k, v in all_samples.items()},
            policy=pol,
        )
        group_means = {k: (r1[k], r2[k]) for k in r1}
        total_loss, eq_losses = _aggregate_equations(
            model, group_means, weights, lambda m: jnp.mean(m[0] * m[1])
        )
    else:
        exp_residuals = expected_residuals(
            model,
            policy_fn,
            states,
            key=key,
            mc_samples=mc_samples,
            shock_scale=shock_scale,
            quad_nodes=quad_nodes,
            quad_weights=quad_weights,
            target_policy_fn=target_policy_fn,
        )
        total_loss, eq_losses = _aggregate_equations(
            model, exp_residuals, weights, _residual_loss
        )

    # State barrier: penalize next_states outside plausible bounds
    if barrier_weight > 0 and model.state_barrier_fn is not None:
        current_states = states[:, -1, :] if states.ndim == 3 else states
        policy = policy_fn(states)
        zero_shock = jnp.zeros((batch_size, model.n_shocks))
        next_states = model.step_fn(current_states, policy, zero_shock, model.constants)
        barrier = jnp.mean(model.state_barrier_fn(next_states))
        total_loss = total_loss + barrier_weight * barrier
        eq_losses["aux_state_barrier"] = barrier

    # Declarative bound penalties (states and/or definitions). Matches the
    # DEQN-MAO ``penalty_bounds_policy`` soft-penalty pattern but driven
    # by per-variable specs on the model rather than hand-written code.
    if model.state_bounds or model.definition_bounds:
        current_states = states[:, -1, :] if states.ndim == 3 else states
        policy_out = None
        defs_dict = None
        if model.definition_bounds and model.definitions_fn is not None:
            policy_out = policy_fn(states)
            defs_dict = model.definitions_fn(
                current_states, policy_out, model.constants
            )

        if model.state_bounds:
            state_vals = {
                name: current_states[:, i]
                for i, name in enumerate(model.state_names or ())
            }
            p_state = _compute_bound_penalty(state_vals, model.state_bounds)
            total_loss = total_loss + p_state
            eq_losses["aux_state_bounds"] = p_state

        if model.definition_bounds and defs_dict is not None:
            p_def = _compute_bound_penalty(defs_dict, model.definition_bounds)
            total_loss = total_loss + p_def
            eq_losses["aux_definition_bounds"] = p_def

    return total_loss, eq_losses


def _compute_bound_penalty(
    values: Dict[str, Array],
    bounds_spec: Dict[str, Dict[str, float]],
) -> Array:
    """Sum of soft-bound penalties across named variables.

    For each variable with a ``lower`` bound, adds
    ``penalty_lower * mean(relu(lower - value) ** 2)`` to the total.
    Analogous for ``upper``. Missing ``penalty_*`` defaults to
    ``1/bound**2`` (matching DEQN-MAO's policy_bounds_hard convention).

    Values whose names don't appear in ``bounds_spec`` are skipped.
    Values whose arrays are not scalar-per-batch are handled via
    ``jnp.mean`` over all axes. The penalty carries the values' precision
    (default float dtype when no bound names a present variable).
    """
    penalty = jnp.asarray(0.0)
    for name, spec in bounds_spec.items():
        if name not in values:
            continue
        v = values[name]
        v = jnp.asarray(v)
        if "lower" in spec:
            lo = float(spec["lower"])
            p_lo = float(spec.get("penalty_lower", 1.0 / (lo * lo + 1e-30)))
            violation = jnp.maximum(0.0, lo - v)
            penalty = penalty + p_lo * jnp.mean(violation**2)
        if "upper" in spec:
            hi = float(spec["upper"])
            p_hi = float(spec.get("penalty_upper", 1.0 / (hi * hi + 1e-30)))
            violation = jnp.maximum(0.0, v - hi)
            penalty = penalty + p_hi * jnp.mean(violation**2)
    return penalty


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def eq_losses_to_array(
    eq_losses: Dict[str, Array], equation_names: Tuple[str, ...] = ()
) -> Array:
    """Convert per-equation loss dict to stacked array [n_eq].

    Filters out aux_ prefixed keys so that adaptive reweighting
    (lr_annealing, relobralo) and per-equation gradient surgery
    (PCGrad, MAO) only see base equilibrium equation losses.

    With ``equation_names`` the array follows that order; without, the
    dict's own. A dict that crossed a JAX transformation (``has_aux``,
    ``jit``) comes back with sorted keys, so a caller whose result is
    positional in ``model.equation_names`` must pass the names.
    """
    names = equation_names or [k for k in eq_losses if not k.startswith("aux_")]
    return jnp.stack([eq_losses[k] for k in names])
