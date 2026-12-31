"""Residual loss plus a list of named terms, one builder per term.

To add a term, write its builder and list it in ``_build_terms``. The aux_* values
are logged but excluded from equation reweighting/surgery.
"""

from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp
from jax import Array

from deqn_jax.config.loss import CompositeLossConfig
from deqn_jax.training.episode import RolloutBound
from deqn_jax.training.history import current_states, make_constant_history
from deqn_jax.training.loss import compute_loss
from deqn_jax.training.shocks import neutral_shock
from deqn_jax.types import ModelSpec

# A path has returned once its distance is halved or is an ordinary half deviation.
_RETURN_FLOOR = 0.5
_RETURN_KEY_TAG = 0x52455455


class CompositeData(NamedTuple):
    """Fixed composite targets: P [policies, states], SS state/policy vectors.

    Covariance Cholesky is [states, states]; anchors/deviations [anchors, states],
    linear targets [anchors, policies]. aux_constants belong to the model hook;
    optional anchor_weights [anchors] gate the value loss.
    """

    P: Array
    ss_state: Array
    ss_policy: Array
    ergodic_cov_chol: Array
    anchor_points: Array
    anchor_deviations: Array
    anchor_lin_policy: Array
    aux_constants: Dict[str, Any]
    anchor_weights: Optional[Array] = None


def prepare_composite_data(
    model: ModelSpec,
    P: Array,
    Q: Array,
    n_anchor_points: int = 64,
    anchor_sigma: float = 1.0,
    seed: int = 12345,
    verbose: bool = True,
    anchor_gate_fn: Optional[Callable[..., Array]] = None,
) -> CompositeData:
    """Sample a fixed near-SS Gaussian cloud from regularized linearized covariance.

    This is not the nonlinear ergodic law. anchor_sigma scales the cloud;
    anchor_gate_fn weights are clipped to [0, 1] once, before JIT.
    Fixed anchors add no per-step sampling noise.
    """
    from deqn_jax.training.linearize import linearized_ergodic_moments

    assert model.steady_state_fn is not None, (
        "composite loss requires a model with steady_state_fn defined "
        "(needed for linearization + ergodic covariance)"
    )
    ss_state, ss_policy = model.steady_state_fn(model.constants)
    _, ergodic_cov = linearized_ergodic_moments(model, P, Q, verbose=verbose)

    # Regularize singular/near-singular covariance before Cholesky.
    n = ergodic_cov.shape[0]
    ergodic_cov_chol = jnp.linalg.cholesky(ergodic_cov + 1e-8 * jnp.eye(n))

    # anchors = SS + anchor_sigma * L @ N(0, I).
    key = jax.random.PRNGKey(seed)
    z = jax.random.normal(key, (n_anchor_points, ss_state.shape[0]))
    deviations = anchor_sigma * z @ ergodic_cov_chol.T
    anchor_points = ss_state + deviations
    anchor_lin_policy = ss_policy + deviations @ P.T

    aux_constants: Dict[str, Any] = {}
    aux_const_fn = getattr(model, "composite_aux_constants_fn", None)
    if aux_const_fn is not None:
        aux_constants = dict(aux_const_fn(model))

    anchor_weights = None
    if anchor_gate_fn is not None:
        anchor_weights = jnp.clip(
            jnp.asarray(
                anchor_gate_fn(anchor_points, anchor_lin_policy, model.constants)
            ).reshape(-1),
            0.0,
            1.0,
        )
        assert anchor_weights.shape[0] == n_anchor_points, (
            f"anchor_gate_fn returned {anchor_weights.shape[0]} weights for "
            f"{n_anchor_points} anchor points"
        )

    if verbose:
        print(f"  Anchor: {n_anchor_points} fixed points, sigma={anchor_sigma}")
        if anchor_weights is not None:
            n_down = int(jnp.sum(anchor_weights < 0.5))
            print(
                f"  Anchor gate: mean weight {float(jnp.mean(anchor_weights)):.3f}, "
                f"{n_down}/{n_anchor_points} points down-weighted (<0.5)"
            )
        if aux_constants:
            print(f"  Aux constants: {list(aux_constants.keys())}")

    return CompositeData(
        P=P,
        ss_state=ss_state,
        ss_policy=ss_policy,
        ergodic_cov_chol=ergodic_cov_chol,
        anchor_points=anchor_points,
        anchor_deviations=deviations,
        anchor_lin_policy=anchor_lin_policy,
        aux_constants=aux_constants,
        anchor_weights=anchor_weights,
    )


def _make_markov_wrapper(
    policy_fn: Callable[[Array], Array],
    history_len: int,
) -> Callable[[Array], Array]:
    """For history_len > 1, tile each state to [H, states] for sequence-policy calls."""
    if history_len <= 1:
        return policy_fn

    def wrapper(state: Array) -> Array:
        return policy_fn(make_constant_history(state, history_len))

    return wrapper


def _anchor_loss(
    policy_fn: Callable[[Array], Array],
    data: CompositeData,
) -> Array:
    """Mean squared policy deviation from fixed linear targets.

    Optional point weights normalize by their mass and policy count;
    zero-weight anchors do not teach outside the linearization's valid region.
    """
    net_policy = jax.vmap(policy_fn)(data.anchor_points)  # [n_anchor, n_policies]
    sq = (net_policy - data.anchor_lin_policy) ** 2
    if data.anchor_weights is None:
        return jnp.mean(sq)
    w = data.anchor_weights[:, None]
    return jnp.sum(w * sq) / (jnp.sum(w) * sq.shape[1] + 1e-12)


def _jac_loss(
    policy_fn: Callable[[Array], Array],
    data: CompositeData,
) -> Array:
    """Mean squared entry of J_policy(SS) - P; a penalty, not a hard slope constraint."""
    J_net = jax.jacfwd(policy_fn)(data.ss_state)
    return jnp.mean((J_net - data.P) ** 2)


def draw_return_probes(
    key: Array,
    metric: RolloutBound,
    cov_chol: Array,
    n: int,
    distances: Tuple[float, float],
) -> Array:
    """Ergodic-shaped states [n, states] at uniform distances from ``metric.center``."""
    k_dir, k_dist = jax.random.split(key)
    z = jax.random.normal(k_dir, (n, metric.center.shape[0]))
    dev = z @ cov_chol.T
    dist = jnp.sqrt(metric.mean_square(metric.center + dev))[:, None]
    low, high = distances
    target = jax.random.uniform(k_dist, (n, 1), minval=low, maxval=high)
    return metric.center + dev * target / dist


def return_excess(
    model: ModelSpec,
    policy_fn: Callable[[Array], Array],
    metric: RolloutBound,
    probes: Array,
    horizon: int,
) -> Array:
    """How far each zero-shock path [n] is from having returned after ``horizon`` steps.

    A path from distance d0 has returned if d_T <= max(0.5, d0 / 2), in RMS ergodic
    standard deviations. The value is the log excess over that limit: exactly zero,
    with zero gradient, for a path that returned.
    """
    batched_policy = jax.vmap(policy_fn)

    def _step(s, _):
        shock = neutral_shock(model, s)
        return model.step_fn(s, batched_policy(s), shock, model.constants), None

    sT, _ = jax.lax.scan(_step, probes, None, length=horizon)
    limit_sq = jnp.maximum(_RETURN_FLOOR**2, metric.mean_square(probes) / 4)
    return 0.5 * jnp.log(jnp.maximum(metric.mean_square(sT) / limit_sq, 1.0))


def _return_loss(
    model: ModelSpec,
    policy_fn: Callable[[Array], Array],
    metric: RolloutBound,
    probes: Array,
    horizon: int,
) -> Array:
    """Mean squared ``return_excess``.

    Small equation residuals do not imply return, so this term selects among
    policies that satisfy them.
    """
    return jnp.mean(return_excess(model, policy_fn, metric, probes, horizon) ** 2)


class TermInputs(NamedTuple):
    """What a term sees at each gradient step.

    policy_fn maps one state [states] to [policies]; states are the current rows
    [batch, states]. decay fades the linearization terms as shocks ramp up.
    """

    model: ModelSpec
    policy_fn: Callable[[Array], Array]
    states: Array
    key: Array
    decay: Array


# A term returns its logged values and its weighted contribution to the loss.
Term = Callable[[TermInputs], Tuple[Dict[str, Array], Array]]


def _anchor_term(data: CompositeData, cfg: CompositeLossConfig) -> Term:
    def term(x: TermInputs):
        value = _anchor_loss(x.policy_fn, data)
        return {"aux_anchor": value}, x.decay * cfg.anchor_weight * value

    return term


def _jac_term(data: CompositeData, cfg: CompositeLossConfig) -> Term:
    def term(x: TermInputs):
        value = _jac_loss(x.policy_fn, data)
        return {"aux_jac": value}, x.decay * cfg.jac_weight * value

    return term


def _return_term(
    model: ModelSpec, data: CompositeData, cfg: CompositeLossConfig
) -> Term:
    from deqn_jax.training.linearize import ergodic_state_std

    metric = RolloutBound(cfg.return_sigma[1], data.ss_state, ergodic_state_std(model))

    def term(x: TermInputs):
        key = jax.random.fold_in(x.key, _RETURN_KEY_TAG)

        def evaluate():
            probes = draw_return_probes(
                key,
                metric,
                data.ergodic_cov_chol,
                cfg.return_n_probes,
                cfg.return_sigma,
            )
            return _return_loss(
                x.model, x.policy_fn, metric, probes, cfg.return_horizon
            )

        if cfg.return_every == 1:
            value = evaluate()
        else:
            # Drawn from the step's key: the loss has no step counter.
            due = jax.random.bernoulli(
                jax.random.fold_in(key, 1), 1.0 / cfg.return_every
            )
            value = jax.lax.cond(
                due, evaluate, lambda: jnp.zeros((), data.ss_state.dtype)
            )
        return {"aux_return": value}, cfg.return_weight * value

    return term


def _model_term(data: CompositeData, cfg: CompositeLossConfig) -> Term:
    """The model's own auxiliaries, which apply their weights themselves."""
    weights = {
        "newton_weight": cfg.newton_weight,
        "barrier_weight": cfg.barrier_weight,
        "leverage_mult": cfg.leverage_mult,
    }

    def term(x: TermInputs):
        m = x.model
        assert m.composite_aux_fn is not None and m.definitions_fn is not None, (
            "composite loss aux hook requires a model with definitions_fn"
        )
        definitions = m.definitions_fn
        defs = jax.vmap(lambda s: definitions(s, x.policy_fn(s), m.constants))(x.states)
        return m.composite_aux_fn(m, defs, data, weights)

    return term


def _build_terms(
    model: ModelSpec, data: CompositeData, cfg: CompositeLossConfig
) -> List[Term]:
    """The enabled terms, in summation order. A zero weight leaves its term out."""
    terms: List[Term] = []
    if cfg.anchor_weight > 0:
        terms.append(_anchor_term(data, cfg))
    if cfg.jac_weight > 0:
        terms.append(_jac_term(data, cfg))
    if cfg.return_weight > 0:
        terms.append(_return_term(model, data, cfg))
    if model.composite_aux_fn is not None and (
        cfg.barrier_weight > 0 or cfg.newton_weight > 0
    ):
        terms.append(_model_term(data, cfg))
    return terms


def make_composite_loss(
    model: ModelSpec,
    data: CompositeData,
    config: Optional[CompositeLossConfig] = None,
    history_len: int = 1,
    base_loss_fn: Callable = compute_loss,
) -> Callable:
    """Build a loss with the ``compute_loss`` step signature: base plus enabled terms.

    base_loss_fn carries its own loss_choice/huber_delta; coverage belongs inside it
    so the terms are added only once. Anchor and Jacobian terms scale by
    max(aux_decay_floor, 1 - mean(shock_scale)); the others do not decay.
    """
    cfg = config if config is not None else CompositeLossConfig()
    terms = _build_terms(model, data, cfg)

    def composite_loss_fn(
        model_: ModelSpec,
        policy_fn: Callable[[Array], Array],
        states: Array,
        key: Array,
        mc_samples: int = 5,
        weights: Optional[Array] = None,
        shock_scale: float = 1.0,
        quad_nodes: Optional[Array] = None,
        quad_weights: Optional[Array] = None,
        target_policy_fn: Optional[Callable[[Array], Array]] = None,
    ) -> Tuple[Array, Dict[str, Array]]:
        total, logged = base_loss_fn(
            model_,
            policy_fn,
            states,
            key,
            mc_samples,
            weights=weights,
            shock_scale=shock_scale,
            quad_nodes=quad_nodes,
            quad_weights=quad_weights,
            target_policy_fn=target_policy_fn,
        )
        inputs = TermInputs(
            model=model_,
            policy_fn=_make_markov_wrapper(policy_fn, history_len),
            states=current_states(states),
            key=key,
            decay=jnp.maximum(cfg.aux_decay_floor, 1.0 - jnp.mean(shock_scale)),
        )
        for term in terms:
            entries, contribution = term(inputs)
            logged.update(entries)
            total = total + contribution
        return total, logged

    return composite_loss_fn
