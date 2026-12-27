"""Residual loss plus fixed-cloud value/Jacobian anchors and optional auxiliaries.

aux_* entries are logged but excluded from equation reweighting/surgery.
"""

from typing import Any, Callable, Dict, NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp
from jax import Array

from deqn_jax.training.episode import RolloutBound
from deqn_jax.training.history import current_states, make_constant_history
from deqn_jax.training.loss import compute_loss, expected_residuals
from deqn_jax.training.shocks import neutral_shock
from deqn_jax.types import ModelSpec

# A path has returned once its distance is halved or is an ordinary half deviation.
_RETURN_FLOOR = 0.5
_RETURN_KEY_TAG = 0x52455455


class CompositeData(NamedTuple):
    """Fixed composite targets: P [policies, states], SS state/policy vectors.

    Covariance Cholesky is [states, states]; anchors/deviations [anchors, states],
    linear targets [anchors, policies]. aux_constants belong to the model hook;
    optional anchor_weights [anchors] gate value and per-anchor Jacobian losses.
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
    history_len: int = 1,
) -> Array:
    """Mean squared policy deviation from fixed linear targets.

    Optional point weights normalize by their mass and policy count;
    zero-weight anchors do not teach outside the linearization's valid region.
    """
    markov_fn = _make_markov_wrapper(policy_fn, history_len)
    net_policy = jax.vmap(markov_fn)(data.anchor_points)  # [n_anchor, n_policies]
    sq = (net_policy - data.anchor_lin_policy) ** 2
    if data.anchor_weights is None:
        return jnp.mean(sq)
    w = data.anchor_weights[:, None]
    return jnp.sum(w * sq) / (jnp.sum(w) * sq.shape[1] + 1e-12)


def _jac_loss(
    policy_fn: Callable[[Array], Array],
    data: CompositeData,
    history_len: int = 1,
) -> Array:
    """Mean squared entry of J_policy(SS) - P; a penalty, not a hard slope constraint."""
    markov_fn = _make_markov_wrapper(policy_fn, history_len)
    J_net = jax.jacfwd(markov_fn)(data.ss_state)
    return jnp.mean((J_net - data.P) ** 2)


def _sobolev_anchor_loss(
    policy_fn: Callable[[Array], Array],
    data: CompositeData,
    history_len: int = 1,
) -> Array:
    """Mean squared J_policy(anchor) - P, optionally normalized by anchor weights.

    Unlike the SS-only Jacobian term, this disciplines slopes throughout the
    cloud (Sobolev training; Czarnecki et al., NeurIPS 2017).
    """
    markov_fn = _make_markov_wrapper(policy_fn, history_len)
    jac_single = jax.jacfwd(markov_fn)
    J_all = jax.vmap(jac_single)(data.anchor_points)
    sq = (J_all - data.P[None, :, :]) ** 2
    if data.anchor_weights is None:
        return jnp.mean(sq)
    w = data.anchor_weights[:, None, None]
    return jnp.sum(w * sq) / (
        jnp.sum(data.anchor_weights) * sq.shape[1] * sq.shape[2] + 1e-12
    )


def _drift_loss(
    model: ModelSpec,
    policy_fn: Callable[[Array], Array],
    data: CompositeData,
    probes: Array,
    horizon: int,
    log_target: float,
    history_len: int = 1,
) -> Array:
    """Penalize finite-horizon zero-shock growth from fixed ergodic-shaped probes.

    Rolls the deterministic (default-branch, non-disaster) closed loop from small
    SS probes and softplus-hinges average per-period log relative growth above
    ``log_target``, approximating ``log rho(SS)`` without eigendecomposition and
    catching non-normal growth Frobenius Jacobian matching misses. Because it uses
    fixed probes over a finite horizon, transient growth, unprobed directions, or
    a non-fixed SS reference can move it; it is not a stability certificate.
    """
    markov_fn = _make_markov_wrapper(policy_fn, history_len)
    ss = data.ss_state
    scale = jnp.abs(ss) + 1e-8
    s0 = ss[None, :] + probes  # [n_probes, n_states]

    def _step(s, _):
        pol = jax.vmap(markov_fn)(s)
        return model.step_fn(s, pol, neutral_shock(model, s), model.constants), None

    sT, _ = jax.lax.scan(_step, s0, None, length=horizon)
    rel0 = jnp.linalg.norm((s0 - ss[None, :]) / scale[None, :], axis=1)
    relT = jnp.linalg.norm((sT - ss[None, :]) / scale[None, :], axis=1)
    g = (jnp.log(relT + 1e-30) - jnp.log(rel0 + 1e-30)) / horizon
    # Smooth hinge: softplus(50*x)/50 approximates max(x, 0).
    return jnp.mean(jax.nn.softplus(50.0 * (g - log_target)) / 50.0)


def _return_loss(
    model: ModelSpec,
    policy_fn: Callable[[Array], Array],
    metric: RolloutBound,
    probes: Array,
    horizon: int,
    history_len: int = 1,
) -> Array:
    """Penalize zero-shock paths that do not come back within ``horizon`` steps.

    A path from distance d0 has returned if d_T <= max(0.5, d0 / 2), in RMS ergodic
    standard deviations. The penalty is the squared log excess over that limit and is
    exactly zero, with zero gradient, for paths that return. Small equation residuals
    do not imply return, so this term selects among policies that satisfy them.
    """
    batched_policy = jax.vmap(_make_markov_wrapper(policy_fn, history_len))

    def _step(s, _):
        shock = neutral_shock(model, s)
        return model.step_fn(s, batched_policy(s), shock, model.constants), None

    sT, _ = jax.lax.scan(_step, probes, None, length=horizon)
    limit_sq = jnp.maximum(_RETURN_FLOOR**2, metric.mean_square(probes) / 4)
    excess = 0.5 * jnp.log(jnp.maximum(metric.mean_square(sT) / limit_sq, 1.0))
    return jnp.mean(excess**2)


def _residual_sobolev_loss(
    model: ModelSpec,
    policy_fn: Callable[[Array], Array],
    states: Array,
    quad_nodes: Array,
    quad_weights: Array,
    shock_scale,
    dirs: Array,
    history_len: int = 1,
) -> Array:
    """Mean squared directional derivatives of ``E[r]`` on a batch subsample.

    The true policy zeroes ``E[r](s)`` on a neighborhood so its state gradient vanishes
    too, whereas an impostor can keep residual values small at sampled states with finite
    slopes. Forward-mode JVPs along fixed ergodic-shaped unit directions chain through
    policy and dynamics Jacobians, constraining local dynamics without a linearization
    oracle. Includes disaster mixtures; setup requires quadrature, single-stage, no chain.
    """
    markov_fn = _make_markov_wrapper(policy_fn, history_len)
    batched_policy = jax.vmap(markov_fn) if history_len > 1 else policy_fn
    eq_names = list(model.equation_names)

    def e_resid(s):
        r = expected_residuals(
            model,
            batched_policy,
            s[None, :],
            shock_scale=shock_scale,
            quad_nodes=quad_nodes,
            quad_weights=quad_weights,
        )
        return jnp.stack(
            [
                jnp.reshape(r[k], ()) if jnp.ndim(r[k]) == 0 else r[k].reshape(-1)[0]
                for k in eq_names
            ]
        )

    def dir_deriv(s, v):
        _, jv = jax.jvp(e_resid, (s,), (v,))
        return jv

    jvs = jax.vmap(lambda s: jax.vmap(lambda v: dir_deriv(s, v))(dirs))(states)
    return jnp.mean(jvs**2)


def make_composite_loss(
    model: ModelSpec,
    data: CompositeData,
    anchor_weight: float = 0.1,
    jac_weight: float = 0.01,
    jac_anchor_weight: float = 0.0,
    barrier_weight: float = 0.01,
    newton_weight: float = 0.01,
    leverage_mult: float = 5.0,
    aux_decay_floor: float = 0.2,
    history_len: int = 1,
    loss_choice: str = "mse",
    huber_delta: float = 1.0,
    base_loss_fn: Optional[Callable] = None,
    drift_weight: float = 0.0,
    drift_horizon: int = 20,
    drift_eps: float = 1e-3,
    drift_n_probes: int = 4,
    drift_target: float = 0.99,
    return_weight: float = 0.0,
    return_horizon: int = 200,
    return_n_probes: int = 32,
    return_sigma: Tuple[float, float] = (0.5, 3.0),
    return_every: int = 1,
    res_sobolev_weight: float = 0.0,
    res_sobolev_n_states: int = 16,
    res_sobolev_n_dirs: int = 2,
) -> Callable:
    """Build (model, policy_fn, states, key, mc_samples, weights, shock_scale,
    quad_nodes, quad_weights, target_policy_fn) -> (total, eq_losses).

    Fix loss_choice/huber_delta at construction. base_loss_fn must accept the
    full compute_loss signature; coverage belongs inside composite so anchors
    are added only once. Value/Jacobian terms scale by
    max(aux_decay_floor, 1 - mean(shock_scale)); drift, return, residual-Sobolev
    and model-supplied terms do not decay. aux_* entries are not equation weights.
    """
    _base_loss_fn = base_loss_fn if base_loss_fn is not None else compute_loss

    # Fixed ergodic-shaped probes; disabled terms consume no per-step randomness.
    _drift_probes = None
    _drift_log_target = 0.0
    if drift_weight > 0.0:
        _dz = jax.random.normal(
            jax.random.PRNGKey(20260707), (drift_n_probes, data.ss_state.shape[0])
        )
        _drift_probes = drift_eps * _dz @ data.ergodic_cov_chol.T
        _drift_log_target = float(jnp.log(drift_target))

    return_metric = None
    if return_weight > 0.0:
        from deqn_jax.training.linearize import ergodic_state_std

        return_metric = RolloutBound(
            return_sigma[1], data.ss_state, ergodic_state_std(model)
        )

    def _return_probes(key: Array) -> Array:
        """Fresh ergodic-shaped deviations at uniform distances in ``return_sigma``."""
        assert return_metric is not None
        k_dir, k_dist = jax.random.split(key)
        n = data.ss_state.shape[0]
        dev = jax.random.normal(k_dir, (return_n_probes, n)) @ data.ergodic_cov_chol.T
        dist = jnp.sqrt(return_metric.mean_square(data.ss_state + dev))[:, None]
        target = jax.random.uniform(
            k_dist,
            (return_n_probes, 1),
            minval=return_sigma[0],
            maxval=return_sigma[1],
        )
        return data.ss_state + dev * target / dist

    # Fixed ergodic-shaped unit directions.
    _rsob_dirs = None
    if res_sobolev_weight > 0.0:
        _rq = jax.random.normal(
            jax.random.PRNGKey(20260708),
            (res_sobolev_n_dirs, data.ss_state.shape[0]),
        )
        _rd = _rq @ data.ergodic_cov_chol.T
        _rsob_dirs = _rd / (jnp.linalg.norm(_rd, axis=1, keepdims=True) + 1e-12)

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
        # Capture barrier_weight here: the trainer does not pass it to this callable.
        base_loss, eq_losses = _base_loss_fn(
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
            loss_choice=loss_choice,
            huber_delta=huber_delta,
        )

        _ss = jnp.mean(shock_scale) if jnp.ndim(shock_scale) > 0 else shock_scale
        aux_decay = jnp.maximum(aux_decay_floor, 1.0 - _ss)

        anchor = _anchor_loss(policy_fn, data, history_len=history_len)
        eq_losses["aux_anchor"] = anchor

        jac = _jac_loss(policy_fn, data, history_len=history_len)
        eq_losses["aux_jac"] = jac

        if jac_anchor_weight > 0.0:
            jac_anchor = _sobolev_anchor_loss(policy_fn, data, history_len=history_len)
            eq_losses["aux_jac_anchor"] = jac_anchor
        else:
            jac_anchor = jnp.array(0.0)

        defs = None
        if model_.composite_aux_fn is not None:
            cur_states = current_states(states)
            assert model_.definitions_fn is not None, (
                "composite loss aux hook requires a model with definitions_fn"
            )
            defs_fn_ = model_.definitions_fn
            defs = jax.vmap(
                lambda s: defs_fn_(
                    s, _make_markov_wrapper(policy_fn, history_len)(s), model_.constants
                )
            )(cur_states)

        if _drift_probes is not None:
            drift = _drift_loss(
                model_,
                policy_fn,
                data,
                _drift_probes,
                drift_horizon,
                _drift_log_target,
                history_len=history_len,
            )
            eq_losses["aux_drift"] = drift

        if return_metric is not None:
            return_key = jax.random.fold_in(key, _RETURN_KEY_TAG)

            def _returns():
                return _return_loss(
                    model_,
                    policy_fn,
                    return_metric,
                    _return_probes(return_key),
                    return_horizon,
                    history_len=history_len,
                )

            if return_every == 1:
                returns = _returns()
            else:
                # Drawn from the step's key: the loss has no step counter.
                due = jax.random.bernoulli(
                    jax.random.fold_in(return_key, 1), 1.0 / return_every
                )
                returns = jax.lax.cond(
                    due, _returns, lambda: jnp.zeros((), data.ss_state.dtype)
                )
            eq_losses["aux_return"] = returns

        if _rsob_dirs is not None:
            _cur = current_states(states)
            rsob = _residual_sobolev_loss(
                model_,
                policy_fn,
                _cur[:res_sobolev_n_states],
                quad_nodes,
                quad_weights,
                shock_scale,
                _rsob_dirs,
                history_len=history_len,
            )
            eq_losses["aux_res_sobolev"] = rsob

        total = base_loss
        total = total + aux_decay * anchor_weight * anchor
        total = total + aux_decay * jac_weight * jac
        if jac_anchor_weight > 0.0:
            total = total + aux_decay * jac_anchor_weight * jac_anchor
        if _drift_probes is not None:
            total = total + drift_weight * drift
        if return_metric is not None:
            total = total + return_weight * returns
        if _rsob_dirs is not None:
            total = total + res_sobolev_weight * rsob

        if model_.composite_aux_fn is not None:
            aux_entries, aux_total = model_.composite_aux_fn(
                model_,
                defs,
                data,
                {
                    "newton_weight": newton_weight,
                    "barrier_weight": barrier_weight,
                    "leverage_mult": leverage_mult,
                },
            )
            eq_losses.update(aux_entries)
            total = total + aux_total

        return total, eq_losses

    return composite_loss_fn
