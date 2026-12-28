"""NamedTuple pytrees shared by model, rollout and training code."""

from typing import Any, Callable, Dict, NamedTuple, Optional, Tuple

import jax.numpy as jnp
from jax import Array


class ModelSpec(NamedTuple):
    """Model callbacks and metadata; numerical callbacks are pure/JAX-compatible.

    Setup and logging hooks run outside JIT and may have side effects.
    """

    name: str
    n_states: int
    n_policies: int
    n_shocks: int

    # equations_fn(state, policy, next_state, next_policy, constants) -> {name: [batch]}.
    equations_fn: Callable[..., Dict[str, Array]]

    # step_fn(state, policy, shock, constants) -> next_state [batch, n_states].
    step_fn: Callable[..., Array]

    constants: Dict[str, float]

    # Metadata defaults to empty tuples; populated models use state/policy/equation order.
    state_names: Tuple[str, ...] = ()
    policy_names: Tuple[str, ...] = ()
    equation_names: Tuple[str, ...] = ()

    # steady_state_fn(constants) -> (ss_state [n_states], ss_policy [n_policies]).
    steady_state_fn: Optional[Callable[..., Tuple[Array, Array]]] = None

    # init_state_fn(key, batch_size, constants) -> states [batch, n_states].
    init_state_fn: Optional[Callable[..., Array]] = None

    # definitions_fn(state, policy, constants) -> named monitoring/bound quantities.
    definitions_fn: Optional[Callable[..., Dict[str, Any]]] = None

    # Two-stage residual: average inside_fn(s,p,s_next,p_next,c) over shocks first;
    # then combine_fn(s,p,E_inside,c) applies nonlinearities such as FB.
    # Nonlinear combine on a sampled mean can introduce Jensen bias.
    # Unset hooks use equations_fn directly.
    inside_fn: Optional[Callable[..., Dict[str, Array]]] = None
    combine_fn: Optional[Callable[..., Dict[str, Array]]] = None

    # Output bounds; enforced by the network, separately from soft definition penalties.
    policy_lower: Optional[Array] = None
    policy_upper: Optional[Array] = None

    # Residual-network links: linear is additive; log uses ss_i*exp(BK_log+MLP).
    # Log links bake in positivity. Length is n_policies; network.output_links
    # overrides the model default (None means all-linear).
    default_output_links: Optional[Tuple[str, ...]] = None

    # Finite-chain support requires BOTH fields: transition_matrix [K,K] and z_state_idx.
    # Rollout passes the categorical next-z index to step_fn; expectation enumerates
    # weighted next-z branches. Config mc resolves to discrete; Gaussian rules reject.
    transition_matrix: Optional[Array] = None
    z_state_idx: Optional[int] = None

    # clip_state_fn(state) -> state; evaluation/IRF safety only, not training.
    clip_state_fn: Optional[Callable[..., Array]] = None

    # state_barrier_fn(next_state) -> [batch] soft penalty when barrier_weight > 0.
    state_barrier_fn: Optional[Callable[..., Array]] = None

    shock_names: Optional[Tuple[str, ...]] = None

    # cycle_hook(train_state, model, episode) runs after scalar/histogram logging
    # every log_every and at the configured end; exceptions warn, do not stop training.
    cycle_hook: Optional[Callable[..., None]] = None

    # {name: {lower/upper, penalty_lower/upper}} for definitions_fn quantities.
    # Add penalty_lower*mean(relu(lower-value)**2), similarly for upper;
    # missing coefficients use 1/(bound**2+1e-30). Missing quantity names are skipped.
    definition_bounds: Optional[Dict[str, Dict[str, float]]] = None

    # setup_fn(model, config) -> calibrated model before training, outside JIT.
    setup_fn: Optional[Callable[..., "ModelSpec"]] = None

    # scalar_diagnostics_fn(model, policy_fn, states, policy_out, defs) -> scalar dict.
    # Runs with logging only if definitions_fn exists; exceptions warn and continue.
    # Sequence diagnostics use a constant-history policy wrapper.
    scalar_diagnostics_fn: Optional[Callable[..., Dict[str, float]]] = None

    # composite_aux_fn(model, defs, CompositeData, weights) -> (aux_entries, total).
    # Hook applies its own weights; aux_* entries are logged, excluded from equation
    # reweighting/surgery. Called inside the composite loss after generic terms.
    composite_aux_fn: Optional[Callable[..., Tuple[Dict[str, Array], Array]]] = None

    # composite_aux_constants_fn(model) -> dict, precomputed outside JIT for aux_constants.
    composite_aux_constants_fn: Optional[Callable[..., Dict[str, Any]]] = None

    # anchor_gate_fn(points [N,S], linear_policy [N,P], constants) -> weights [N].
    # Computed once when anchor_gate is enabled; gates value/per-anchor Jacobian
    # losses where linearization is invalid, not the SS-only Jacobian term.
    anchor_gate_fn: Optional[Callable[..., Array]] = None

    # anchor_slope_fn(constants) -> P [n_policies, n_states], solved together with
    # steady_state_fn's point; linearize_model uses it instead of Blanchard-Kahn.
    anchor_slope_fn: Optional[Callable[..., Array]] = None


class ReweightState(NamedTuple):
    """Adaptive equation-weight history; initialized by the first adaptive update."""

    # Running weights [n_eq], initialized to ones.
    running_ema: Array
    # Previous update losses [n_eq].
    prev_losses: Array
    # First-step losses [n_eq], populated only by relobralo.
    init_losses: Array
    # Scalar bool; any adaptive update sets it.
    initialized: Array


def make_reweight_state(n_equations: int) -> "ReweightState":
    """Initialize n_equations weights to one and loss history to zero."""
    return ReweightState(
        running_ema=jnp.ones(n_equations),
        prev_losses=jnp.zeros(n_equations),
        init_losses=jnp.zeros(n_equations),
        initialized=jnp.array(False),
    )


class ReplayState(NamedTuple):
    """Fixed-shape float32 ring buffer, serialized with TrainState on checkpoint resume."""

    # [capacity, n_states], float32; writes begin at write_idx and wrap.
    buffer: Array
    # [capacity], float32; write-time sum of squared residuals.
    # Sample probability is proportional to (priority+eps)**alpha.
    priorities: Array
    # Scalar int32 modulo capacity.
    write_idx: Array
    # Scalar int32 capped at capacity; masks unfilled sampling rows.
    n_filled: Array


def make_replay_state(capacity: int, n_states: int) -> "ReplayState":
    """Allocate an empty float32 replay ring with int32 cursor and fill count."""
    return ReplayState(
        buffer=jnp.zeros((capacity, n_states), dtype=jnp.float32),
        priorities=jnp.zeros((capacity,), dtype=jnp.float32),
        write_idx=jnp.array(0, dtype=jnp.int32),
        n_filled=jnp.array(0, dtype=jnp.int32),
    )


class TrainState(NamedTuple):
    """Dynamic training snapshot; Python cycle/controllers remain outside JIT."""

    params: Any
    opt_state: Any
    # Rollout seed states [sim_batch, n_states], using s_{T-1} from the last cycle.
    episode_state: Array
    key: Array
    # Gradient-step count; episode counts outer rollout/sweep cycles.
    step: int
    episode: int
    # [n_eq] in model.equation_names order.
    loss_weights: Array
    reweight_state: ReweightState
    # Frozen target-policy copy; None disables.
    target_params: Any = None
    # Optional second module; ignored by the default training loop.
    aux_params: Any = None
    # Final rollout history [sim_batch,H,n_states], passed as-is to the next rollout.
    # None for history_len=1; sequence resets rebuild selected rows' histories.
    history_state: Any = None
    # ReplayState when enabled, otherwise None; cycle hooks write/mix it once per rollout.
    replay_state: Any = None


class EpisodeState(NamedTuple):
    """lax.scan carry for simulation."""

    # Current states [batch, n_states].
    state: Array
    # PRNG key for simulation shocks.
    key: Array


class Metrics(NamedTuple):
    """Step losses and unclipped scalar-gradient norm, optionally with aux_* entries.

    residuals contains loss scalars, not signed equation residuals. At cycle
    level, losses average over minibatches and grad_norm is their maximum;
    rollout_replacements counts guarded seeds and next-state proposals if enabled.
    """

    loss: Array
    residuals: Optional[Dict[str, Array]] = None
    grad_norm: Optional[Array] = None
    rollout_replacements: Optional[Array] = None
