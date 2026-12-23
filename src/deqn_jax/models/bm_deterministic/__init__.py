"""Deterministic Brock-Mirman (1972): 1 state ``k``, 1 policy ``sav_rate``, 0 shocks.

At ``delta=1, gamma=1``, exact policy is ``sav_rate* = alpha * beta``. Train with
``initialize_each_episode=True, episode_length=1`` so the attractor does not
collapse the state grid. Refs: Brock & Mirman (1972); Azinovic et al. (2022).
"""

from deqn_jax.models.bm_deterministic.dynamics import step
from deqn_jax.models.bm_deterministic.equations import (
    EQUATION_NAMES,
    definitions,
    equations,
)
from deqn_jax.models.bm_deterministic.hooks import make_cycle_hook
from deqn_jax.models.bm_deterministic.steady_state import init_state, steady_state
from deqn_jax.models.bm_deterministic.variables import (
    CONSTANTS,
    N_SHOCKS,
    POLICY_LOWER,
    POLICY_UPPER,
    SPEC,
)
from deqn_jax.types import ModelSpec

MODEL = ModelSpec(
    name="bm_deterministic",
    n_states=SPEC.n_states,
    n_policies=SPEC.n_policies,
    n_shocks=N_SHOCKS,
    state_names=SPEC.state_names,
    policy_names=SPEC.policy_names,
    equation_names=EQUATION_NAMES,
    constants=CONSTANTS,
    equations_fn=equations,
    step_fn=step,
    steady_state_fn=steady_state,
    init_state_fn=init_state,
    definitions_fn=definitions,
    policy_lower=POLICY_LOWER,
    policy_upper=POLICY_UPPER,
    cycle_hook=make_cycle_hook(),  # default: writes to ./figures/bm_deterministic
)
