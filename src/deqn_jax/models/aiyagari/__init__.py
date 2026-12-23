"""Unregistered partial-equilibrium Aiyagari (1994) savings model (state ``(k, a)``, policy ``c_share``, ``k >= 0``).

To register: add ``DESCRIPTION`` in ``variables.py``, add ``"aiyagari"`` to
``_BUILTIN_MODELS`` in ``deqn_jax/models/__init__.py``, and add tests.
"""

from deqn_jax.models.aiyagari.dynamics import step
from deqn_jax.models.aiyagari.equations import EQUATION_NAMES, definitions, equations
from deqn_jax.models.aiyagari.steady_state import init_state, steady_state
from deqn_jax.models.aiyagari.variables import (
    CONSTANTS,
    N_SHOCKS,
    POLICY_LOWER,
    POLICY_UPPER,
    SPEC,
)
from deqn_jax.types import ModelSpec

MODEL = ModelSpec(
    name="aiyagari",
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
)
