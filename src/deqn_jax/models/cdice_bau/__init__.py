"""CDICE business-as-usual (Folini, Friedl, Kübler & Scheidegger, REStud 2024, Sec. 6 & App. D).

Annual multi-model-mean (``mmm_mmm``) calibration, deterministic, non-stationary
(no steady state; 500-year paths from 2015). 7 states (``k``, 3 carbon reservoirs,
2 temperatures, compressed clock ``tau``), 7 policies, 7 equilibrium conditions.
"""

from deqn_jax.models.cdice_bau.dynamics import step
from deqn_jax.models.cdice_bau.equations import (
    EQUATION_NAMES,
    definitions,
    equations,
)
from deqn_jax.models.cdice_bau.initial_state import init_state
from deqn_jax.models.cdice_bau.variables import (
    CONSTANTS,
    N_SHOCKS,
    POLICY_LOWER,
    POLICY_UPPER,
    SPEC,
)
from deqn_jax.types import ModelSpec

MODEL = ModelSpec(
    name="cdice_bau",
    n_states=SPEC.n_states,
    n_policies=SPEC.n_policies,
    n_shocks=N_SHOCKS,
    state_names=SPEC.state_names,
    policy_names=SPEC.policy_names,
    equation_names=EQUATION_NAMES,
    constants=CONSTANTS,
    equations_fn=equations,
    step_fn=step,
    steady_state_fn=None,
    init_state_fn=init_state,
    definitions_fn=definitions,
    policy_lower=POLICY_LOWER,
    policy_upper=POLICY_UPPER,
)
