"""Variables for ``bm_labor_constrained``: ``bm_labor`` with labor output ceiling ``L_OUT_BOUND=1.01`` and FB cap ``L_max=1.02`` (slack by construction; graph @aleph/deqn, node #62)."""

import numpy as np

from deqn_jax.models.bm_labor.variables import CONSTANTS as _BM_LABOR_CONSTANTS
from deqn_jax.models.variable_spec import VariableSpec

SPEC = VariableSpec(state_names=("k", "z"), policy_names=("sav_rate", "L"))

L_OUT_BOUND = 1.01
L_MAX = 1.02
CONSTANTS = {**_BM_LABOR_CONSTANTS, "L_max": L_MAX}

POLICY_LOWER = np.array([1e-6, 1e-6], dtype=np.float64)
POLICY_UPPER = np.array([1 - 1e-6, L_OUT_BOUND], dtype=np.float64)

N_SHOCKS = 1

DESCRIPTION = (
    "Brock-Mirman with endogenous labor and an upper labor cap (Fischer-Burmeister)"
)
