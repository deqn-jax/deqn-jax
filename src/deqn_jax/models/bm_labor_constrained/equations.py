"""Equations for ``bm_labor_constrained``: capital Euler from ``bm_labor`` + FB KKT for ``L <= L_max``.

``labor_foc = fb(slack, wedge)`` with ``slack = L_max - L`` and
``wedge = w * u'(c) / (psi * L^theta) - 1``. Interior: ``L < L_max`` and the labor
FOC holds, ``wedge = 0``. Binding: ``L = L_max`` and ``wedge > 0``, the household
would work more at this wage.
"""

from typing import Dict

import jax.numpy as jnp
from jax import Array

from deqn_jax.models._complementarity import fischer_burmeister
from deqn_jax.models.bm_labor.equations import definitions
from deqn_jax.models.bm_labor_constrained.variables import SPEC

EQUATION_NAMES = ("euler", "labor_foc")


def equations(
    state: Array,
    policy: Array,
    next_state: Array,
    next_policy: Array,
    constants: Dict,
) -> Dict[str, Array]:
    beta = constants["beta"]
    delta = constants["delta"]
    psi = constants["psi"]
    theta = constants["theta"]
    L_max = constants["L_max"]

    p = SPEC.unpack_policy(policy)
    defs = definitions(state, policy, constants)
    next_defs = definitions(next_state, next_policy, constants)

    u_c = defs["u_c"]
    w = defs["w"]
    u_c_next = next_defs["u_c"]
    mpk_next = next_defs["mpk"]

    euler = u_c - beta * u_c_next * (1.0 + mpk_next - delta)

    slack = L_max - p.L
    wedge = w * u_c / (psi * jnp.power(p.L, theta)) - 1.0
    labor_foc = fischer_burmeister(slack, wedge)

    return {"euler": euler, "labor_foc": labor_foc}
