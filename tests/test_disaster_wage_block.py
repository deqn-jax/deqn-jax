"""Independent off-steady-state checks for the disaster model's Calvo wage block.

Verifies ``definitions``, ``equations``, ``_eq4_diagnostics``, and
``CalvoWage`` against a standalone NumPy oracle derived directly from
nominal wage growth and indexation without reusing model helpers.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from deqn_jax.models.disaster import MODEL as model
from deqn_jax.models.disaster.diagnostics import _eq4_diagnostics
from deqn_jax.models.disaster.equations import definitions, equations
from deqn_jax.models.disaster.reparams import CalvoWage
from deqn_jax.models.disaster.variables import SPEC

# Frozen off-steady-state state/policy/next-state/next-policy point.
# N is the zero-shock step output of (S, P); current, next, and long-run
# trend growth are 1.025, 1.0071245702319467, and 1.0041 (all distinct).
S = [1.003, 27.4, 1.60, 1.0, 0.80, 1.012, 1.90, 1.96, 1.0, 1.0, 0.616, 1.025, 0.0]
P = [0.61, 0.81, 1.012, 1.59, 2.0835, 0.93, 0.88, 4.53, 1.0, 4.56, 2.2]
N = [
    1.0120077595743542,
    26.872494042694782,
    1.5900004752432269,
    1.0000007449170143,
    0.8100019270399077,
    1.0132744364631243,
    2.083500490316511,
    1.941483249173288,
    0.9999999999972227,
    0.9999999999972227,
    0.615999086121465,
    1.0071245702319467,
    0.0,
]
V = [0.60, 0.79, 1.009, 1.61, 2.10, 0.95, 0.91, 4.55, 1.0, 4.54, 2.32]


def _wage_oracle(s, p, n, v, fault=""):
    """Independent scalar reference derived from W_t = P_t * Z_t * w_tilda_t."""
    beta, xi, markup, nu, tax = 0.9985, 0.6, 1.2, 2.0, 0.24
    a = 1.0 / (1.0 - markup)
    b = a - 1.0

    def period(state, pol, growth):
        price, w = pol[2], pol[4]
        gross = price * (1.0 if fault == "omit" else growth) * w / state[6]
        trend = 1.0041 if fault == "ss" else growth**0.94 * 1.0041**0.06
        index = 1.006**0.49 * state[0] ** 0.51 * trend
        return gross, index / gross, index / (price * growth)

    pw, q, _ = period(s, p, s[11])
    _, q1, pay1 = period(n, v, s[11] if fault == "current" else n[11])
    inner = (1.0 - xi * q**a) / (1.0 - xi)
    soft = 0.01 + np.logaddexp(0.0, 10.0 * (inner - 0.01)) / 10.0
    demand = q1**b
    f = (1.0 - tax) * p[0] * p[5] / markup + beta * xi * pay1 * demand * v[6]
    k = p[5] ** nu + beta * xi * demand**nu * v[10]
    return np.array(
        [
            pw,
            q,
            inner,
            soft,
            f / (p[6] + 1e-8) - 1.0,
            k / (p[10] + 1e-8) - 1.0,
            q1,
            demand**nu,
            k - p[5] ** nu,
            np.log(k / p[10]),
        ]
    )


def test_wage_block_matches_independent_oracle():
    s, p, n, v = map(jnp.asarray, (S, P, N, V))
    assert s.dtype == jnp.float64
    c = model.constants
    d = definitions(s, p, c)
    r = equations(s, p, n, v, c)

    np.testing.assert_allclose(
        model.step_fn(s[None], p[None], jnp.zeros((1, 5)), c)[0],
        n,
        rtol=0,
        atol=2e-14,
    )

    g = _eq4_diagnostics(
        model,
        lambda _: v,
        s[None],
        p[None],
        {key: val[None] for key, val in d.items()},
    )
    a = _wage_oracle(S, P, N, V)
    actual = np.array(
        [
            d["pi_w"],
            d["wage_index_ratio"],
            d["K_w_inner"],
            r["eq3_wage_phillips_F"],
            r["eq4b_Kw_recursion"],
            g["ratio_base_mean"],
            g["eq4_ratio_mean"],
            g["expect_term_mean"],
            g["log_residual_mean"],
        ]
    )
    np.testing.assert_allclose(actual, np.delete(a, 2), rtol=0, atol=3e-14)
    assert g["K_w_inner_floor_frac"] == float(a[2] < 0.02)

    for fault in ("omit", "ss", "current"):
        z = _wage_oracle(S, P, N, V, fault)
        assert min(abs(z[4:6] - a[4:6])) > 1e-4

    cw = CalvoWage.from_model(model)
    inner_bk = float(cw.bk_target(p, s))
    rec = cw.recover(p.at[4].set(a[2]), s)
    np.testing.assert_allclose(inner_bk, a[2], rtol=0, atol=1e-11)
    np.testing.assert_allclose(rec[4], P[4], rtol=0, atol=3e-12)
    np.testing.assert_allclose(
        rec[10], a[2] ** (-1.4) * P[4] * P[6] / 0.7705, rtol=4e-12
    )

    # Tighter comparisons accounting for the reparameterisation's 1e-12 guards
    q_bk = a[1] * (1.0 + 1e-12 / S[6])
    np.testing.assert_allclose(
        inner_bk, (1.0 - 0.6 * q_bk ** (-5.0)) / 0.4, atol=2e-14, rtol=0
    )
    np.testing.assert_allclose(
        rec[4], P[4] * P[2] * S[11] / (P[2] * S[11] + 1e-12), atol=2e-14, rtol=0
    )


@pytest.mark.parametrize("mu_z", [0.985, 1.0041, 1.025])
def test_calvo_wage_round_trip_across_growth(mu_z):
    """CalvoWage bk_target <-> recover round-trips across realized growth
    rates and matches definitions()'s wage_index_ratio and eq4a."""
    c = model.constants
    ss_state, ss_policy = model.steady_state_fn(c)
    s = jnp.asarray(ss_state, dtype=jnp.float64)
    p = jnp.asarray(ss_policy, dtype=jnp.float64)

    mu_z_idx = SPEC.state_names.index("mu_z")
    pi_lag_idx = SPEC.state_names.index("pi_lag")
    w_lag_idx = SPEC.state_names.index("w_tilda_lag")
    w_idx = SPEC.policy_names.index("w_tilda")
    pi_idx = SPEC.policy_names.index("pi")

    # Perturb growth and wage slightly off-SS so growth-indexation differences
    # do not cancel out.
    s = s.at[mu_z_idx].set(mu_z).at[pi_lag_idx].set(1.003).at[w_lag_idx].set(1.91)
    p = p.at[w_idx].set(1.93).at[pi_idx].set(1.008)

    cw = CalvoWage.from_model(model)
    d = definitions(s, p, c)
    raw_inner_from_defs = (
        1.0 - c["xi_w"] * d["wage_index_ratio"] ** (1.0 / (1.0 - c["lambda_w"]))
    ) / (1.0 - c["xi_w"])

    inner_bk = cw.bk_target(p, s)
    np.testing.assert_allclose(
        float(inner_bk), float(raw_inner_from_defs), rtol=0, atol=1e-11
    )

    rec = cw.recover(p.at[cw.slot].set(inner_bk), s)
    np.testing.assert_allclose(float(rec[w_idx]), float(p[w_idx]), rtol=0, atol=5e-12)

    d_rec = definitions(s, rec, c)
    soft_inner = 0.01 + np.logaddexp(0.0, 10.0 * (float(inner_bk) - 0.01)) / 10.0
    np.testing.assert_allclose(
        float(d_rec["K_w_inner"]), soft_inner, rtol=0, atol=1e-11
    )

    r_rec = equations(s, rec, s, rec, c)
    # K_w uses raw inner_bk while eq4a uses soft_inner, leaving the soft-floor wedge
    expected_eq4a = (1.0 - c["lambda_w"] * (1.0 + c["sigma_L"])) * np.log(
        float(inner_bk) / soft_inner
    )
    np.testing.assert_allclose(
        float(r_rec["eq4a_Kw_definition"]), expected_eq4a, rtol=0, atol=1e-8
    )
