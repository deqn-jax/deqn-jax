"""Variable specification and constants for Disaster (NK-DSGE) model."""

import numpy as np

from deqn_jax.models.variable_spec import VariableSpec

SPEC = VariableSpec(
    state_names=(
        "pi_lag",
        "k_lag",
        "c_lag",
        "q_lag",
        "i_lag",
        "R_lag",
        "w_tilda_lag",
        "L_lag",
        "eps",
        "mu_ups",
        "g",
        "mu_z",
        "m_p",
    ),
    policy_names=(
        "lambda_z",
        "i",
        "pi",
        "c",
        "w_tilda",
        "h",
        "F_w",
        "F_p",
        "q",
        "K_p",
        "K_w",
    ),
)

CONSTANTS = {
    # Preferences
    "beta": 0.9985,
    "b": 0.74,
    "sigma_L": 1.0,
    "psi_L": 0.7705,
    # Production
    "alpha": 0.4,
    "delta": 0.025,
    "kappa": 2.0,
    "Phi": 0.606,
    # Price/wage setting (xi=0.6 is required for BK determinacy here: 13 stable eigenvalues)
    "lambda_f": 1.2,
    "lambda_w": 1.2,
    "xi_p": 0.6,
    "xi_w": 0.6,
    "iota": 0.9,
    "iota_w": 0.49,
    "iota_mu": 0.94,
    # Monetary policy
    "rho_p": 0.85,
    "alpha_pi": 1.5,
    "alpha_y": 0.36,
    # Effective lower bound on gross nominal rate (1.0 = 0% ZLB), soft-floored in definitions().
    "R_lb": 1.0,
    "R_lb_sharpness": 500.0,
    # Taxes
    "tau_c": 0.047,
    "tau_k": 0.32,
    "tau_l": 0.24,
    # Financial frictions
    "Theta": 0.005,
    "gamma_e": 0.985,
    "w_e": 0.005,
    "sigma_omega": 0.26822,
    "mu_mon": 0.22,
    # Steady states
    "pi_ss": 1.006,
    "mu_z_ss": 1.0041,
    # Derived Taylor targets from steady_state.consistent_targets so SS sits at pi_ss.
    "R_ss": 1.0116024777734063,
    "y_ss": 3.0177148930958593,
    "g_ss": 0.616,
    # Shock parameters
    "rho_eps": 0.809,
    "sigma_eps": 0.0046,
    "rho_mu_ups": 0.987,
    "sigma_mu_ups": 0.004,
    "rho_mu_z": 0.146,
    "sigma_mu_z": 0.00715,
    "rho_g": 0.94,
    "sigma_g": 0.023,
    "sigma_mp": 0.0049,
    # Disaster parameters: prob per quarter; capital multiplied by exp(-theta_disaster).
    "p_disaster": 0.0,
    "theta_disaster": 0.05,
}

STEADY_STATE = {
    # 6-digit reference SS at CONSTANTS; policy entries seed steady_state._solve_steady_state.
    "pi_lag": 1.006,
    "k_lag": 27.577678,
    "c_lag": 1.602481,
    "q_lag": 1.0,
    "i_lag": 0.799234,
    "R_lag": 1.011642,
    "w_tilda_lag": 1.923428,
    "L_lag": 1.965719,
    "eps": 1.0,
    "mu_ups": 1.0,
    "g": 0.616,
    "mu_z": 1.0041,
    "m_p": 0.0,
    "lambda_z": 0.598524,
    "i": 0.799234,
    "pi": 1.006,
    "c": 1.602481,
    "w_tilda": 1.923428,
    "h": 0.946269,
    "F_w": 0.894732,
    "F_p": 4.529869,
    "q": 1.0,
    "K_p": 4.529866,
    "K_w": 2.233541,
}

# omega_bar SS value (computed analytically from bank participation constraint)
OMEGA_BAR_SS = 0.488466

# pi upper=1.1 is pinned at the Calvo validity edge (K_p_inner > 0 requires pi < ~1.1*pi_tilda).
# NumPy float64 so bounds are not truncated to float32 before x64 is enabled.
POLICY_LOWER = np.array([0.2, 0.4, 0.95, 0.3, 1.0, 0.6, 0.3, 2.0, 0.5, 1.0, 0.5])
_inf = float("inf")
POLICY_UPPER = np.array(
    [_inf, _inf, 1.1, _inf, _inf, _inf, _inf, _inf, _inf, _inf, _inf]
)

N_SHOCKS = 5

DESCRIPTION = "NK-DSGE with financial frictions"
