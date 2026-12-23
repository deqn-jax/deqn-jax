"""Evaluation suite (Azinovic et al. 2022, Den Haan & Marcet 1994): Euler errors, moments, stability, and Dynare checks."""

from deqn_jax.evaluate.cli import run_evaluate_cli
from deqn_jax.evaluate.diagnostics import (
    euler_equation_errors,
    market_clearing_errors,
    print_euler_errors,
    print_moments,
    simulated_moments,
    stability_check,
)
from deqn_jax.evaluate.dynare import (
    compare_to_dynare_ghx,
    compare_to_dynare_irfs,
    compare_to_dynare_moments,
    print_dynare_comparison,
)

__all__ = [
    "euler_equation_errors",
    "market_clearing_errors",
    "simulated_moments",
    "stability_check",
    "print_euler_errors",
    "print_moments",
    "compare_to_dynare_moments",
    "compare_to_dynare_ghx",
    "compare_to_dynare_irfs",
    "print_dynare_comparison",
    "run_evaluate_cli",
]
