"""Plotting helpers for training histories, IRFs, and solution checks.

``plot_*`` functions take in-memory dicts or ``SolutionCheck`` objects and
return a ``matplotlib`` ``Axes`` (single-panel, accepting ``ax``) or ``Figure``
(multi-panel). Log-file parsing lives in ``deqn_jax.plots.compare``.
"""

from deqn_jax.plots.compare import (
    parse_log,
    parse_log_single,
    plot_multi_run_loss,
    plot_schedule_alignment,
)
from deqn_jax.plots.irf import (
    plot_irf_grid,
)
from deqn_jax.plots.training import (
    plot_grad_norm,
    plot_loss_curve,
    plot_per_equation_residuals,
)

__all__ = [
    "plot_loss_curve",
    "plot_per_equation_residuals",
    "plot_grad_norm",
    "plot_irf_grid",
    "parse_log",
    "parse_log_single",
    "plot_multi_run_loss",
    "plot_schedule_alignment",
]
