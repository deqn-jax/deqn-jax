"""Shock × variable grid plots for ``run_irf`` / ``run_girf`` outputs.

Panels plot percent deviation from ``t=0``, switching to absolute deviation
when ``|series[0]| < 1e-3`` (e.g. log-deviation states or GIRF series).
"""

from __future__ import annotations

from typing import Mapping, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

from deqn_jax.plots._style import deqn_style


def _deviation(series: np.ndarray, ss_floor: float = 1e-3):
    """Return ``(dev, unit)`` from ``series[0]``: percent, or absolute if ``|series[0]| < ss_floor``."""
    ss = series[0]
    if abs(ss) < ss_floor:
        return series - ss, ""
    return (series - ss) / abs(ss) * 100, "%"


def plot_irf_grid(
    irf_by_shock: Mapping[str, Mapping[str, Sequence[float]]],
    *,
    variables: Sequence[str] = ("y_gdp", "pi", "R", "i", "c", "K_p"),
    shock_labels: Optional[Mapping[str, str]] = None,
    var_labels: Optional[Mapping[str, str]] = None,
    title: str = "Impulse responses (dev. from steady state)",
    mark_t1: bool = True,
    row_height: float = 2.0,
    col_width: float = 3.0,
) -> plt.Figure:
    """Render a shock × variable IRF grid from ``{shock: {var: series}}``.

    ``shock_labels`` and ``var_labels`` override built-in macro defaults (falling
    back to raw names). ``mark_t1`` annotates the impact value at ``t=1``.
    """
    shocks = list(irf_by_shock.keys())
    nrows = len(shocks)
    ncols = len(variables)
    if nrows == 0:
        raise ValueError("irf_by_shock is empty")

    default_labels = {
        "eps": r"Transitory TFP ($\varepsilon$)",
        "mu_ups": r"Investment-specific ($\mu_\Upsilon$)",
        "mu_z": r"Permanent growth ($\mu_z$)",
        "g": r"Government spending ($g$)",
        "m_p": r"Monetary policy ($m^p$)",
    }
    labels = {**default_labels, **(shock_labels or {})}

    default_var_labels = {
        "k": "capital",
        "K": "capital",
        "K_p": r"Calvo price term ($K_p$)",
        "z": "log TFP (state)",
        "Z": "TFP level",
        "c": "consumption",
        "i": "investment",
        "pi": "inflation",
        "R": "policy rate",
        "y": "output",
        "y_gdp": "output",
        "L": "labor",
        "w": "wage",
        "mpk": "MPK",
        "sav_rate": "savings rate",
    }
    vlabels = {**default_var_labels, **(var_labels or {})}

    with deqn_style():
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(col_width * ncols, row_height * nrows),
            sharex=True,
            squeeze=False,
        )

        for i, shock in enumerate(shocks):
            shock_data = irf_by_shock[shock]
            period_series = shock_data.get("period")
            if period_series is None:
                first_var = variables[0]
                period_series = list(range(len(shock_data[first_var])))
            periods = np.asarray(period_series, dtype=int)

            for j, var in enumerate(variables):
                ax = axes[i, j]
                if var not in shock_data:
                    ax.axis("off")
                    continue
                series = np.asarray(shock_data[var], dtype=float)
                dev, unit = _deviation(series)
                ax.plot(periods, dev, lw=1.3)
                ax.axhline(0, color="gray", lw=0.5, ls="--")
                if mark_t1 and len(dev) > 1:
                    ax.annotate(
                        f"t=1: {dev[1]:+.3g}{unit}",
                        xy=(periods[1], dev[1]),
                        xytext=(6, dev[1]),
                        fontsize=7,
                        arrowprops=dict(arrowstyle="->", lw=0.4),
                    )
                if i == 0:
                    ax.set_title(vlabels.get(var, var), fontsize=9)
                if j == 0:
                    ax.set_ylabel(labels.get(shock, shock), fontsize=8)
                ax.tick_params(labelsize=7)

        for ax in axes[-1]:
            ax.set_xlabel("Period", fontsize=8)

        fig.suptitle(title, fontsize=11, y=1.00)
        fig.tight_layout()
    return fig
