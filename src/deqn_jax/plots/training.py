"""Single-run plots for ``history`` dicts (from ``train_from_config`` or ``parse_log``).

Expected keys: ``loss`` (per cycle), optional ``grad_norm``, optional ``episodes``
(falls back to 0..N-1), optional ``best`` ``(loss, episode)``.
"""

from __future__ import annotations

from typing import Mapping, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

from deqn_jax.plots._style import deqn_style, get_ax


def _x_axis(history: Mapping, fallback_len: int) -> np.ndarray:
    """Return ``history['episodes']`` if length matches, else ``0..fallback_len-1``."""
    eps = history.get("episodes")
    if eps is not None and len(eps) == fallback_len:
        return np.asarray(eps)
    return np.arange(fallback_len)


def plot_loss_curve(
    history: Mapping,
    *,
    ax: Optional[plt.Axes] = None,
    label: Optional[str] = None,
    color=None,
    log_y: bool = True,
    best_marker: bool = True,
) -> plt.Axes:
    """Plot ``history['loss']`` vs cycle, optionally marking ``history['best']``."""
    losses = np.asarray(history["loss"], dtype=float)
    x = _x_axis(history, len(losses))

    with deqn_style():
        ax = get_ax(ax, figsize=(7, 4))
        ax.plot(x, losses, color=color, label=label)
        if log_y:
            ax.set_yscale("log")
        ax.set_xlabel("Cycle")
        ax.set_ylabel("Training loss")

        best = history.get("best")
        if best_marker and best is not None:
            loss_b, ep_b = best
            ax.plot([ep_b], [loss_b], marker="o", color=color, markersize=6)

        if label is not None:
            ax.legend(loc="best")
    return ax


def plot_grad_norm(
    history: Mapping,
    *,
    ax: Optional[plt.Axes] = None,
    label: Optional[str] = None,
    color=None,
    log_y: bool = True,
) -> plt.Axes:
    """Plot ``history['grad_norm']`` vs cycle; raises ``KeyError`` if absent."""
    if "grad_norm" not in history:
        raise KeyError(
            "history is missing 'grad_norm'; plot_grad_norm needs it. "
            "Pre-v0.2.0 train logs may not include it."
        )
    grads = np.asarray(history["grad_norm"], dtype=float)
    x = _x_axis(history, len(grads))

    with deqn_style():
        ax = get_ax(ax, figsize=(7, 4))
        ax.plot(x, grads, color=color, label=label)
        if log_y:
            ax.set_yscale("log")
        ax.set_xlabel("Cycle")
        ax.set_ylabel("Gradient ℓ² norm")
        if label is not None:
            ax.legend(loc="best")
    return ax


def plot_per_equation_residuals(
    residuals_by_eq: Mapping[str, Sequence[float]],
    *,
    episodes: Optional[Sequence[int]] = None,
    ax: Optional[plt.Axes] = None,
    log_y: bool = True,
    max_eqs: Optional[int] = None,
) -> plt.Axes:
    """Overlay per-equation residual series ``{eq_name: [value_per_cycle]}`` (first ``max_eqs`` if set)."""
    if not residuals_by_eq:
        raise ValueError("residuals_by_eq is empty")

    items = list(residuals_by_eq.items())
    if max_eqs is not None:
        items = items[:max_eqs]

    with deqn_style():
        ax = get_ax(ax, figsize=(8, 5))
        cmap = plt.cm.tab20
        for i, (eq_name, series) in enumerate(items):
            series = np.asarray(series, dtype=float)
            x = np.asarray(episodes) if episodes is not None else np.arange(len(series))
            ax.plot(x, series, color=cmap(i % 20), label=eq_name, lw=1.1)
        if log_y:
            ax.set_yscale("log")
        ax.set_xlabel("Cycle")
        ax.set_ylabel("Per-equation residual")
        ax.legend(loc="upper right", ncol=2, fontsize=7)
    return ax
