"""Training console output and metric/hook reporting, outside JIT."""

import re
import time
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from deqn_jax.training.history import make_constant_history
from deqn_jax.training.loss import QUADRATURE_EXPECTATION_TYPES
from deqn_jax.types import ModelSpec, TrainState

# Disaster runs: at most 0.0013% in the seven sound seeds, 3.4% in the failed one.
_RUNAWAY_SHARE = 1e-3


def strip_eq_prefix(name: str) -> str:
    """Strip 'eq1_', 'eq12_' numeric prefixes from equation names."""
    return re.sub(r"^eq\d+_", "", name)


def print_residual_table(items: list, n_cols: int = 3):
    """Print residuals as an aligned multi-column table."""
    name_width = max(len(n) for n, _ in items)
    rows = (len(items) + n_cols - 1) // n_cols
    for r in range(rows):
        parts = []
        for c in range(n_cols):
            idx = r + c * rows
            if idx < len(items):
                n, v = items[idx]
                parts.append(f"{n:<{name_width}} {v:>9.2e}")
        print("    " + "   ".join(parts))


def count_params(model: eqx.Module) -> int:
    """Count elements in all array leaves, including non-trainable arrays."""
    params = eqx.filter(model, eqx.is_array)
    leaves = jax.tree_util.tree_leaves(params)
    return sum(x.size for x in leaves)


def _network_shape_str(model_spec: ModelSpec, hidden_sizes) -> str:
    """Format network shape as e.g. '2 -> 64 -> 64 -> 1'."""
    if isinstance(hidden_sizes, int):
        hidden_sizes = (hidden_sizes,)
    sizes = [model_spec.n_states] + list(hidden_sizes) + [model_spec.n_policies]
    return " → ".join(str(s) for s in sizes)


def _format_time(seconds: float) -> str:
    """Format seconds as a human-readable duration string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds / 60:.1f}m"
    else:
        return f"{seconds / 3600:.1f}h"


def format_expectations_label(
    exp_type: str,
    model_spec: ModelSpec,
    mc_samples: int,
    n_quadrature_points: int,
    quad: Optional[Tuple[Any, Any]],
) -> str:
    """Describe the expectation operator actually active in the training loop."""
    if exp_type == "discrete":
        n_states = int(jnp.asarray(model_spec.transition_matrix).shape[0])
        return f"discrete ({n_states}-state Markov chain)"
    if quad is not None:
        n_nodes = quad[0].shape[0]
        if exp_type == "monomial":
            return f"monomial ({n_nodes} nodes)"
        return (
            f"Gauss-Hermite ({n_quadrature_points}^{model_spec.n_shocks}"
            f" = {n_nodes} nodes)"
        )
    if exp_type in QUADRATURE_EXPECTATION_TYPES:
        return f"{mc_samples} MC samples (fallback from {exp_type})"
    if model_spec.n_shocks == 0:
        return "deterministic (no shocks)"
    return f"{mc_samples} MC samples"


def format_warm_start_label(config, model_spec: ModelSpec, policy_net: Any) -> str:
    """Describe whether warm start actually ran and with which target."""
    if not config.warm_start:
        return "no"
    if config.resume:
        return "skipped (resumed)"
    if hasattr(policy_net, "P"):
        return "skipped (anchored at linear policy)"
    if model_spec.steady_state_fn is None:
        return "skipped (no steady_state_fn)"
    if config.warm_start_dynare:
        return "yes (Dynare)"
    if config.warm_start_linearize:
        return "yes (linearized)"
    return "yes (steady state)"


def print_header(
    model_spec: ModelSpec,
    optimizer: str,
    learning_rate: float,
    hidden_sizes: Tuple[int, ...],
    n_params: int,
    batch_size: int,
    mc_samples: int,
    warm_start: Union[bool, str],
    grad_clip: Optional[float],
    loss_reweight: str,
    fp64: bool,
    lr_schedule: str = "constant",
    lr_warmup: int = 0,
    lr_min_factor: float = 0.0,
    net_type: str = "mlp",
    history_len: int = 1,
    expectations: Optional[str] = None,
):
    """Print rich training header."""
    eq_names = list(model_spec.equation_names or [])
    if not eq_names:
        eq_names = ["(auto-discovered)"]

    precision = "float64" if fp64 else "float32"
    ws_str = (
        warm_start if isinstance(warm_start, str) else ("yes" if warm_start else "no")
    )
    exp_str = expectations if expectations is not None else f"{mc_samples} MC samples"
    clip_str = str(grad_clip) if grad_clip else "none"
    reweight_str = loss_reweight if loss_reweight != "none" else "none"

    w = 60
    print("=" * w)
    print("DEQN-JAX Training")
    print("=" * w)
    print(f"  Model:           {model_spec.name}")
    learning_rate = float(learning_rate)
    lr_str = f"lr={learning_rate:.0e}"
    if lr_schedule != "constant":
        lr_str += f", {lr_schedule}"
        if lr_warmup > 0:
            lr_str += f", warmup={lr_warmup}"
        lr_str += f", min={learning_rate * float(lr_min_factor):.0e}"
    print(f"  Optimizer:       {optimizer} ({lr_str})")
    print(f"  Precision:       {precision}")
    net_str = _network_shape_str(model_spec, hidden_sizes)
    if net_type != "mlp":
        net_str = f"{net_type.upper()} {net_str} (H={history_len})"
    print(f"  Network:         {net_str}")
    print(f"  Parameters:      {n_params:,}")
    print(f"  Batch size:      {batch_size}")
    print(f"  Expectations:    {exp_str}")
    print(f"  Warm start:      {ws_str}")
    if grad_clip:
        print(f"  Grad clip:       {clip_str}")
    if loss_reweight != "none":
        print(f"  Reweighting:     {reweight_str}")
    print("=" * w)


def print_final(
    elapsed: float,
    episodes: int,
    final_loss: float,
    final_residuals: Optional[Dict[str, float]],
):
    """Print final training summary."""
    eps_per_sec = episodes / elapsed if elapsed > 0 else 0
    w = 60
    print("=" * w)
    print(f"Training complete in {_format_time(elapsed)} ({eps_per_sec:.0f} ep/s)")
    print(f"Final loss: {final_loss:.2e}")
    if final_residuals:
        eq_items = [
            (strip_eq_prefix(k), float(v))
            for k, v in final_residuals.items()
            if not k.startswith("aux_")
        ]
        aux_items = [
            (k[4:], float(v))
            for k, v in final_residuals.items()
            if k.startswith("aux_")
        ]
        if len(eq_items) <= 3:
            for n, v in eq_items:
                print(f"  {n}: {v:.2e}")
        else:
            print_residual_table(eq_items)
        if aux_items:
            print("  aux: " + "  ".join(f"{n}={v:.2e}" for n, v in aux_items))
    print("=" * w)


def runaway_warning(
    replacements: Sequence[int], n_paths: int, episode_length: int
) -> Optional[str]:
    """Warn if rollouts still ran away in the last tenth of the episodes.

    Restarts hide runaway paths from the loss, so a policy that is unstable
    without them can finish with a small loss.
    """
    if not replacements:
        return None
    tail = replacements[-max(1, len(replacements) // 10) :]
    share = sum(tail) / (len(tail) * n_paths * episode_length)
    if share <= _RUNAWAY_SHARE:
        return None
    return (
        f"WARNING: training paths were still running away at the end: "
        f"{share:.2%} of simulated states in the last {len(tail)} episode(s) were "
        "restarted by rollout_max_sigma. Without restarts this policy may leave "
        "the steady state; do not trust its small loss, simulate it first."
    )


def log_episode(
    config,
    model: ModelSpec,
    state: TrainState,
    metrics,
    ep_num: int,
    total_episodes: int,
    start_episode: int,
    t_start: float,
    current_lr: float,
    history_len: int,
    logger,
) -> None:
    """Log scalars/histograms and model hooks, evaluating policy outputs once.

    Hook failures warn without stopping training; sequence diagnostics use
    constant histories, not the carried rollout window.
    """
    import numpy as np

    elapsed = time.perf_counter() - t_start
    eps_done = ep_num - start_episode
    ep_per_sec = eps_done / elapsed if elapsed > 0 else 0
    loss_val = float(metrics.loss)
    grad_val = float(metrics.grad_norm)

    param_norm = float(optax.global_norm(eqx.filter(state.params, eqx.is_array)))

    log_dict: Dict[str, Any] = {
        "train/loss": loss_val,
        "train/grad_norm": grad_val,
        "train/param_norm": param_norm,
        "train/ep_per_sec": ep_per_sec,
        "train/lr": current_lr,
    }
    if metrics.residuals:
        for k, v in metrics.residuals.items():
            if k.startswith("aux_"):
                log_dict[f"aux/{k[4:]}"] = float(v)
            else:
                log_dict[f"eq/{k}"] = float(v)
    if config.loss_reweight != "none" and model.equation_names:
        for i, name in enumerate(model.equation_names):
            log_dict[f"weights/{name}"] = float(state.loss_weights[i])

    hist_dict: Dict[str, Any] = {}
    ep_states = state.episode_state  # [batch, n_states]

    if model.state_names:
        for i, name in enumerate(model.state_names):
            hist_dict[f"state/{name}"] = np.asarray(ep_states[:, i])

    if history_len > 1:
        ep_history = make_constant_history(ep_states, history_len)
        policy_out = jax.vmap(state.params)(ep_history)
    else:
        policy_out = jax.vmap(state.params)(ep_states)
    if model.policy_names:
        for i, name in enumerate(model.policy_names):
            hist_dict[f"policy/{name}"] = np.asarray(policy_out[:, i])

    if model.definitions_fn is not None:
        defs_fn = model.definitions_fn
        defs = jax.vmap(lambda s, p: defs_fn(s, p, model.constants))(
            ep_states, policy_out
        )
        for name, vals in defs.items():
            hist_dict[f"derived/{name}"] = np.asarray(vals)

        if model.scalar_diagnostics_fn is not None:
            if history_len > 1:
                _diag_policy_fn = lambda s: state.params(
                    make_constant_history(s[None], history_len)[0]
                )
            else:
                _diag_policy_fn = state.params
            try:
                diag = model.scalar_diagnostics_fn(
                    model,
                    _diag_policy_fn,
                    ep_states,
                    policy_out,
                    defs,
                )
                for dk, dv in diag.items():
                    log_dict[dk] = float(dv)
            except Exception as exc:
                import warnings

                warnings.warn(f"scalar_diagnostics_fn raised at ep {ep_num}: {exc}")

    logger.log_scalars(log_dict, step=ep_num)

    hist_dict = {
        k: v for k, v in hist_dict.items() if np.isfinite(v).all() and v.size > 0
    }
    if hist_dict:
        logger.log_histograms(hist_dict, step=ep_num)

    if model.cycle_hook is not None:
        try:
            model.cycle_hook(state, model, ep_num)
        except Exception as exc:
            import warnings

            warnings.warn(f"cycle_hook raised at ep {ep_num}: {exc}")


def print_episode_progress(
    metrics,
    ep_num: int,
    total_episodes: int,
    ep_width: int,
    start_episode: int,
    t_start: float,
) -> None:
    """Console summary line + residual table (verbose path)."""
    elapsed = time.perf_counter() - t_start
    eps_done = ep_num - start_episode
    ep_per_sec = eps_done / elapsed if elapsed > 0 else 0
    loss_val = float(metrics.loss)
    grad_val = float(metrics.grad_norm)
    residuals = metrics.residuals or {}
    replacements = metrics.rollout_replacements
    bounded = (
        f" | rollout_replacements={int(replacements)}"
        if replacements is not None
        else ""
    )

    print(
        f"  [{ep_num:>{ep_width}}/{total_episodes}] "
        f"loss={loss_val:.2e} | grad={grad_val:.2e} | {ep_per_sec:.0f} ep/s{bounded}"
    )

    if residuals:
        eq_items = [
            (strip_eq_prefix(k), float(v))
            for k, v in residuals.items()
            if not k.startswith("aux_")
        ]
        aux_items = [
            (k[4:], float(v)) for k, v in residuals.items() if k.startswith("aux_")
        ]
        if len(eq_items) <= 3:
            print("    " + "  ".join(f"{n}={v:.2e}" for n, v in eq_items))
        else:
            print_residual_table(eq_items)
        if aux_items:
            print("    aux: " + "  ".join(f"{n}={v:.2e}" for n, v in aux_items))
