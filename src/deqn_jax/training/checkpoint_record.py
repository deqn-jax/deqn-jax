"""Per-snapshot reconstruction data and a small, deterministic behavior witness.

This is a compatibility check, not a solution-quality certificate. Stored states
are authoritative; loading never resamples them. No evaluator/loss dependency.
"""

import hashlib
import json
import warnings
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import yaml

from deqn_jax.training.history import get_history_len, make_constant_history


class CheckpointMismatchError(ValueError):
    """A checkpoint no longer reconstructs the behavior recorded at save time."""


# Incremented when serialized optimizer/reweighting state changes shape or
# semantics. Checked only on resume and only
# when the saved run used an affected option (loading the policy alone ignores
# optimizer and reweighting state).
TRAINING_STATE_VERSION = 3


def _affected_training_state_options(saved_config, episode=None) -> list[str]:
    """Saved-run options whose serialized training state changed meaning."""
    affected = []
    if getattr(saved_config, "loss_reweight", "none") == "lr_annealing":
        affected.append("loss_reweight='lr_annealing'")
    name = saved_config.optimizer.name
    switch = getattr(saved_config, "switch_optimizer", None)
    switch_episode = getattr(saved_config, "switch_episode", None)
    if switch is not None and (episode is None or episode >= switch_episode):
        name = switch
    if name == "shampoo" or (
        episode is None and saved_config.optimizer.name == "shampoo"
    ):
        affected.append("optimizer='shampoo'")
    return affected


def check_resume_training_state(saved_config, record, checkpoint_path) -> None:
    """Refuse resuming when a saved run used state whose meaning changed."""
    episode = record["episode"] if record is not None else None
    affected = _affected_training_state_options(saved_config, episode)
    if not affected:
        return
    saved_version = (
        record.get("training_state_version", 1) if record is not None else None
    )
    required_version = 3 if "optimizer='shampoo'" in affected else 2
    if (
        saved_version is not None
        and required_version <= saved_version <= TRAINING_STATE_VERSION
    ):
        return
    opts = ", ".join(affected)
    if record is None:
        reason = "has no sidecar record (cannot verify training_state_version)"
    else:
        reason = (
            f"records training_state_version={saved_version} "
            f"(current is {TRAINING_STATE_VERSION})"
        )
    raise ValueError(
        f"Cannot resume {checkpoint_path}: saved run used {opts}, whose "
        f"serialized optimizer/reweighting state changed layout or meaning, and the "
        f"checkpoint {reason}. Loading the policy alone with "
        "load_policy_from_checkpoint still works; retrain to create a "
        "resumable checkpoint."
    )


def record_path(checkpoint_path):
    return Path(str(checkpoint_path) + ".json")


def checkpoint_digest(path):
    """Bind the record to its leaf file, including across interrupted overwrites."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


_REMOVED_DISASTER_REPARAM_FLAGS = (
    "reparam_q_as_m",
    "reparam_pi_as_kp_inner",
    "reparam_wtilda_as_kw_inner",
)


def migrate_saved_config(cfg):
    """Migrate legacy saved-run config dicts to the current schema.

    Applied ONLY when reading a saved run's config (sidecar ``record.json``
    or legacy ``config.yaml``), never as a schema alias on fresh configs:

    - ``network.options.bk_pin`` → ``network.bk_pin`` (moved from
      ``DisasterNetOptions`` onto ``NetworkConfig`` / ``LinearPlusMLP``).
    - Inert ``network.options.reparam_*`` flags (when False) are dropped;
      an enabled ``reparam_*`` flag raises so a checkpoint built with a
      removed reparametrization is never silently reconstructed wrong.
    """
    if not isinstance(cfg, dict):
        return cfg
    net = cfg.get("network")
    if not isinstance(net, dict):
        return cfg
    opts = net.get("options")
    if not isinstance(opts, dict):
        return cfg

    changed = False
    new_net = dict(net)
    new_opts = dict(opts)

    if "bk_pin" in new_opts:
        legacy_bk_pin = new_opts.pop("bk_pin")
        if "bk_pin" in new_net and bool(new_net["bk_pin"]) != bool(legacy_bk_pin):
            raise ValueError(
                "Saved config has conflicting network.bk_pin "
                f"({new_net['bk_pin']!r}) and legacy network.options.bk_pin "
                f"({legacy_bk_pin!r})"
            )
        new_net["bk_pin"] = legacy_bk_pin
        changed = True

    for flag in _REMOVED_DISASTER_REPARAM_FLAGS:
        if flag in new_opts:
            if bool(new_opts.pop(flag)):
                raise ValueError(
                    f"Saved config enabled removed option network.options.{flag}; "
                    "this version no longer includes disaster output reparametrizations."
                )
            changed = True

    if not changed:
        return cfg
    new_net["options"] = new_opts
    return {**cfg, "network": new_net}


def read_checkpoint_config(checkpoint_path, config_path=None, fallback=None):
    """Prefer the snapshot's config, even when an explicit legacy config is given."""
    path = record_path(checkpoint_path)
    if path.exists():
        record = json.loads(path.read_text())
        if record.get("schema_version") != 1:
            raise ValueError(f"Unsupported checkpoint record schema in {path}")
        return migrate_saved_config(record["config"]), record
    warnings.warn(
        f"Checkpoint {checkpoint_path} has no sidecar; policy could not be verified. "
        "Using the legacy config.yaml reconstruction.",
        UserWarning,
        stacklevel=2,
    )
    cfg_path = (
        Path(config_path)
        if config_path
        else Path(checkpoint_path).parent / "config.yaml"
    )
    if cfg_path.exists():
        raw = yaml.safe_load(cfg_path.read_text()) or {}
        return migrate_saved_config(raw), None
    if fallback is not None:
        return migrate_saved_config(fallback.to_dict()), None
    raise FileNotFoundError(
        f"No config.yaml found in {cfg_path.parent}. Pass --config explicitly."
    )


def policy_fields(net):
    """Numeric static reconstruction fields, including a residual net's MLP.

    Bounds/scales must be checked even when a zero correction makes them
    invisible in a finite behavioral probe.
    """
    fields = {}
    for name in (
        "input_shift",
        "input_scale",
        "output_lower",
        "output_upper",
        "policy_lower",
        "policy_upper",
    ):
        value = getattr(net, name, None)
        if value is not None:
            fields[name] = np.asarray(value).tolist()
    if hasattr(net, "mlp"):
        fields["mlp"] = policy_fields(net.mlp)
    return fields


def evaluate_probe(net, model, states):
    """Policy, zero-shock transition, and named one-step equation residuals.

    Sequence policies see a constant history at each current/next state.
    For two-stage equations a single zero-shock draw is passed through both
    stages (not a stochastic expectation or a training loss).
    """
    history_len = get_history_len(net)

    def policy(s):
        return net(make_constant_history(s, history_len) if history_len > 1 else s)

    policies = jax.vmap(policy)(states)
    zero = jnp.zeros((len(states), model.n_shocks), dtype=states.dtype)
    next_states = model.step_fn(states, policies, zero, model.constants)
    next_policies = jax.vmap(policy)(next_states)

    def residuals(s, p, ns, np_):
        if model.combine_fn is not None:
            inside = model.inside_fn(s, p, ns, np_, model.constants)
            return model.combine_fn(s, p, inside, model.constants)
        return model.equations_fn(s, p, ns, np_, model.constants)

    equations = residuals(states, policies, next_states, next_policies)
    return {
        "policy": np.asarray(policies).tolist(),
        "transition": np.asarray(next_states).tolist(),
        "equations": {k: np.asarray(v).tolist() for k, v in equations.items()},
    }


def probe_states(model, dtype):
    """Sixteen interior states from the model's initialization region.

    Contract its initializer toward the steady state to avoid domain edges;
    keep variation in zero-SS coordinates (multiplicative SS noise cannot).
    """
    from deqn_jax.training.episode import sample_initial_states

    states = sample_initial_states(model, jax.random.PRNGKey(1729), 16)
    if model.steady_state_fn is not None:
        ss, _ = model.steady_state_fn(model.constants)
        states = ss + 0.25 * (states - ss)
    return jnp.asarray(states, dtype=dtype)


def make_record(state, config, model, episode):
    from deqn_jax import __version__

    leaves = jax.tree_util.tree_leaves(eqx.filter(state.params, eqx.is_inexact_array))
    dtype = np.result_type(*[x.dtype for x in leaves])
    states = probe_states(model, dtype)
    probe = evaluate_probe(state.params, model, states)
    # A diverged run must still be saved: its checkpoints are what a diagnosis
    # reads. Without a finite probe only constants and static fields are checked.
    values = (states, probe["policy"], probe["transition"])
    if all(
        np.isfinite(np.asarray(v)).all()
        for v in (*values, *probe["equations"].values())
    ):
        probe = {"states": np.asarray(states).tolist(), **probe}
    else:
        warnings.warn(
            f"Checkpoint of episode {episode}: nonfinite probe values; its policy "
            "cannot be verified on load",
            UserWarning,
            stacklevel=2,
        )
        probe = None
    return {
        "schema_version": 1,
        "training_state_version": TRAINING_STATE_VERSION,
        "config": config.model_dump(mode="json"),
        "dtype": str(dtype),
        "package_version": __version__,
        "episode": episode,
        "constants": {k: np.asarray(v).tolist() for k, v in model.constants.items()},
        "policy_fields": policy_fields(state.params),
        "probe": probe,
    }


def _differences(expected, actual, label, tolerance):
    if isinstance(expected, dict) and isinstance(actual, dict):
        differences = []
        if expected.keys() != actual.keys():
            differences.append(
                f"{label} names differ: saved={sorted(expected)}, current={sorted(actual)}"
            )
        for name in expected.keys() & actual.keys():
            differences.extend(
                _differences(expected[name], actual[name], f"{label}.{name}", tolerance)
            )
        return differences
    a, b = np.asarray(expected, dtype=float), np.asarray(actual, dtype=float)
    if a.shape != b.shape:
        return [f"{label} shape differs: {a.shape} != {b.shape}"]
    # Unit floor gives an absolute tolerance near zero, relative elsewhere.
    same_inf = np.isinf(a) & (a == b)
    with np.errstate(invalid="ignore"):
        delta = np.where(same_inf, 0, np.abs(a - b))
        relative = delta / np.maximum(1.0, np.abs(a))
    if not np.isfinite(relative).all():
        return [f"{label} differs: largest difference is nonfinite"]
    if np.any(relative > tolerance):
        return [
            f"{label} differs: largest absolute difference={delta.max():.6g}, scaled difference={relative.max():.6g} (tolerance={tolerance:g})"
        ]
    return []


def verify_record(state, model, record, checkpoint_path, *, allow_mismatch=False):
    """Raise a diagnostic naming every mismatching component (and its maximum)."""
    if record is None:
        return
    tolerance = 1e-9 if record["dtype"] == "float64" else 1e-4
    differences = _differences(
        record["constants"], model.constants, "constants", tolerance
    )
    differences += _differences(
        record["policy_fields"],
        policy_fields(state.params),
        "policy static fields",
        tolerance,
    )
    if record["probe"] is None:
        warnings.warn(
            f"Checkpoint {checkpoint_path} was saved without a finite probe; "
            "policy could not be verified",
            UserWarning,
            stacklevel=2,
        )
    else:
        current = evaluate_probe(
            state.params,
            model,
            jnp.asarray(record["probe"]["states"], dtype=record["dtype"]),
        )
        for label in ("policy", "transition", "equations"):
            differences += _differences(
                record["probe"][label], current[label], label, tolerance
            )
    if differences:
        message = f"Checkpoint {checkpoint_path} failed verification: " + "; ".join(
            differences
        )
        if not allow_mismatch:
            raise CheckpointMismatchError(message)
        warnings.warn(message + "; loading despite mismatch", UserWarning, stacklevel=2)
