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
from deqn_jax.training.shocks import has_discrete_chain, neutral_shock


class CheckpointMismatchError(ValueError):
    """A checkpoint no longer reconstructs the behavior recorded at save time."""


# Bump when serialized optimizer/reweighting layout or semantics change (checked on resume only).
TRAINING_STATE_VERSION = 2


def _affected_training_state_options(saved_config, episode=None) -> list[str]:
    """Saved-run options whose serialized training state changed."""
    affected = []
    if saved_config.loss_reweight == "lr_annealing":
        affected.append("loss_reweight='lr_annealing'")
    names = [saved_config.optimizer.name]
    if saved_config.switch_optimizer is not None:
        if episode is None:
            names.append(saved_config.switch_optimizer)
        elif episode >= saved_config.switch_episode:
            names = [saved_config.switch_optimizer]
    affected += [f"optimizer '{n}'" for n in ("shampoo", "ngd") if n in names]
    return affected


def check_resume_training_state(saved_config, record, checkpoint_path) -> None:
    """Refuse resuming when a saved run used state whose meaning changed."""
    if (
        record is not None
        and record.get("training_state_version", 1) > TRAINING_STATE_VERSION
    ):
        raise ValueError(
            f"Cannot resume {checkpoint_path}: training_state_version="
            f"{record['training_state_version']} is newer than current "
            f"{TRAINING_STATE_VERSION}; update deqn-jax"
        )
    episode = record["episode"] if record is not None else None
    affected = _affected_training_state_options(saved_config, episode)
    if not affected:
        return
    saved_version = (
        record.get("training_state_version", 1) if record is not None else None
    )
    if saved_version == TRAINING_STATE_VERSION:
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


_REMOVED_LOSS_FIELDS = (
    "jac_anchor_weight",
    "drift_weight",
    "drift_horizon",
    "drift_eps",
    "drift_n_probes",
    "drift_target",
    "res_sobolev_weight",
    "res_sobolev_n_states",
    "res_sobolev_n_dirs",
)


def _drop_removed_loss_terms(cfg):
    """Every saved config lists these fields; the policy does not depend on them."""
    comp = cfg.get("composite_loss")
    if not isinstance(comp, dict) or not comp.keys() & set(_REMOVED_LOSS_FIELDS):
        return cfg
    used = [w for w in _REMOVED_LOSS_FIELDS if w.endswith("_weight") and comp.get(w)]
    if used and cfg.get("loss_type") == "composite":
        warnings.warn(
            f"Saved run trained with removed loss terms {used}. Its policy loads "
            "unchanged; resumed training would continue without them.",
            UserWarning,
            stacklevel=3,
        )
    kept = {k: v for k, v in comp.items() if k not in _REMOVED_LOSS_FIELDS}
    return {**cfg, "composite_loss": kept}


def migrate_saved_config(cfg):
    """Migrate saved-run config dicts only (not fresh configs).

    Drops removed loss fields, moves ``options.bk_pin``, drops False ``reparam_*``
    and raises on True.
    """
    if not isinstance(cfg, dict):
        return cfg
    cfg = _drop_removed_loss_terms(cfg)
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
        config = yaml.safe_load(cfg_path.read_text()) or {}
        return migrate_saved_config(config), None
    if fallback is not None:
        config = fallback.to_dict()
        return migrate_saved_config(config), None
    raise FileNotFoundError(
        f"No config.yaml found in {cfg_path.parent}. Pass --config explicitly."
    )


def policy_fields(net):
    """Static numeric bounds/scales (recursing into ``.mlp``) that a finite probe might miss."""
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
    """Deterministic zero-shock witness: policy, transition, and one-step residuals (constant history for sequences)."""
    history_len = get_history_len(net)

    def policy(s):
        return net(make_constant_history(s, history_len) if history_len > 1 else s)

    policies = jax.vmap(policy)(states)
    zero = neutral_shock(model, states, dtype=states.dtype)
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
    """16 interior states contracted 0.25x toward SS to stay off domain edges while keeping variation at zero-SS coords."""
    from deqn_jax.training.episode import sample_initial_states

    raw = sample_initial_states(model, jax.random.PRNGKey(1729), 16)
    states = raw
    if model.steady_state_fn is not None:
        ss, _ = model.steady_state_fn(model.constants)
        states = ss + 0.25 * (states - ss)
    if has_discrete_chain(model):
        z_idx = int(model.z_state_idx)
        k_states = jnp.asarray(model.transition_matrix).shape[0]
        z_vals = jnp.clip(jnp.round(raw[:, z_idx]), 0, k_states - 1)
        states = states.at[:, z_idx].set(z_vals)
    return jnp.asarray(states, dtype=dtype)


def make_record(state, config, model, episode):
    from deqn_jax import __version__

    leaves = jax.tree_util.tree_leaves(eqx.filter(state.params, eqx.is_inexact_array))
    dtype = np.result_type(*[x.dtype for x in leaves])
    states = probe_states(model, dtype)
    probe = evaluate_probe(state.params, model, states)
    # Diverged runs must still save; non-finite probes fall back to constants/static-field checks.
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
        "transition_matrix": (
            np.asarray(model.transition_matrix).tolist()
            if model.transition_matrix is not None
            else None
        ),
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
    if "transition_matrix" in record:
        saved_matrix = record["transition_matrix"]
        current_matrix = model.transition_matrix
        if (saved_matrix is None) != (current_matrix is None):
            differences.append("transition_matrix presence differs")
        elif saved_matrix is not None:
            differences += _differences(
                saved_matrix, current_matrix, "transition_matrix", tolerance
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
