"""Supervised near-SS initialization: L-BFGS for SS/BK targets, Adam for Dynare."""

from typing import Callable, Optional, Tuple

import equinox as eqx
import jax
import jax.flatten_util
import jax.numpy as jnp
import optax
from jax import Array

from deqn_jax.types import ModelSpec


def _init_output_bias_to_ss(
    policy_net: eqx.Module,
    ss_policy: Array,
    policy_lower: Optional[Array],
    policy_upper: Optional[Array],
) -> eqx.Module:
    """Set a constant near-SS output by zeroing final weights and inverting bounds.

    Clamp sigmoid fractions to [0.01,0.99] and softplus offsets to >=1e-4;
    outputs therefore approximate SS. Composite policies change only inner_mlp.
    """
    n_policies = ss_policy.shape[0]

    if policy_lower is None:
        target_raw = ss_policy
    else:
        lo = policy_lower
        target_raw = jnp.zeros(n_policies)

        for i in range(n_policies):
            if policy_upper is not None and jnp.isfinite(policy_upper[i]):
                # bounded = lo + (hi-lo)*sigmoid(raw); raw = logit((target-lo)/(hi-lo)).
                hi = float(policy_upper[i])
                lo_i = float(lo[i])
                frac = (float(ss_policy[i]) - lo_i) / (hi - lo_i)
                frac = max(0.01, min(0.99, frac))  # clamp to avoid inf
                raw_i = float(jnp.log(frac / (1 - frac)))
            else:
                # bounded = lo + softplus(raw); raw = log(exp(target-lo)-1).
                diff = float(ss_policy[i]) - float(lo[i])
                diff = max(1e-4, diff)
                raw_i = float(jnp.log(jnp.exp(diff) - 1))
            target_raw = target_raw.at[i].set(raw_i)

    if hasattr(policy_net, "inner_mlp"):
        other_idx = jnp.asarray(policy_net.other_indices)  # pyright: ignore[reportAttributeAccessIssue]
        inner_ss_policy = ss_policy[other_idx]
        inner_policy_lower = (
            policy_lower[other_idx] if policy_lower is not None else None
        )
        inner_policy_upper = (
            policy_upper[other_idx] if policy_upper is not None else None
        )
        new_inner = _init_output_bias_to_ss(
            policy_net.inner_mlp,
            inner_ss_policy,
            inner_policy_lower,
            inner_policy_upper,
        )
        return eqx.tree_at(lambda net: net.inner_mlp, policy_net, new_inner)

    last_layer = policy_net.layers[-1]  # pyright: ignore[reportAttributeAccessIssue]  # ty: ignore[unresolved-attribute]
    new_bias = target_raw
    new_weight = jnp.zeros_like(last_layer.weight)

    new_last = eqx.tree_at(
        lambda l: (l.weight, l.bias),
        last_layer,
        (new_weight, new_bias),
    )
    policy_net = eqx.tree_at(lambda net: net.layers[-1], policy_net, new_last)

    return policy_net


def _adam_minimize(
    loss_fn: Callable,
    init_params,
    n_steps: int = 2000,
    lr: float = 3e-3,
    verbose: bool = True,
) -> eqx.Module:
    """Fit with Adam; bounded softplus/sigmoid outputs can make L-BFGS overshoot."""
    opt = optax.adam(lr)
    params_arrays = eqx.filter(init_params, eqx.is_array)
    opt_state = opt.init(params_arrays)

    @jax.jit
    def step(params, opt_state):
        params_arr = eqx.filter(params, eqx.is_array)
        loss, grads = eqx.filter_value_and_grad(loss_fn)(params)
        grads_arr = eqx.filter(grads, eqx.is_array)
        updates, new_opt_state = opt.update(grads_arr, opt_state, params_arr)
        new_params_arr = optax.apply_updates(params_arr, updates)
        new_params = eqx.combine(new_params_arr, params)
        return new_params, new_opt_state, loss

    params = init_params
    for i in range(n_steps):
        params, opt_state, loss = step(params, opt_state)
        if verbose and (i + 1) % 500 == 0:
            print(f"    Adam step {i + 1}/{n_steps}: loss={float(loss):.2e}")

    return params


def _lbfgs_minimize(
    loss_fn: Callable,
    init_params,
    max_iter: int = 100,
    tol: float = 1e-6,
    memory_size: int = 10,
) -> Tuple:
    """Minimize over a flattened parameter pytree using optax L-BFGS.

    Stop on pre-update loss < tol. Return (params, iterations, last_preupdate_loss),
    not a fresh loss at returned parameters.
    """
    flat, unravel = jax.flatten_util.ravel_pytree(init_params)

    def flat_loss(x):
        return loss_fn(unravel(x))

    opt = optax.lbfgs(memory_size=memory_size)
    opt_state = opt.init(flat)

    @jax.jit
    def step(x, opt_state):
        val, g = jax.value_and_grad(flat_loss)(x)
        updates, new_opt_state = opt.update(
            g,
            opt_state,
            x,
            value=val,
            grad=g,
            value_fn=flat_loss,
        )
        new_x = optax.apply_updates(x, updates)
        return new_x, new_opt_state, val

    n_iters = 0
    for i in range(max_iter):
        flat, opt_state, val = step(flat, opt_state)
        n_iters = i + 1
        if float(val) < tol:
            break

    return unravel(flat), n_iters, float(val)


def warm_start_network(
    policy_net: eqx.Module,
    model: ModelSpec,
    n_points: int = 256,
    max_iter: int = 100,
    tol: float = 1e-6,
    verbose: bool = True,
    key: Optional[Array] = None,
    linearize: bool = False,
) -> eqx.Module:
    """Fit fixed states SS*(1+U[-0.2,0.2]) to constant SS or BK-linear targets.

    linearize=True clips linear targets inside policy bounds. Without a
    steady_state_fn return the original network. key defaults to PRNGKey(0).
    """
    if model.steady_state_fn is None:
        if verbose:
            print("No steady_state_fn, skipping warm start")
        return policy_net

    if key is None:
        key = jax.random.PRNGKey(0)

    ss_state, ss_policy = model.steady_state_fn(model.constants)

    if verbose:
        print("Warm starting from steady state...")
        print(f"  SS state: {ss_state}")
        print(f"  SS policy: {ss_policy}")

    noise = jax.random.uniform(key, (n_points, model.n_states), minval=-0.2, maxval=0.2)
    states = ss_state * (1 + noise)

    if linearize:
        from deqn_jax.training.linearize import linear_policy_fn, linearize_model

        if verbose:
            print("  Computing linearized policy rule (Blanchard-Kahn)...")
        P, Q = linearize_model(model, verbose=verbose)
        lin_fn = linear_policy_fn(P, ss_state, ss_policy)

        targets = jax.vmap(lin_fn)(states)

        if model.policy_lower is not None:
            targets = jnp.maximum(targets, model.policy_lower + 1e-4)
        if model.policy_upper is not None:
            targets = jnp.minimum(targets, model.policy_upper - 1e-4)

        if verbose:
            target_std = jnp.std(targets, axis=0)
            print("  Linear policy std across samples:")
            names = model.policy_names or [f"p{i}" for i in range(model.n_policies)]
            for i, name in enumerate(names):
                print(f"    {name:>12s}: {float(target_std[i]):.6f}")
    else:
        targets = jnp.tile(ss_policy, (n_points, 1))

    def loss_fn(params):
        pred = jax.vmap(params)(states)
        return jnp.mean((pred - targets) ** 2)

    final_params, n_iters, final_loss = _lbfgs_minimize(
        loss_fn,
        policy_net,
        max_iter=max_iter,
        tol=tol,
    )

    if verbose:
        mode = "linearized" if linearize else "constant-SS"
        print(f"  Warm start ({mode}): loss={final_loss:.2e}, iters={n_iters}")

    return final_params


def warm_start_from_dynare(
    policy_net: eqx.Module,
    model: ModelSpec,
    dynare_dir: str,
    n_points: int = 1024,
    max_iter: int = 200,
    verbose: bool = True,
    key: Optional[Array] = None,
) -> eqx.Module:
    """Fit Dynare's first-order policy ss_policy + J@(state-ss_state) with Adam.

    Load ghx/ghu via load_dynare_jacobian, initialize near-SS output bias and
    clip targets inside policy bounds on SS*(1+U[-0.1,0.1]). Wider clouds can
    saturate the bounded targets. key defaults to PRNGKey(42).
    This fits local values/slopes, not closed-loop stability.
    """
    if key is None:
        key = jax.random.PRNGKey(42)

    assert model.steady_state_fn is not None, (
        "warm_start_network requires a model with steady_state_fn defined"
    )
    ss_state, ss_policy = model.steady_state_fn(model.constants)

    from deqn_jax.evaluate.dynare_io import load_dynare_jacobian

    J = load_dynare_jacobian(model, dynare_dir)

    n_policies = model.n_policies
    n_states = model.n_states
    deqn_policy_names = list(model.policy_names)

    if verbose:
        print("Warm starting from Dynare linear policy...")
        print(f"  Jacobian J: [{n_policies} x {n_states}]")
        print(f"  Max |J|: {float(jnp.max(jnp.abs(J))):.4f}")
        for pi, pname in enumerate(deqn_policy_names):
            row_norm = float(jnp.sqrt(jnp.sum(J[pi] ** 2)))
            print(f"    {pname:>12s}: ||J_row|| = {row_norm:.4f}")

    def linear_policy(state):
        dev = state - ss_state
        policy = ss_policy + J @ dev
        if model.policy_lower is not None:
            policy = jnp.maximum(policy, model.policy_lower + 1e-4)
        if model.policy_upper is not None:
            has_upper = jnp.isfinite(model.policy_upper)
            upper_clip = jnp.where(has_upper, model.policy_upper - 1e-4, policy)
            policy = jnp.where(has_upper, jnp.minimum(policy, upper_clip), policy)
        return policy

    policy_net = _init_output_bias_to_ss(
        policy_net,
        ss_policy,
        model.policy_lower,
        model.policy_upper,
    )
    if verbose:
        test_out = policy_net(ss_state)  # pyright: ignore[reportCallIssue]  # ty: ignore[call-non-callable]
        ss_err = float(jnp.max(jnp.abs(test_out - ss_policy)))
        print(f"  After bias init: max SS error = {ss_err:.2e}")

    key, sample_key = jax.random.split(key)
    noise = jax.random.uniform(
        sample_key, (n_points, n_states), minval=-0.1, maxval=0.1
    )
    states = ss_state * (1 + noise)

    targets = jax.vmap(linear_policy)(states)

    def loss_fn(params):
        pred = jax.vmap(params)(states)
        return jnp.mean((pred - targets) ** 2)

    policy_net = _adam_minimize(
        loss_fn,
        policy_net,
        n_steps=max_iter,
        lr=3e-3,
        verbose=verbose,
    )

    final_loss = float(loss_fn(policy_net))
    if verbose:
        print(f"  Warm start (Dynare): final loss={final_loss:.2e}")

    return policy_net
