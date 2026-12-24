"""RMSProp preserves the numerical update formerly registered as ngd."""

import jax.numpy as jnp
import numpy as np
import optax

from deqn_jax.config import OptimizerConfig
from deqn_jax.optimizers import OptimizerKind, create_optimizer


def test_registered_rmsprop_matches_old_hand_update():
    lr, damping, decay = 0.02, 1e-3, 0.95
    opt, kind = create_optimizer(
        OptimizerConfig(name="rmsprop", learning_rate=lr, damping=damping, decay=decay)
    )
    assert kind == OptimizerKind.STANDARD
    p = jnp.zeros(5)
    state = opt.init(p)
    v = np.zeros(5)
    rng = np.random.default_rng(0)
    for _ in range(6):
        g = rng.standard_normal(5)
        v = decay * v + (1 - decay) * g**2
        expected = -lr * g / (np.sqrt(v) + damping)
        updates, state = opt.update(jnp.asarray(g), state, p)
        np.testing.assert_allclose(updates, expected, rtol=1e-12)
        p = optax.apply_updates(p, updates)


def test_first_step_is_not_bias_corrected():
    lr, decay = 1e-3, 0.999
    # Direct optax factory allows zero epsilon for this exact limit.
    opt = optax.rmsprop(lr, decay=decay, eps=0.0, eps_in_sqrt=False)
    g = jnp.array([3.0, -0.01, 50.0])
    updates, _ = opt.update(g, opt.init(g), g)
    np.testing.assert_allclose(
        updates, -lr / np.sqrt(1 - decay) * np.sign(g), rtol=1e-12
    )
