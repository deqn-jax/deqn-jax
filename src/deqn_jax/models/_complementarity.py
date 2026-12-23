"""Fischer-Burmeister NCP helper: ``f_FB(a, b) = sqrt(a^2 + b^2 + eps) - a - b``.

With ``eps = 0``, ``f_FB(a, b) = 0`` iff ``a >= 0, b >= 0, a * b = 0``; ``eps > 0``
smooths the gradient at ``(0, 0)`` with shift at most ``sqrt(eps)``.
"""

from typing import Union

import jax.numpy as jnp
from jax import Array


def fischer_burmeister(
    a: Union[Array, float],
    b: Union[Array, float],
    eps: float = 1e-13,
) -> Array:
    """Return ``sqrt(a^2 + b^2 + eps) - a - b`` for the NCP ``a >= 0, b >= 0, a*b = 0``."""
    return jnp.sqrt(a * a + b * b + eps) - a - b
