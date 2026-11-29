from functools import partial

import jax.numpy as jnp
from jax import jit, lax

from src.correction import compile_step


def discretize(f, dt, *, compiled=True):
    # Discrete dynamics with RK4
    def F(x, u):
        # Keep the RK4 arithmetic consistent in planning and replay.
        x, u = lax.optimization_barrier((x, u))
        k1 = f(x, u)
        k2 = f(x + dt * k1 / 2, u)
        k3 = f(x + dt * k2 / 2, u)
        k4 = f(x + dt * k3, u)
        return lax.optimization_barrier(x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6)
    return compile_step(F) if compiled else F


@partial(jit, static_argnames=('F',))
def scan_rollout(F, x0, u, x_ref=None, K=None):
    """Apply one torque per sample, with optional feedback about x_ref."""
    def advance(x, uk):
        xn = F(x, uk)
        return xn, (xn, uk)

    def feedback(x, terms):
        uk, xk, Kk = terms
        return advance(x, uk - Kk @ (x - xk))

    if K is None:
        _, (x, u) = lax.scan(advance, x0, u)
    else:
        _, (x, u) = lax.scan(feedback, x0, (u, x_ref, K))
    return jnp.concatenate((x0[None, :], x)), u
