from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import solve_discrete_are

from src.solver import discretize


NUMERIC_ERRORS = (FloatingPointError, OverflowError, np.linalg.LinAlgError)
MODES = ('open_loop', 'open_then_lqr', 'closed_loop', 'lqr_only')


def final_gains(controller, result, xg):
    # Linearize about the accepted plan. The feedforward step is for planning.
    controller.x_bar, controller.u_bar = result.x.copy(), result.u.copy()
    if not getattr(controller, 'uses_corrections', True):
        terms = controller.final_terms if controller.history and controller.history[-1] is result else None
        if terms is None:
            terms = controller.backward_pass(xg)
        d_max = float(np.max(np.linalg.norm(terms['d'], axis=1)))
        if not (np.isfinite(terms['L']).all() and np.isfinite(d_max)):
            raise FloatingPointError('Nonfinite final trajectory gains')
        return terms['L'], d_max, 0.
    damping = getattr(controller, 'damping', 0.)
    try:
        for value in (0., 1e-6, 1e-4, 1e-2, 1., 1e2, 1e4, 1e6, 1e8):
            controller.damping = value
            try:
                with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                    terms = controller.backward_pass(xg)
                    return terms['L'], float(np.max(np.linalg.norm(terms['d'], axis=1))), value
            except NUMERIC_ERRORS:
                continue
        raise FloatingPointError('Could not compute final trajectory gains')
    finally:
        controller.damping = damping


@partial(jax.jit, static_argnames=('F', 'substeps'))
def _rollout(F, x0, x_ref, u_ref, K, kick_step, kick, substeps):
    def sample(x, inputs):
        k, x_bar, u_bar, K_k = inputs
        before = x
        x = x + jnp.where(k == kick_step, kick, 0.)
        u = u_bar - K_k @ (x - x_bar)

        def advance(state, _):
            next_state = F(state, u)
            return next_state, next_state

        xn, sub = jax.lax.scan(advance, x, None, length=substeps)
        return xn, (before, jnp.concatenate((x[None], sub[:-1])), u)

    xn, (before, fine, u) = jax.lax.scan(sample, x0, (jnp.arange(len(u_ref)), x_ref, u_ref, K))
    fine = jnp.concatenate((fine.reshape(-1, len(x0)), xn[None]))
    return fine, u, before[kick_step], fine[kick_step*substeps]


class Policy:
    def __init__(self, model, params, xg, hold=5., Q_L=None, R_L=0.01):
        if hold < 0:
            raise ValueError('Hold duration must be nonnegative')
        self.model, self.dt, self.N = model, params.dt, params.N
        self.xg = np.asarray(xg, dtype=float)
        self.hold_steps = round(hold/self.dt)
        self.F = {1: discretize(model.dynamics, self.dt)}
        self.Q_L = np.diag([100.,100.,10.,10.]) if Q_L is None else np.asarray(Q_L)
        self.R_L = np.asarray(R_L, dtype=float).reshape(1, 1)
        A, B = jax.device_get(jax.jacfwd(self.F[1], argnums=(0, 1))(self.xg, np.zeros(1)))
        Q, R = self.dt*self.Q_L, self.dt*self.R_L
        P = solve_discrete_are(A, B, Q, R)
        self.K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        self.A, self.B = A, B
        self.spectral_radius = float(np.max(abs(np.linalg.eigvals(A - B @ self.K))))

    def execute(self, x0, plan=None, mode='closed_loop', *, substeps=1, offset=None,
                kick=None, kick_time=None):
        if mode not in MODES:
            raise ValueError(f'Unknown policy mode: {mode}')
        if not isinstance(substeps, (int, np.integer)) or substeps < 1:
            raise ValueError('Expected a positive integer substep count')
        hold = 0 if mode == 'open_loop' else self.hold_steps
        if mode == 'lqr_only':
            x_ref = np.broadcast_to(self.xg, (self.N+hold, 4))
            u_ref = np.zeros((self.N+hold, 1))
            gains = np.broadcast_to(self.K, (self.N+hold, 1, 4))
        else:
            if plan is None or len(plan['u']) != self.N:
                raise ValueError('Expected a complete swing-up plan')
            x_ref = np.concatenate((plan['x'][:-1], np.broadcast_to(self.xg, (hold, 4))))
            u_ref = np.concatenate((plan['u'], np.zeros((hold, 1))))
            gains = plan['gains'] if mode == 'closed_loop' else np.zeros((self.N, 1, 4))
            if gains is None:
                raise ValueError('Trajectory feedback requires the final gains')
            gains = np.concatenate((gains, np.broadcast_to(self.K, (hold, 1, 4))))

        x0 = np.asarray(x0, dtype=float)
        if offset is not None:
            x0 = x0 + np.asarray(offset, dtype=float)
        k, jump = -1, np.zeros(4)
        if kick is not None:
            if kick_time is None or not 0 <= (k := round(kick_time/self.dt)) < self.N:
                raise ValueError('Kick time must round to a swing-up sample')
            jump[2:] = kick
        if substeps not in self.F:
            self.F[substeps] = discretize(self.model.dynamics, self.dt/substeps)
        fine, u, before, after = jax.device_get(_rollout(
            self.F[substeps], x0, x_ref, u_ref, gains, k, jump, substeps))

        bad_x = np.flatnonzero(~np.isfinite(fine).all(axis=1) | (abs(fine) > 1e6).any(axis=1))
        bad_u = np.flatnonzero(~np.isfinite(u).all(axis=1))
        complete, failure_time = len(u), None
        if len(bad_x):
            complete = (int(bad_x[0])-1)//substeps
            failure_time = int(bad_x[0])*self.dt/substeps
        if len(bad_u) and (failure_time is None or bad_u[0]*self.dt <= failure_time):
            complete, failure_time = int(bad_u[0]), int(bad_u[0])*self.dt
        attempted = u[:max(0, complete+1)]
        finite_u = attempted[np.isfinite(attempted).all(axis=1)]
        fine = fine[:max(0, complete*substeps+1)]
        return dict(x=fine[::substeps], u=u[:max(0, complete)], fine_x=fine,
                    failure_step=None if failure_time is None else complete+1,
                    failure_time=failure_time, hold_steps=hold,
                    kick_step=k, kick_before=before, kick_after=after,
                    peak_requested_torque=float(np.max(abs(finite_u))) if len(finite_u) else None)
