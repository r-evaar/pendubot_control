from dataclasses import dataclass
from datetime import datetime
from functools import wraps
from time import time

import numpy as np


@dataclass
class TrajectoryResult:
    x: np.ndarray            # (N+1, 4)
    u: np.ndarray            # (N, m)
    J: float
    status: str
    iterations: int
    Ji: list[float]
    error: str | None = None
    optim_time: float = 0.0
    log_time: str | None = None
    log: list[tuple] | None = None


def history_entry(optimize):
    # Time and log each optimization.
    @wraps(optimize)
    def wrapped(self, *args, **kwargs):
        t_i = time()
        entry = optimize(self, *args, **kwargs)
        entry.optim_time = time() - t_i
        entry.log_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.history.append(entry)
        return entry
    return wrapped


def is_positive_definite(A, strict=True):
    A = np.asarray(A, dtype=float)
    assert A.ndim == 2 and A.shape[0] == A.shape[1], "A must be square"
    assert np.allclose(A, A.T), "A must be symmetric"
    eigenvalues = np.linalg.eigvalsh(A)
    # Allow roundoff at zero eigenvalues.
    tol = A.shape[0] * np.finfo(float).eps * np.max(np.abs(eigenvalues))
    return bool(eigenvalues[0] > 0 if strict else eigenvalues[0] >= -tol)

def tracking_error(x, xg):
    # x=[q1, q2, dq1, dq2] against xg
    # Values in rad, rad/s.
    e = x - xg
    # Wrap angle errors to [-pi, pi) for (q1, q2)
    # e_q = [(e_q+pi) % (2pi) - pi]
    e[:, :2] = (e[:, :2] + np.pi) % (2 * np.pi) - np.pi
    return {
        'tracking_error': e,
        'final_error': e[-1].copy(),
        'rmse': np.sqrt(np.mean(e**2, axis=0)),
        'max_error': np.max(np.abs(e), axis=0),
    }


def running_quadratic(e, u, dt, Q, R):
    # One quadratic per sample, including the last torque.
    g = dt/2 * (np.sum((e[:-1] @ Q) * e[:-1], axis=1)
                + np.sum((u @ R) * u, axis=1))
    return np.sum(g)

def terminal_quadratic(e, Q_N):
    eN = e[-1]
    return 0.5 * (eN @ Q_N @ eN)

def quadratic_cost(xg, x, u, dt, Q, Q_N, R):
    e = x - xg
    return running_quadratic(e, u, dt, Q, R) + terminal_quadratic(e, Q_N)


def objective_terms(xg, x, u, dt, Q, Q_N, R):
    # Policy outputs to evaluate against the defined criteria
    e = x - xg
    return dict(
        state=float(dt/2 * np.sum((e[:-1] @ Q) * e[:-1])),
        torque=float(dt/2 * np.sum((u @ R) * u)),
        terminal=float(terminal_quadratic(e, Q_N))
        )


def mechanical_energy(model, x):
    q1, q2, dq1, dq2 = np.moveaxis(np.asarray(x), -1, 0)
    a, b, d = model.helper_terms()
    dq12 = dq1 + dq2
    kinetic = .5*a*dq1**2 + b*np.cos(q2)*dq1*dq12 + .5*d*dq12**2
    potential = model.g*((model.m1*model.r1 + model.m2*model.l1)*(1-np.cos(q1))
                         + model.m2*model.r2*(1-np.cos(q1+q2)))
    return kinetic, potential


def wrap_angle(a):
    return (a + np.pi) % (2*np.pi) - np.pi


def link_error(x, xg):
    e = np.asarray(x) - xg
    return np.stack((wrap_angle(e[..., 0]), wrap_angle(e[..., 0] + e[..., 1])), axis=-1)


def torque_metrics(u, dt):
    if not len(u):
        return dict(peak_torque=None, rms_torque=None, effort=0., torque_variation=0., max_torque_jump=None)
    jumps = np.abs(np.diff(u, axis=0))
    return dict(peak_torque=float(np.max(np.abs(u))), rms_torque=float(np.sqrt(np.mean(u**2))),
                effort=float(dt*np.sum(u**2)), torque_variation=float(np.sum(jumps)),
                max_torque_jump=float(jumps.max(initial=0.)))


def execution_metrics(x, u, dt, N, hold_steps, xg, params, x_ref=None, *, fine_x=None, substeps=1):
    x, u = np.asarray(x), np.asarray(u)
    fine = x if fine_x is None else np.asarray(fine_x)
    substeps = 1 if fine_x is None else substeps
    handoff = N*substeps
    angle_lim, speed_lim = np.deg2rad(5), .25
    terminal_joint, terminal_tilt, capture = None, None, False
    if len(x) > N and np.isfinite(x[N]).all():
        terminal_joint = tracking_error(x[N:N+1], xg)['final_error']
        terminal_tilt = link_error(x[N], xg)
        capture = bool(np.max(np.abs(terminal_tilt)) <= angle_lim
                       and np.max(np.abs(terminal_joint[2:])) <= speed_lim)

    report = dict(**torque_metrics(u, dt), capture=capture, hold=None, success=capture,
                  terminal_joint=terminal_joint, terminal_tilt=terminal_tilt,
                  hold_max_angle=None, hold_max_speed=None, settling=None, first_breach=None,
                  hold_overshoot=None, handoff_jump=None, tracking_rmse=None, tracking_max=None,
                  hold_rmse=None, hold_max=None, objective=None)
    report['swing_torque'] = torque_metrics(u[:N], dt)
    report['hold_torque'] = torque_metrics(u[N:], dt)
    if len(x) > N and len(u) >= N and np.isfinite(x[:N+1]).all() and np.isfinite(u[:N]).all():
        report['objective'] = objective_terms(xg, x[:N+1], u[:N], dt, params.Q, params.Q_N, params.R)
    if x_ref is not None and len(x):
        n = min(len(x), len(x_ref), N+1)
        e = tracking_error(x[:n], x_ref[:n])
        report.update(tracking_rmse=e['rmse'], tracking_max=e['max_error'])
    if not hold_steps:
        return report

    tail = fine[handoff:handoff + hold_steps*substeps + 1]
    complete = len(tail) == hold_steps*substeps + 1 and len(u) >= N + hold_steps
    if len(u) > N > 0:
        report['handoff_jump'] = float(np.max(np.abs(u[N]-u[N-1])))
    report.update(hold=False, success=False)
    if not len(tail):
        return report
    tilt, speed = link_error(tail, xg), tail[:, 2:] - xg[2:]
    bad = np.column_stack((np.abs(tilt) > angle_lim, np.abs(speed) > speed_lim))
    bad |= ~np.isfinite(np.column_stack((tilt, speed)))
    breaches = np.argwhere(bad)
    if len(breaches):
        i, j = breaches[0]
        report['first_breach'] = dict(time=float(N*dt+i*dt/substeps),
                                      component=('link1', 'link2', 'dq1', 'dq2')[j])
    held = bool(complete and not len(breaches))
    report.update(hold=held, success=capture and held,
                  hold_max_angle=float(np.max(np.abs(tilt))), hold_max_speed=float(np.max(np.abs(speed))))
    e = tracking_error(tail, xg)
    report.update(hold_rmse=e['rmse'], hold_max=e['max_error'])
    side = np.sign(tilt[0])
    report['hold_overshoot'] = np.maximum(0., (-side*tilt).max(axis=0))
    report['hold_overshoot'][side == 0] = np.max(np.abs(tilt[:, side == 0]), axis=0)
    tight = (np.max(np.abs(tilt), axis=1) <= np.deg2rad(2)) & (np.max(np.abs(speed), axis=1) <= .10)
    outside = np.flatnonzero(~tight)
    first = outside[-1] + 1 if len(outside) else 0
    if complete and (len(tail)-1-first)*dt/substeps >= .5:
        report['settling'] = float(first*dt/substeps)
    return report


def model_checks(model, dt=.02):
    import jax
    import jax.numpy as jnp
    from src.solver import discretize, scan_rollout

    with jax.enable_x64(True):
        xg = np.array([np.pi, 0., 0., 0.])
        u = np.zeros(1)
        f0, fg = (np.asarray(model.dynamics(x, u)) for x in (np.zeros(4), xg))
        x0 = np.array([.35, -.13, .2, .1])
        drift = {}
        for s in (1, 4, 8):
            step = dt/s
            F = discretize(model.dynamics, step)
            x, _ = scan_rollout(F, x0, np.zeros((round(6/step), 1)))
            energy = sum(mechanical_energy(model, x))
            drift[str(s)] = float(np.max(np.abs(energy-energy[0])))

        F = discretize(model.dynamics, dt)
        joined = lambda z: F(z[:4], z[4:])
        jac = jax.jit(jax.jacfwd(joined))
        z = jnp.array([.4, -.6, .7, -.2, 1.3])
        perturbation = 1e-5*jnp.eye(5)
        J_fd = jax.vmap(lambda d: (joined(z+d)-joined(z-d))/2e-5)(perturbation).T
        H_fd = jax.vmap(lambda d: (jac(z+d)-jac(z-d))/2e-5)(perturbation).transpose(1, 2, 0)
        H = jax.jacfwd(jac)(z)
        return dict(equilibrium_residual=[float(np.max(np.abs(f0))), float(np.max(np.abs(fg)))],
                    energy_gap=float(sum(mechanical_energy(model, xg))), unforced_energy_drift=drift,
                    jacobian_fd_error=float(np.max(np.abs(jac(z)-J_fd))),
                    hessian_fd_error=float(np.max(np.abs(H-H_fd))),
                    hessian_asymmetry=float(np.max(np.abs(H-H.swapaxes(-1, -2)))))
