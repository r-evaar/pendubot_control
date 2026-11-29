"""Paired, one-change-at-a-time controller experiments (python -m tests.ablation)."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter
from types import MethodType
from unittest.mock import patch

import numpy as np

from src import correction
from src.controllers import ControllerParams, DDP, LQR, iLQR
from src.metrics import tracking_error
from src.model import PendubotModel


def trial_cost(scheduler, C, J, d):
    return np.inf if correction.invalid_run(C.x, C.u, J, C.dt) else J


def roundoff_cost(scheduler, C, J, d):
    tol = 100*np.finfo(float).eps*max(1., abs(C.J_bar))
    if 0 < J - C.J_bar <= tol and np.linalg.norm(d, axis=1).max() <= scheduler.eps_u:
        C.x, C.u = C.x_bar.copy(), C.u_bar.copy()
        return C.J_bar
    return J


def value_hessian(C, P, *, symmetric=True, damped=True, checked=True):
    if checked and not np.isfinite(P).all():
        raise FloatingPointError('Nonfinite value Hessian')
    if symmetric:
        P = P/2 + P.T/2
    return P + C.damping*np.eye(P.shape[0]) if damped else P


def control_hessian(C, H, *, ordered=True, repaired=True, symmetric=True,
                    checked=True, duplicate=True, damped=True):
    if checked and not np.isfinite(H).all():
        raise FloatingPointError('Nonfinite control Hessian')
    if symmetric:
        H = H/2 + H.T/2
    if C.damping:
        if damped: H = H + C.damping*np.eye(H.shape[0])
        np.linalg.cholesky(H)
        return H
    e_H = np.linalg.eigvalsh(H).min()
    if repaired and e_H <= 0:
        I = np.eye(H.shape[0])
        if ordered:
            return (H - e_H*I) + C.mu*I
        return H + (C.mu - e_H)*I
    if duplicate and e_H > 0:
        np.linalg.eigvalsh(H).min()
    return H


def variant(C, name, stack):
    def method(key, value):
        stack.enter_context(patch.object(C, key, MethodType(value, C)))

    if name != 'production':
        # Keep the committed behavior as the common base for each removal.
        def update(C, H):
            return control_hessian(C, H, ordered=name!='naive_shift', repaired=name!='no_shift',
                                   symmetric=name!='no_control_symmetry', checked=name!='no_control_finite_check',
                                   duplicate=name!='one_eigensolve', damped=name!='no_control_damping')
        method('regularize', update)
    if name == 'no_roundoff':
        stack.enter_context(patch.object(correction, 'trial', trial_cost))
    if name == 'no_candidate_scan':
        # Keep the roundoff rule and examine only the duplicate finite scan.
        stack.enter_context(patch.object(correction, 'trial', roundoff_cost))
    if name == 'no_gain_check':
        stack.enter_context(patch.object(correction, 'direction', lambda d, L: {'d': d, 'L': L}))
    if name in ('no_value_symmetry', 'no_value_damping', 'no_value_finite_check'):
        def update(C, P):
            return value_hessian(C, P, symmetric=name!='no_value_symmetry',
                                 damped=name!='no_value_damping', checked=name!='no_value_finite_check')
        stack.enter_context(patch.object(correction, 'value_hessian', update))
    if name == 'no_forward_guard':
        method('forward_pass', iLQR.forward_pass.__wrapped__)
    if name == 'no_result_guard':
        C.damping, C.error = 0., None
        method('optimize', iLQR.optimize.__wrapped__.__wrapped__)
    if name == 'no_damped_confirmation':
        method('iteration', correction.retry(iLQR.iteration.__wrapped__, confirm_undamped=False))
    if name == 'no_retry':
        method('iteration', iLQR.iteration.__wrapped__)
    if name == 'full_step_only':
        stack.enter_context(patch.object(C.scheduler, 'alphas', np.ones(1)))
        stack.enter_context(patch.object(C.scheduler, 'i', 1))


VARIANTS = ('baseline', 'no_roundoff', 'no_candidate_scan', 'no_gain_check',
            'no_value_symmetry', 'no_value_damping', 'no_value_finite_check',
            'naive_shift', 'no_shift', 'no_control_symmetry', 'no_control_finite_check',
            'one_eigensolve', 'no_control_damping', 'no_forward_guard', 'no_result_guard',
            'no_damped_confirmation', 'no_retry', 'full_step_only')


def measure(C, x0, xg, seed, name):
    try:
        with ExitStack() as stack, np.errstate(all='ignore'):
            variant(C, name, stack)
            start = perf_counter()
            result = C.optimize(x0, xg, seed)
            elapsed = perf_counter() - start
    except (FloatingPointError, OverflowError, np.linalg.LinAlgError) as e:
        return {'status': 'EXCEPTION', 'reason': str(e)}
    row = {'status': result.status, 'iterations': result.iterations,
           'J': float(result.J) if np.isfinite(result.J) else None,
           'seconds': elapsed}
    if result.error: row['reason'] = result.error
    if result.x.size:
        e = tracking_error(result.x, xg)['final_error']
        row.update(angle_deg=float(np.rad2deg(np.max(np.abs(e[:2])))),
                   speed=float(np.max(np.abs(e[2:]))), peak_torque=float(np.max(np.abs(result.u))),
                   monotonic=bool(np.all(np.diff(result.Ji) <= 0)))
    if result.log:
        row['rejected'] = sum(row[-1] in ('REJECTED', 'FAILED', 'BACKWARD_FAILED') for row in result.log)
    return row


def run(cap, variants, starts, strict=False, methods=('iLQR', 'DDP')):
    model = PendubotModel()
    if strict:
        p = ControllerParams(np.diag([10., 10., 1., 1.]), 100*np.eye(4), np.array([[.1]]),
                             N=250, dt=.02, max_itr=cap)
    else:
        p = ControllerParams(np.diag([1., 1., .1, .1]), np.diag([1000., 1000., 100., 100.]),
                             np.array([[.01]]), N=300, dt=.02, max_itr=cap, eps_u=1e-3)
    t = p.dt*np.arange(p.N)
    xg = np.array([np.pi, 0., 0., 0.])
    near = xg + [-np.pi/120, 0., 0., 0.]
    cases = {'near': (near, LQR(model, params=p).optimize(near, xg).u),
             'hanging': (np.zeros(4), np.zeros((p.N, 1))),
             'tilt': (xg + [-np.pi/4, 0., 0., 0.], (8*np.sin(2*np.pi*t/3))[:, None]),
             'offset': (np.array([.05, -.05, 0., 0.]), np.zeros((p.N, 1)))}
    rows = []
    for name, p0 in ((name, cases[name]) for name in starts):
        for cls in (iLQR, DDP):
            if cls.__name__ not in methods: continue
            C = cls(model, params=p)
            C.Ni = 1
            measure(C, p0[0], xg, p0[1], 'baseline') # JIT warm-up.
            C.Ni = cap
            for option in variants:
                result = measure(C, p0[0], xg, p0[1], option)
                row = dict(case=name, method=cls.__name__, variant=option, **result)
                rows.append(row)
                print(row, flush=True)
    H = np.array([[-1e20]])
    shift = dict(H_uu=H.item(), mu=1., naive=(H+(1.-H.item())).item(),
                 ordered=correction.control_hessian(H, 1.).item())
    return dict(baseline_commit='91a94cc', dt=p.dt, N=p.N, max_itr=cap, Q=p.Q.diagonal().tolist(),
                Q_N=p.Q_N.diagonal().tolist(), R=p.R.item(), mu=p.mu,
                eps_J=p.eps_J, eps_u=p.eps_u, a_decay=p.a_decay, shift_stress=shift, runs=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cap', type=int, default=150)
    parser.add_argument('--strict', action='store_true', help='Use the tight debug setting.')
    parser.add_argument('--variants', nargs='+', choices=(*VARIANTS, 'production'), default=VARIANTS)
    parser.add_argument('--starts', nargs='+', choices=('near', 'hanging', 'tilt', 'offset'),
                        default=('near', 'hanging', 'tilt'))
    parser.add_argument('--methods', nargs='+', choices=('iLQR', 'DDP'), default=('iLQR', 'DDP'))
    parser.add_argument('--output', type=Path, default=Path('results/ablation.json'))
    args = parser.parse_args()
    rows = run(args.cap, args.variants, args.starts, args.strict, args.methods)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False), encoding='utf-8')
