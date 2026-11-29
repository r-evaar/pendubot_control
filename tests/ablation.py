"""Paired, one-change-at-a-time controller experiments (python -m tests.ablation)."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from types import MethodType
from unittest.mock import patch

import jax
import numpy as np

from src import controllers, correction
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
        # Use the same baseline for each variant.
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


def point_derivatives(F, x, u):
    return tuple(np.stack(block) for block in zip(*(F(xk, uk) for xk, uk in zip(x, u)), strict=True))


def loop_rollout(F, x0, u, x_ref=None, K=None):
    x, u = np.empty((len(u)+1, len(x0))), u.copy()
    x[0] = x0
    for k in range(len(u)):
        if K is not None: u[k] -= K[k] @ (x[k] - x_ref[k])
        x[k+1] = F(x[k], u[k])
    return x, u


def loop_cost(C, xg, x, u):
    e = x - xg
    running = sum(ek @ C.Q @ ek + uk @ C.R @ uk for ek, uk in zip(e[:-1], u, strict=True))
    return C.dt/2 * running + e[-1] @ C.Q_N @ e[-1]/2


def speed_variant(C, name, stack):
    if name == 'point_jacobian_jit':
        C.Fx, C.Fu = (jax.jacfwd(C.F, argnums=i) for i in (0, 1))
    if name == 'point_hessian_jit':
        C.Fxx = jax.jacfwd(C.Fx, argnums=0)
        C.Fxu = jax.jacfwd(C.Fx, argnums=1)
        C.Fuu = jax.jacfwd(C.Fu, argnums=1)
        C._hessians = jax.jit(jax.vmap(C._dynamics_hessians))
    if name == 'jacobian_batch':
        C._jacobians = lambda x, u: point_derivatives(lambda xk, uk: (C.Fx(xk, uk), C.Fu(xk, uk)), x, u)
    if name == 'hessian_batch':
        C._hessians = lambda x, u: point_derivatives(C._dynamics_hessians, x, u)
    if name == 'array_transfer':
        stack.enter_context(patch.object(controllers.jax, 'device_get', lambda x: x))
    if name == 'scan':
        stack.enter_context(patch.object(controllers, 'scan_rollout', loop_rollout))
    if name == 'cost_vectorization':
        C.cost = MethodType(loop_cost, C)
    if name == 'scalar_eigenvalue':
        C.regularize = MethodType(lambda C, H: control_hessian(C, H), C)


CORRECTIONS = ('backtracking', 'invalid_run', 'guard_result', 'value_hessian', 'direction',
               'control_hessian', 'guard_forward', 'trial', 'retry')


def without_correction(C, name, stack):
    if name == 'guard_result':
        C.damping, C.error, C.repair_eigenvalues = 0., None, []
        optimize = controllers.history_entry(iLQR.optimize.__wrapped__.__wrapped__)
        stack.enter_context(patch.object(C, 'optimize', MethodType(optimize, C)))
    elif name == 'guard_forward' or name == 'retry':
        method = 'forward_pass' if name == 'guard_forward' else 'iteration'
        stack.enter_context(patch.object(C, method, MethodType(getattr(iLQR, method).__wrapped__, C)))
    elif name == 'backtracking':
        stack.enter_context(patch.object(C.scheduler, 'alphas', np.ones(1)))
        stack.enter_context(patch.object(C.scheduler, 'i', 1))
    else:
        unchanged = {'invalid_run': lambda x, u, J, dt: None,
                     'value_hessian': lambda C, P: P,
                     'control_hessian': lambda H, mu, damping, repairs: H,
                     'direction': lambda d, L: {'d': d, 'L': L},
                     'trial': lambda scheduler, C, J, d: J}
        stack.enter_context(patch.object(correction, name, unchanged[name]))


def speed(cap, repeats, selected=None, *, safeguards=False):
    model = PendubotModel()
    p = ControllerParams(np.diag([1., 1., .1, .1]), np.diag([1000., 1000., 100., 100.]),
                         np.array([[.01]]), N=300, dt=.02, max_itr=cap, eps_u=1e-3)
    xg = np.array([np.pi, 0., 0., 0.])
    near = xg + [-np.pi/120, 0., 0., 0.]
    cases = {'near': (near, LQR(model, params=p).optimize(near, xg).u),
             'hanging': (np.zeros(4), np.zeros((p.N, 1)))}
    options = (('step_jit', LQR, 'near'), ('step_jit', iLQR, 'near'),
               ('step_jit', iLQR, 'hanging'), ('step_jit', DDP, 'hanging'),
               ('point_jacobian_jit', LQR, 'near'),
               ('point_hessian_jit', DDP, 'near'), ('point_hessian_jit', DDP, 'hanging'),
               ('jacobian_batch', iLQR, 'near'), ('hessian_batch', DDP, 'near'),
               ('array_transfer', iLQR, 'near'), ('scan', iLQR, 'near'), ('cost_vectorization', iLQR, 'near'),
               ('scalar_eigenvalue', iLQR, 'near'), ('scalar_eigenvalue', DDP, 'hanging'))
    if safeguards:
        options = [(name, iLQR, 'near') for name in CORRECTIONS]
    rows = []
    for name, cls, case in options:
        if selected and name not in selected: continue
        x0, seed = cases[case]
        solve_args = (x0, xg) if cls is LQR else (x0, xg, seed)
        if safeguards:
            pair = [cls(model, params=p), cls(model, params=p)]
        else:
            pair = []
            for compiled in (True, name != 'step_jit'):
                with patch.object(cls, '_compile_step', compiled):
                    pair.append(cls(model, params=p))
        elapsed, exact, max_dx, max_du = [[], []], True, 0., 0.
        patched = safeguards or name in ('array_transfer', 'scan')
        if not patched: speed_variant(pair[1], name, None)
        for trial in range(repeats+2):
            results = [None, None]
            for i in (range(2) if trial % 2 == 0 else (1, 0)):
                with ExitStack() as active:
                    if i and patched:
                        change = without_correction if safeguards else speed_variant
                        change(pair[i], name, active)
                    start = perf_counter()
                    results[i] = pair[i].optimize(*solve_args)
                    duration = perf_counter() - start
                    if trial >= 2: elapsed[i].append(duration)
            base, alternate = results
            if trial >= 2:
                exact &= (base.status, base.iterations, base.Ji) == (alternate.status, alternate.iterations, alternate.Ji)
                max_dx = max(max_dx, float(np.max(np.abs(base.x-alternate.x))))
                max_du = max(max_du, float(np.max(np.abs(base.u-alternate.u))))
        ratios = [b/a for a, b in zip(*elapsed, strict=True)]
        row = dict(variant=name, method=cls.__name__, case=case, current_seconds=elapsed[0],
                   alternate_seconds=elapsed[1], speedup=median(ratios), exact_status_and_Ji=exact,
                   max_state_difference=max_dx, max_control_difference=max_du,
                   current_status=base.status, alternate_status=alternate.status,
                   current_J=base.J, alternate_J=alternate.J,
                   current_iterations=base.iterations, alternate_iterations=alternate.iterations)
        rows.append(row)
        print(row, flush=True)
    baseline = {'baseline': 'Production iLQR'} if safeguards else {'baseline_commit': 'c7a8d08'}
    return dict(**baseline, dt=p.dt, N=p.N, max_itr=cap, repeats=repeats, warmups=2,
                jax=jax.__version__, backend=jax.default_backend(), numpy=np.__version__, runs=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cap', type=int, default=150)
    parser.add_argument('--strict', action='store_true', help='Use the tight debug setting.')
    parser.add_argument('--variants', nargs='+', choices=(*VARIANTS, 'production'), default=VARIANTS)
    parser.add_argument('--starts', nargs='+', choices=('near', 'hanging', 'tilt', 'offset'),
                        default=('near', 'hanging', 'tilt'))
    parser.add_argument('--methods', nargs='+', choices=('iLQR', 'DDP'), default=('iLQR', 'DDP'))
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument('--speed', action='store_true', help='Compare warmed end-to-end speed shortcuts.')
    timing.add_argument('--correction-speed', action='store_true', help='Time each safeguard near upright.')
    parser.add_argument('--speed-variants', nargs='+')
    parser.add_argument('--repeats', type=int, default=7)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    rows = (speed(args.cap, args.repeats, args.speed_variants, safeguards=args.correction_speed)
            if args.speed or args.correction_speed else
            run(args.cap, args.variants, args.starts, args.strict, args.methods))
    filename = 'correction_speed' if args.correction_speed else 'speed_ablation' if args.speed else 'ablation'
    output = args.output or Path(f'results/{filename}.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=2, allow_nan=False), encoding='utf-8')
