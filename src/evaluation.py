from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter

import jax
import numpy as np
from tqdm import tqdm

from src.controllers import ControllerParams, DDP, LQR, iLQR
from src import controllers_base, metrics
from src.model import PendubotModel
from src.policy import NUMERIC_ERRORS, Policy, final_gains
from src.simulator import animate


METHODS = {'iLQR': iLQR, 'DDP': DDP, 'LQR': LQR}
BASE_METHODS = {'iLQR': controllers_base.iLQR, 'DDP': controllers_base.DDP, 'LQR': controllers_base.LQR}
RESULT_PATH = Path('results/study.json')


def default_proposals(params):
    t = params.dt*np.arange(params.N)
    sine = (8*np.sin(np.pi*t))[:, None]
    return dict(zero=np.zeros_like(sine), sine_plus=sine, sine_minus=-sine)


def default_scenarios(T):
    scenarios = {'nominal': {}}
    for i, name in enumerate(('q1', 'q2', 'dq1', 'dq2')):
        amount = np.deg2rad(5) if i < 2 else 0.25
        for sign in (-1, 1):
            scenarios[f'offset_{name}_{sign:+d}'] = {'offset': sign*amount*np.eye(4)[i]}
    for phase in (0.25, 0.5, 0.75):
        for j in range(2):
            for sign in (-1, 1):
                scenarios[f'kick_{int(phase*100)}_dq{j+1}_{sign:+d}'] = {
                    'kick': sign*0.5*np.eye(2)[j], 'kick_time': phase*T}
    return scenarios


def _solve(C, x0, xg, u):
    if C.params.use_corrections:
        return C.optimize(x0, xg, u)
    started = perf_counter()
    try:
        return C.optimize(x0, xg, u)
    except NUMERIC_ERRORS as exc:
        return metrics.TrajectoryResult(np.empty((0, C.n)), np.empty((0, C.m)), np.inf,
                                        'FAILED', 0, [], error=str(exc), optim_time=perf_counter()-started)


def _plan(C, method, name, x0, xg, u, repeats):
    result = _solve(C, x0, xg, u)
    repairs = C.repair_eigenvalues.copy()
    results = [result] + [_solve(C, x0, xg, u) for _ in range(repeats-1)]
    t = np.array([r.optim_time for r in results])
    gains, damping, d_max, gain_error = None, None, None, None
    log = result.log or []
    if not C.params.use_corrections and log and log[-1][-1] == 'BACKWARD_FAILED':
        gain_error = result.error
    elif len(result.u) == C.N and np.isfinite(result.J):
        try:
            gains, d_max, damping = final_gains(C, result, xg)
        except NUMERIC_ERRORS as exc:
            gain_error = str(exc)
    objective = None
    if len(result.u) == C.N and np.isfinite(result.J):
        objective = metrics.objective_terms(xg, result.x, result.u, C.dt, C.Q, C.Q_N, C.R)
    return dict(method=method, proposal=name, x=result.x, u=result.u, J=result.J,
                Ji=result.Ji, status=result.status, iterations=result.iterations,
                seconds=float(np.median(t)), times=t, time_iqr=np.diff(np.percentile(t, [25, 75]))[0],
                error=result.error, gains=gains, gain_damping=damping, d_max=d_max, gain_error=gain_error, log=log,
                objective=objective, accepted_updates=int(np.count_nonzero(np.diff(result.Ji) < 0)),
                forward_trials=sum(np.isfinite(row[1]) for row in log),
                rejected_trials=sum(np.isfinite(row[1]) and row[-1] in ('REJECTED', 'FAILED') for row in log),
                backward_failures=sum(row[-1] == 'BACKWARD_FAILED' for row in log),
                hessian_repairs=len(repairs), repair_eigenvalues=repairs,
                peak_torque=float(np.max(abs(result.u))) if len(result.u) else None)


def _recovery(x, nominal, dt, kick_step):
    length = min(len(x), len(nominal))
    e = x[kick_step:length] - nominal[kick_step:length]
    if not len(e):
        return dict(recovery=None, peak_kick_angle=None, peak_kick_speed=None)
    a = np.max(abs(metrics.link_error(x[kick_step:length], nominal[kick_step:length])), axis=1)
    v = np.max(abs(e[:, 2:]), axis=1)
    in_band = (a <= np.deg2rad(2)) & (v <= 0.1)
    span = int(np.ceil(0.25/dt)) + 1
    starts = np.flatnonzero(np.convolve(in_band, np.ones(span), mode='valid') == span) if len(e) >= span else []
    return dict(recovery=float(starts[0]*dt) if len(starts) else None,
                peak_kick_angle=float(max(a)), peak_kick_speed=float(max(v)))


def _energy(model, data, substeps):
    fine, u, k = data['fine_x'], data['u'], data['kick_step']
    if not len(fine):
        return {}
    kinetic, potential = metrics.mechanical_energy(model, fine)
    work = np.repeat(u[:, 0], substeps)*np.diff(fine[:, 0])
    cumulative = np.r_[0., np.cumsum(work)]
    impulse = np.zeros_like(cumulative)
    if 0 <= k*substeps < len(fine):
        E_before = sum(metrics.mechanical_energy(model, data['kick_before']))
        E_after = sum(metrics.mechanical_energy(model, data['kick_after']))
        impulse[k*substeps:] = E_after - E_before
    energy = kinetic + potential
    defect = energy - energy[0] - cumulative - (impulse-impulse[0])
    return dict(work=float(cumulative[-1]), positive_work=float(np.maximum(work, 0).sum()),
                kick_energy=float(impulse[-1]), energy_balance_max=float(np.max(abs(defect))),
                kinetic=np.asarray(kinetic)[::substeps], potential=np.asarray(potential)[::substeps],
                cumulative_work=cumulative[::substeps], energy_balance=defect[::substeps])


def _execute(policy, plan, x0, params, method, proposal, mode, name, scenario, substeps, *, keep_fine=False):
    started = perf_counter()
    unavailable = mode != 'lqr_only' and (len(plan['u']) != params.N or
                   (mode == 'closed_loop' and plan['gains'] is None))
    if unavailable:
        hold = 0 if mode == 'open_loop' else policy.hold_steps
        data = dict(x=np.empty((0,4)), u=np.empty((0,1)), fine_x=np.empty((0,4)),
                    hold_steps=hold, failure_step=None, failure_time=None, kick_step=-1)
        error = 'Missing usable trajectory or final gains'
    else:
        data = policy.execute(x0, plan, mode, substeps=substeps, **scenario)
        error = None if data['failure_time'] is None else 'Nonfinite state/torque or state magnitude exceeded 1e6'
    x, u = data['x'], data['u']
    x_ref = None if plan is None or len(plan['u']) != params.N else plan['x']
    m = metrics.execution_metrics(x, u, params.dt, params.N, data['hold_steps'], policy.xg, params,
                                  x_ref, fine_x=data['fine_x'], substeps=substeps)
    energy = _energy(policy.model, data, substeps)
    m.update({key: value for key, value in energy.items() if np.ndim(value) == 0})
    m['failure_step'] = data['failure_step']
    m['peak_requested_torque'] = data.get('peak_requested_torque')
    a, v = np.deg2rad(5), 0.25
    capture = (np.inf if m['terminal_tilt'] is None else
               max(np.max(abs(m['terminal_tilt']))/a, np.max(abs(m['terminal_joint'][2:]))/v))
    hold = 0.
    if data['hold_steps']:
        hold = (np.inf if len(u) < params.N + data['hold_steps'] else
                max(m['hold_max_angle']/a, m['hold_max_speed']/v))
    m['band_ratio'] = float(max(capture, hold))
    m['threshold_sensitivity'] = {str(s): bool(m['band_ratio'] <= s) for s in (0.8,1.0,1.2)}
    if (name == 'nominal' and substeps == 1 and x_ref is not None and
            len(x) > params.N and mode != 'lqr_only'):
        m['replay_state_max'] = float(np.max(abs(x[:params.N+1]-x_ref)))
        m['replay_torque_max'] = float(np.max(abs(u[:params.N]-plan['u'])))
    record = dict(method=method, proposal=proposal, mode=mode, scenario=name, substeps=int(substeps),
                  x=x, u=u, metrics=m, error=error, hold_steps=data['hold_steps'],
                  failure_time=data['failure_time'], kick_step=data['kick_step'])
    if name == 'nominal' and substeps == 1:
        record.update({key: value for key, value in energy.items() if np.ndim(value) != 0})
    if keep_fine:
        record['_fine_x'] = data['fine_x']
    record['seconds'] = perf_counter() - started
    return record


def _executions(policy, plans, x0, params, primary, include_lqr, scenarios, substeps,
                execution_modes, refine, progress=False):
    jobs = [(plan, plan['method'], plan['proposal'], mode, name, scenario)
            for plan in plans for mode in execution_modes
            for name, scenario in (scenarios if plan['proposal'] == primary else {'nominal': {}}).items()]
    if include_lqr:
        jobs.extend((None, 'LQR', None, 'lqr_only', name, scenario) for name, scenario in scenarios.items())

    runs = []
    for plan, method, proposal, mode, name, scenario in tqdm(
            jobs, desc='Execute policies', unit='case', disable=not (progress and jobs)):
        keep = name == 'nominal' or 'kick' in scenario
        rows = [_execute(policy, plan, x0, params, method, proposal, mode, name, scenario, s,
                         keep_fine=keep) for s in dict.fromkeys(substeps)]
        fine = max(substeps)
        boundary = any(0.8 <= r['metrics']['band_ratio'] <= 1.2 for r in rows)
        if plan is not None and refine and fine > 1 and (name == 'nominal' or boundary):
            rows.append(_execute(policy, plan, x0, params, method, proposal, mode, name,
                                 scenario, 2*fine, keep_fine=keep))
        runs.extend(rows)

    nominal = {(r['method'],r['proposal'],r['mode'],r['substeps']):r['_fine_x'] for r in runs
               if r['scenario'] == 'nominal'}
    for r in runs:
        fine = r.pop('_fine_x', None)
        s, k = r['substeps'], r['kick_step']
        normal = nominal.get((r['method'],r['proposal'],r['mode'],s))
        if k >= 0 and normal is not None:
            detail = _recovery(fine, normal, params.dt/s, k*s)
            elapsed = detail['recovery']
            detail['recovery_phase'] = (None if elapsed is None else
                                        'swing' if elapsed < (params.N-k)*params.dt else 'hold')
            r['metrics'].update(detail)
    return runs


def optimize(model, params, proposals=None, *, x0=None, xg=None, modes=('iLQR','DDP','LQR'),
             scenarios=None, substeps=(1,4), hold=5., execution_modes=('open_loop','open_then_lqr','closed_loop'),
             primary='zero', refine=True, checks=True, repeats=1, Q_L=None, R_L=0.01,
             progress=False):
    x0 = np.zeros(4) if x0 is None else np.asarray(x0, dtype=float)
    xg = np.array([np.pi,0.,0.,0.]) if xg is None else np.asarray(xg, dtype=float)
    proposals = default_proposals(params) if proposals is None else proposals
    scenarios = default_scenarios(params.N*params.dt) if scenarios is None else scenarios
    if not proposals or repeats < 1 or not substeps:
        raise ValueError('Provide at least one proposal, repeat, and integration resolution')
    for name, u in proposals.items():
        if np.shape(u) != (params.N, 1) or not np.isfinite(u).all():
            raise ValueError(f'Proposal {name} must contain {params.N} finite shoulder torques')
    policy = Policy(model, params, xg, hold, Q_L=Q_L, R_L=R_L)
    plans, warmup = [], {}
    methods = [method for method in modes if method != 'LQR']
    planners = METHODS if params.use_corrections else BASE_METHODS
    with tqdm(total=len(methods)*(1+len(proposals)), desc='Plan trajectories', unit='task',
              disable=not (progress and methods)) as bar:
        for method in methods:
            C = planners[method](model, params=params)
            C.Ni = 1
            bar.set_postfix_str(f'{method} warm-up')
            warmup[method] = _solve(C, x0, xg, next(iter(proposals.values()))).optim_time
            bar.update()
            C.Ni = params.max_itr
            for name, u in proposals.items():
                bar.set_postfix_str(f'{method} {name}')
                plans.append(_plan(C, method, name, x0, xg, u, repeats))
                bar.update()

    # Compare the same proposal across methods. Preserve alternative planning outcomes.
    preferred = [primary] + [name for name in proposals if name != primary]
    primary = next((name for name in preferred if name in proposals and
                    all(any(p['method'] == method and p['proposal'] == name and p['gains'] is not None
                            for p in plans) for method in modes if method != 'LQR')), next(iter(proposals)))
    runs = _executions(policy, plans, x0, params, primary, 'LQR' in modes, scenarios, substeps,
                       execution_modes, refine, progress)
    return dict(model=asdict(model), params=asdict(params), x0=x0, xg=xg, dt=params.dt, N=params.N,
                hold_steps=policy.hold_steps, proposals=proposals, primary=primary, scenarios=scenarios,
                thresholds=dict(angle=float(np.deg2rad(5)), velocity=0.25,
                                settling_angle=float(np.deg2rad(2)), settling_velocity=0.1),
                upright=dict(K=policy.K, Q=policy.Q_L, R=policy.R_L, spectral_radius=policy.spectral_radius),
                plans=plans, runs=runs, warmup=warmup, timing_repeats=repeats,
                execution_modes=execution_modes, substeps=substeps, refine=refine, include_lqr='LQR' in modes,
                timing_note='Warm-up times include compilation of one outer iteration. Solve times are warmed medians.',
                runtime=dict(device=str(jax.devices()[0]), jax=jax.__version__, numpy=np.__version__,
                             x64=bool(jax.config.read('jax_enable_x64'))),
                model_checks=metrics.model_checks(model, params.dt) if checks else None)


def replay(results, *, scenarios=None, substeps=None, refine=None, progress=False):
    """Execute saved plans with the same feedback gains, without reoptimizing."""
    p = results['params'] | {key: np.asarray(results['params'][key]) for key in ('Q','Q_N','R')}
    params = ControllerParams(**p)
    model = PendubotModel(**results['model'])
    upright = results['upright']
    policy = Policy(model, params, results['xg'], results['hold_steps']*params.dt,
                    Q_L=upright['Q'], R_L=upright['R'])
    scenarios = results['scenarios'] if scenarios is None else scenarios
    substeps = results.get('substeps', (1,4)) if substeps is None else substeps
    refine = results.get('refine', True) if refine is None else refine
    modes = results.get('execution_modes', ('open_loop','open_then_lqr','closed_loop'))
    include_lqr = results.get('include_lqr', any(r['method'] == 'LQR' for r in results['runs']))
    runs = _executions(policy, results['plans'], results['x0'], params, results['primary'], include_lqr,
                       scenarios, substeps, modes, refine, progress)
    return results | dict(runs=runs, scenarios=scenarios, substeps=substeps, refine=refine)


def _json(value):
    if isinstance(value, np.ndarray): return _json(value.tolist())
    if isinstance(value, np.generic): return _json(value.item())
    if isinstance(value, dict): return {key: _json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)): return [_json(item) for item in value]
    return None if isinstance(value, float) and not np.isfinite(value) else value


def save(results, path=RESULT_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(_json(results), f, separators=(',', ':'), allow_nan=False)
    temp.replace(path)
    return path


def load(path=RESULT_PATH):
    results = json.loads(Path(path).read_text(encoding='utf-8'))
    results['params'].setdefault('use_corrections', True)
    for row in results['plans']+results['runs']:
        row['x'] = np.array(row['x'], dtype=float).reshape(-1, 4)
        row['u'] = np.array(row['u'], dtype=float).reshape(-1, 1)
        if row.get('gains') is not None:
            row['gains'] = np.array(row['gains'], dtype=float)
    return results


def display_run(results, run=0):
    row = results['runs'][run]
    if len(row['x']) == 0:
        raise ValueError(row['error'] or 'No states to animate')
    torque = row['u'] if len(row['u']) else None
    return animate(PendubotModel(**results['model']), row['x'], results['dt'], torque=torque)


def sweep(model, params, *, cap=100, factors=None, methods=('iLQR', 'DDP'), progress=False):
    """Screen named factors or exact (factor, level) pairs. None runs every setting."""
    base = replace(params, max_itr=cap)
    T = base.N*base.dt
    candidates = [('baseline', '1', base, .01)]
    candidates.extend(('iterations', str(n), replace(base, max_itr=n), .01)
                      for n in dict.fromkeys((10, 300, params.max_itr)) if n != cap)
    for level in (.25, 4.):
        for i, name in enumerate(('Q_q1', 'Q_q2', 'Q_dq1', 'Q_dq2')):
            Q = base.Q.copy()
            Q[i, i] *= level
            candidates.append((name, f'{level:g}x', replace(base, Q=Q), .01))
        for block, name in [(slice(0, 2), 'Q_N_angles'), (slice(2, 4), 'Q_N_speeds')]:
            Q_N = base.Q_N.copy()
            Q_N[block, block] *= level
            candidates.append((name, f'{level:g}x', replace(base, Q_N=Q_N), .01))
        candidates.append(('R', f'{level:g}x', replace(base, R=level*base.R), .01))
        candidates.append(('hold_R', f'{level:g}x', base, level*.01))
        for duration in (4., 8.):
            p = replace(base, N=round(duration/base.dt), R=level*base.R)
            candidates.append(('horizon_R', f'{duration:g}s / {level:g}x', p, .01))
        for braking in (.25, 4.):
            Q_N = base.Q_N.copy()
            Q_N[2:, 2:] *= braking
            p = replace(base, Q_N=Q_N, R=level*base.R)
            candidates.append(('braking_R', f'{braking:g}x / {level:g}x', p, .01))
    for duration in (4., 8.):
        candidates.append(('horizon', f'{duration:g}s', replace(base, N=round(duration/base.dt)), .01))
    for factor, levels in [('a_decay', (.125, .25, .75)), ('mu', (.1, 10.)),
                           ('eps_J', (.1*base.eps_J, 10*base.eps_J)),
                           ('eps_u', (.1*base.eps_u, 10*base.eps_u))]:
        candidates.extend((factor, f'{level:g}', replace(base, **{factor: level}), .01) for level in levels)
    for dt in (.01, .04):
        candidates.append(('sample_interval', f'{dt:g}s', replace(base, N=round(T/dt), dt=dt), .01))
    scaled = replace(base, Q=np.diag([np.pi**-2, (np.pi/2)**-2, 4.**-2, 6.**-2]),
                     Q_N=np.diag([np.deg2rad(5)**-2]*2 + [.25**-2]*2))
    candidates.append(('weights', 'scale-based plan', scaled, .01))

    if factors is not None:
        factors = {factors} if isinstance(factors, str) else set(factors)
        candidates = [c for c in candidates if c[0] in factors or c[:2] in factors]
    rows = []
    with tqdm(candidates, desc='Parameter screen', unit='setting', disable=not (progress and candidates)) as bar:
        for factor, level, p, R_L in bar:
            bar.set_postfix_str(f'{factor} {level}')
            cases = default_scenarios(p.N*p.dt)
            cases = {name: cases[name] for name in ('nominal', 'offset_q1_+1', 'kick_50_dq2_-1')}
            result = optimize(model, p, {'zero': np.zeros((p.N, 1))}, modes=methods, scenarios=cases,
                              substeps=(4,), checks=False, refine=False, execution_modes=('closed_loop',), R_L=R_L)
            for plan in result['plans']:
                m = [r['metrics'] for r in result['runs'] if r['method'] == plan['method']]
                J0 = metrics.quadratic_cost(result['xg'], plan['x'], plan['u'], p.dt, base.Q, base.Q_N, base.R) \
                    if len(plan['u']) == p.N else None
                rows.append(dict(factor=factor, level=level, method=plan['method'], params=asdict(p),
                                 T=p.N*p.dt, R_L=R_L, J=plan['J'], baseline_J=J0,
                                 status=plan['status'], iterations=plan['iterations'], seconds=plan['seconds'],
                                 forward_trials=plan['forward_trials'], backward_failures=plan['backward_failures'],
                                 hessian_repairs=plan['hessian_repairs'], repair_eigenvalues=plan['repair_eigenvalues'],
                                 peak_torque=plan['peak_torque'], capture_rate=float(np.mean([x['capture'] for x in m])),
                                 success_rate=float(np.mean([x['success'] for x in m])), cases=list(cases)))
    return rows


def kick_severity(results, substeps=4):
    runs = {(r['method'], r['mode'], r['scenario']): r for r in results['runs']
            if r['proposal'] == results['primary'] and r['substeps'] == substeps}
    name = next((name for (method, mode, name), r in runs.items()
                 if mode == 'closed_loop' and name.startswith('kick_') and
                 (method, 'open_then_lqr', name) in runs and
                 r['metrics']['success'] != runs[method, 'open_then_lqr', name]['metrics']['success']), None)
    if name is None:
        return []
    s = results['scenarios'][name]
    direction = np.sign(s['kick'])
    params = ControllerParams(**(results['params'] | {k: np.asarray(results['params'][k]) for k in ('Q','Q_N','R')}))
    model = PendubotModel(**results['model'])
    policy = Policy(model, params, results['xg'], results['hold_steps']*params.dt,
                    Q_L=results['upright']['Q'], R_L=results['upright']['R'])
    rows = []
    for p in results['plans']:
        if p['proposal'] != results['primary']:
            continue
        for speed in (.125, .25, .5, 1., 2.):
            case = dict(kick=direction*speed, kick_time=s['kick_time'])
            for mode in ('open_then_lqr', 'closed_loop'):
                run = _execute(policy, p, results['x0'], params, p['method'], p['proposal'], mode, name, case, substeps)
                rows.append(dict(method=p['method'], mode=mode, case=name, kick=speed,
                                 metrics=run['metrics'], error=run['error']))
    return rows
