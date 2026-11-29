from html import escape

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import numpy as np
from IPython.display import HTML

from .metrics import link_error, mechanical_energy
from .model import PendubotModel


def _success(run):
    return bool(run['metrics'].get('success'))


def _family(scenario):
    if scenario.get('kick') is not None:
        return 'kick'
    if scenario.get('offset') is not None:
        return 'offset'
    return 'nominal'


def analyze(results):
    """Summarize saved or live runs without rerunning the optimizer."""
    plans = [{k: p[k] for k in ('method', 'proposal', 'status', 'iterations', 'seconds', 'J')}
             | dict(peak_torque=np.max(np.abs(p['u'])) if np.size(p['u']) else None,
                    error=p.get('error')) for p in results['plans']]
    runs, groups, pairs = [], {}, {}
    for i, r in enumerate(results['runs']):
        labels = {k: r[k] for k in ('method', 'proposal', 'mode', 'scenario', 'substeps')}
        m = r['metrics']
        runs.append(dict(run=i) | labels | {k: m.get(k) for k in (
            'capture', 'hold', 'success', 'terminal_tilt', 'hold_max_angle', 'hold_max_speed',
            'peak_torque', 'rms_torque', 'settling', 'handoff_jump', 'failure_step')} | dict(error=r.get('error')))
        scenario = results.get('scenarios', {}).get(r['scenario'], {})
        family = _family(scenario)
        group = (r['method'], r['proposal'], r['mode'], r['substeps'], family)
        counts = groups.setdefault(group, dict(runs=0, captured=0, held=0, successful=0, hold_attempted=0))
        counts['runs'] += 1
        counts['captured'] += bool(m.get('capture'))
        if r['mode'] != 'open_loop':
            counts['hold_attempted'] += 1
            counts['held'] += bool(m.get('hold'))
            counts['successful'] += _success(r)
        if r['mode'] in ('open_then_lqr', 'closed_loop'):
            key = (r['method'], r['proposal'], r['substeps'], family)
            pairs.setdefault(key, {}).setdefault(r['scenario'], {})[r['mode']] = _success(r)

    paired = []
    for (method, proposal, substeps, family), cases in pairs.items():
        counts = dict(both=0, feedback_only=0, open_only=0, neither=0)
        for pair in cases.values():
            if len(pair) == 2:
                code = int(pair['open_then_lqr']) + 2*int(pair['closed_loop'])
                counts[('neither', 'open_only', 'feedback_only', 'both')[code]] += 1
        paired.append(dict(method=method, proposal=proposal, substeps=substeps, family=family) | counts)
    summary = [dict(method=m, proposal=p, mode=mode, substeps=s, family=f) | counts
               for (m, p, mode, s, f), counts in groups.items()]
    return dict(plans=plans, runs=runs, summary=summary, paired=paired)


def table(rows):
    if not rows:
        return HTML('<p>No recorded runs.</p>')

    def value(x):
        if x is None: return '—'
        if isinstance(x, (bool, np.bool_)): return 'yes' if x else 'no'
        if isinstance(x, (float, np.floating)): return f'{x:.5g}' if np.isfinite(x) else '—'
        return escape(str(x))

    keys = list(rows[0])
    head = ''.join(f'<th>{escape(k.replace("_", " "))}</th>' for k in keys)
    body = ''.join('<tr>' + ''.join(f'<td>{value(r.get(k))}</td>' for k in keys) + '</tr>' for r in rows)
    return HTML(f'<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>')


def convergence(results, proposal=None):
    fig, ax = plt.subplots(figsize=(7, 3.3), layout='constrained')
    colors = {'iLQR': 'tab:blue', 'DDP': 'tab:orange'}
    styles = ('-', '--', ':', '-.')
    guesses = list(dict.fromkeys(p['proposal'] for p in results['plans']))
    for p in results['plans']:
        if proposal is not None and proposal != p['proposal']:
            continue
        J = np.asarray(p['Ji'], dtype=float)
        valid = np.isfinite(J) & (J > 0)
        if valid.any():
            ax.semilogy(np.flatnonzero(valid), J[valid], label=f"{p['method']} · {p['proposal']}",
                        color=colors.get(p['method']), ls=styles[guesses.index(p['proposal']) % 4])
    ax.set(xlabel='Accepted updates', ylabel='Objective J')
    ax.grid(alpha=.25)
    if ax.lines: ax.legend(fontsize='small', ncols=2)
    return fig


def _mark(axes, results, run):
    T = results['N'] * results['dt']
    kick = results.get('scenarios', {}).get(run['scenario'], {}).get('kick_time')
    for ax in axes:
        if len(run['x']) > results['N'] and run['mode'] in ('open_then_lqr', 'closed_loop'):
            ax.axvline(T, color='.35', ls='--', lw=.9)
        if kick is not None:
            ax.axvline(kick, color='.35', ls=':', lw=.9)
        if run.get('failure_time') is not None:
            ax.axvline(run['failure_time'], color='tab:red', ls='-.', lw=.9)
        ax.grid(alpha=.22)


def trajectory(results, run=0):
    r = results['runs'][run]
    x, u = np.asarray(r['x']), np.asarray(r['u']).reshape(-1)
    if not len(x): return None
    dt = results['dt']
    t = dt * np.arange(len(x))
    fig, ax = plt.subplots(4, 1, figsize=(7, 6), sharex=True, layout='constrained')
    ax[0].plot(t, np.rad2deg(x[:, :2]), label=['Shoulder', 'Elbow (relative)'])
    ax[1].plot(t, x[:, 2:], label=['Shoulder', 'Elbow'])
    if len(u):
        ax[2].step(dt*np.arange(len(u)+1), np.r_[u, u[-1]], where='post', color='tab:purple')
    model = PendubotModel(**results['model'])
    kinetic, potential = mechanical_energy(model, x)
    ax[3].plot(t, kinetic, label='Kinetic', color='tab:blue')
    ax[3].plot(t, potential, label='Potential', color='tab:orange')
    ax[3].plot(t, kinetic + potential, label='Total', color='.2')
    if r.get('failure_time') is not None:
        for a, linear in zip(ax[1:], (10., 30., 50.)):
            a.set_yscale('symlog', linthresh=linear)
    for a, label in zip(ax, ('Angle (°)', 'Speed (rad/s)', 'Torque (N·m)', 'Energy (J)')):
        a.set_ylabel(label)
    ax[-1].set_xlabel('Time (s)')
    ax[0].legend(fontsize='small', ncols=2)
    ax[3].legend(fontsize='small', ncols=3)
    fig.suptitle(f"{r['method']} · {r['mode'].replace('_', ' ')} · {r['scenario']}")
    _mark(ax, results, r)
    return fig


def hold_trace(results, run=0):
    r = results['runs'][run]
    N, dt = results['N'], results['dt']
    x = np.asarray(r['x'])
    if len(x) <= N+1: return None
    x = x[N:]
    t = dt * np.arange(len(x))
    theta = link_error(x, results['xg'])
    fig, ax = plt.subplots(2, 1, figsize=(7, 3.6), sharex=True, layout='constrained')
    ax[0].plot(t, np.rad2deg(theta), label=['Link 1', 'Link 2'])
    ax[1].plot(t, x[:, 2:] - np.asarray(results['xg'])[2:], label=['Joint 1', 'Joint 2'])
    bands = results.get('thresholds', {})
    for a, limit in zip(ax, (bands.get('angle'), bands.get('velocity'))):
        if limit is not None:
            limit = np.rad2deg(limit) if a is ax[0] else limit
            a.axhspan(-limit, limit, color='tab:green', alpha=.15)
        a.legend(fontsize='small', ncols=2)
        a.grid(alpha=.22)
    ax[0].set_ylabel('Link tilt (°)')
    ax[1].set(ylabel='Speed (rad/s)', xlabel='Time after handoff (s)',
              xlim=(0., r.get('hold_steps', results['hold_steps'])*dt))
    return fig


def kick_map(results, proposal='zero', substeps=None):
    kicks = {k: (s['kick_time'], tuple(s['kick'])) for k, s in results.get('scenarios', {}).items()
             if s.get('kick') is not None and s.get('kick_time') is not None}
    selected = [r for r in results['runs'] if r['scenario'] in kicks and r['proposal'] == proposal
                and r['mode'] in ('open_then_lqr', 'closed_loop')]
    if not selected: return None
    substeps = max(r['substeps'] for r in selected) if substeps is None else substeps
    selected = [r for r in selected if r['substeps'] == substeps]
    methods = list(dict.fromkeys(r['method'] for r in selected))
    if not methods: return None
    phases = sorted({v[0] for v in kicks.values()})
    changes = sorted({v[1] for v in kicks.values()})
    names = {v: k for k, v in kicks.items()}
    lookup = {(r['method'], r['scenario'], r['mode']): _success(r) for r in selected}
    fig, axes = plt.subplots(1, len(methods), figsize=(7, 3.5), squeeze=False, layout='constrained')
    for ax, method in zip(axes[0], methods):
        m = np.full((len(changes), len(phases)), np.nan)
        for i, delta in enumerate(changes):
            for j, phase in enumerate(phases):
                s = names.get((phase, delta))
                a, b = (lookup.get((method, s, mode)) for mode in ('open_then_lqr', 'closed_loop'))
                if a is not None and b is not None: m[i, j] = int(a)+2*int(b)
        im = ax.imshow(m, cmap=ListedColormap(['#e5a997', '#b4a9da', '#99cbde', '#60b18b']),
                       vmin=-.5, vmax=3.5, aspect='auto', interpolation='nearest')
        ax.set(xticks=range(len(phases)), xticklabels=phases, xlabel='Kick time (s)', title=method)
        labels = ['(' + ', '.join(f'{v:+g}' if v else '0' for v in d) + ')' for d in changes]
        ax.set(yticks=range(len(changes)), yticklabels=labels)
        ax.set_xticks(np.arange(len(phases)+1)-.5, minor=True)
        ax.set_yticks(np.arange(len(changes)+1)-.5, minor=True)
        ax.grid(which='minor', color='white', lw=1)
        ax.tick_params(which='minor', bottom=False, left=False)
    axes[0, 0].set_ylabel('Velocity jump (rad/s)')
    bar = fig.colorbar(im, ax=axes.ravel(), ticks=range(4), shrink=.85)
    bar.ax.set_yticklabels(['Neither', 'Open only', 'Feedback only', 'Both'])
    return fig


def comparison(results, proposal='zero', substeps=4):
    labels = dict(open_loop='Replay', open_then_lqr='Replay → LQR',
                  closed_loop='Track → LQR', lqr_only='LQR only')
    groups = {}
    for r in results['runs']:
        if r['substeps'] == substeps and (r['proposal'] == proposal or r['method'] == 'LQR'):
            groups.setdefault((r['method'], r['mode']), []).append(r)
    if not groups: return None
    i = np.arange(len(groups))
    labels = [f'{m} · {labels[mode]}' if m != 'LQR' else 'LQR only' for m, mode in groups]
    counts = [len(g) for g in groups.values()]
    capture = [sum(bool(r['metrics'].get('capture')) for r in g) for g in groups.values()]
    success = [np.nan if mode == 'open_loop' else sum(map(_success, g))
               for (_, mode), g in groups.items()]
    fig, ax = plt.subplots(figsize=(7, 3.7), layout='constrained')
    for offset, values, label in [(-.17, capture, 'Capture'), (.17, success, 'Capture and hold')]:
        bar = ax.barh(i+offset, np.array(values)/counts, height=.30, label=label)
        ax.bar_label(bar, labels=[f'{v:g}/{n}' if np.isfinite(v) else '' for v, n in zip(values, counts)],
                     padding=3, fontsize='x-small')
    ax.set(yticks=i, yticklabels=labels, xlim=(0, 1.12), xticks=np.linspace(0, 1, 6),
           xlabel='Fraction of cases')
    ax.invert_yaxis()
    ax.legend(fontsize='small')
    ax.grid(axis='x', alpha=.22)
    return fig


def design_plot(results):
    rows = [r for r in results.get('sweep', []) if r.get('peak_torque') is not None
            and np.isfinite(r['peak_torque'])]
    if not rows: return None
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.7), sharex=True, sharey=True, layout='constrained')
    factors = sorted({r['factor'] for r in rows})
    colors = plt.get_cmap('tab20')
    for i, factor in enumerate(factors):
        q = [r for r in rows if r['factor'] == factor]
        for marker, method in (('o', 'iLQR'), ('x', 'DDP')):
            r = [p for p in q if p['method'] == method]
            if r:
                for ax, metric in zip(axes, ('capture_rate', 'success_rate')):
                    ax.scatter([p['peak_torque'] for p in r], [p[metric] for p in r],
                               marker=marker, color=colors(i), alpha=.75)
    axes[0].set(ylabel='Fraction of cases', title='Capture')
    axes[1].set(title='Capture and hold', ylim=(-.04, 1.04))
    for ax in axes:
        ax.set_xlabel('Nominal peak torque (N·m)')
        ax.grid(alpha=.22)
    handles = [Line2D([], [], ls='', color=colors(i), marker='s', label=f)
               for i, f in enumerate(factors)]
    handles += [Line2D([], [], ls='', color='.2', marker=m, label=name)
                for m, name in (('o', 'iLQR'), ('x', 'DDP'))]
    fig.legend(handles=handles, fontsize='x-small', ncols=5, loc='outside lower center')
    return fig


def amplification(results, proposal=None):
    proposal = results.get('primary') if proposal is None else proposal
    plans = [p for p in results['plans'] if p['proposal'] == proposal and p.get('amplification')]
    if not plans: return None
    fig, axes = plt.subplots(len(plans), 1, figsize=(7, 2.7*len(plans)), squeeze=False,
                             sharex=True, layout='constrained')
    for ax, p in zip(axes[:, 0], plans):
        for i, row in enumerate(p['amplification']):
            for mode, ls in (('open_loop', '--'), ('closed_loop', '-')):
                name = 'Open' if mode == 'open_loop' else 'Feedback'
                ax.semilogy(row['time'], row[mode], ls=ls, color=f'C{i}', lw=1.1,
                            label=f"{name}, {row['phase']:.0%} of T")
        ax.axhline(1., color='.55', lw=.7)
        ax.axvline(results['N']*results['dt'], color='.35', ls=':', lw=.8)
        ax.set(title=p['method'], ylabel='Scaled amplification')
        ax.grid(alpha=.22)
    axes[-1, 0].set_xlabel('Time (s)')
    axes[0, 0].legend(ncols=3, fontsize='x-small')
    return fig


def visualize(results, run=0):
    """Return the main figures for the selected run and paired kick study."""
    figures = dict(convergence=convergence(results), design=design_plot(results),
                   amplification=amplification(results))
    if results['runs']:
        r = results['runs'][run]
        proposal = results.get('primary', r['proposal'])
        figures |= dict(trajectory=trajectory(results, run), hold=hold_trace(results, run),
                        comparison=comparison(results, proposal, r['substeps']),
                        kicks=kick_map(results, proposal, r['substeps']))
    return {name: fig for name, fig in figures.items() if fig is not None}
