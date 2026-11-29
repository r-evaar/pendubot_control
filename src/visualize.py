from html import escape

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML

from .metrics import mechanical_energy, tracking_error
from .model import PendubotModel


MODES = dict(open_loop='Replay', open_then_lqr='Replay → LQR',
             closed_loop='Track → LQR', lqr_only='LQR only')
TRACKING = ('q1_rmse_rad', 'q2_rmse_rad', 'dq1_rmse_rad_s', 'dq2_rmse_rad_s')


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
    return dict(plans=plans, runs=runs, summary=summary, paired=paired,
                execution=execution_comparison(results))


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


def replay_picker(results):
    import ipywidgets as widgets
    from IPython.display import display
    from .evaluation import display_run

    available = {i: r for i, r in enumerate(results['runs']) if len(r['x'])}
    if not available:
        return HTML('<p>No trajectories are available to replay.</p>')

    def scenario_label(name):
        case = results.get('scenarios', {}).get(name, {})
        joints = ('Shoulder', 'Elbow')
        if case.get('kick') is not None:
            changes = ', '.join(f'{joint} {v:+g} rad/s' for joint, v in zip(joints, case['kick']) if v)
            return f"Kick at {case['kick_time']:g} s · {changes}"
        if case.get('offset') is not None:
            q1, q2, dq1, dq2 = case['offset']
            changes = [f'{joint} {np.rad2deg(q):+g}°' for joint, q in zip(joints, (q1, q2)) if q]
            changes += [f'{joint} {v:+g} rad/s' for joint, v in zip(joints, (dq1, dq2)) if v]
            return 'Initial offset · ' + ', '.join(changes)
        return name.replace('_', ' ').capitalize()

    style = {'description_width': 'initial'}
    controller = widgets.Dropdown(options=list(dict.fromkeys(r['method'] for r in available.values())),
                                  description='Controller', style=style,
                                  layout=widgets.Layout(flex='1 1 8rem', margin='0'))
    scenario = widgets.Dropdown(description='Scenario', style=style,
                                layout=widgets.Layout(flex='2 1 15rem', margin='0'))
    run = widgets.Dropdown(description='Run', style=style,
                           layout=widgets.Layout(flex='2 1 16rem', margin='0'))
    animation, status, history = widgets.HTML(), widgets.HTML(), widgets.Output()
    details = widgets.Accordion(children=[history], titles=('State and torque history',), selected_index=None)

    def show_history(*_):
        if details.selected_index is None or run.value is None:
            return
        fig = trajectory(results, run.value)
        history.clear_output(wait=True)
        with history:
            display(fig)
        plt.close(fig)

    def show_run(*_):
        if run.value is None:
            animation.value, status.value = '', '<p>No matching trajectory.</p>'
            return
        row = available[run.value]
        animation.value = display_run(results, run.value)._repr_html_()
        capture = 'Yes' if row['metrics']['capture'] else 'No'
        hold = '—' if row['mode'] == 'open_loop' else ('Yes' if row['metrics']['hold'] else 'No')
        error = row.get('error')
        status.value = f'<p><b>Capture</b> {capture} · <b>Hold</b> {hold}</p>'
        if error:
            status.value += f'<p>{escape(error)}</p>'
        show_history()

    def select_run(*_):
        matches = [(i, r) for i, r in available.items()
                   if r['method'] == controller.value and r['scenario'] == scenario.value]
        matches.sort(key=lambda item: (not _success(item[1]), item[1]['mode'] != 'closed_loop',
                                       item[1]['proposal'] != results.get('primary'), item[1]['substeps'] != 4))
        options = []
        for i, row in matches:
            label = f"{MODES[row['mode']]} · {row['substeps']} RK4 steps"
            if row['proposal'] is not None:
                label += ' · ' + row['proposal'].replace('_', ' ')
            options.append((label, i))
        run.options = options
        if options:
            run.index = 0
        show_run()

    def select_scenario(*_):
        names = list(dict.fromkeys(r['scenario'] for r in available.values() if r['method'] == controller.value))
        previous = scenario.value
        scenario.options = [(scenario_label(name), name) for name in names]
        scenario.value = previous if previous in names else ('nominal' if 'nominal' in names else names[0])
        select_run()

    controller.observe(select_scenario, names='value')
    scenario.observe(select_run, names='value')
    run.observe(show_run, names='value')
    details.observe(show_history, names='selected_index')
    select_scenario()
    toolbar = widgets.HBox([controller, scenario, run], layout=widgets.Layout(flex_flow='row wrap'))
    toolbar.add_class('pendubot-replay-toolbar')
    animation.add_class('pendubot-replay-animation')
    status.add_class('pendubot-replay-status')
    details.add_class('pendubot-replay-details')
    theme = widgets.HTML('''<style>
        .pendubot-replay {
            color-scheme: only light;
            --replay-surface: #fff;
            --replay-panel: #f8fafc;
            --replay-border: #dbe3ee;
            --replay-text: #1e293b;
            --replay-focus: #2563eb;
            background: var(--replay-surface); color: var(--replay-text); border-radius: 14px;
        }
        .pendubot-replay :is(.pendubot-replay-toolbar, .pendubot-replay-status, .pendubot-replay-details) {
            box-sizing: border-box; align-self: center; margin: 0; width: calc(100% - 20px);
        }
        .pendubot-replay .pendubot-replay-animation { align-self: stretch; margin: 0; }
        .pendubot-replay .pendubot-replay-toolbar {
            justify-content: space-between; align-items: flex-start; gap: 10px 12px; padding: 10px 12px;
            overflow: visible; font-family: var(--jp-ui-font-family, var(--vscode-font-family, system-ui, sans-serif));
            border: 1px solid var(--replay-border); border-radius: 12px; background: var(--replay-panel);
        }
        .pendubot-replay-toolbar .widget-dropdown {
            display: flex; flex-direction: column; align-items: stretch; gap: 4px;
            height: auto; min-width: 0; overflow: visible;
        }
        .pendubot-replay-toolbar .widget-label {
            width: auto; height: auto; line-height: 1.25; margin: 0; text-align: left;
            font-size: .83rem; font-weight: 600; color: var(--replay-text);
        }
        .pendubot-replay .pendubot-replay-toolbar select {
            box-sizing: border-box; flex: none; width: 100%; height: 34px; padding: 4px 8px;
            border-radius: 7px; cursor: pointer; border: 1px solid var(--replay-border);
            appearance: auto; color-scheme: only light;
            color: var(--replay-text) !important; background: var(--replay-surface) !important;
        }
        .pendubot-replay-toolbar select:focus-visible { outline: 2px solid var(--replay-focus); outline-offset: 2px; }
        .pendubot-replay-status p { color: var(--replay-text); margin: 4px 0 8px; }
        .pendubot-replay-details :is(.jupyter-widget-Collapse-header, .lm-AccordionPanel-title, .p-AccordionPanel-title) {
            color: var(--replay-text); background: var(--replay-panel); border-color: var(--replay-border);
        }
    </style>''', layout=widgets.Layout(display='none'))
    panel = widgets.VBox([theme, toolbar, animation, status, details],
                         layout=widgets.Layout(width='100%', max_width='900px', margin='0 auto', align_self='center'))
    return panel.add_class('pendubot-replay')


def convergence(results, proposal=None):
    proposal = results.get('primary', 'zero') if proposal is None else proposal
    fig, ax = plt.subplots(figsize=(7, 3.3), layout='constrained')
    colors = {'iLQR': 'tab:blue', 'DDP': 'tab:orange'}
    for p in results['plans']:
        if proposal != p['proposal']:
            continue
        J = np.asarray(p['Ji'], dtype=float)
        valid = np.isfinite(J) & (J > 0)
        if valid.any():
            ax.semilogy(np.flatnonzero(valid), J[valid], label=p['method'],
                        color=colors.get(p['method']), ls='--' if p['method'] == 'DDP' else '-')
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


def execution_comparison(results, proposal=None, substeps=None):
    """Outcome counts and full swing-up nominal RMS about each method's saved plan."""
    proposal = results.get('primary', 'zero') if proposal is None else proposal
    n = results['N']+1
    refs = {p['method']: np.asarray(p['x']) for p in results['plans']
            if p['proposal'] == proposal and len(p['x']) == n}
    groups = {}
    for r in results['runs']:
        if (substeps is None or r['substeps'] == substeps) and (r['proposal'] == proposal or r['method'] == 'LQR'):
            groups.setdefault((r['substeps'], r['method'], r['mode']), []).append(r)
    rows = []
    for (steps, method, mode), runs in groups.items():
        nominal = next((r for r in runs if r['scenario'] == 'nominal' and len(r['x']) >= n), None)
        rms = [None]*4
        if nominal is not None and method in refs and mode != 'lqr_only':
            rms = tracking_error(np.asarray(nominal['x'][:n]), refs[method])['rmse']
        rows.append(dict(method=method, mode=MODES[mode], substeps=steps,
                         cases=len(runs), captured=sum(bool(r['metrics']['capture']) for r in runs),
                         captured_and_held=None if mode == 'open_loop' else sum(map(_success, runs)))
                    | dict(zip(TRACKING, rms)))
    return rows


def comparison(results, proposal=None, substeps=4):
    rows = execution_comparison(results, proposal, substeps)
    if not rows: return None
    i = np.arange(len(rows))
    labels = [f"{r['method']} · {r['mode']}" if r['method'] != 'LQR' else 'LQR only' for r in rows]
    counts = [r['cases'] for r in rows]
    capture, success = (np.array([r[k] for r in rows], dtype=float)
                        for k in ('captured', 'captured_and_held'))
    fig, axes = plt.subplots(1, 3, figsize=(8.5, 3.9), sharey=True, width_ratios=(1.6, 1, 1), layout='constrained')
    ax = axes[0]
    for offset, values, label in [(-.17, capture, 'Capture'), (.17, success, 'Capture and hold')]:
        bar = ax.barh(i+offset, values/counts, height=.30, label=label)
        ax.bar_label(bar, labels=[f'{v:g}/{n}' if np.isfinite(v) else '' for v, n in zip(values, counts)],
                     padding=3, fontsize='x-small')
    ax.set(yticks=i, yticklabels=labels, xlim=(0, 1.24), xticks=(0, .5, 1.), xlabel='Fraction of cases')
    ax.invert_yaxis()
    ax.legend(fontsize='x-small', loc='lower right')
    for a, ks, label in zip(axes[1:], (TRACKING[:2], TRACKING[2:]), ('Angle RMS (rad)', 'Speed RMS (rad/s)')):
        for k, marker, offset, color, name in zip(ks, ('o', 's'), (-.09, .09), ('tab:blue', 'tab:orange'), ('Joint 1', 'Joint 2')):
            a.plot([r[k] for r in rows], i+offset, marker=marker, ls='', color=color, ms=4, label=name)
        a.set_xscale('symlog', linthresh=1e-7)
        a.set(xlim=(0, None), xlabel=label)
        top = a.get_xlim()[1]
        ticks = [v for v in (0., 1e-7, 1e-5, 1e-3, .1, 10.) if v <= top]
        a.set_xticks(ticks, ['0' if not v else rf'$10^{{{np.log10(v):.0f}}}$' for v in ticks],
                     fontsize='x-small')
        for j, r in enumerate(rows):
            if r[ks[0]] is None:
                a.text(.5, j, '—', transform=a.get_yaxis_transform(), ha='center', va='center', color='.4')
    axes[-1].legend(fontsize='x-small', loc='lower right')
    for a in axes: a.grid(axis='x', alpha=.22)
    T = results['N']*results['dt']
    fig.suptitle(f'{substeps} RK4 substeps per sample · nominal tracking RMS over 0–{T:g} s', fontsize=11)
    return fig


def design_plot(results):
    cases = {('baseline', '1'): 'Baseline\n100 iterations', ('iterations', '300'): '300 iterations',
             ('R', '4x'): 'Torque\nweight ×4', ('Q_N_speeds', '4x'): 'Terminal speed\nweights ×4',
             ('braking_R', '4x / 4x'): 'Both weights ×4'}
    rows = {(r['factor'], r['level'], r['method']): r for r in results.get('sweep', [])}
    if not any(key[:2] in cases for key in rows): return None
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 4.2), sharex=True, layout='constrained')
    i = np.arange(len(cases))
    for offset, method in ((-.19, 'iLQR'), (.19, 'DDP')):
        selected = [rows.get((*k, method), {}) for k in cases]
        axes[0].bar(i+offset, [np.nan if r.get('peak_torque') is None else r['peak_torque'] for r in selected],
                    width=.36, label=method)
        bars = axes[1].bar(i+offset, [np.nan if r.get('baseline_J') is None else r['baseline_J'] for r in selected],
                           width=.36, label=method)
        labels = [f"{round(r['success_rate']*len(r['cases']))}/{len(r['cases'])}" if r.get('cases') else ''
                  for r in selected]
        axes[1].bar_label(bars, labels=labels, padding=2, fontsize='x-small')
    axes[0].set_ylabel('Peak nominal torque (N·m)', fontsize='small')
    axes[0].legend(fontsize='small')
    axes[1].set(ylabel='Baseline-weight cost', xticks=i, xticklabels=list(cases.values()))
    axes[1].margins(y=.2)
    for ax in axes: ax.grid(axis='y', alpha=.22)
    return fig


def visualize(results, run=0):
    """Return the main figures for the selected run and controller comparison."""
    figures = dict(convergence=convergence(results), design=design_plot(results))
    if results['runs']:
        r = results['runs'][run]
        proposal = results.get('primary', r['proposal'])
        figures |= dict(trajectory=trajectory(results, run),
                        comparison=comparison(results, proposal, r['substeps']))
    return {name: fig for name, fig in figures.items() if fig is not None}
