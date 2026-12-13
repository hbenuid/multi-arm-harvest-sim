"""
Every figure and table of the paper, from the sweep's records (M4), into paper/figures/.

    uv run python scripts/make_figures.py              # all of them
    uv run python scripts/make_figures.py --no-render  # skip the MuJoCo pictures

- results.pdf        apples per minute by method at both speeds: (a) how the arms share
                     the wall, (b) what each method knows about the branches
- planning.pdf       real planning time per decision, by method
- table_results.tex  every method at both speeds, plus stop-and-go and separated arms
- table_windows.tex  how branches change the pick windows of the sweep's rows
- numbers.tex        a \\newcommand for every number the text quotes, so the text and
                     the data cannot drift apart (\\input{figures/numbers} in the preamble)
- scene.png          the harvester and a row (scripts/render_scene.py)
- frames.png         frames of a test run of the joint schedule (scripts/render_frames.py)
- windows.pdf        pick windows of a stretch of a sweep row, and one apple mode by mode

Every number is over the middle of the row (docs/plan.md, "Metrics"); intervals are 95%
t-intervals over the 5 rows; methods are compared pair by pair on the same rows.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')

import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sweep_report import FAILED, interval, load, promised, rates, waiting_share  # noqa: E402

from harvest.experiments import ROW_LENGTH, Job, windows_for  # noqa: E402
from harvest.paths import REPO_ROOT  # noqa: E402
from harvest.windows import merge_intervals  # noqa: E402

OUT = REPO_ROOT / 'paper' / 'figures'

# Colour (dataviz skill, reference palette; validated: CVD dE 26.6, normal 35.2). The
# orange is under 3:1 on white, so each speed also has its own marker and the numbers are
# in the results table.
SPEED_STYLE = {
    0.015: dict(color='#257de0', marker='o', label='1.5 cm/s'),
    0.03: dict(color='#f47230', marker='s', label='3 cm/s'),
}
INK, INK_2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
COLUMN = 3.25  # in, one CVPR column

NAMES = {
    'joint schedule': 'Joint schedule (ours)',
    'take turns': 'Take turns (ours)',
    'fixed zones': 'Fixed zones',
    'wait outside': 'Wait outside',
    'obstacle blind': 'Obstacle blind',
    'check each trip': 'Check each trip',
    'separated': 'Separated arms (2 m apart)',
}
KEYS = {  # macro names (letters only)
    'joint schedule': 'Js',
    'take turns': 'Tt',
    'fixed zones': 'Fz',
    'wait outside': 'Wo',
    'obstacle blind': 'Ob',
    'check each trip': 'Ce',
    'separated': 'Sep',
}
SPEED_KEY = {0.015: 'Slow', 0.03: 'Fast'}


def style(ax):
    """
    Give an axis the paper style: no frame except the x axis, light grid.
    """
    ax.tick_params(colors=INK_2, labelsize=7, length=0)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(AXIS)
    ax.spines['bottom'].set_linewidth(0.6)
    ax.grid(axis='x', color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def setup():
    """
    Set the fonts and sizes the paper figures use.
    """
    plt.rcParams.update(
        {
            'font.family': 'sans-serif',
            'font.sans-serif': ['Liberation Sans', 'DejaVu Sans'],
            'font.size': 7.5,
            'axes.labelcolor': INK_2,
            'text.color': INK,
            'pdf.fonttype': 42,  # embed TrueType: text stays text in the PDF
        }
    )


# ------------------------------------------------------------------ the numbers


class Numbers:
    """
    Collects the numbers the text quotes, as LaTeX macros.
    """

    def __init__(self):
        self.lines = []

    def add(self, name, value, digits=1):
        """
        Add the macro \name holding value, rounded to digits decimals.
        """
        if isinstance(value, str):
            text = value
        elif value is None or np.isnan(value):
            text = '--'
        else:
            text = f'{value:.{digits}f}'
        self.lines.append(f'\\newcommand{{\\{name}}}{{{text}}}')

    def write(self, path):
        """
        Write every macro to path, after a note that the file is generated.
        """
        head = "% Made by scripts/make_figures.py from the sweep's records. Do not edit.\n"
        path.write_text(head + '\n'.join(self.lines) + '\n')


def by_key(records):
    """
    Index records by (method, speed, row seed).
    """
    return {(r['job']['method'], r['job']['speed'], r['job']['row_seed']): r for r in records}


def per_method(main, separated):
    """
    {method: {speed: [records by row]}}; separated arms as their own 'method'.
    """
    out = {}
    for r in main:
        out.setdefault(r['job']['method'], {}).setdefault(r['job']['speed'], []).append(r)
    for r in separated:
        out.setdefault('separated', {}).setdefault(r['job']['speed'], []).append(r)
    for speeds in out.values():
        for v in speeds:
            speeds[v].sort(key=lambda r: r['job']['row_seed'])
    return out


def paired(a, b):
    """
    Row by row a - b in apples per minute: (mean, half width, rows where a is higher).
    """
    rows_b = {r['job']['row_seed']: r for r in b}
    d = [
        rates(r).apples_per_minute - rates(rows_b[r['job']['row_seed']]).apples_per_minute
        for r in a
        if r['job']['row_seed'] in rows_b
    ]
    mean, half = interval(d)
    return mean, half, sum(x > 0 for x in d), len(d)


# ------------------------------------------------------------------ figure: results


def dot_rows(ax, rows, data, speeds):
    """
    One row per entry: for each speed a marker at the mean and a thin line over its 95%
    interval. data[label][speed] = (mean, half); hollow=True draws the marker hollow.
    """
    offsets = {v: d for v, d in zip(speeds, (-0.14, 0.14), strict=True)}
    for i, (label, hollow) in enumerate(rows):
        y = len(rows) - 1 - i
        for v in speeds:
            if v not in data[label]:
                continue
            mean, half = data[label][v]
            st = SPEED_STYLE[v]
            yy = y + offsets[v]
            if not np.isnan(half):
                ax.plot([mean - half, mean + half], [yy, yy], color=st['color'], lw=1.0)
            ax.plot(
                mean,
                yy,
                marker=st['marker'],
                markersize=4.6,
                color=st['color'],
                markerfacecolor='white' if hollow else st['color'],
                markeredgewidth=1.0,
                linestyle='none',
                zorder=3,
            )
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([label for label, _ in rows][::-1], color=INK)
    ax.set_ylim(-0.6, len(rows) - 0.4)


def figure_results(groups, speeds, path):
    """
    Plot apples per minute by method at both speeds, with 95% intervals over rows:
    (a) how the arms share the wall, (b) what each method knows about the branches.
    """
    apm = {}
    for m, by_speed in groups.items():
        apm[NAMES[m]] = {
            v: interval([rates(r).apples_per_minute for r in rs]) for v, rs in by_speed.items()
        }
    blind = groups.get('obstacle blind', {})
    apm['Obstacle blind, as planned'] = {
        v: interval([rates(promised(r)).apples_per_minute for r in rs]) for v, rs in blind.items()
    }
    sharing = [
        (NAMES[m], False)
        for m in ('joint schedule', 'take turns', 'fixed zones', 'wait outside', 'separated')
    ]
    branches = [
        (NAMES['take turns'], False),
        (NAMES['check each trip'], False),
        (NAMES['obstacle blind'], False),
        ('Obstacle blind, as planned', True),
    ]
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(COLUMN, 2.9),
        sharex=True,
        gridspec_kw={'height_ratios': [len(sharing), len(branches)], 'hspace': 0.35},
    )
    for ax, rows, title in (
        (axes[0], sharing, '(a) Sharing the wall'),
        (axes[1], branches, '(b) Knowing the branches (all take turns)'),
    ):
        style(ax)
        dot_rows(ax, rows, apm, speeds)
        ax.set_title(title, loc='left', fontsize=7.5, color=INK, pad=3)
    axes[1].set_xlabel('Apples picked per minute (middle of the row)')
    axes[1].set_xlim(0, 27)
    handles = [
        Line2D(
            [],
            [],
            color=SPEED_STYLE[v]['color'],
            marker=SPEED_STYLE[v]['marker'],
            markersize=4.6,
            lw=1.0,
            label=SPEED_STYLE[v]['label'],
        )
        for v in speeds
    ]
    fig.legend(
        handles=handles,
        loc='upper center',
        ncol=2,
        frameon=False,
        fontsize=6.8,
        bbox_to_anchor=(0.6, 1.02),
        handlelength=1.6,
        columnspacing=1.2,
    )
    fig.savefig(path, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


# ------------------------------------------------------------------ figure: planning time


def figure_planning(groups, path):
    """
    Real planning time per decision: the median run's median (dot) and its 90th
    percentile (end of the line), both speeds together. The simulation charges 0.3 s.
    """
    order = [
        'joint schedule',
        'take turns',
        'fixed zones',
        'wait outside',
        'obstacle blind',
        'check each trip',
    ]
    rows = []
    for m in order:
        rs = [r for v in groups.get(m, {}) for r in groups[m][v]]
        if rs:
            med = float(np.median([r['plan_seconds']['median'] for r in rs]))
            p90 = float(np.median([r['plan_seconds']['p90'] for r in rs]))
            rows.append((NAMES[m], med, p90))
    fig, ax = plt.subplots(figsize=(COLUMN, 1.75))
    color = SPEED_STYLE[0.015]['color']
    for i, (_, med, p90) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([med, p90], [y, y], color=color, lw=1.0)
        ax.plot(med, y, 'o', markersize=4.6, color=color, zorder=3)
        ax.plot(p90, y, '|', markersize=6, color=color, markeredgewidth=1.0)
    ax.axvline(0.3, color=INK_2, lw=0.8)
    ax.text(0.33, len(rows) - 0.55, '0.3 s charged per decision', color=INK_2, fontsize=6.5)
    style(ax)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([name for name, _, _ in rows][::-1], color=INK)
    ax.set_ylim(-0.6, len(rows) - 0.2)
    ax.set_xscale('log')
    ax.set_xticks([0.1, 0.3, 1, 3, 10, 30])
    ax.set_xticklabels(['0.1', '0.3', '1', '3', '10', '30'])
    ax.set_xlabel('Real planning time per decision (s): median and 90th percentile')
    fig.savefig(path, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    return rows


# ------------------------------------------------------------------ figure: pick windows

BLIND = '#b4b4b4'  # neutral grey: the reference without branches, not a second series
APPROACH = ('straight', 'up', 'down', 'forward', 'back')


def figure_windows(row, path, arm=0, n_apples=18):
    """
    (a) A stretch of one sweep row: each apple's windows without branches (grey) and its
    pick windows (blue), for the front arm. (b) One apple of it, mode by mode.
    """
    w, _ = windows_for(Job('joint schedule', row, 0.015, row_length=ROW_LENGTH))
    xs = np.array(
        [
            w.union(a, arm, obstacles=False)[0][0] if w.union(a, arm, False) else np.inf
            for a in range(w.n_apples)
        ]
    )
    order = [a for a in np.argsort(xs) if np.isfinite(xs[a])]

    def changed(a):
        aware, blind = w.union(a, arm), w.union(a, arm, obstacles=False)
        return (
            (not aware)
            + (len(aware) > len(blind))
            + (sum(hi - lo for lo, hi in blind) - sum(hi - lo for lo, hi in aware) > 0.01)
        )

    # The stretch with the most apples changed by branches, away from the row's ends.
    best = max(
        range(len(order) // 5, len(order) - n_apples - len(order) // 5),
        key=lambda k: (sum(changed(a) for a in order[k : k + n_apples]), -k),
    )
    stretch = order[best : best + n_apples]

    def modes(a, obstacles):
        return {(x.direction, x.branch) for x in w.windows(a, arm, obstacles=obstacles)}

    def closed_modes(a):
        blind = modes(a, False)
        return len(blind - modes(a, True)), len(blind)

    def lost(a):
        blind = sum(hi - lo for lo, hi in w.union(a, arm, obstacles=False))
        return 1 - sum(hi - lo for lo, hi in w.union(a, arm)) / blind

    # The point of (b): branches close several modes while the apple's overall window barely
    # changes. Among the stretch's apples whose window loses under 2%, the one with the
    # most modes closed (the caption says it was chosen so).
    focus = max(
        (a for a in stretch if w.union(a, arm) and lost(a) < 0.02),
        key=lambda a: (closed_modes(a)[0], -a),
    )
    fig, axes = plt.subplots(
        2, 1, figsize=(COLUMN, 3.3), gridspec_kw={'height_ratios': [1.15, 1], 'hspace': 0.55}
    )
    blue = SPEED_STYLE[0.015]['color']
    ax = axes[0]
    for i, a in enumerate(stretch):
        y = len(stretch) - 1 - i
        for lo, hi in w.union(a, arm, obstacles=False):
            ax.barh(y, hi - lo, left=lo, height=0.72, color=BLIND, linewidth=0)
        for lo, hi in w.union(a, arm):
            ax.barh(y, hi - lo, left=lo, height=0.42, color=blue, linewidth=0)
        if a == focus:
            end_x = max(hi for _, hi in w.union(a, arm, obstacles=False))
            ax.annotate(
                '(b)',
                xy=(end_x, y),
                xytext=(4, 0),
                textcoords='offset points',
                va='center',
                fontsize=6.5,
                color=INK,
            )
    style(ax)
    ax.set_yticks([])
    ax.set_ylabel(f'{len(stretch)} apples, in order', fontsize=7)
    ax.set_xlabel('Vehicle position along the row (m)')
    ax.set_title('(a) Front arm, a stretch of one row', loc='left', fontsize=7.5, pad=3)

    # (b) One row per approach direction; inside it a thin lane per arm posture.
    ax = axes[1]
    style(ax)
    blind_modes = modes(focus, False)
    directions = sorted({d for d, _ in blind_modes})
    for i, d in enumerate(directions):
        y0 = len(directions) - 1 - i
        lanes = sorted(b for dd, b in blind_modes if dd == d)
        h = 0.8 / len(lanes)
        for k, branch in enumerate(lanes):
            y = y0 + 0.4 - (k + 0.5) * h
            for x in w.windows(focus, arm, obstacles=False):
                if (x.direction, x.branch) == (d, branch):
                    ax.barh(
                        y, x.end - x.start, left=x.start, height=h * 0.8, color=BLIND, linewidth=0
                    )
            for x in w.windows(focus, arm):
                if (x.direction, x.branch) == (d, branch):
                    ax.barh(
                        y, x.end - x.start, left=x.start, height=h * 0.8, color=blue, linewidth=0
                    )
    ax.set_yticks(range(len(directions)))
    ax.set_yticklabels([APPROACH[d] for d in directions][::-1], color=INK)
    ax.set_ylim(-0.6, len(directions) - 0.4)
    closed, total = closed_modes(focus)
    ax.set_title(
        f'(b) One apple: branches close {closed} of its {total} modes',
        loc='left',
        fontsize=7.5,
        pad=3,
    )
    ax.set_ylabel('approach (lanes: posture)', fontsize=7)
    ax.set_xlabel('Vehicle position along the row (m)')
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=BLIND, label='without branches'),
        plt.Rectangle((0, 0), 1, 1, color=SPEED_STYLE[0.015]['color'], label='pick window'),
    ]
    fig.legend(
        handles=handles,
        loc='upper center',
        ncol=2,
        frameon=False,
        fontsize=6.8,
        bbox_to_anchor=(0.55, 1.03),
        handlelength=1.2,
    )
    fig.savefig(path, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    return stretch, focus, closed, total


# ------------------------------------------------------------------ tables


def fmt(mean, half, digits=1):
    """
    Format a mean and its 95% half width for a LaTeX table cell.
    """
    if np.isnan(mean):
        return '--'
    if np.isnan(half):
        return f'{mean:.{digits}f}'
    return f'{mean:.{digits}f} $\\pm$ {half:.{digits}f}'


def table_results(groups, stop_go, speeds, path, nums):
    """
    Write the results table: every method at both speeds, then separated arms and
    stopping to pick, and add the numbers the text quotes from it.
    """
    order = [
        'joint schedule',
        'take turns',
        'fixed zones',
        'wait outside',
        'check each trip',
        'obstacle blind',
        'separated',
    ]
    lines = [
        r'\begin{tabular}{@{}l' + 'rrr' * len(speeds) + '@{}}',
        r'\toprule',
        ' & '
        + ' & '.join(f'\\multicolumn{{3}}{{c}}{{{SPEED_STYLE[v]["label"]}}}' for v in speeds)
        + r' \\',
        ''.join(f'\\cmidrule(lr){{{2 + 3 * k}-{4 + 3 * k}}}' for k in range(len(speeds))),
        'Method & ' + ' & '.join(['Apples/min & Picked & Waiting'] * len(speeds)) + r' \\',
        r'\midrule',
    ]
    for m in order:
        if m not in groups:
            continue
        cells = []
        for v in speeds:
            rs = groups[m].get(v, [])
            apm = interval([rates(r).apples_per_minute for r in rs])
            share = np.mean([rates(r).picked_share for r in rs]) * 100
            wait = np.mean([waiting_share(r) for r in rs]) * 100
            cells += [fmt(*apm), f'{share:.0f}\\%', f'{wait:.1f}\\%']
            k = KEYS[m] + SPEED_KEY[v]
            nums.add(f'Apm{k}', apm[0])
            nums.add(f'ApmCi{k}', apm[1])
            nums.add(f'Share{k}', share, 0)
            nums.add(f'Wait{k}', wait, 1)
        if m == 'separated':
            lines.append(r'\midrule')
        lines.append(f'{NAMES[m]} & ' + ' & '.join(cells) + r' \\')
    lines.append(r'\midrule')
    lines.append(
        r'\multicolumn{' + str(1 + 3 * len(speeds)) + r'}{@{}l}{Stopping to pick '
        r'(stops every 2.99\,m; average speed in brackets)} \\'
    )
    for m in ('joint schedule', 'fixed zones', 'wait outside', 'obstacle blind'):
        rs = [r for r in stop_go if r['job']['method'] == m]
        if not rs:
            continue
        apm = interval([rates(r).apples_per_minute for r in rs])
        share = np.mean([rates(r).picked_share for r in rs]) * 100
        speed = np.mean([rates(r).metres_per_minute / 60 * 100 for r in rs])
        wait = np.mean([waiting_share(r) for r in rs]) * 100
        name = NAMES[m] + (' / take turns' if m == 'joint schedule' else '')
        lines.append(
            f'\\quad {name} ({speed:.2f}\\,cm/s) & {fmt(*apm)} & {share:.0f}\\% & '
            f'{wait:.1f}\\% & & & \\\\'
        )
        k = KEYS[m] + 'Stops'
        nums.add(f'Apm{k}', apm[0])
        nums.add(f'Share{k}', share, 0)
        nums.add(f'Speed{k}', speed, 2)
    lines += [r'\bottomrule', r'\end{tabular}']
    path.write_text('\n'.join(lines) + '\n')


def window_stats(rows, nums, path):
    """
    How branches change the pick windows of the sweep's rows (3 arms, 0.8 m apart):
    per apple, and per mode (one approach direction and arm posture).
    """
    apples = reachable = blind_reach = blocked = shrunk = split = 0
    modes_open, modes_closed, modes_split = 0, 0, 0
    closed_share, union_lost = [], []
    for row in rows:
        job = Job('joint schedule', row, 0.015, row_length=ROW_LENGTH)
        w, _ = windows_for(job)
        s = w.summary()
        apples += s.n_apples
        reachable += s.reachable
        blind_reach += s.reachable_blind
        blocked += s.blocked
        shrunk += s.shrunk
        split += s.split
        aware = {}
        for x in w.aware:
            aware.setdefault((x.apple, x.arm, x.direction, x.branch), []).append((x.start, x.end))
        for apple in range(w.n_apples):
            total = closed = 0
            for arm in w.arms:
                for b in w.windows(apple, arm, obstacles=False):
                    pieces = [
                        p
                        for p in aware.get((apple, arm, b.direction, b.branch), [])
                        if p[1] > b.start and p[0] < b.end
                    ]
                    total += 1
                    if not pieces:
                        closed += 1
                        modes_closed += 1
                    else:
                        modes_open += 1
                        modes_split += len(merge_intervals(pieces)) > 1
            if total:
                blind_len = sum(
                    hi - lo for arm in w.arms for lo, hi in w.union(apple, arm, obstacles=False)
                )
                aware_len = sum(hi - lo for arm in w.arms for lo, hi in w.union(apple, arm))
                if aware_len > 0 and closed > 0:  # still reachable, some mode closed
                    closed_share.append(closed / total)
                    union_lost.append(1 - aware_len / blind_len)
    pct = lambda a, b: 100.0 * a / b  # noqa: E731
    stats = {
        'apples': apples,
        'blocked': pct(blocked, blind_reach),
        'shrunk': pct(shrunk, blind_reach),
        'split': pct(split, blind_reach),
        'modes_closed': pct(modes_closed, modes_open + modes_closed),
        'modes_split': pct(modes_split, modes_open + modes_closed),
        'closed_median': 100 * float(np.median(closed_share)),
        'lost_median': 100 * float(np.median(union_lost)),
    }
    nums.add('WinApples', str(apples))
    nums.add('WinBlocked', stats['blocked'], 0)
    nums.add('WinShrunk', stats['shrunk'], 0)
    nums.add('WinSplit', stats['split'], 0)
    nums.add('WinModesClosed', stats['modes_closed'], 0)
    nums.add('WinModesSplit', stats['modes_split'], 0)
    nums.add('WinAffected', str(len(closed_share)))
    nums.add('WinClosedMedian', stats['closed_median'], 0)
    nums.add('WinLostMedian', stats['lost_median'], 0)
    lines = [
        r'\begin{tabular}{@{}lr@{}}',
        r'\toprule',
        r'Apples an arm could reach without branches & ' + str(blind_reach) + r' \\',
        r'\midrule',
        f'Blocked for every arm & {stats["blocked"]:.0f}\\% \\\\',
        f'Window shortened (some arm) & {stats["shrunk"]:.0f}\\% \\\\',
        f'Window split in two or more (some arm) & {stats["split"]:.0f}\\% \\\\',
        r'\midrule',
        f'Modes closed by branches & {stats["modes_closed"]:.0f}\\% \\\\',
        f'Modes split by branches & {stats["modes_split"]:.0f}\\% \\\\',
        r'\multicolumn{2}{@{}l}{Apples still reachable with some mode closed ('
        + str(len(closed_share))
        + r'), median:} \\',
        f'\\quad modes closed & {stats["closed_median"]:.0f}\\% \\\\',
        f'\\quad window length lost & {stats["lost_median"]:.0f}\\% \\\\',
        r'\bottomrule',
        r'\end{tabular}',
    ]
    path.write_text('\n'.join(lines) + '\n')
    return stats


def mode_use(groups, nums):
    """
    How the methods with pick windows get apples the branches get in the way of: in
    another approach when branches close the straight-on one at that moment, in the later
    part of a window branches split, or by an arm behind when branches block an arm in
    front of it.
    """
    out = {}
    windows = {}
    for m in ('joint schedule', 'take turns'):
        picks = not_straight = straight_closed = later_piece = left_back = 0
        for rs in groups.get(m, {}).values():
            for r in rs:
                row = r['job']['row_seed']
                if row not in windows:
                    windows[row], _ = windows_for(
                        Job('joint schedule', row, 0.015, row_length=ROW_LENGTH)
                    )
                w = windows[row]
                veh = r['vehicle']
                for p in r['picks']:
                    if p['outcome'] != 'picked':
                        continue
                    picks += 1
                    not_straight += p['direction'] != 0
                    x = veh['x0'] + veh['speed'] * p['t_contact']
                    mode = (p['direction'], p['branch'])
                    # The mode's window without branches that the cup landed in, and the
                    # pieces the branches left of it: landing after the first piece is
                    # using the later part of a split window.
                    for b in w.windows(p['apple'], p['arm'], obstacles=False):
                        if (b.direction, b.branch) != mode or not b.start <= x <= b.end:
                            continue
                        pieces = sorted(
                            (a.start, a.end)
                            for a in w.windows(p['apple'], p['arm'])
                            if (a.direction, a.branch) == mode
                            and a.end > b.start
                            and a.start < b.end
                        )
                        later_piece += any(lo <= x <= hi for lo, hi in pieces[1:])
                        break

                    def straight(obstacles, p=p, x=x, w=w):
                        return any(
                            a.direction == 0 and a.start <= x <= a.end
                            for a in w.windows(p['apple'], p['arm'], obstacles=obstacles)
                        )

                    straight_closed += straight(False) and not straight(True)
                    left_back += any(
                        w.windows(p['apple'], a, obstacles=False) and not w.windows(p['apple'], a)
                        for a in range(p['arm'])
                    )
        out[m] = dict(
            picks=picks,
            not_straight=100 * not_straight / picks,
            straight_closed=100 * straight_closed / picks,
            later_piece=100 * later_piece / picks,
            left_back=100 * left_back / picks,
        )
        k = KEYS[m]
        nums.add(f'Modes{k}NotStraight', out[m]['not_straight'], 0)
        nums.add(f'Modes{k}StraightClosed', out[m]['straight_closed'], 1)
        nums.add(f'Modes{k}LaterPiece', out[m]['later_piece'], 1)
        nums.add(f'Modes{k}LeftBack', out[m]['left_back'], 0)
    return out


# ------------------------------------------------------------------ main


def main():
    """
    Make every figure, table and quoted number of the paper from the records.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--no-render', action='store_true', help='skip the MuJoCo pictures')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    setup()
    main_records, errors = load('main')
    stop_go, sg_errors = load('stop-and-go')
    separated, sep_errors = load('separated')
    if errors or sg_errors or sep_errors:
        sys.exit(f'failed runs: {errors + sg_errors + sep_errors}')
    main_records = [r for r in main_records if r['job']['vehicle'] == 'continuous']
    groups = per_method(main_records, separated)
    speeds = sorted({r['job']['speed'] for r in main_records})
    rows = sorted({r['job']['row_seed'] for r in main_records})
    nums = Numbers()
    nums.add('Rows', str(len(rows)))
    nums.add('Runs', str(len(main_records) + len(stop_go) + len(separated)))

    figure_results(groups, speeds, OUT / 'results.pdf')
    planning = figure_planning(groups, OUT / 'planning.pdf')
    for name, med, p90 in planning:
        key = next(KEYS[m] for m, n in NAMES.items() if n == name)
        nums.add(f'Plan{key}', med, 2)
        nums.add(f'PlanNinety{key}', p90, 1)
    table_results(groups, stop_go, speeds, OUT / 'table_results.tex', nums)

    # Paired comparisons the text quotes.
    fz_rows = 0  # rows (at either speed) where the joint schedule beats fixed zones
    for v in speeds:
        s = SPEED_KEY[v]
        for m in ('take turns', 'fixed zones', 'wait outside', 'check each trip'):
            mean, half, better, n = paired(groups['joint schedule'][v], groups[m][v])
            nums.add(f'JsOver{KEYS[m]}{s}', mean)
            nums.add(f'JsOver{KEYS[m]}Ci{s}', half)
            nums.add(f'JsOver{KEYS[m]}Rows{s}', str(better))
            fz_rows += better if m == 'fixed zones' else 0
        for m in ('check each trip', 'obstacle blind'):
            mean, half, better, n = paired(groups['take turns'][v], groups[m][v])
            nums.add(f'TtOver{KEYS[m]}{s}', mean)
            nums.add(f'TtOver{KEYS[m]}Ci{s}', half)
            nums.add(f'TtOver{KEYS[m]}Rows{s}', str(better))
        # The other way round as well, so the text can say "check each trip is ahead on ...".
        mean, half, better, n = paired(groups['check each trip'][v], groups['take turns'][v])
        nums.add(f'CeOverTt{s}', mean)
        nums.add(f'CeOverTtRows{s}', str(better))
        mean, half, better, n = paired(groups['separated'][v], groups['joint schedule'][v])
        nums.add(f'SepOverJs{s}', mean)
        nums.add(f'SepOverJsCi{s}', half)
        nums.add(f'SepOverJsRows{s}', str(better))
        blind = groups['obstacle blind'][v]
        planned = np.mean([rates(promised(r)).apples_per_minute for r in blind])
        real = np.mean([rates(r).apples_per_minute for r in blind])
        nums.add(f'ObPlanned{s}', planned)
        nums.add(f'ObDelivered{s}', 100 * real / planned, 0)
        failed = sum(p['outcome'] in FAILED for r in blind for p in r['picks'])
        nums.add(f'ObFailedPerRun{s}', failed / len(blind), 0)
        touches = np.mean([r['summary'].get('hits', 0) for r in blind])
        nums.add(f'ObTouchesPerRun{s}', touches, 0)
    nums.add('JsOverFzRowsBoth', str(fz_rows))
    nums.add('RunsBoth', str(len(rows) * len(speeds)))  # one run per row and speed
    gaps = {
        m: min(float(r['summary']['closest arm gap']) for v in g for r in g[v])
        for m, g in groups.items()
    }
    nums.add('ClosestGapOverlapping', 100 * min(g for m, g in gaps.items() if m != 'separated'))
    nums.add('ClosestGapSeparated', 100 * gaps['separated'])

    windows = window_stats(rows, nums, OUT / 'table_windows.tex')
    modes = mode_use(groups, nums)
    stretch, focus, closed, total = figure_windows(rows[0], OUT / 'windows.pdf')
    nums.add('FigWindowsClosed', str(closed))
    nums.add('FigWindowsModes', str(total))
    nums.write(OUT / 'numbers.tex')
    scripts = Path(__file__).parent
    if not args.no_render:
        render = [sys.executable, scripts / 'render_scene.py', '--arms', '3']
        subprocess.run([*render, '--out', OUT / 'scene.png'], check=True)
        # A test run of the joint schedule, rerun and cached (about 45 min the first time).
        frames = [sys.executable, scripts / 'render_frames.py', '--out', OUT / 'frames.png']
        subprocess.run(frames, check=True)
    print(f'figures and tables in {OUT}')
    print('pick windows:', {k: round(v, 1) for k, v in windows.items()})
    print('mode use:', modes)


if __name__ == '__main__':
    main()
