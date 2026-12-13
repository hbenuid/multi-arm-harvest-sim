"""
What the pilot says (docs/plan.md, M3): where the picked share along the row is flat
(the stretch to measure and how long rows must be), roughly where the speed curve lies
(the 5 speeds), and what runs cost.

    uv run python scripts/pilot_report.py      # prints tables, writes profile.png

Reads results/experiments/pilot/runs/; writes results/experiments/pilot/profile.png.
"""

import collections

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from harvest.experiments import EXPERIMENTS_DIR, load_records  # noqa: E402
from harvest.metrics import middle_rates, share_profile  # noqa: E402

OUT = EXPERIMENTS_DIR / 'pilot'
BIN = 0.5  # m
# Reference palette, light mode (dataviz skill): the first three slots pass all pairs.
COLORS = {'joint schedule': '#257de0', 'fixed zones': '#f47230', 'stop and go': '#00b894'}
TEXT, MUTED, GRID = '#191919', '#666666', '#e6e6e6'


def group_key(r):
    """
    The group a pilot record belongs to: (vehicle mode, speed, method).
    """
    job = r['job']
    if job['vehicle'] == 'stop and go':
        return ('stop and go', None, job['method'])
    return ('continuous', job['speed'], job['method'])


def pooled_profile(records):
    """
    (bin starts, reachable, picked) summed over rows.
    """
    rows = [share_profile(r, BIN) for r in records]
    starts = np.array([b for b, _, _ in rows[0]])
    reach = np.sum([[n for _, n, _ in p] for p in rows], axis=0)
    picked = np.sum([[k for _, _, k in p] for p in rows], axis=0)
    return starts, reach, picked


def pooled_rates(records, lo, hi):
    """
    Picked share, apples per minute and number of rows, pooled over the records,
    between vehicle positions lo and hi. None if no record covers that stretch.
    """
    rates = [middle_rates(r, lo, hi) for r in records]
    rates = [x for x in rates if x is not None]
    if not rates:
        return None
    reach = sum(x.reachable for x in rates)
    picked = sum(x.picked for x in rates)
    seconds = sum(x.seconds for x in rates)
    return picked / max(reach, 1), 60 * picked / seconds, len(rates)


def main():
    """
    Print the pilot tables and save the picked-share profile.
    """
    records = load_records(OUT)
    groups = collections.defaultdict(list)
    for r in records:
        groups[group_key(r)].append(r)
    length = records[0]['row_length']
    print(f'{len(records)} records, rows of {length:g} m, code {records[0]["code"]}\n')

    print('Picked share along the row (all rows pooled), per 0.5 m bin:')
    for key in sorted(groups, key=str):
        starts, reach, picked = pooled_profile(groups[key])
        share = picked / np.maximum(reach, 1)
        label = f'{key[2]}, ' + ('stop and go' if key[1] is None else f'{key[1]} m/s')
        print(f'  {label:28s} ' + ' '.join(f'{s:4.0%}' for s in share))
    print('  ' + ' ' * 28 + ' '.join(f'{s:4.1f}' for s in starts) + '  (bin start, m)\n')

    print('Middle stretch [start, length - end]: picked share / apples per minute')
    margins = [(0, 0), (1, 1), (2, 1), (2, 2), (3, 1), (3, 2), (3.5, 2), (4, 3)]
    print(f'  {"":28s} ' + '  '.join(f'{a:g}-{b:g} m'.rjust(13) for a, b in margins))
    for key in sorted(groups, key=str):
        cells = []
        for a, b in margins:
            got = pooled_rates(groups[key], a, length - b)
            cells.append(
                '-'.rjust(13) if got is None else f'{got[0]:4.0%} {got[1]:5.1f}/min'.rjust(13)
            )
        label = f'{key[2]}, ' + ('stop and go' if key[1] is None else f'{key[1]} m/s')
        print(f'  {label:28s} ' + '  '.join(cells))
    print()

    print('Whole run (as measured before 2026-12-01), for comparison:')
    for key in sorted(groups, key=str):
        s = [r['summary'] for r in groups[key]]
        share = sum(x['picked'] for x in s) / sum(x['reachable'] for x in s)
        rate = 60 * sum(x['picked'] for x in s) / sum(r['end_time'] for r in groups[key])
        label = f'{key[2]}, ' + ('stop and go' if key[1] is None else f'{key[1]} m/s')
        print(f'  {label:28s} {share:4.0%} {rate:5.1f}/min')
    print()

    print('Cost and safety:')
    for key in sorted(groups, key=str):
        g = groups[key]
        wall = [r['wall_seconds'] for r in g]
        ratio = [r['wall_seconds'] / r['end_time'] for r in g]
        gap = min(float(r['summary']['closest arm gap']) for r in g)
        label = f'{key[2]}, ' + ('stop and go' if key[1] is None else f'{key[1]} m/s')
        print(
            f'  {label:28s} run {np.median(wall) / 60:5.0f} min (max {max(wall) / 60:4.0f}),'
            f' {np.median(ratio):4.1f}x real time, closest arm gap {gap * 100:.1f} cm'
        )
    windows = [r['windows_seconds'] for r in records if r['windows_seconds'] > 0]
    if windows:
        print(f'  pick windows: {np.median(windows):.0f} s per row')

    # The profile, one panel per speed (and one for stop-and-go).
    panels = sorted({(k[0], k[1]) for k in groups}, key=lambda p: (p[1] is None, p[1] or 0))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.4), sharey=True)
    for ax, (mode, speed) in zip(np.atleast_1d(axes), panels, strict=True):
        placed = []  # end labels so far (the legend names every line anyway)
        for key in sorted(k for k in groups if (k[0], k[1]) == (mode, speed)):
            starts, reach, picked = pooled_profile(groups[key])
            share = picked / np.maximum(reach, 1)
            name = 'stop and go' if mode == 'stop and go' else key[2]
            color = COLORS[name]
            mids = starts + BIN / 2
            ax.plot(mids, share, color=color, lw=2, label=key[2])
            ax.plot(mids, share, 'o', color=color, ms=4, mec='white', mew=1)
            if all(abs(share[-1] - y) > 0.06 for y in placed):
                ax.annotate(
                    key[2],
                    (mids[-1], share[-1]),
                    xytext=(4, 0),
                    textcoords='offset points',
                    color=TEXT,
                    fontsize=8,
                    va='center',
                )
                placed.append(share[-1])
        ax.set_title('stop and go' if speed is None else f'{speed} m/s', color=TEXT, fontsize=10)
        ax.set_xlabel('apple position along the row (m)', color=MUTED, fontsize=9)
        ax.set_xlim(0, length + 2.2)
        ax.set_ylim(0, 1.05)
        ax.grid(axis='y', color=GRID, lw=0.8)
        ax.tick_params(colors=MUTED, labelsize=8)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color(GRID)
        ax.legend(frameon=False, fontsize=8, loc='lower left', labelcolor=TEXT)
    np.atleast_1d(axes)[0].set_ylabel('picked share of reachable apples', color=MUTED, fontsize=9)
    np.atleast_1d(axes)[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0%}'))
    fig.suptitle('Pilot: picked share along a 10 m row (4 rows pooled)', color=TEXT, fontsize=11)
    fig.tight_layout()
    path = OUT / 'profile.png'
    fig.savefig(path, dpi=150)
    print(f'\nwrote {path}')


if __name__ == '__main__':
    main()
