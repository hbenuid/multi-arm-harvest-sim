"""
Plot the pick windows of one row for one arm, with and without obstacles.

    uv run python scripts/plot_windows.py                 # -> results/windows.png
    uv run python scripts/plot_windows.py --seed 4 --branches dense --out /tmp/w.png

Left: every apple of the row. A grey bar is where an obstacle-blind planner thinks the arm
can pick the apple; blue is where it really can. Grey showing through is lost to
obstacles. Right: one apple's windows split by mode (approach direction and arm posture);
a pull must fit inside one of these bars.
"""

import argparse
import os

os.environ.setdefault('MUJOCO_GL', 'egl')

import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from harvest.kinematics import APPROACH_NAMES  # noqa: E402
from harvest.orchard import BRANCH_DENSITIES, RowConfig, generate_row  # noqa: E402
from harvest.paths import RESULTS_DIR  # noqa: E402
from harvest.scene import build_scene  # noqa: E402
from harvest.windows import compute_windows  # noqa: E402

AWARE = '#257de0'  # categorical slot 1 (blue)
BLIND = '#8c8c8c'  # neutral grey: the obstacle-blind reference, not a second series
TEXT = '#191919'
TEXT_2 = '#666666'
GRID = '#e6e6e6'


def bars(ax, y, intervals, color, height):
    """
    Draw one horizontal bar per interval at height y.
    """
    for lo, hi in intervals:
        ax.barh(y, hi - lo, left=lo, height=height, color=color, linewidth=0)


def style(ax):
    """
    Give an axis a light frame and grid.
    """
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelcolor=TEXT_2, labelsize=8)
    ax.grid(axis='x', color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def main():
    """
    Plot the pick windows of one row for one arm.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--branches', choices=sorted(BRANCH_DENSITIES), default='typical')
    parser.add_argument('--arm', type=int, default=0)
    parser.add_argument('--out', default=str(RESULTS_DIR / 'windows.png'))
    args = parser.parse_args()

    row = generate_row(RowConfig(branches=BRANCH_DENSITIES[args.branches]), seed=args.seed)
    scene = build_scene(row)
    windows = compute_windows(scene, arms=[args.arm])
    summary = windows.summary()

    fig, (ax_row, ax_apple) = plt.subplots(
        1, 2, figsize=(10, 6.2), gridspec_kw={'width_ratios': [1.35, 1]}
    )

    # ---- left: the whole row
    blocked = []
    for apple in range(row.n_apples):
        blind = windows.union(apple, args.arm, obstacles=False)
        aware = windows.union(apple, args.arm)
        bars(ax_row, apple, blind, BLIND, 0.8)
        bars(ax_row, apple, aware, AWARE, 0.8)
        if blind and not aware:
            blocked.append((apple, blind[0][0]))
    for apple, x in blocked:
        ax_row.annotate(
            'blocked',
            (x, apple),
            xytext=(-4, 0),
            textcoords='offset points',
            ha='right',
            va='center',
            fontsize=7,
            color=TEXT,
        )
    ax_row.set_ylim(row.n_apples, -1)
    ax_row.set_xlabel('vehicle position along the row (m)', color=TEXT, fontsize=9)
    ax_row.set_ylabel('apple, in order along the row', color=TEXT, fontsize=9)
    ax_row.set_title(
        f'All {row.n_apples} apples, arm {args.arm}', loc='left', fontsize=10, color=TEXT
    )
    style(ax_row)

    # ---- right: one apple, by mode. The apple whose modes lose the most to obstacles.
    def lost(apple):
        blind = sum(w.length for w in windows.windows(apple, args.arm, obstacles=False))
        aware = sum(w.length for w in windows.windows(apple, args.arm))
        return blind - aware if aware else -1.0

    apple = max(range(row.n_apples), key=lost)
    modes = sorted(
        {(w.direction, w.branch) for w in windows.windows(apple, args.arm, obstacles=False)}
    )
    for y, (direction, branch) in enumerate(modes):
        for obstacles, color in ((False, BLIND), (True, AWARE)):
            ws = [
                (w.start, w.end)
                for w in windows.windows(apple, args.arm, obstacles)
                if (w.direction, w.branch) == (direction, branch)
            ]
            bars(ax_apple, y, ws, color, 0.75)
    ax_apple.set_yticks(
        range(len(modes)),
        [f'{APPROACH_NAMES[d]}, posture {b}' for d, b in modes],
        fontsize=7,
    )
    ax_apple.set_ylim(len(modes), -1)
    ax_apple.set_xlabel('vehicle position along the row (m)', color=TEXT, fontsize=9)
    ax_apple.set_title(
        f'Apple {apple}, by approach direction and arm posture',
        loc='left',
        fontsize=10,
        color=TEXT,
    )
    style(ax_apple)

    fig.legend(
        handles=[
            Patch(color=AWARE, label='can pick (obstacles checked)'),
            Patch(color=BLIND, label='lost to obstacles (an obstacle-blind planner thinks it can)'),
        ],
        loc='upper left',
        bbox_to_anchor=(0.01, 0.995),
        ncol=2,
        frameon=False,
        fontsize=9,
        labelcolor=TEXT,
    )
    fig.text(
        0.012,
        0.948,
        f'Row with {args.branches} branches (seed {args.seed}). Obstacles block '
        f'{summary.blocked}, shorten {summary.shrunk} and split {summary.split} of the '
        f"{row.n_apples} apples' windows.",
        ha='left',
        va='top',
        fontsize=8.5,
        color=TEXT_2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(summary)
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
