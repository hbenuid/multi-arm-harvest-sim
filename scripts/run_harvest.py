"""
Arms harvest a random row while the vehicle drives on; prints a summary, saves a clip.

    uv run python scripts/run_harvest.py               # two arms -> results/harvest_2arms.mp4
    uv run python scripts/run_harvest.py --arms 1      # the front arm alone
    uv run python scripts/run_harvest.py --speed 0.04 --branches dense --seed 3
    uv run python scripts/run_harvest.py --method interlock --no-video
    uv run python scripts/run_harvest.py --vehicle "stop and go"
    uv run python scripts/run_harvest.py --no-video

The clip plays `--speedup` times faster than real time.
"""

import argparse
import os
import time

os.environ.setdefault('MUJOCO_GL', 'egl')

from harvest.orchard import BRANCH_DENSITIES, RowConfig, generate_row  # noqa: E402
from harvest.paths import RESULTS_DIR  # noqa: E402
from harvest.planners.zones import METHODS  # noqa: E402
from harvest.render import render_run  # noqa: E402
from harvest.scene import HarvesterLayout, build_scene  # noqa: E402
from harvest.sim import RunSettings, run_harvest  # noqa: E402
from harvest.windows import compute_windows  # noqa: E402


def main():
    """
    Harvest one random row, print a summary and save a clip.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--arms', type=int, choices=[1, 2, 3], default=2)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--branches', choices=sorted(BRANCH_DENSITIES), default='typical')
    parser.add_argument('--length', type=float, default=2.0, help='metres of row with fruit')
    parser.add_argument('--speed', type=float, default=0.03, help='vehicle speed (m/s)')
    parser.add_argument('--method', default='take turns', choices=METHODS)
    parser.add_argument('--vehicle', default='continuous', choices=['continuous', 'stop and go'])
    parser.add_argument('--camera', default=None, choices=['front arm', 'chase', 'overview'])
    parser.add_argument('--speedup', type=float, default=4.0)
    parser.add_argument('--out', default=None)
    parser.add_argument('--no-video', action='store_true')
    args = parser.parse_args()

    config = RowConfig(length=args.length, branches=BRANCH_DENSITIES[args.branches])
    # One arm runs where the front arm sits in the two-arm layout.
    layout = HarvesterLayout(n_arms=max(2, args.arms))
    scene = build_scene(generate_row(config, seed=args.seed), layout, arms=list(range(args.arms)))
    clock = time.perf_counter()
    windows = compute_windows(scene)
    print(f'pick windows: {time.perf_counter() - clock:.1f} s')
    clock = time.perf_counter()
    settings = RunSettings(
        speed=args.speed, seed=args.seed, method=args.method, vehicle=args.vehicle
    )
    result = run_harvest(scene, windows, settings)
    print(f'harvest: {time.perf_counter() - clock:.1f} s')
    for key, value in result.summary().items():
        print(f'  {key}: {value:.3g}' if isinstance(value, float) else f'  {key}: {value}')
    if not args.no_video:
        camera = args.camera or ('front arm' if args.arms == 1 else 'chase')
        out = args.out or str(RESULTS_DIR / f'harvest_{args.arms}arms.mp4')
        frames = render_run(result, out, camera=camera, speedup=args.speedup)
        print(f'wrote {out} ({frames} frames)')


if __name__ == '__main__':
    main()
