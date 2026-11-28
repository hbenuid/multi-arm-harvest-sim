"""One arm harvests a random row while the vehicle drives on; prints a summary, saves a clip.

    uv run python scripts/run_single_arm.py                       # -> results/single_arm.mp4
    uv run python scripts/run_single_arm.py --speed 0.04 --branches dense --seed 3
    uv run python scripts/run_single_arm.py --no-video

The clip plays `--speedup` times faster than real time.
"""

import argparse
import os
import time

os.environ.setdefault("MUJOCO_GL", "egl")

from harvest.orchard import BRANCH_DENSITIES, RowConfig, generate_row  # noqa: E402
from harvest.paths import RESULTS_DIR  # noqa: E402
from harvest.render import render_run  # noqa: E402
from harvest.scene import build_scene  # noqa: E402
from harvest.sim import RunSettings, run_single_arm  # noqa: E402
from harvest.windows import compute_windows  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--branches", choices=sorted(BRANCH_DENSITIES), default="typical")
    parser.add_argument("--length", type=float, default=2.0, help="metres of row with fruit")
    parser.add_argument("--speed", type=float, default=0.02, help="vehicle speed (m/s)")
    parser.add_argument("--camera", default="front arm", choices=["front arm", "chase", "overview"])
    parser.add_argument("--speedup", type=float, default=4.0)
    parser.add_argument("--out", default=str(RESULTS_DIR / "single_arm.mp4"))
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    config = RowConfig(length=args.length, branches=BRANCH_DENSITIES[args.branches])
    scene = build_scene(generate_row(config, seed=args.seed), arms=[0])
    clock = time.perf_counter()
    windows = compute_windows(scene)
    print(f"pick windows: {time.perf_counter() - clock:.1f} s")
    clock = time.perf_counter()
    result = run_single_arm(scene, windows, settings=RunSettings(speed=args.speed, seed=args.seed))
    print(f"harvest: {time.perf_counter() - clock:.1f} s")
    for key, value in result.summary().items():
        print(f"  {key}: {value:.3g}" if isinstance(value, float) else f"  {key}: {value}")
    if not args.no_video:
        frames = render_run(result, args.out, camera=args.camera, speedup=args.speedup)
        print(f"wrote {args.out} ({frames} frames)")


if __name__ == "__main__":
    main()
