"""
Run a harvest, then replay it in MuJoCo's interactive viewer (needs a display).

    uv run python scripts/watch_run.py                      # 3 arms, 1 m of dense row
    uv run python scripts/watch_run.py --arms 2 --method interlock
    uv run python scripts/watch_run.py --vehicle "stop and go" --speedup 8
    uv run python scripts/watch_run.py --variant "before tuning"

The run is computed first (minutes, for dense rows), then played back in a loop at
`--speedup` times real time, the camera following the vehicle. In the window: drag to
orbit, scroll to zoom, space to pause the viewer, close it to quit. The finished run is
cached in results/ (the file name carries a fingerprint of every setting), so the same
settings open at once the next time.
"""

import argparse
import hashlib
import pickle
import time
from typing import Any

import mujoco
import mujoco.viewer

from harvest.orchard import BRANCH_DENSITIES, RowConfig, generate_row
from harvest.paths import RESULTS_DIR
from harvest.planners.zones import METHODS
from harvest.scene import HarvesterLayout, build_scene
from harvest.sim import RunSettings, run_harvest
from harvest.windows import compute_windows

# Planner variants tried on 2026-11-30 (docs/plan.md, "Keeping every arm busy"), written
# against today's defaults (tuned 2026-12-01: height split, 5 apples, 15 trip plans).
BEFORE_TUNING = dict(
    max_apples=3, max_trip_plans=10, spread_radius=0.3, spread_penalty=5.0, spread_height=None
)
VARIANTS: dict[str, dict[str, Any]] = {
    'today': {},
    'before tuning': BEFORE_TUNING,
    'bigger nudge': dict(spread_height=None),  # 45 cm, 15 s, at any height
    'plan together': dict(plan_together=True),
    'detours': dict(detour_tries=2),
}


def main():
    """
    Run a harvest, then replay it in the interactive viewer.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--arms', type=int, choices=[1, 2, 3], default=3)
    parser.add_argument('--method', default='take turns', choices=METHODS)
    parser.add_argument('--vehicle', default='continuous', choices=['continuous', 'stop and go'])
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--branches', choices=sorted(BRANCH_DENSITIES), default='typical')
    parser.add_argument('--length', type=float, default=1.0, help='metres of row with fruit')
    parser.add_argument('--speed', type=float, default=0.02, help='vehicle speed (m/s)')
    parser.add_argument('--speedup', type=float, default=4.0)
    parser.add_argument('--variant', default='today', choices=list(VARIANTS))
    args = parser.parse_args()

    settings = RunSettings(
        speed=args.speed,
        seed=args.seed,
        method=args.method,
        vehicle=args.vehicle,
        **VARIANTS[args.variant],
    )
    fingerprint = hashlib.sha1(repr(settings).encode()).hexdigest()[:8]
    name = (
        f'watch_{args.arms}arms_{args.method}_{args.vehicle}_{args.branches}'
        f'_seed{args.seed}_{args.length}m_{args.speed}_{args.variant}_{fingerprint}.pkl'
    ).replace(' ', '-')
    cache = RESULTS_DIR / name
    if cache.exists():
        result = pickle.loads(cache.read_bytes())
        print(f'loaded {cache}')
    else:
        config = RowConfig(length=args.length, branches=BRANCH_DENSITIES[args.branches])
        layout = HarvesterLayout(n_arms=max(2, args.arms))
        scene = build_scene(generate_row(config, seed=args.seed), layout, list(range(args.arms)))
        print('computing pick windows ...', flush=True)
        windows = compute_windows(scene)
        print('planning and running the harvest (this takes a few minutes) ...', flush=True)
        clock = time.perf_counter()
        result = run_harvest(scene, windows, settings)
        print(f'done in {time.perf_counter() - clock:.0f} s', flush=True)
        try:
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(pickle.dumps(result))
        except Exception as e:  # caching is a convenience only
            print(f'(not cached: {e})')
    summary = result.summary(arm_gap=False)
    print(
        f'{summary["picked"]} of {summary["reachable"]} reachable apples picked; '
        f'{summary["apples per minute"]:.1f} per minute'
    )

    scene = result.scene
    model, data = scene.model, mujoco.MjData(scene.model)
    vehicle = model.body('vehicle').id
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = vehicle
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 3.4, 90.0, -18.0
        viewer.cam.lookat[:] = [0.0, -0.4, 1.4]
        start = time.perf_counter()
        while viewer.is_running():
            t = ((time.perf_counter() - start) * args.speedup) % (result.end_time + 2.0)
            t = min(t, result.end_time)
            data.qpos[:] = scene.qpos(
                result.vehicle_x(t), {a: result.arm_q(t, a) for a in result.arms}
            )
            data.mocap_pos[scene.apple_mocap] = result.apple_positions(t)
            mujoco.mj_forward(model, data)
            picked = sum(
                p.outcome == 'picked' and p.t_release is not None and p.t_release <= t
                for p in result.picks
            )
            if hasattr(viewer, 'set_texts'):
                viewer.set_texts(
                    (
                        mujoco.mjtFontScale.mjFONTSCALE_150,
                        mujoco.mjtGridPos.mjGRID_TOPLEFT,
                        f'{args.method} ({args.variant}), {args.arms} arms, {args.vehicle}',
                        f't = {t:5.1f} s   in the bin {picked}/{summary["reachable"]}',
                    )
                )
            viewer.sync()
            time.sleep(1 / 60)


if __name__ == '__main__':
    main()
