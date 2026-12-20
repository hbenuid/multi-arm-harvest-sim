"""
Frames from one test run of the joint schedule, for the paper (paper/figures/frames.png).

    uv run python scripts/render_frames.py          # about 45 min the first time, then cached
    uv run python scripts/render_frames.py --out /tmp/frames.png --camera overview

Reruns the sweep's joint-schedule job on test row 100 at 1.5 cm/s and checks that it picks
the same apples, with the same arms at the same times, as that job's record in
results/experiments/main/runs (runs are seeded, so a rerun is the same run). The run is
cached in results/frames/. The strip shows the moment in the middle of the row when two
neighbouring arms hold apples closest together along the row, with frames before and
after it, seen from behind the vehicle (the chase camera).
"""

import argparse
import json
import os
import pickle

os.environ.setdefault('MUJOCO_GL', 'egl')

import imageio.v3 as iio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from harvest.experiments import EXPERIMENTS_DIR, Job, record_path, windows_for  # noqa: E402
from harvest.paths import RESULTS_DIR  # noqa: E402
from harvest.sim import run_harvest  # noqa: E402

JOB = Job(method='joint schedule', row_seed=100, speed=0.015, row_length=10.0, run_seed=100)
MIDDLE = (1.0, 9.0)  # m of row: the stretch the results count
STEP = 2.0  # s between frames
# Part of each frame kept, as fractions of its height and width (top, bottom, left, right):
# the chase view without most of the sky and the deck, so the arms print larger.
CROP = {'chase': (0.24, 0.80, 0.10, 0.84)}


def harvest(job: Job):
    """
    The job's run, from the cache in results/frames/ if there.
    """
    path = RESULTS_DIR / 'frames' / f'{job.name}.pkl'
    if path.exists():
        return pickle.loads(path.read_bytes())
    scene = job.scene()
    windows, _ = windows_for(job, scene)
    result = run_harvest(scene, windows, job.settings())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(result))
    return result


def _rounded(t: float | None) -> float | None:
    """
    A time rounded to the microsecond, or None for a trip that never got there.
    """
    return None if t is None else round(t, 6)


def check_against_record(result, job: Job, *, experiment: str = 'main') -> None:
    """
    Stop if the rerun differs from the sweep's record of the same job.
    """
    path = record_path(EXPERIMENTS_DIR / experiment, job)
    if not path.exists():
        print(f'no record at {path}; not checked')
        return
    recorded = [
        (p['arm'], p['apple'], p['outcome'], _rounded(p['t_contact']))
        for p in json.loads(path.read_text())['picks']
    ]
    rerun = [(p.arm, p.apple, p.outcome, _rounded(p.t_contact)) for p in result.picks]
    if rerun != recorded:
        raise SystemExit(f'the rerun differs from {path}: not the run behind the results')
    print(f'same picks as the record ({len(rerun)} trips)')


def closest_moment(result) -> tuple[float, tuple[int, int]]:
    """
    The time in the middle of the row when two neighbouring arms both hold an apple and
    those apples are closest together along the row, and the two arms.
    """
    apples = result.scene.row.apples
    picks = [
        p
        for p in result.picks
        if p.outcome == 'picked' and MIDDLE[0] <= apples[p.apple, 0] <= MIDDLE[1]
    ]
    best = None
    for i, p in enumerate(picks):
        for q in picks[i + 1 :]:
            if abs(p.arm - q.arm) != 1:
                continue
            start, end = max(p.t_contact, q.t_contact), min(p.t_detach, q.t_detach)
            if start >= end:
                continue
            gap = abs(apples[p.apple, 0] - apples[q.apple, 0])
            if best is None or gap < best[0]:
                best = (gap, (start + end) / 2, tuple(sorted((p.arm, q.arm))))
    if best is None:
        raise SystemExit('no two neighbouring arms hold apples at once in the middle')
    gap, t, arms = best
    print(f'arms {arms} hold apples {100 * gap:.0f} cm apart (along the row) at t = {t:.1f} s')
    return t, arms


def render(result, times, camera: str, size=(810, 1080)) -> np.ndarray:
    """
    Render the run at the given times from the named camera, one image each.
    """
    scene = result.scene
    data = mujoco.MjData(scene.model)
    frames = []
    with mujoco.Renderer(scene.model, *size) as renderer:
        for t in times:
            data.qpos[:] = scene.qpos(
                result.vehicle_x(t), {a: result.arm_q(t, a) for a in result.arms}
            )
            data.mocap_pos[scene.apple_mocap] = result.apple_positions(t)
            mujoco.mj_forward(scene.model, data)
            renderer.update_scene(data, camera=scene.camera[camera])
            frames.append(renderer.render())
    top, bottom, left, right = CROP.get(camera, (0.0, 1.0, 0.0, 1.0))
    h, w = size
    frames = [
        f[round(top * h) : round(bottom * h), round(left * w) : round(right * w)] for f in frames
    ]
    gap = np.full((frames[0].shape[0], 12, 3), 255, dtype=np.uint8)  # white rule between frames
    strip = [frames[0]]
    for frame in frames[1:]:
        strip += [gap, frame]
    return np.concatenate(strip, axis=1)


def main():
    """
    Rerun the test run, check it against its record, and save the frames strip.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', default=str(RESULTS_DIR / 'frames.png'))
    parser.add_argument('--camera', default='chase', choices=['chase', 'overview', 'front arm'])
    parser.add_argument('--frames', type=int, default=4)
    parser.add_argument('--step', type=float, default=STEP, help='seconds between frames')
    args = parser.parse_args()

    result = harvest(JOB)
    check_against_record(result, JOB)
    t, _ = closest_moment(result)
    times = t + args.step * (np.arange(args.frames) - (args.frames - 1) // 2)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    iio.imwrite(args.out, render(result, times, args.camera))
    print('frames at t = ' + ', '.join(f'{x:.1f}' for x in times) + f' s; wrote {args.out}')


if __name__ == '__main__':
    main()
