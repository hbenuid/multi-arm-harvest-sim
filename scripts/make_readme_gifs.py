"""
The README's GIFs, from the test runs behind the paper's numbers, into docs/media/.

    uv run python scripts/make_readme_gifs.py --runs-only  # rerun the runs (about 1 hour)
    uv run python scripts/make_readme_gifs.py              # then make every GIF
    uv run python scripts/make_readme_gifs.py --only pick  # one GIF (see GIFS)

Each run is a sweep job on test row 100, rerun and checked against its record in
results/experiments/ (runs are seeded, so a rerun is the same run). Runs are cached in
results/frames/. Every moment shown is chosen by a fixed rule, written next to it.
"""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
# One thread per run for numpy's and scipy's math libraries (set before they load), as the
# experiments ran.
for _var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import imageio_ffmpeg  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from harvest import experiments  # noqa: E402
from harvest.collision import ArmGapChecker  # noqa: E402
from harvest.experiments import Job, windows_for  # noqa: E402
from harvest.paths import REPO_ROOT  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from render_frames import check_against_record, harvest  # noqa: E402

ROW = 100
SPEED = 0.015  # m/s
MIDDLE = (1.0, 9.0)  # m of row: the stretch the results count
MEDIA = REPO_ROOT / 'docs' / 'media'
WIDTH = 480  # px, every GIF
FPS = 10
# Side-by-side GIFs follow the moving vehicle, so every frame changes everywhere: fewer
# frames and colours keep them near 3 MB.
STACKED_FPS = 6
STACKED_COLORS = 96
RENDER = (720, 1280)  # MuJoCo renders this big (height, width), then shrinks: smooth edges
# Part of the chase view kept (top, bottom, left, right, as fractions): less sky and deck.
CHASE_CROP = (0.22, 0.80, 0.08, 0.92)
FONT = ImageFont.truetype(
    font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans', weight='bold')), 15
)
INK = (25, 25, 25)
INK_HEX = '#191919'
BLUE = '#257de0'  # pick windows, as in the paper's figure
GREY = '#8c8c8c'


def sweep_job(experiment: str, method: str, *, speed: float | None = SPEED) -> Job:
    """
    The experiment's job for this method on the test row, at this speed.
    """
    jobs = getattr(experiments, experiment.replace('-', '_'))()
    found = [j for j in jobs if j.method == method and j.row_seed == ROW and j.speed == speed]
    assert len(found) == 1, (experiment, method, speed, len(found))
    return found[0]


# Name -> (experiment, job) for every run a GIF shows.
RUNS = {
    'joint schedule': ('main', sweep_job('main', 'joint schedule')),
    'obstacle blind': ('main', sweep_job('main', 'obstacle blind')),
    'wait outside': ('main', sweep_job('main', 'wait outside')),
    'stop and go': ('stop-and-go', sweep_job('stop-and-go', 'joint schedule', speed=None)),
    'separated': ('separated', sweep_job('separated', 'joint schedule')),
}


def run(name: str):
    """
    The named run, from the cache or rerun, checked against its record.
    """
    experiment, job = RUNS[name]
    result = harvest(job)
    check_against_record(result, job, experiment=experiment)
    return result


def run_quietly(name: str) -> str:
    """
    Run one in a worker process and return its name.
    """
    run(name)
    return name


# ---- frames


def render(result, times, *, camera, crop=(0.0, 1.0, 0.0, 1.0)) -> list[np.ndarray]:
    """
    The run at the given times, from a named camera or a function t -> mjvCamera, cropped
    and shrunk to WIDTH.
    """
    scene = result.scene
    data = mujoco.MjData(scene.model)
    top, bottom, left, right = crop
    h, w = RENDER
    box = (round(left * w), round(top * h), round(right * w), round(bottom * h))
    size = (WIDTH, round(WIDTH * (box[3] - box[1]) / (box[2] - box[0])))
    frames = []
    with mujoco.Renderer(scene.model, h, w) as renderer:
        for t in times:
            data.qpos[:] = scene.qpos(
                result.vehicle_x(t), {a: result.arm_q(t, a) for a in result.arms}
            )
            data.mocap_pos[scene.apple_mocap] = result.apple_positions(t)
            mujoco.mj_forward(scene.model, data)
            cam = scene.camera[camera] if isinstance(camera, str) else camera(result, t)
            renderer.update_scene(data, camera=cam)
            image = Image.fromarray(renderer.render()).crop(box)
            frames.append(np.asarray(image.resize(size, Image.Resampling.LANCZOS)))
    return frames


def text(frame: np.ndarray, words: str, *, right: bool = False, bottom: bool = False):
    """
    The frame with the words in a white box in one corner.
    """
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = draw.textbbox((0, 0), words, font=FONT)
    pad, margin = 5, 6
    w, h = x1 - x0 + 2 * pad, y1 - y0 + 2 * pad
    x = image.width - w - margin if right else margin
    y = image.height - h - margin if bottom else margin
    draw.rounded_rectangle((x, y, x + w, y + h), radius=4, fill=(255, 255, 255))
    draw.text((x + pad - x0, y + pad - y0), words, font=FONT, fill=INK)
    return np.asarray(image)


def stack(top: list[np.ndarray], bottom: list[np.ndarray]) -> list[np.ndarray]:
    """
    Two clips one above the other, with a white rule between them.
    """
    rule = np.full((4, WIDTH, 3), 255, dtype=np.uint8)
    return [np.concatenate([a, rule, b]) for a, b in zip(top, bottom, strict=True)]


def write_gif(frames: list[np.ndarray], name: str, *, fps: int = FPS, colors: int = 128) -> None:
    """
    Save the frames as docs/media/<name>.gif, looping, with one palette for the whole clip.
    """
    h, w, _ = frames[0].shape
    path = MEDIA / f'{name}.gif'
    palette = (
        f'split[a][b];[a]palettegen=max_colors={colors}:stats_mode=diff[p];'
        '[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle'
    )
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo']
    cmd += ['-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', str(fps), '-i', '-']
    cmd += ['-filter_complex', palette, '-loop', '0', str(path)]
    subprocess.run(cmd, input=np.stack(frames).astype(np.uint8).tobytes(), check=True)
    seconds = len(frames) / fps
    print(f'{path.name}: {w}x{h}, {seconds:.1f} s, {path.stat().st_size / 1e6:.1f} MB')


def clip_times(t0: float, t1: float, speedup: float, *, fps: int = FPS) -> np.ndarray:
    """
    Frame times from t0 to t1, played `speedup` times faster than real time.
    """
    return np.arange(t0, t1, speedup / fps)


def picked_since(result, t0: float, t: float) -> int:
    """
    Apples dropped into the bin between t0 and t.
    """
    return sum(
        p.outcome == 'picked' and p.t_release is not None and t0 <= p.t_release <= t
        for p in result.picks
    )


def in_middle(result, pick) -> bool:
    """
    Whether the pick's apple lies in the stretch of row the results count.
    """
    return MIDDLE[0] <= result.scene.row.apples[pick.apple, 0] <= MIDDLE[1]


def versus(panels, t0: float, t1: float, speedup: float, *, camera='chase', crop=CHASE_CROP):
    """
    Runs one above the other over the same time, each with its label and a count of the
    apples it has picked since t0. `panels`: (run, label) pairs.
    """
    times = clip_times(t0, t1, speedup, fps=STACKED_FPS)
    clips = []
    for result, label in panels:
        frames = render(result, times, camera=camera, crop=crop)
        clips.append(
            [
                text(text(f, label), f'picked: {picked_since(result, t0, t)}', right=True)
                for f, t in zip(frames, times, strict=True)
            ]
        )
    out = clips[0]
    for clip in clips[1:]:
        out = stack(out, clip)
    return out


# ---- the GIFs


def gif_pick(runs) -> None:
    """
    One trip of the front arm, close up. Rule: of its picks in the middle of the row, the
    one of median length.
    """
    result = runs['joint schedule']
    picks = [p for p in result.picks if p.arm == 0 and p.outcome == 'picked']
    picks = sorted(
        (p for p in picks if in_middle(result, p)), key=lambda p: p.t_release - p.t_depart
    )
    p = picks[len(picks) // 2]
    times = clip_times(p.t_depart - 0.5, p.t_release + 1.0, 1.0)
    frames = render(result, times, camera='front arm', crop=(0.05, 0.95, 0.05, 0.95))
    steps = [(p.t_contact, '1. Reach the apple'), (p.t_detach, '2. Pull it off')]
    steps += [(np.inf, '3. Carry it to the bin')]
    write_gif(
        [
            text(f, next(s for end, s in steps if t < end))
            for f, t in zip(frames, times, strict=True)
        ],
        'pick',
    )


def gap_at(result, checker: ArmGapChecker, t: float) -> float:
    """
    The smallest gap between any two arms (and the apples they carry) at time t.
    """
    radii = result.scene.row.apple_radii
    for arm in result.arms:
        held = [
            p.apple
            for p in result.picks
            if p.arm == arm and p.outcome == 'picked' and p.t_detach <= t < p.t_release
        ]
        checker.set_carrying(arm, float(radii[held[0]]) if held else None)
    return checker.gap({a: result.arm_q(t, a) for a in result.arms})


def gif_arms_close(runs) -> None:
    """
    The arms at their closest, with the live gap between them. Rule: the moment the gap
    is smallest while the vehicle is in the middle of the row (sampled every 0.25 s).
    """
    result = runs['joint schedule']
    checker = ArmGapChecker(result.scene, strict=True)
    scan = np.arange(result.vehicle.t_at(MIDDLE[0]), result.vehicle.t_at(MIDDLE[1]), 0.25)
    t = min(scan, key=lambda s: gap_at(result, checker, s))
    print(f'closest at t = {t:.1f} s: {100 * gap_at(result, checker, t):.1f} cm')
    times = clip_times(t - 4.0, t + 4.0, 1.0)
    frames = render(result, times, camera='chase', crop=CHASE_CROP)
    out = []
    for raw, s in zip(frames, times, strict=True):
        gap = gap_at(result, checker, s)
        frame = text(raw, f'Closest gap between arms: {100 * gap:.1f} cm')
        out.append(text(frame, 'Must stay over 2 cm', right=True, bottom=True))
    write_gif(out, 'arms-close')


def minus(intervals, cut) -> list[tuple[float, float]]:
    """
    The parts of the intervals outside every interval of `cut`.
    """
    out = []
    for s, e in intervals:
        pieces = [(s, e)]
        for cs, ce in cut:
            pieces = [
                piece
                for ps, pe in pieces
                for piece in ((ps, min(pe, cs)), (max(ps, ce), pe))
                if piece[1] - piece[0] > 1e-9
            ]
        out += pieces
    return out


def gif_windows(runs) -> None:
    """
    The front arm's pick windows as the vehicle drives on: a window is solid while open.
    Rule: the 10 apples whose windows start nearest the middle of the row.
    """
    result = runs['joint schedule']
    _, job = RUNS['joint schedule']
    windows, _ = windows_for(job, result.scene)
    apples = [
        a
        for a in range(result.scene.row.n_apples)
        if windows.union(a, 0, obstacles=False)
        and MIDDLE[0] <= result.scene.row.apples[a, 0] <= MIDDLE[1]
    ]
    blind = {a: windows.union(a, 0, obstacles=False) for a in apples}
    aware = {a: windows.union(a, 0) for a in apples}
    apples.sort(key=lambda a: blind[a][0][0])
    shown = apples[len(apples) // 2 - 5 : len(apples) // 2 + 5]
    x0 = min(blind[a][0][0] for a in shown) - 0.05
    x1 = max(blind[a][-1][1] for a in shown) + 0.05
    pulls = {
        p.apple: (result.vehicle_x(p.t_contact), result.vehicle_x(p.t_detach))
        for p in result.picks
        if p.arm == 0 and p.outcome == 'picked'
    }

    fig, ax = plt.subplots(figsize=(4.8, 3.0), dpi=100)
    bars = []  # (interval, its bar) for every window that branches leave open
    for y, a in enumerate(shown):
        blocked = [(s, e - s) for s, e in minus(blind[a], aware[a])]
        ax.broken_barh(blocked, (y - 0.35, 0.7), color=GREY)
        for s, e in aware[a]:
            bars.append(((s, e), ax.broken_barh([(s, e - s)], (y - 0.35, 0.7), color=BLUE)))
    ax.set_xlim(x0, x1)
    ax.set_ylim(len(shown) - 0.4, -0.6)
    ax.set_yticks([])
    ax.set_ylabel('apples', fontsize=9)
    ax.set_xlabel('vehicle position along the row (m)', fontsize=9)
    ax.tick_params(labelsize=8)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.legend(
        handles=[
            Patch(color=BLUE, label='can pick'),
            Patch(color=GREY, label='blocked by branches'),
            Line2D([], [], color='black', marker='o', ls='', label='picked here'),
        ],
        loc='lower left',
        fontsize=8,
        frameon=False,
        ncols=3,
        bbox_to_anchor=(0.0, 1.0),
        borderaxespad=0.2,
    )
    fig.tight_layout()
    canvas = FigureCanvasAgg(fig)
    line = ax.axvline(x0, color=INK_HEX, lw=1.5)
    done = set()
    frames = []
    for x in np.linspace(x0, x1, 100):
        line.set_xdata([x, x])
        for (s, e), bar in bars:
            bar.set_alpha(1.0 if s <= x <= e else 0.3)
        for y, a in enumerate(shown):
            if a in pulls and a not in done and pulls[a][0] <= x:
                done.add(a)
                ax.plot([sum(pulls[a]) / 2], [y], color='black', marker='o', ms=6)
        canvas.draw()
        frames.append(np.asarray(canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    write_gif(frames + [frames[-1]] * 15, 'windows')


def gif_blind(runs) -> None:
    """
    Obstacle blind touches a branch: the arm stops, backs out, and the apple is lost.
    Rule: the front arm's first touch in the middle of the row.
    """
    result = runs['obstacle blind']
    p = next(
        p
        for p in sorted(result.picks, key=lambda p: p.t_hit or np.inf)
        if p.arm == 0 and p.t_hit is not None and in_middle(result, p)
    )
    times = clip_times(p.t_hit - 5.0, p.t_hit + 6.0, 1.5)
    frames = render(result, times, camera='front arm', crop=(0.05, 0.95, 0.05, 0.95))
    out = []
    for raw, t in zip(frames, times, strict=True):
        frame = text(raw, 'Planner that ignores branches')
        if t >= p.t_hit:
            frame = text(frame, 'Touched a branch: stop, apple lost', bottom=True)
        out.append(frame)
    write_gif(out, 'obstacle-blind')


def gif_wait_outside(runs) -> None:
    """
    The joint schedule against wait outside on the same row. Rule: 90 s from when the
    vehicle is at 4 m.
    """
    js = runs['joint schedule']
    t0 = js.vehicle.t_at(4.0)
    panels = [(js, 'Joint schedule (ours)'), (runs['wait outside'], 'Wait outside')]
    write_gif(
        versus(panels, t0, t0 + 90.0, 9.0),
        'joint-vs-wait-outside',
        fps=STACKED_FPS,
        colors=STACKED_COLORS,
    )


def gif_stop_and_go(runs) -> None:
    """
    Picking while moving against stopping to pick. Rule: from the first stop at or after
    4 m to the arrival at the next one, a full stop-and-go cycle.
    """
    sg = runs['stop and go']
    k = next(k for k, (_, x) in enumerate(sg.vehicle.stops) if x >= 4.0)
    t0, t1 = sg.vehicle.stops[k][0], sg.vehicle.stops[k + 1][0]
    speedup = float(round((t1 - t0) / 12.0))  # about 12 s of GIF
    print(f'stop-and-go cycle: {t1 - t0:.0f} s, played at {speedup:.0f}x')
    panels = [(runs['joint schedule'], 'Moving'), (sg, 'Stop and go')]
    write_gif(
        versus(panels, t0, t1 + 2.0, speedup),
        'moving-vs-stop-and-go',
        fps=STACKED_FPS,
        colors=STACKED_COLORS,
    )


def side_camera(result, t):
    """
    A camera from the road side, far enough back to show a 5 m machine, following it.
    """
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = (result.vehicle_x(t), -0.3, 1.3)
    cam.distance = 5.4
    cam.azimuth = 90.0
    cam.elevation = -14.0
    return cam


def gif_separated(runs) -> None:
    """
    Overlapping arms against arms too far apart to meet, seen from the same distance.
    Rule: 60 s from when the vehicle is at 4 m.
    """
    js, sep = runs['joint schedule'], runs['separated']
    t0 = js.vehicle.t_at(4.0)

    def machine(result) -> str:
        layout = result.scene.layout
        return f'{(layout.n_arms - 1) * layout.arm_spacing + 2 * layout.deck_overhang:.1f} m'

    panels = [(js, f'Overlapping: {machine(js)} long'), (sep, f'Apart: {machine(sep)} long')]
    crop = (0.18, 0.86, 0.0, 1.0)
    write_gif(
        versus(panels, t0, t0 + 60.0, 6.0, camera=side_camera, crop=crop),
        'overlap-vs-apart',
        fps=STACKED_FPS,
        colors=STACKED_COLORS,
    )


GIFS = {
    'pick': (gif_pick, ['joint schedule']),
    'arms-close': (gif_arms_close, ['joint schedule']),
    'windows': (gif_windows, ['joint schedule']),
    'obstacle-blind': (gif_blind, ['obstacle blind']),
    'wait-outside': (gif_wait_outside, ['joint schedule', 'wait outside']),
    'stop-and-go': (gif_stop_and_go, ['joint schedule', 'stop and go']),
    'separated': (gif_separated, ['joint schedule', 'separated']),
}


def main():
    """
    Rerun the runs, then make the GIFs.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--runs-only', action='store_true', help='only rerun and cache the runs')
    parser.add_argument('--only', choices=sorted(GIFS), action='append', help='repeatable')
    args = parser.parse_args()

    if args.runs_only:
        with ProcessPoolExecutor(max_workers=len(RUNS)) as pool:
            for name in pool.map(run_quietly, RUNS):
                print(f'{name}: ready', flush=True)
        return
    names = args.only or list(GIFS)
    runs = {}
    for name in names:
        make, needs = GIFS[name]
        for run_name in needs:
            if run_name not in runs:
                runs[run_name] = run(run_name)
        make(runs)


if __name__ == '__main__':
    main()
