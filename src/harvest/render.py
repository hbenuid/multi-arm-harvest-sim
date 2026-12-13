"""
Video clips of a run (headless: set MUJOCO_GL=egl).
"""

from __future__ import annotations

import os

import imageio.v2 as imageio
import mujoco
import numpy as np

from harvest.sim import RunResult


def render_run(
    result: RunResult,
    path: str | os.PathLike,
    *,
    camera: str = 'front arm',
    fps: int = 30,
    speedup: float = 4.0,
    size: tuple[int, int] = (540, 960),  # height, width
    t_start: float = 0.0,
    t_end: float | None = None,
) -> int:
    """
    Write an mp4 of the run, `speedup` times faster than real time. Returns frames written.
    """
    scene = result.scene
    model = scene.model
    data = mujoco.MjData(model)
    t_end = result.end_time if t_end is None else min(t_end, result.end_time)
    times = np.arange(t_start, t_end, speedup / fps)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with (
        mujoco.Renderer(model, *size) as renderer,
        imageio.get_writer(path, fps=fps, codec='libx264', quality=7, macro_block_size=4) as out,
    ):
        for t in times:
            arm_q = {arm: result.arm_q(t, arm) for arm in result.arms}
            data.qpos[:] = scene.qpos(result.vehicle_x(t), arm_q)
            data.mocap_pos[scene.apple_mocap] = result.apple_positions(t)
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=scene.camera[camera])
            out.append_data(renderer.render())
    return len(times)
