"""
Render a picture of the scene: a random row, with arm 0 reaching for an apple.

    uv run python scripts/render_scene.py                 # -> results/scene.png
    uv run python scripts/render_scene.py --seed 4 --branches dense --out /tmp/x.png

The other arms wait over the bin; arm 0 (the front arm) holds its cup on the first apple
(from the middle of the row onward) it can reach straight on without a collision.

    uv run python scripts/render_scene.py --arms 3   # the layout of the sweep
"""

import argparse
import os

os.environ.setdefault('MUJOCO_GL', 'egl')

import imageio.v3 as iio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from harvest.collision import CollisionChecker, release_configuration, safe_ik  # noqa: E402
from harvest.kinematics import pick_pose  # noqa: E402
from harvest.orchard import BRANCH_DENSITIES, RowConfig, generate_row  # noqa: E402
from harvest.paths import RESULTS_DIR  # noqa: E402
from harvest.scene import HarvesterLayout, build_scene  # noqa: E402


def main():
    """
    Render the scene with the front arm on an apple and save the picture.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--branches', choices=sorted(BRANCH_DENSITIES), default='typical')
    parser.add_argument('--arms', type=int, default=2, help='arms on the vehicle')
    parser.add_argument('--out', default=str(RESULTS_DIR / 'scene.png'))
    args = parser.parse_args()

    row = generate_row(RowConfig(branches=BRANCH_DENSITIES[args.branches]), seed=args.seed)
    scene = build_scene(row, HarvesterLayout(n_arms=args.arms))
    checker = CollisionChecker(scene)
    q = {
        a: release_configuration(CollisionChecker(scene, arms=[a]), a) for a in range(1, args.arms)
    }
    checker.set_state(arm_q=q)

    mount_x = scene.layout.arm_mount(0)[0]
    for i in np.argsort(np.abs(row.apples[:, 0] - row.config.length / 2)):
        vehicle_x = row.apples[i, 0] - mount_x - 0.2
        pose = pick_pose(row.apples[i], row.apple_radii[i], [0.0, 1.0, 0.0])
        solutions = safe_ik(checker, 0, vehicle_x, pose)
        if solutions:
            q[0] = solutions[0].q
            break
    else:
        raise SystemExit('no apple in this row is reachable straight on')

    data = mujoco.MjData(scene.model)
    data.qpos[:] = scene.qpos(vehicle_x, q)
    mujoco.mj_forward(scene.model, data)
    with mujoco.Renderer(scene.model, 540, 960) as renderer:
        frames = []
        for camera in ('chase', 'overview'):
            renderer.update_scene(data, camera=scene.camera[camera])
            frames.append(renderer.render())
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    iio.imwrite(args.out, np.concatenate(frames, axis=1))
    print(f'apple {i} at x = {row.apples[i, 0]:.2f} m; wrote {args.out}')


if __name__ == '__main__':
    main()
