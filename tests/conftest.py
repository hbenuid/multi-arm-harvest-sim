"""
Shared test setup.
"""

import os

# Headless rendering: EGL works on this machine without a display.
os.environ.setdefault('MUJOCO_GL', 'egl')

import pytest  # noqa: E402

from harvest.orchard import RowConfig, generate_row  # noqa: E402
from harvest.scene import build_scene  # noqa: E402


@pytest.fixture(scope='session')
def row():
    return generate_row(RowConfig(), seed=1)


@pytest.fixture(scope='session')
def scene(row):
    """
    Two arms beside a typical row.
    """
    return build_scene(row)


@pytest.fixture(scope='session')
def bare_scene():
    """
    Two arms and the vehicle, no row.
    """
    return build_scene(None)


# A point between the two arms both can reach with the cup pointing along the row.
FACING_POINT = (0.0, -0.25, 1.75)


@pytest.fixture(scope='session')
def facing_cups(bare_scene):
    """
    Joint angles that put the two arms' cups face to face along the row, `gap` apart.

    Optional carried apples (radii r0, r1) sit on the cups, between them; the gap is then
    between whatever faces each other (lip or apple surface). Of the IK solutions, the
    first pair where those facing parts are the closest parts of the two arms.
    """
    import numpy as np

    from harvest.collision import ArmGapChecker, CollisionChecker, safe_ik
    from harvest.kinematics import pick_pose

    x = np.array([1.0, 0.0, 0.0])
    p = np.array(FACING_POINT)
    alone = {arm: CollisionChecker(bare_scene, arms=[arm]) for arm in (0, 1)}
    gaps = ArmGapChecker(bare_scene, strict=True)

    def make(gap, r0=None, r1=None):
        lip0 = p + (gap / 2 + 2 * (r0 or 0.0)) * x
        lip1 = p - (gap / 2 + 2 * (r1 or 0.0)) * x
        s0 = safe_ik(alone[0], 0, 0.0, pick_pose(lip0, 0.0, -x))
        s1 = safe_ik(alone[1], 1, 0.0, pick_pose(lip1, 0.0, x))
        expect = {
            'arm0/carried_apple' if r0 else 'arm0/tool',
            'arm1/carried_apple' if r1 else 'arm1/tool',
        }
        gaps.set_carrying(0, r0)
        gaps.set_carrying(1, r1)
        try:
            for a in s0:
                for b in s1:
                    q = {0: a.q, 1: b.q}
                    measured, n0, n1 = gaps.closest(q)
                    if {n0, n1} == expect and abs(measured - gap) < 1e-6:
                        return q
        finally:
            gaps.set_carrying(0, None)
            gaps.set_carrying(1, None)
        raise AssertionError(f'test setup: no facing configuration for gap {gap}')

    return make


# ------------------------------------------------------------------ whole-run safety replays
# Shared by the end-to-end tests of every method: they replay a finished run on their own,
# independently of the checks the planner made.


def replay_times(run, dt=0.002):
    import numpy as np

    return np.append(np.arange(0.0, run.end_time, dt), run.end_time)


def smallest_arm_gap(run, dt=0.002):
    """
    The smallest gap between the two arms over the run, apples at the cup included,
    from a fresh arm-to-arm check at the true clearance.
    """
    from harvest.collision import ArmGapChecker

    scene = run.scene
    gaps = ArmGapChecker(scene, strict=True, arms=run.arms)
    radii = scene.row.apple_radii
    smallest = float('inf')
    for t in replay_times(run, dt):
        for arm in run.arms:
            apple = run.timelines[arm].carried(t)
            gaps.set_carrying(arm, None if apple is None else float(radii[apple]))
        smallest = min(smallest, gaps.gap({arm: run.arm_q(t, arm) for arm in run.arms}))
    return smallest


def first_row_contact(run, arm, dt=0.002):
    """
    The first (segment kind, time) at which the arm comes closer than the true
    clearance to the moving row, or None.
    """
    import numpy as np

    from harvest.collision import CollisionChecker

    scene = run.scene
    checker = CollisionChecker(scene, arms=[arm], strict=True)
    radius = dict(enumerate(scene.row.apple_radii))
    for seg in run.timelines[arm].segments:
        checker.set_carrying(arm, seg.carrying, radius.get(seg.apple) if seg.carrying else None)
        for t in np.append(np.arange(seg.traj.start, seg.traj.end, dt), seg.traj.end):
            if checker.in_collision(run.vehicle_x(t), {arm: run.arm_q(t, arm)}):
                return seg.kind, float(t)
    return None


def joins_up(run, arm):
    import numpy as np

    segments = run.timelines[arm].segments
    for a, b in zip(segments, segments[1:], strict=False):
        if abs(b.traj.start - a.traj.end) > 1e-9:
            return False
        if np.max(np.abs(b.traj.q[0] - a.traj.q[-1])) > 1e-6:
            return False
    return True
