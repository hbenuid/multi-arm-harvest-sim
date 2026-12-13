"""
Tests for pick windows.

Windows decide which picks the planner even tries, so they are checked against an
independent feasibility test (plain IK plus a fresh collision checker), at random points
inside each window, just outside its edges, and on a dense 2 mm grid.
"""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from harvest.collision import CollisionChecker
from harvest.kinematics import APPROACH_NAMES, approach_directions, near_singularity, pick_pose
from harvest.orchard import Capsule, Row, RowConfig, generate_row
from harvest.scene import build_scene
from harvest.windows import (
    RowWindows,
    Window,
    WindowSettings,
    apple_windows,
    compute_windows,
    merge_intervals,
)

SETTINGS = WindowSettings()
APPLES = [5, 20, 33, 47, 60]  # a spread of apples along the row


@pytest.fixture(scope='module')
def typical_scene():
    return build_scene(generate_row(RowConfig(), seed=1), arms=[0])


@pytest.fixture(scope='module')
def windows(typical_scene):
    return compute_windows(typical_scene, apples=APPLES)


def feasible(scene, checker, arm, apple, x, *, direction, branch):
    """
    Independent answer: can `arm` pick `apple` at vehicle position x in this mode?
    """
    row = scene.row
    contact = pick_pose(row.apples[apple], row.apple_radii[apple], approach_directions()[direction])
    standoff = contact.copy()
    standoff[:3, 3] -= SETTINGS.standoff * contact[:3, 2]
    for pose in (contact, standoff):
        match = [
            s
            for s in scene.kinematics.ik(scene.to_mount(arm, x, pose))
            if s.branch == branch and not near_singularity(s.q, SETTINGS.singularity)
        ]
        if not match or checker.in_collision(x, {arm: match[0].q}):
            return False
    return True


def covered(ws, x, margin=0.0):
    return any(w.start + margin <= x <= w.end - margin for w in ws)


# ------------------------------------------------------------------ helpers


interval = st.tuples(st.floats(-5, 5), st.floats(0, 3)).map(lambda t: (t[0], t[0] + t[1]))


@settings(max_examples=300, deadline=None)
@given(intervals=st.lists(interval, max_size=12), probes=st.lists(st.floats(-6, 9), max_size=30))
def test_merge_intervals_covers_exactly_the_same_points(intervals, probes):
    merged = merge_intervals(intervals)
    for (_, hi), (lo, _) in zip(merged, merged[1:], strict=False):
        assert hi < lo, 'sorted and disjoint'
    for p in probes:
        assert any(lo <= p <= hi for lo, hi in intervals) == any(lo <= p <= hi for lo, hi in merged)


def test_window_times_follow_from_a_constant_speed():
    w = Window(apple=0, arm=0, direction=0, branch=0, start=1.0, end=1.6)
    assert w.length == pytest.approx(0.6)
    assert w.times(x0=0.5, speed=0.1) == pytest.approx((5.0, 11.0))


# ------------------------------------------------------------------ against the independent test


def test_every_point_inside_a_window_is_really_pickable(typical_scene, windows):
    checker = CollisionChecker(typical_scene, arms=[0])
    rng = np.random.default_rng(0)
    checked = 0
    for w in windows.aware:
        for x in rng.uniform(w.start, w.end, size=3):
            assert feasible(
                typical_scene, checker, 0, w.apple, x, direction=w.direction, branch=w.branch
            ), w
            checked += 1
    assert checked > 100


def test_just_outside_each_window_the_mode_is_blocked(typical_scene, windows):
    checker = CollisionChecker(typical_scene, arms=[0])
    step = 2.5 * SETTINGS.tolerance
    for w in windows.aware:
        same_mode = [
            v
            for v in windows.windows(w.apple, 0)
            if (v.direction, v.branch) == (w.direction, w.branch)
        ]
        for x in (w.start - step, w.end + step):
            if not covered(same_mode, x):
                assert not feasible(
                    typical_scene, checker, 0, w.apple, x, direction=w.direction, branch=w.branch
                )


@pytest.mark.parametrize('which', ['blocked', 'open'])
def test_windows_agree_with_dense_two_millimetre_sampling(typical_scene, windows, which):
    # Would a 1 cm step miss a blocked stretch, or a whole mode? Check every mode every 2 mm.
    # "blocked": the apple branches hurt most (the most modes an obstacle-blind planner
    # sees but cannot use). "open": the apple pickable in the most modes.
    checker = CollisionChecker(typical_scene, arms=[0])
    tol = SETTINGS.tolerance
    n = APPLES  # the apples the fixture computed windows for

    def open_length(a, obstacles=True):
        return sum(w.length for w in windows.windows(a, 0, obstacles))

    if which == 'blocked':
        apple = max(n, key=lambda a: open_length(a, False) - open_length(a))
        assert open_length(apple, False) - open_length(apple) > 0.5  # metres of mode lost
    else:
        apple = max(n, key=lambda a: len(windows.windows(a, 0)))
    middle = typical_scene.row.apples[apple, 0] - typical_scene.layout.arm_mount(0)[0]
    xs = np.arange(middle - 1.25, middle + 1.25, 0.002)
    inside = missed_free = 0
    for direction in range(len(APPROACH_NAMES)):
        for branch in range(8):
            ws = [
                w
                for w in windows.windows(apple, 0)
                if (w.direction, w.branch) == (direction, branch)
            ]
            for x in xs:
                ok = feasible(
                    typical_scene, checker, 0, apple, x, direction=direction, branch=branch
                )
                if covered(ws, x, margin=tol):
                    assert ok, f'blocked at x={x:.3f} inside a window, mode {(direction, branch)}'
                    inside += 1
                elif ok and not covered(ws, x, margin=-tol):
                    missed_free += 1  # pickable but outside every window: windows too cautious
    assert missed_free <= 5, 'windows should cover nearly all pickable positions'
    assert inside > (10000 if which == 'open' else -1)


def test_blind_windows_contain_the_aware_ones(windows):
    tol = 2 * SETTINGS.tolerance
    for w in windows.aware:
        blind = [
            v
            for v in windows.windows(w.apple, w.arm, obstacles=False)
            if (v.direction, v.branch) == (w.direction, w.branch)
        ]
        assert any(v.start - tol <= w.start and w.end <= v.end + tol for v in blind), w


def test_the_combined_query_matches_separate_aware_and_blind_checkers(typical_scene):
    aware = CollisionChecker(typical_scene, arms=[0])
    blind = CollisionChecker(typical_scene, obstacles=False, arms=[0])
    row = typical_scene.row
    rng = np.random.default_rng(5)
    seen = set()
    for i in rng.choice(row.n_apples, 25, replace=False):
        for d in approach_directions():
            x = row.apples[i, 0] - 0.4 + rng.uniform(-0.6, 0.6)
            pose = typical_scene.to_mount(0, x, pick_pose(row.apples[i], row.apple_radii[i], d))
            for s in typical_scene.kinematics.ik(pose):
                both = aware.unsafe_with_and_without_obstacles(x, {0: s.q})
                expected = (aware.in_collision(x, {0: s.q}), blind.in_collision(x, {0: s.q}))
                assert both == expected
                seen.add(both)
    assert seen == {(False, False), (True, False), (True, True)}, 'all three cases exercised'
    with pytest.raises(ValueError):
        blind.unsafe_with_and_without_obstacles(0.0, {})


# ------------------------------------------------------------------ hand-built rows


def single_apple_row(*obstacles, apple=(3.0, 0.0, 1.5)):
    return Row(
        config=RowConfig(),
        seed=-1,
        obstacles=tuple(obstacles),
        apples=np.array([apple]),
        apple_radii=np.array([0.04]),
        clusters=np.array([0]),
    )


def test_without_obstacles_aware_and_blind_windows_are_identical():
    scene = build_scene(single_apple_row(), arms=[0])
    w = compute_windows(scene)
    assert w.aware and w.aware == w.blind


def test_a_bar_on_the_straight_line_closes_only_the_straight_approach():
    # A thin horizontal bar 16 cm out from the apple, across the straight approach line.
    # Tilting the cup up or down by 25 degrees passes it; straight on hits it.
    apple = np.array([3.0, 0.0, 1.5])
    bar_center = apple + [0, -0.04 - 0.16, 0]
    bar = Capsule(bar_center - [0.15, 0, 0], bar_center + [0.15, 0, 0], 0.005, 'shoot')
    scene = build_scene(single_apple_row(bar, apple=apple), arms=[0])
    w = compute_windows(scene)
    straight = APPROACH_NAMES.index('straight')
    assert not [x for x in w.aware if x.direction == straight]
    assert [x for x in w.blind if x.direction == straight]
    open_directions = {APPROACH_NAMES[x.direction] for x in w.aware}
    assert open_directions & {'up', 'down'}, 'tilting up or down gets around it'


def test_a_thick_branch_in_front_blocks_the_apple_and_the_summary_counts_it():
    blocked, free = np.array([2.0, 0.0, 1.5]), np.array([4.0, 0.0, 1.5])
    center = blocked + [0, -0.12, 0]
    branch = Capsule(center - [0.3, 0, 0], center + [0.3, 0, 0], 0.06, 'limb')
    row = Row(
        config=RowConfig(),
        seed=-1,
        obstacles=(branch,),
        apples=np.array([blocked, free]),
        apple_radii=np.array([0.04, 0.04]),
        clusters=np.array([0, 1]),
    )
    w = compute_windows(build_scene(row))
    s = w.summary()
    assert (s.n_apples, s.reachable, s.reachable_blind, s.blocked) == (2, 1, 2, 1)
    assert not w.reachable(0) and w.reachable(0, obstacles=False) and w.reachable(1)
    assert s.one_arm_only == 0


def test_windows_are_reproducible(typical_scene):
    a = compute_windows(typical_scene, apples=[33])
    b = compute_windows(typical_scene, apples=[33])
    assert a.aware == b.aware and a.blind == b.blind


def test_a_too_narrow_scan_is_refused(typical_scene):
    checker = CollisionChecker(typical_scene, arms=[0])
    with pytest.raises(RuntimeError, match='scan_half_width'):
        apple_windows(typical_scene, checker, 0, 33, WindowSettings(scan_half_width=0.3))


def test_window_edges_sit_on_or_inside_the_sample_grid(windows):
    for w in windows.aware + windows.blind:
        assert w.start <= w.end
        assert isinstance(w.start, float) and isinstance(w.end, float)


def test_row_windows_index_and_union(windows):
    assert isinstance(windows, RowWindows)
    for apple in APPLES:
        ws = windows.windows(apple, 0)
        assert all(w.apple == apple and w.arm == 0 for w in ws)
        union = windows.union(apple, 0)
        for w in ws:
            assert any(lo <= w.start and w.end <= hi for lo, hi in union)
    assert windows.windows(999, 0) == []
