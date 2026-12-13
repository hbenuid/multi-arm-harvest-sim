"""
Tests for the arms' reach, the shared strip, fixed zones and the strip lock, and
end-to-end runs of the three zone baselines (fixed zones, interlock, wait outside).
"""

import numpy as np
import pytest

from conftest import first_row_contact, joins_up, smallest_arm_gap
from harvest.collision import CollisionChecker, idle_limit_y, wall_side_extent
from harvest.coordination import MAX_DIP, Reservations, Timeline, hold
from harvest.orchard import Row, RowConfig, generate_row
from harvest.planners.zones import (
    APPLE_DEPTH,
    StripLock,
    clip_to_zones,
    edge_configuration,
    reach,
    zone_boundaries,
)
from harvest.scene import HarvesterLayout, build_scene
from harvest.sim import RunSettings, run_harvest
from harvest.trips import JointTrajectory, Segment
from harvest.windows import _ModeTest, compute_windows

LAYOUT = HarvesterLayout()
CLEARANCE = LAYOUT.clearance
SETTINGS = RunSettings(speed=0.03, seed=4)


@pytest.fixture(scope='module')
def strip_scene():
    return build_scene(None)


# ------------------------------------------------------------------ reach and the strip


def test_the_reach_is_mirrored_between_the_arms_and_the_strip_is_around_the_middle():
    r = reach(LAYOUT)
    for (lo0, hi0), (lo1, hi1) in zip(r.ranges[0], r.ranges[1], strict=True):
        assert lo0 == pytest.approx(-hi1, abs=0.003) and hi0 == pytest.approx(-lo1, abs=0.003)
    for arm in (0, 1):  # each arm reaches the wall in front of its own base
        x = LAYOUT.arm_mount(arm)[0]
        assert all(lo < x < hi for lo, hi in r.ranges[arm])
    lo, hi = r.strip()
    assert lo < zone_boundaries(LAYOUT)[0] < hi
    assert lo == pytest.approx(-hi, abs=0.003)
    assert r.covered() > LAYOUT.arm_spacing


def any_mode(test, apple_x_in_vehicle):
    """
    Does the arm have a pick mode for an apple at x = 0 that sits at this position in the
    vehicle frame?
    """
    x = -apple_x_in_vehicle
    return any(test.ok(x, d, b, True) for d in range(5) for b in test.states(x, d))


@pytest.mark.parametrize('height', [0.9, 1.5, 2.1])
def test_the_reach_matches_the_pick_test_itself(height):
    # An independent look with the windows' own mode test: just inside an arm's range at
    # this height it has a mode; 3 cm outside it has none.
    r = reach(LAYOUT)
    k = list(r.heights).index(height)
    row = Row(
        RowConfig(), -1, (), np.array([[0.0, APPLE_DEPTH, height]]), np.array([0.04]), np.array([0])
    )
    scene = build_scene(row)
    settings = compute_windows(scene, apples=[]).settings
    for arm in (0, 1):
        test = _ModeTest(scene, CollisionChecker(scene, arms=[arm]), arm, 0, settings)
        lo, hi = r.ranges[arm][k]
        assert any_mode(test, lo + 0.01) and any_mode(test, hi - 0.01)
        assert not any_mode(test, lo - 0.03) and not any_mode(test, hi + 0.03)


# ------------------------------------------------------------------ fixed zones


@pytest.fixture(scope='module')
def row_setup():
    scene = build_scene(generate_row(RowConfig(length=0.6), seed=4))
    return scene, compute_windows(scene)


def test_fixed_zones_cut_each_arms_windows_at_the_midpoint(row_setup):
    scene, windows = row_setup
    mid = zone_boundaries(scene.layout)[0]
    clipped = clip_to_zones(windows, scene.row, scene.layout)
    for w in clipped.aware:
        a = scene.row.apples[w.apple][0]
        original = [
            o
            for o in windows.windows(w.apple, w.arm)
            if (o.direction, o.branch) == (w.direction, w.branch)
            and o.start <= w.start
            and w.end <= o.end
        ]
        assert original, 'a clipped window lies inside an original one'
        for x in np.linspace(w.start, w.end, 5):
            if w.arm == 0:
                assert a - x >= mid - 1e-9  # the apple is in front of the midpoint
            else:
                assert a - x <= mid + 1e-9
    # Nothing is lost that an arm could reach in its own zone.
    for w in windows.aware:
        a = scene.row.apples[w.apple][0]
        inside = w.end > a - mid if w.arm == 1 else w.start < a - mid
        if inside:
            assert clipped.windows(w.apple, w.arm)


# ------------------------------------------------------------------ the strip lock


def cup_at(scene, arm, point, direction=(0.0, 1.0, 0.0)):
    from harvest.collision import safe_ik
    from harvest.kinematics import pick_pose

    sols = safe_ik(CollisionChecker(scene, arms=[arm]), arm, 0.0, pick_pose(point, 0.0, direction))
    assert sols, f'test setup: arm {arm} reaches {point}'
    return sols[0].q


def test_the_strip_is_the_shared_stretch_near_the_wall_and_never_the_bin(strip_scene):
    lock = StripLock.for_scene(strip_scene)
    q_in = cup_at(strip_scene, 0, [0.0, -0.2, 1.6])
    q_far = cup_at(strip_scene, 0, [lock.hi + 0.2, -0.2, 1.6])
    q_back = cup_at(strip_scene, 0, [0.0, -0.5, 1.6])  # behind the line idle arms keep
    from harvest.collision import release_configuration

    q_bin = release_configuration(CollisionChecker(strip_scene, arms=[0]), 0)
    assert len(lock.strips) == 1  # two arms share one strip
    assert list(lock.inside(0, np.array([q_in, q_far, q_back, q_bin]))[:, 0]) == [
        True,
        False,
        False,
        False,
    ]


def test_holds_are_padded_and_ignore_waiting(strip_scene):
    lock = StripLock.for_scene(strip_scene)
    q_in = cup_at(strip_scene, 0, [0.0, -0.2, 1.6])
    q_out = cup_at(strip_scene, 0, [lock.hi + 0.25, -0.2, 1.6])
    segments = [
        Segment('in', JointTrajectory.hold(q_in, 2.0, 3.0)),
        Segment('wait', JointTrajectory.hold(q_in, 3.0, 9.0)),  # waiting never counts
        Segment('out', JointTrajectory.hold(q_out, 9.0, 10.0)),
    ]
    (lo, hi), *rest = lock.held(0, segments)[0]
    assert not rest
    assert lo == pytest.approx(2.0 - lock.pad, abs=lock.dt + 1e-9)
    assert hi == pytest.approx(3.0 + lock.pad, abs=lock.dt + 1e-9)


def test_a_trip_into_a_held_strip_conflicts_until_the_hold_ends(strip_scene):
    lock = StripLock.for_scene(strip_scene)
    q0_in = cup_at(strip_scene, 0, [0.1, -0.2, 1.6])
    q1_in = cup_at(strip_scene, 1, [-0.1, -0.2, 1.6])
    q1_out = cup_at(strip_scene, 1, [lock.lo - 0.25, -0.2, 1.6])
    res = Reservations(
        strip_scene,
        {0: Timeline(0, q0_in, 0.0, [hold('pull', q0_in, 0.0, 4.0)]), 1: Timeline(1, q1_out, 0.0)},
    )
    entering = [hold('in', q1_in, 0.0, 1.0)]
    assert lock.conflict(1, entering, res) == pytest.approx(4.0 + lock.pad, abs=lock.dt + 1e-9)
    later = [hold('wait', q1_out, 0.0, 6.0), hold('in', q1_in, 6.0, 7.0)]
    assert lock.conflict(1, later, res) is None
    outside = [hold('out', q1_out, 0.0, 5.0)]
    assert lock.conflict(1, outside, res) is None


def test_the_edge_waiting_poses_are_outside_the_strip_and_out_of_the_rows_reach(strip_scene):
    lock = StripLock.for_scene(strip_scene)
    for arm in (0, 1):
        checker = CollisionChecker(strip_scene, arms=[arm], strict=True)
        q = edge_configuration(CollisionChecker(strip_scene, arms=[arm]), arm, lock)
        assert not checker.in_collision(0.0, {arm: q})
        assert wall_side_extent(checker, arm, q) <= idle_limit_y(strip_scene)
        cup = strip_scene.layout.arm_mount(arm) + strip_scene.kinematics.fk(q)[:3, 3]
        assert not (lock.lo <= cup[0] <= lock.hi)
        assert np.sign(cup[0]) == strip_scene.layout.outward(arm)  # on its own side


# ------------------------------------------------------------------ the baselines, end to end


@pytest.fixture(scope='module', params=['fixed zones', 'interlock', 'wait outside'])
def run(request, row_setup):
    scene, windows = row_setup
    settings = RunSettings(speed=SETTINGS.speed, seed=SETTINGS.seed, method=request.param)
    return request.param, run_harvest(scene, windows, settings)


def test_every_baseline_picks_with_both_arms_and_stays_safe(run):
    method, result = run
    s = result.summary(arm_gap=False)
    assert s['picked by arm 0'] > 0 and s['picked by arm 1'] > 0
    assert smallest_arm_gap(result) >= CLEARANCE - MAX_DIP
    for arm in (0, 1):
        assert joins_up(result, arm)
        assert first_row_contact(result, arm) is None, method


def test_fixed_zones_keep_each_arm_on_its_side_of_the_midpoint(run):
    method, result = run
    if method != 'fixed zones':
        pytest.skip('fixed zones only')
    mid = zone_boundaries(result.scene.layout)[0]
    for p in result.picks:
        a = result.scene.row.apples[p.apple][0]
        for t in np.linspace(p.t_contact, p.t_leave, 5):
            r = a - result.vehicle_x(t)
            assert (r >= mid - 1e-9) if p.arm == 0 else (r <= mid + 1e-9)


def test_with_a_strip_lock_the_two_cups_are_never_in_the_strip_together(run):
    method, result = run
    if method == 'fixed zones':
        pytest.skip('strip lock only')
    lock = StripLock.for_scene(result.scene)
    ts = np.arange(0.0, result.end_time, 0.01)
    inside = {
        arm: lock.inside(arm, np.array([result.arm_q(t, arm) for t in ts]))[:, 0] for arm in (0, 1)
    }
    assert inside[0].any() and inside[1].any()
    assert not (inside[0] & inside[1]).any()
    # One leaves at least two pads (less the sampling) before the other enters.
    switches = []
    for k in range(1, len(ts)):
        for arm in (0, 1):
            if inside[arm][k] and not inside[arm][k - 1]:
                switches.append((ts[k], arm, 'in'))
            if inside[arm][k - 1] and not inside[arm][k]:
                switches.append((ts[k - 1], arm, 'out'))
    switches.sort()
    for (t_a, arm_a, what_a), (t_b, arm_b, what_b) in zip(switches, switches[1:], strict=False):
        if what_a == 'out' and what_b == 'in' and arm_a != arm_b:
            assert t_b - t_a >= 2 * lock.pad - 3 * lock.dt


def test_wait_outside_waits_at_the_edge_out_of_the_rows_reach(run):
    method, result = run
    if method != 'wait outside':
        pytest.skip('wait outside only')
    edges = [
        s for arm in (0, 1) for s in result.timelines[arm].segments if s.kind == 'wait at edge'
    ]
    assert edges, 'on this row some trip waits at the edge'
    limit = idle_limit_y(result.scene)
    for arm in (0, 1):
        checker = CollisionChecker(result.scene, arms=[arm])
        for s in result.timelines[arm].segments:
            if s.kind == 'wait at edge':
                assert wall_side_extent(checker, arm, s.traj.q[0]) <= limit
