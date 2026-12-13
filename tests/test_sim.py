"""
End-to-end tests of one arm harvesting a short row (through the same loop as two arms).

The run is checked as a whole, independently of how it was planned: one continuous motion
within the joint limits, nothing ever closer than allowed to the moving row (replayed here
with a fresh checker), the cup on the apple for the whole pull, and every pick inside a
window.
"""

import numpy as np
import pytest

from harvest.collision import CollisionChecker
from harvest.kinematics import approach_directions, branch_of, pick_pose
from harvest.orchard import RowConfig, generate_row
from harvest.scene import build_scene
from harvest.sim import RunSettings, run_single_arm
from harvest.trips import MotionLimits
from harvest.windows import compute_windows

SETTINGS = RunSettings(speed=0.03, seed=4)


@pytest.fixture(scope='module')
def setup():
    scene = build_scene(generate_row(RowConfig(length=0.6), seed=4), arms=[0])
    return scene, compute_windows(scene)


@pytest.fixture(scope='module')
def run(setup):
    scene, windows = setup
    return run_single_arm(scene, windows, settings=SETTINGS)


def test_the_run_picks_apples_and_accounts_for_every_one(run):
    s = run.summary()
    assert s['picked'] > 0
    attempted = {p.apple for p in run.picks}
    assert len(attempted) == len(run.picks), 'each apple is attempted at most once'
    assert attempted <= run.reachable
    assert s['picked'] + s['let go'] + s['never tried'] == s['reachable']
    assert 0 <= s['idle share'] < 1


def test_the_run_is_reproducible(setup, run):
    scene, windows = setup
    again = run_single_arm(scene, windows, settings=SETTINGS)
    assert [(p.apple, p.t_contact, p.t_detach, p.outcome) for p in again.picks] == [
        (p.apple, p.t_contact, p.t_detach, p.outcome) for p in run.picks
    ]
    other = run_single_arm(scene, windows, settings=RunSettings(speed=0.03, seed=5))
    assert [p.pull_time for p in other.picks] != [p.pull_time for p in run.picks]


def test_segments_join_up_into_one_continuous_motion(run):
    for a, b in zip(run.segments, run.segments[1:], strict=False):
        assert b.traj.start == pytest.approx(a.traj.end, abs=1e-9), (a.kind, b.kind)
        np.testing.assert_allclose(
            b.traj.q[0], a.traj.q[-1], atol=1e-6, err_msg=f'{a.kind}->{b.kind}'
        )
    # The first trip can only set off once the first plan is made.
    assert run.segments[0].kind == 'wait'
    assert run.segments[0].traj.start == 0.0
    first_move = next(s for s in run.segments if s.kind == 'transit out')
    assert first_move.traj.start >= SETTINGS.plan_budget - 1e-9


def test_the_whole_run_stays_within_joint_speed_and_acceleration_limits(run):
    limits = MotionLimits()
    dt = 0.004
    ts = np.arange(0, run.end_time, dt)
    qs = np.array([run.arm_q(t) for t in ts])
    v = np.diff(qs, axis=0) / dt
    a = np.diff(v, axis=0) / dt
    assert np.max(np.abs(v)) <= limits.vmax[0] * 1.02
    # Junctions between segments (for example landing on the apple) may change the
    # acceleration abruptly, but never the velocity, so accelerations stay bounded.
    assert np.max(np.abs(a)) <= limits.amax[0] * 1.1


def test_nothing_ever_comes_too_close_to_the_moving_row(setup, run):
    # A fresh checker and our own dense replay, separate from the planner's checks.
    scene, _ = setup
    checker = CollisionChecker(scene, arms=[0], strict=True)  # the true 2 cm clearance
    radius = dict(enumerate(scene.row.apple_radii))
    for seg in run.segments:
        checker.set_carrying(0, seg.carrying, radius.get(seg.apple) if seg.carrying else None)
        ts = np.arange(seg.traj.start, seg.traj.end, 0.002)
        for t in np.append(ts, seg.traj.end):
            assert not checker.in_collision(run.vehicle_x(t), {0: run.arm_q(t)}), (seg.kind, t)


def test_the_cup_stays_on_the_apple_for_the_whole_pull(setup, run):
    scene, _ = setup
    row = scene.row
    for p in run.picks:
        target = pick_pose(
            row.apples[p.apple], row.apple_radii[p.apple], approach_directions()[p.direction]
        )
        # On the apple from landing until the arm backs off (the pull, then holding the
        # apple until the way back is clear).
        assert p.t_contact < p.t_detach <= p.t_leave <= p.t_reserved + 1e-9
        for t in np.linspace(p.t_contact, p.t_leave, 9):
            np.testing.assert_allclose(run.cup_pose(t), target, atol=1e-6)
        assert branch_of(run.arm_q(p.t_contact)) == p.branch


def test_the_pull_reservation_and_early_exits(run):
    longest = SETTINGS.pull_time[1]
    early = 0
    for p in run.picks:
        assert p.t_reserved <= p.t_contact + longest + 1e-9
        if p.t_leave < p.t_reserved - 1e-9:  # left early: only after planning the way back
            early += 1
            assert p.outcome == 'picked'
            assert p.t_leave >= p.t_detach + SETTINGS.plan_budget - 1e-9
    assert early == run.counts['early exits'] > 0


def test_one_plan_at_a_time(run):
    jobs = sorted(run.jobs, key=lambda j: j.start)
    for a, b in zip(jobs, jobs[1:], strict=False):
        assert b.start >= a.end - 1e-9
    assert all(j.end - j.start == pytest.approx(SETTINGS.plan_budget) for j in jobs)


def test_every_pull_lands_inside_its_window_and_lasts_as_drawn(setup, run):
    _, windows = setup
    lo, hi = SETTINGS.pull_time
    for p in run.picks:
        mode = [
            w
            for w in windows.windows(p.apple, 0)
            if (w.direction, w.branch) == (p.direction, p.branch)
            and w.start <= run.vehicle_x(p.t_contact) <= w.end
        ]
        assert mode, f'apple {p.apple} picked outside its windows'
        assert lo <= p.pull_time <= hi
        if p.outcome == 'picked':
            assert p.t_detach - p.t_contact == pytest.approx(p.pull_time)
            assert run.vehicle_x(p.t_detach) <= mode[0].end


def test_a_picked_apple_rides_on_the_cup_then_lies_in_the_bin(setup, run):
    scene, _ = setup
    layout = scene.layout
    for p in run.picks:
        if p.outcome != 'picked':
            continue
        t_mid = 0.5 * (p.t_detach + p.t_release)
        cup = run.cup_pose(t_mid)
        expected = cup[:3, 3] + scene.row.apple_radii[p.apple] * cup[:3, 2]
        np.testing.assert_allclose(run.apple_positions(t_mid)[p.apple], expected, atol=1e-9)
        t_after = p.t_release + 1.0
        inside = run.apple_positions(t_after)[p.apple] - [run.vehicle_x(t_after), 0, 0]
        center, (bx, by, bz) = layout.bin_center, layout.bin_size
        share = bx / layout.n_arms  # it lands on the arm's own share of the bin
        drop = layout.drop_point(run.arm)
        assert abs(inside[0] - drop[0]) < share / 2 and abs(inside[1] - center[1]) < by / 2
        assert center[2] - bz < inside[2] < center[2]
        np.testing.assert_allclose(
            run.apple_positions(p.t_detach - 0.1)[p.apple], scene.row.apples[p.apple]
        )


def test_a_pull_that_runs_too_long_makes_the_arm_let_go_in_time(setup):
    scene, windows = setup
    stubborn = RunSettings(speed=0.08, pull_time=(30.0, 30.0), seed=4)
    run = run_single_arm(scene, windows, settings=stubborn)
    assert run.picks and all(p.outcome == 'let go' for p in run.picks)
    for p in run.picks:
        mode = [
            w
            for w in windows.windows(p.apple, 0)
            if (w.direction, w.branch) == (p.direction, p.branch)
            and w.start <= run.vehicle_x(p.t_contact) <= w.end
        ][0]
        # Let go early enough that even the slowest retreat ends inside the window.
        trip = stubborn.trip
        slowest = (trip.retreat_time * max(trip.slow_downs) + trip.sync_time) * stubborn.speed
        assert run.vehicle_x(p.t_detach) <= mode.end - slowest - stubborn.window_margin + 1e-6
        # Nothing is carried, and the apple stays on the tree.
        np.testing.assert_allclose(
            run.apple_positions(run.end_time)[p.apple], scene.row.apples[p.apple]
        )
