"""
End-to-end tests of two arms sharing a short row by taking turns.

The run is checked as a whole, independently of how it was planned: a fresh arm-to-arm
check replays both arms every 2 ms (apples at the cup included), MuJoCo's own contact
detection confirms the arms never touch, each arm stays clear of the moving row, and the
rules of the plan hold: one planner, one plan at a time; every pull inside its reservation
and its window; an early exit only after the way back was planned.
"""

from typing import Any, cast

import numpy as np
import pytest

from harvest.collision import ArmGapChecker, CollisionChecker
from harvest.coordination import MAX_DIP
from harvest.kinematics import approach_directions, branch_of, pick_pose
from harvest.orchard import RowConfig, generate_row
from harvest.planners.take_turns import TripPlan, choose
from harvest.scene import HarvesterLayout, build_scene
from harvest.sim import RunSettings, run_harvest
from harvest.trips import MotionLimits
from harvest.windows import compute_windows

SETTINGS = RunSettings(speed=0.03, seed=4)
CLEARANCE = HarvesterLayout().clearance


@pytest.fixture(scope='module')
def setup():
    scene = build_scene(generate_row(RowConfig(length=0.6), seed=4))
    return scene, compute_windows(scene)


@pytest.fixture(scope='module')
def run(setup):
    scene, windows = setup
    return run_harvest(scene, windows, SETTINGS)


def replay_times(run, dt=0.002):
    return np.append(np.arange(0.0, run.end_time, dt), run.end_time)


def test_both_arms_pick_and_every_apple_is_accounted_for(run):
    s = run.summary(arm_gap=False)
    assert s['picked by arm 0'] > 0 and s['picked by arm 1'] > 0
    picked = [p.apple for p in run.picks if p.outcome == 'picked']
    assert len(picked) == len(set(picked)), 'an apple is picked once'
    tries = [(p.arm, p.apple) for p in run.picks]
    assert len(tries) == len(set(tries)), 'an arm tries an apple at most once'
    for apple in {p.apple for p in run.picks}:
        attempts = [p for p in run.picks if p.apple == apple]
        # A second arm only tries an apple the first one let go of, after it did.
        for first, second in zip(attempts, attempts[1:], strict=False):
            assert first.outcome == 'let go' and second.t_contact > first.t_detach
    assert (
        s['picked']
        + s['never tried']
        + len({p.apple for p in run.picks if p.outcome == 'let go'} - set(picked))
        == s['reachable']
    )


def test_the_run_is_reproducible(setup, run):
    scene, windows = setup
    again = run_harvest(scene, windows, SETTINGS)
    key = [(p.arm, p.apple, p.t_contact, p.t_detach, p.t_leave) for p in run.picks]
    assert key == [(p.arm, p.apple, p.t_contact, p.t_detach, p.t_leave) for p in again.picks]


def test_the_arms_never_come_closer_than_the_clearance(setup, run):
    # A fresh arm-to-arm check at the true 2 cm, every 2 ms, apples at the cup included.
    scene, _ = setup
    gaps = ArmGapChecker(scene, strict=True)
    radii = scene.row.apple_radii
    smallest = np.inf
    for t in replay_times(run):
        for arm in (0, 1):
            apple = run.timelines[arm].carried(t)
            gaps.set_carrying(arm, None if apple is None else float(radii[apple]))
        smallest = min(smallest, gaps.gap({arm: run.arm_q(t, arm) for arm in (0, 1)}))
    assert smallest >= CLEARANCE - MAX_DIP
    assert run.closest_arm_gap() == pytest.approx(smallest, abs=0.002)


def test_mujoco_never_sees_the_arms_touch(setup, run):
    scene, _ = setup
    ordinary = CollisionChecker(scene, obstacles=False)
    for t in replay_times(run, 0.005):
        q = {arm: run.arm_q(t, arm) for arm in (0, 1)}
        contacts = ordinary.contacts(run.vehicle_x(t), q)
        assert not [c for c in contacts if c.geom1[:4] == 'arm0' and c.geom2[:4] == 'arm1']
        assert not [c for c in contacts if c.geom1[:4] == 'arm1' and c.geom2[:4] == 'arm0']


@pytest.mark.parametrize('arm', [0, 1])
def test_each_arm_stays_clear_of_the_moving_row(setup, run, arm):
    scene, _ = setup
    checker = CollisionChecker(scene, arms=[arm], strict=True)
    radius = dict(enumerate(scene.row.apple_radii))
    for seg in run.timelines[arm].segments:
        checker.set_carrying(arm, seg.carrying, radius.get(seg.apple) if seg.carrying else None)
        for t in np.append(np.arange(seg.traj.start, seg.traj.end, 0.002), seg.traj.end):
            assert not checker.in_collision(run.vehicle_x(t), {arm: run.arm_q(t, arm)}), (
                arm,
                seg.kind,
                t,
            )


@pytest.mark.parametrize('arm', [0, 1])
def test_each_arm_moves_continuously_within_its_limits(run, arm):
    segments = run.timelines[arm].segments
    for a, b in zip(segments, segments[1:], strict=False):
        assert b.traj.start == pytest.approx(a.traj.end, abs=1e-9)
        np.testing.assert_allclose(b.traj.q[0], a.traj.q[-1], atol=1e-6)
    limits = MotionLimits()
    dt = 0.004
    ts = np.arange(0, run.end_time, dt)
    qs = np.array([run.arm_q(t, arm) for t in ts])
    v = np.diff(qs, axis=0) / dt
    assert np.max(np.abs(v)) <= limits.vmax[0] * 1.02
    assert np.max(np.abs(np.diff(v, axis=0) / dt)) <= limits.amax[0] * 1.1


def test_every_pull_is_inside_its_window_and_its_reservation(setup, run):
    scene, windows = setup
    row = scene.row
    for p in run.picks:
        mode = [
            w
            for w in windows.windows(p.apple, p.arm)
            if (w.direction, w.branch) == (p.direction, p.branch)
            and w.start <= run.vehicle_x(p.t_contact) <= w.end
        ]
        assert mode, f'apple {p.apple} picked by arm {p.arm} outside its windows'
        assert p.t_contact < p.t_detach <= p.t_leave <= p.t_reserved + 1e-9
        assert p.t_reserved <= p.t_contact + SETTINGS.pull_time[1] + 1e-9
        assert run.vehicle_x(p.t_leave) <= mode[0].end
        target = pick_pose(
            row.apples[p.apple], row.apple_radii[p.apple], approach_directions()[p.direction]
        )
        for t in np.linspace(p.t_contact, p.t_leave, 7):
            np.testing.assert_allclose(run.cup_pose(t, p.arm), target, atol=1e-6)
        assert branch_of(run.arm_q(p.t_contact, p.arm)) == p.branch
        if p.t_leave < p.t_reserved - 1e-9:  # an early exit: after planning the way back
            assert p.t_leave >= p.t_detach + SETTINGS.plan_budget - 1e-9


def test_one_plan_at_a_time_on_one_planner(run):
    jobs = sorted(run.jobs, key=lambda j: j.start)
    for a, b in zip(jobs, jobs[1:], strict=False):
        assert b.start >= a.end - 1e-9
    assert {j.arm for j in jobs} == {0, 1}
    # A trip is committed only once its plan is made: no arm sets off before that.
    for arm in (0, 1):
        starts = [j.end for j in jobs if j.arm == arm and j.kind == 'trip']
        for seg in run.timelines[arm].segments:
            if seg.kind == 'transit out':
                assert any(e <= seg.traj.start + 1e-9 for e in starts)


def test_picked_apples_end_up_in_the_picking_arms_share_of_the_bin(setup, run):
    scene, _ = setup
    layout = scene.layout
    share = layout.bin_size[0] / layout.n_arms
    t = run.end_time + 1.0
    positions = run.apple_positions(t)
    for p in run.picks:
        if p.outcome != 'picked':
            continue
        inside = positions[p.apple] - [run.vehicle_x(t), 0, 0]
        assert abs(inside[0] - layout.drop_point(p.arm)[0]) < share / 2


# ------------------------------------------------------------------ the choice rule


def option(apple, t_contact):
    # The choice rule reads only the apple and the times; no window or release posture.
    nothing = cast(Any, None)
    return TripPlan(0, apple, nothing, [], t_contact, t_contact + 2, t_contact + 3, nothing)


def test_choose_prefers_ready_apples_by_deadline_then_the_soonest_landing():
    vx = lambda t: t  # noqa: E731  (1 m/s from 0: positions equal times)
    # Two ready (landing by 5): the one whose deadline comes first wins, even if later.
    options = [(option(1, 4.0), 30.0), (option(2, 4.5), 20.0), (option(3, 9.0), 10.0)]
    chosen = choose(options, ready_by=5.0, vehicle_x=vx)
    assert chosen is not None and chosen.apple == 2
    # None ready: the soonest landing wins.
    options = [(option(1, 8.0), 30.0), (option(2, 7.0), 40.0)]
    chosen = choose(options, ready_by=5.0, vehicle_x=vx)
    assert chosen is not None and chosen.apple == 2
    assert choose([], ready_by=5.0, vehicle_x=vx) is None
