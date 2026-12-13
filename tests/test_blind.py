"""
Tests for the obstacle-blind baseline: planning as if there were no branches, a
protective stop at the first touch, and backing out the way it came.
"""

import numpy as np
import pytest

from conftest import joins_up, smallest_arm_gap
from harvest.collision import CollisionChecker
from harvest.coordination import MAX_DIP
from harvest.kinematics import pick_pose
from harvest.orchard import Capsule, Row, RowConfig, generate_row
from harvest.scene import HarvesterLayout, build_scene
from harvest.sim import RunSettings, run_harvest
from harvest.trips import TransitPlanner
from harvest.windows import compute_windows

CLEARANCE = HarvesterLayout().clearance
SETTINGS = RunSettings(speed=0.03, seed=4, method='obstacle blind')
FAILED = ('hit', 'dropped', 'stopped')


def test_a_touch_checker_counts_only_actual_contact():
    tip = np.array([0.7, -0.10, 1.5])
    straight = np.array([0.0, 1.0, 0.0])

    def bar(gap, radius=0.005):
        c = tip + straight * (gap + radius)
        return Capsule(c - [0, 0, 0.2], c + [0, 0, 0.2], radius, 'shoot')

    for gap, expected in ((0.001, False), (-0.001, True), (0.015, False)):
        row = Row(RowConfig(), -1, (bar(gap),), np.zeros((0, 3)), np.zeros(0), np.zeros(0, int))
        scene = build_scene(row, arms=[0])
        free = CollisionChecker(scene, obstacles=False, arms=[0])
        q = scene.kinematics.ik(scene.to_mount(0, 0.0, pick_pose(tip, 0.0, straight)))
        q = next(s.q for s in q if not free.in_collision(0.0, {0: s.q}))
        assert CollisionChecker(scene, touch=True).in_collision(0.0, {0: q}) is expected
        assert CollisionChecker(scene, strict=True).in_collision(0.0, {0: q})  # within 2 cm
    with pytest.raises(ValueError):
        CollisionChecker(scene, touch=True).set_carrying(0, True)


def test_a_blind_transit_planner_never_plans_around_the_row():
    scene = build_scene(generate_row(RowConfig(length=0.6), seed=4), arms=[0])
    blind = TransitPlanner(scene, 0, blind=True)
    seeing = TransitPlanner(scene, 0)
    assert not blind.checker(False, with_row=True).obstacles
    assert seeing.checker(False, with_row=True).obstacles


@pytest.fixture(scope='module')
def run():
    scene = build_scene(generate_row(RowConfig(length=0.6), seed=4))
    return run_harvest(scene, compute_windows(scene), SETTINGS)


def first_touch(run, arm, t0, t1, dt=0.002):
    touch = CollisionChecker(run.scene, arms=[arm], touch=True)
    for t in np.append(np.arange(t0, t1, dt), t1):
        if touch.in_collision(run.vehicle_x(t), {arm: run.arm_q(t, arm)}):
            return float(t)
    return None


def test_blind_arms_touch_branches_and_lose_picks(run):
    s = run.summary(arm_gap=False)
    assert s['hits'] > 0 and s['stopped (blind)'] > 0
    assert s['picked'] < s['reachable']


def test_every_stop_says_why(run):
    for p in run.picks:
        if p.outcome in FAILED:
            assert p.stop_cause in ('touch', 'other arm') and p.t_hit is not None
        else:
            assert p.stop_cause is None and p.t_hit is None
        if p.outcome == 'hit':
            assert p.stop_cause == 'touch'
        if p.outcome == 'stopped':
            assert p.stop_cause == 'other arm'


def test_the_arm_stops_at_its_first_touch_and_not_before(run):
    stops = [p for p in run.picks if p.outcome in FAILED]
    assert any(p.stop_cause == 'touch' for p in stops)
    for p in stops:
        # Whatever the cause, no touch from setting off until the stop ...
        assert first_touch(run, p.arm, p.t_depart, p.t_hit - 0.004) is None
        if p.stop_cause == 'touch':  # ... and its own touch right at it
            assert first_touch(run, p.arm, p.t_hit - 0.004, p.t_hit + 0.004) is not None
        else:  # ... or the other arm touched a branch first
            assert any(
                q.arm != p.arm and q.stop_cause == 'touch' and q.t_hit <= p.t_hit + 1e-9
                for q in stops
            )


def test_after_a_touch_no_other_arm_sets_off_on_a_plan_made_before_it(run):
    # A trip planned before another arm's touch, but not started then, is called off and
    # planned again; it is kept only when its arm had nowhere safe to wait (counted).
    touches = [p for p in run.picks if p.stop_cause == 'touch']
    stale = [
        (p, q)
        for q in touches
        for p in run.picks
        if p.arm != q.arm and p.t_depart > q.t_hit + 1e-9 and p.t_planned < q.t_hit - 1e-9
    ]
    assert len(stale) == run.counts["trips kept after the other arm's touch"]
    assert run.counts["trips called off after the other arm's touch"] > 0  # it happens here


def test_a_picked_apple_was_never_touched_on_its_trip(run):
    for p in run.picks:
        if p.outcome == 'picked':
            assert first_touch(run, p.arm, p.t_depart, p.t_release) is None


def test_after_stopping_the_arm_backs_out_the_way_it_came(run):
    for p in run.picks:
        if p.outcome not in FAILED:
            continue
        segments = run.timelines[p.arm].segments
        back = next(s for s in segments if s.kind == 'back out' and s.traj.start >= p.t_hit)
        wait = back.traj.start - p.t_hit
        for tau in np.linspace(0.0, p.t_hit - p.t_depart, 9):
            np.testing.assert_allclose(
                run.arm_q(back.traj.start + tau, p.arm), run.arm_q(p.t_hit - tau, p.arm), atol=1e-9
            )
        assert back.traj.end == pytest.approx(p.t_hit + wait + (p.t_hit - p.t_depart))


def test_blind_runs_still_keep_the_arms_apart(run):
    assert smallest_arm_gap(run) >= CLEARANCE - MAX_DIP
    assert joins_up(run, 0) and joins_up(run, 1)


def test_a_dropped_apple_lies_on_the_ground(run):
    for p in run.picks:
        if p.outcome == 'dropped':
            where = run.apple_positions(p.t_hit + 1.0)[p.apple]
            assert where[2] == pytest.approx(run.scene.row.apple_radii[p.apple])
