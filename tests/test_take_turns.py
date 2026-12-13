"""
Tests for the take-turns decision: waiting for another arm, and parking an idle one.

A stand-in for the commitments makes another arm block every trip that sets off before a
given time, so the wait the planner finds can be checked exactly.
"""

import numpy as np
import pytest

from harvest.coordination import Clash, Timeline, hold
from harvest.kinematics import nearest_copy
from harvest.orchard import RowConfig, generate_row
from harvest.planners.soonest_closing import rank_candidates
from harvest.planners.take_turns import Decision, Detours, clear_trip
from harvest.scene import build_scene
from harvest.sim import RunSettings, _Harvest, run_harvest
from harvest.trips import first_collision
from harvest.windows import compute_windows

SETTINGS = RunSettings(speed=0.03, seed=4)


@pytest.fixture(scope='module')
def harvest():
    scene = build_scene(generate_row(RowConfig(length=0.6), seed=4))
    h = _Harvest(scene, compute_windows(scene), SETTINGS, (0, 1))
    h.drive_continuously()
    return h


class Blocking:
    """
    Stands in for Reservations: arm 1 is in the way of any trip of arm 0 that sets off
    before t_free; arm 1's commitments end at other_end.
    """

    def __init__(self, harvest, t_free, other_end):
        q1 = harvest.kits[1].q_default
        self.timelines = {
            0: harvest.res[0],
            1: Timeline(1, q1, 0.0, [hold('wait', q1, 0.0, other_end)] if other_end else []),
        }
        self.t_free = t_free
        self.checked = []

    def __getitem__(self, arm):
        return self.timelines[arm]

    def clash_of(self, arm, segments):
        """
        Clash with arm 1 if the trip sets off before t_free.
        """
        depart = next(s.traj.start for s in segments if s.kind == 'transit out')
        self.checked.append(depart)
        return Clash(1, depart + 0.2) if depart < self.t_free else None


def first_candidate(harvest, t_ready):
    out = rank_candidates(
        harvest.windows,
        0,
        set(),
        harvest.vx(t_ready),
        harvest.travel,
        lookahead=SETTINGS.lookahead,
        x_seen=harvest.vx(t_ready),
    )
    assert out, 'test setup: arm 0 has an apple to pick'
    return out[0]


def plan(harvest, reservations, t_ready, candidate, detours=None):
    decision = Decision(None)
    trip = clear_trip(
        harvest.scene,
        harvest.kits[0],
        reservations,
        candidate,
        t_ready,
        timing=harvest.timing,
        trip=SETTINGS.trip,
        rng=np.random.default_rng(0),
        delay_step=SETTINGS.delay_step,
        max_replans=SETTINGS.max_replans,
        decision=decision,
        detours=detours,
    )
    return trip, decision


def test_with_nothing_in_the_way_there_is_no_wait(harvest):
    t_ready = 0.3
    candidate = first_candidate(harvest, t_ready)
    trip, _ = plan(harvest, Blocking(harvest, -np.inf, 0.0), t_ready, candidate)
    assert trip is not None and trip.delay == 0.0


def test_a_trip_waits_just_long_enough_for_the_other_arm(harvest):
    t_ready = 0.3
    candidate = first_candidate(harvest, t_ready)
    free, _ = plan(harvest, Blocking(harvest, -np.inf, 0.0), t_ready, candidate)
    t_free = free.depart + 1.25
    blocking = Blocking(harvest, t_free, other_end=t_free + 5.0)
    trip, decision = plan(harvest, blocking, t_ready, candidate)
    assert trip is not None
    assert trip.depart >= t_free  # clear
    assert trip.delay > 0 and trip.t_contact > free.t_contact
    # The wait is found in delay steps: no more than a step (plus the replanned transit's
    # own variation) longer than needed.
    assert trip.depart < t_free + SETTINGS.delay_step + 0.5
    assert decision.tried >= 2  # planned again after the wait was found
    assert not decision.blocked_by


# ------------------------------------------------------------------ going around


class Avoidable(Blocking):
    """
    Arm 1 blocks arm 0's trips that set off before t_free, but a trip whose travel was
    planned around it (a detour) is clear when `way_around` is True. With way_around
    False, no configuration passes the detour's test, so no detour can be planned.
    """

    def __init__(self, harvest, t_free, other_end, way_around, at='transit out'):
        super().__init__(harvest, t_free, other_end)
        self.harvest, self.way_around, self.at = harvest, way_around, at
        self.asked = []

    def keep_clear_of(self, arm, windows, margin=0.02):
        """
        The detour test: every configuration passes if way_around.
        """
        self.asked.append(list(windows))
        return lambda q: self.way_around

    def clash_of(self, arm, segments):
        """
        Clash unless the trip was planned around arm 1 and way_around.
        """
        segments = list(segments)
        depart = next(s.traj.start for s in segments if s.kind == 'transit out')
        self.checked.append(depart)
        if self.harvest.kits[0].planner.keep_clear is not None and self.way_around:
            return None
        if depart >= self.t_free:
            return None
        meet = next((s.traj.start + 0.2 for s in segments if s.kind == self.at), None)
        return Clash(1, depart + 0.2 if meet is None else meet)


def test_a_trip_goes_around_the_other_arm_instead_of_waiting(harvest):
    t_ready = 0.3
    candidate = first_candidate(harvest, t_ready)
    free, _ = plan(harvest, Blocking(harvest, -np.inf, 0.0), t_ready, candidate)
    t_free = free.depart + 1.25
    blocking = Avoidable(harvest, t_free, t_free + 5.0, way_around=True)
    trip, _ = plan(harvest, blocking, t_ready, candidate, Detours())
    assert trip is not None and trip.delay == 0.0 and trip.detoured
    # The detour keeps clear of where arm 1 is around the meeting, not at all times.
    ((other, t0, t1),) = blocking.asked[0]
    assert other == 1 and t1 - t0 == pytest.approx(2 * Detours().window)
    assert harvest.kits[0].planner.keep_clear is None  # never outlives the decision


def test_with_no_way_around_the_trip_waits_as_before(harvest):
    t_ready = 0.3
    candidate = first_candidate(harvest, t_ready)
    free, _ = plan(harvest, Blocking(harvest, -np.inf, 0.0), t_ready, candidate)
    t_free = free.depart + 1.25
    waited, _ = plan(harvest, Blocking(harvest, t_free, t_free + 5.0), t_ready, candidate)
    blocking = Avoidable(harvest, t_free, t_free + 5.0, way_around=False)
    trip, _ = plan(harvest, blocking, t_ready, candidate, Detours())
    assert blocking.asked, 'a detour was tried first'
    assert trip is not None and not trip.detoured
    assert trip.depart >= t_free and trip.delay == pytest.approx(waited.delay)
    assert harvest.kits[0].planner.keep_clear is None


def test_a_meeting_at_the_apple_is_not_worked_around(harvest):
    # Only the travel can bend: on the apple the motion is fixed, so the trip waits.
    t_ready = 0.3
    candidate = first_candidate(harvest, t_ready)
    free, _ = plan(harvest, Blocking(harvest, -np.inf, 0.0), t_ready, candidate)
    t_free = free.depart + 1.25
    blocking = Avoidable(harvest, t_free, t_free + 5.0, way_around=True, at='pull')
    trip, _ = plan(harvest, blocking, t_ready, candidate, Detours())
    assert not blocking.asked
    assert trip is not None and trip.delay > 0 and not trip.detoured


def test_an_idle_arm_that_blocks_for_good_is_reported(harvest):
    t_ready = 0.3
    candidate = first_candidate(harvest, t_ready)
    # Arm 1 has no commitments (idle from the start) and blocks every trip.
    trip, decision = plan(harvest, Blocking(harvest, np.inf, 0.0), t_ready, candidate)
    assert trip is None and decision.blocked_by == {1}


def test_a_waiting_pose_in_the_way_is_reported_even_while_its_arm_is_busy(harvest):
    t_ready = 0.3
    candidate = first_candidate(harvest, t_ready)
    deadline = harvest.t_at(candidate.deadline_x)
    # Arm 1 is busy past the apple's deadline, and its waiting pose afterwards still blocks.
    trip, decision = plan(harvest, Blocking(harvest, np.inf, deadline + 50.0), t_ready, candidate)
    assert trip is None and decision.blocked_by == {1}


def test_an_arm_that_only_blocks_while_busy_is_not_asked_to_park(harvest):
    t_ready = 0.3
    candidate = first_candidate(harvest, t_ready)
    deadline = harvest.t_at(candidate.deadline_x)
    # In the way until well after the deadline, but clear once its commitments end.
    blocking = Blocking(harvest, deadline + 40.0, deadline + 50.0)
    trip, decision = plan(harvest, blocking, t_ready, candidate)
    assert trip is None and not decision.blocked_by


def test_parking_moves_an_idle_arm_out_of_the_way_safely(harvest):
    h = _Harvest(harvest.scene, harvest.windows, SETTINGS, (0, 1))
    h.drive_continuously()
    t = 2.0
    assert h.park_idle({1}, t)
    timeline = h.res[1]
    park = timeline.segments[-1]
    assert park.kind == 'park' and park.traj.start == pytest.approx(t)
    np.testing.assert_allclose(
        timeline.final_q, nearest_copy(h.kits[1].q_park, timeline.final_q), atol=1e-9
    )
    np.testing.assert_allclose(
        h.scene.mount_pose(1, 0.0) @ h.scene.kinematics.fk(timeline.final_q),
        h.scene.park_pose(1, 0.0),
        atol=1e-9,
    )
    assert first_collision(h.kits[1].strict_checker, 1, park.traj, h.vx) is None
    assert h.res.clash_of(0, []) is None
    # Parked already: nothing more to do.
    assert not h.park_idle({1}, park.traj.end + 1.0)
    # A busy arm parks once its commitments end; those never change.
    h2 = _Harvest(harvest.scene, harvest.windows, SETTINGS, (0, 1))
    h2.drive_continuously()
    q1 = h2.kits[1].q_default
    h2.res.commit(1, [hold('wait', q1, 0.0, 10.0)])
    committed = list(h2.res[1].segments)
    assert h2.park_idle({1}, 5.0)
    assert h2.res[1].segments[: len(committed)] == committed
    assert h2.res[1].segments[-1].kind == 'park'
    assert h2.res[1].segments[-1].traj.start == pytest.approx(10.0)


# ------------------------------------------------------------------ parking and spreading out


def test_a_trip_ends_parked_out_of_the_rows_reach(harvest):
    from harvest.collision import wall_side_extent
    from harvest.planners.take_turns import park_move

    kit = harvest.kits[0]
    move = park_move(kit, kit.q_default, 5.0, SETTINGS.trip)
    assert move is not None and move.kind == 'park' and move.traj.start == 5.0
    np.testing.assert_allclose(move.traj.q[-1], nearest_copy(kit.q_park, kit.q_default))
    checker = kit.planner.checker(False)
    for q in move.traj.q[:: max(1, len(move.traj.q) // 50)]:
        assert wall_side_extent(checker, 0, q) <= kit.idle_limit  # safe at any vehicle position
        assert not checker.in_collision(0.0, {0: q})
    again = park_move(kit, kit.q_default, 9.0, SETTINGS.trip)  # planned once, reused
    assert again is not None
    np.testing.assert_allclose(again.traj.q, move.traj.q)


@pytest.mark.parametrize('n_arms', [2, 3])
def test_every_arm_can_park_from_every_release_posture(n_arms):
    # An arm releases in the posture it picked in. Some postures cannot be changed without
    # stretching towards the row, so the arm parks in its own posture when the preferred
    # one is out of its reach. A trip that cannot end parked leaves the arm over the bin,
    # in its neighbours' way.
    from harvest.collision import ArmGapChecker, wall_side_extent
    from harvest.planners.take_turns import park_move
    from harvest.scene import HarvesterLayout

    scene = build_scene(generate_row(RowConfig(length=0.3), seed=4), HarvesterLayout(n_arms=n_arms))
    h = _Harvest(scene, compute_windows(scene), SETTINGS, tuple(range(n_arms)))
    gaps = ArmGapChecker(scene)
    for arm, kit in h.kits.items():
        checker = kit.planner.checker(False)
        assert len(kit.parks) > 1
        for branch, q_release in kit.releases.items():
            move = park_move(kit, q_release, 0.0, SETTINGS.trip)
            assert move is not None, (n_arms, arm, branch)
            for q in move.traj.q[:: max(1, len(move.traj.q) // 50)]:
                assert wall_side_extent(checker, arm, q) <= kit.idle_limit
                assert not checker.in_collision(0.0, {arm: q})
            cup = scene.mount_pose(arm, 0.0) @ scene.kinematics.fk(move.traj.q[-1])
            np.testing.assert_allclose(cup, scene.park_pose(arm, 0.0), atol=1e-9)
        # Parked in any posture, the arm is out of the way of the others at the bin or
        # parked in any posture.
        for q in kit.parks.values():
            for other, okit in h.kits.items():
                if other != arm:
                    poses = [*okit.releases.values(), *okit.parks.values()]
                    worst = min(gaps.gap({arm: q, other: p}) for p in poses)
                    assert worst > gaps.clearance + 0.1, (n_arms, arm, other, worst)


def test_arms_park_when_idle_and_skip_parking_when_the_next_trip_is_ready(harvest):
    result = run_harvest(harvest.scene, harvest.windows, SETTINGS)
    assert result.counts['parking moves skipped'] > 0
    for arm in result.arms:
        last = result.timelines[arm].segments[-1]
        assert last.kind == 'park'  # every arm ends the run out of the way
        cup = harvest.scene.mount_pose(arm, 0.0) @ harvest.scene.kinematics.fk(
            result.timelines[arm].final_q
        )
        np.testing.assert_allclose(cup, harvest.scene.park_pose(arm, 0.0), atol=1e-9)
    off = run_harvest(
        harvest.scene, harvest.windows, RunSettings(speed=0.03, seed=4, park_after_trips=False)
    )
    assert not any(s.kind == 'park' for tl in off.timelines.values() for s in tl.segments)


def test_spreading_out_ranks_apples_near_another_arms_apple_later(harvest):
    # Distance along the row only (heights: see the height-split test below); this short
    # row's apples span 44 cm, so a 30 cm radius.
    settings = RunSettings(
        speed=0.03, seed=4, spread_radius=0.3, spread_penalty=5.0, spread_height=None
    )
    h = _Harvest(harvest.scene, harvest.windows, settings, (0, 1))
    h.drive_continuously()
    apples = harvest.scene.row.apples
    # The two ends of the row: farther apart along it than the spread radius.
    near, far = int(np.argmin(apples[:, 0])), int(np.argmax(apples[:, 0]))
    assert apples[far, 0] - apples[near, 0] > settings.spread_radius
    from harvest.sim import PickRecord

    h.claims[near] = [PickRecord(1, near, 0, 0, 10.0, 20.0, 1.0, 'picked', 22.0)]
    ranking = {near: 1.0, far: 1.0}
    spread = h.spread_out(0, ranking, t=5.0)
    assert spread[near] == pytest.approx(1.0 + settings.spread_penalty * settings.speed)
    assert spread[far] == 1.0
    assert h.spread_out(0, ranking, t=25.0) == ranking  # that pull is over by then
    assert h.spread_out(1, ranking, t=5.0) == ranking  # its own apple is not a reason


def _spread_setup(harvest, settings, apples):
    """
    A harvest whose row has these apples (vehicle frame x at t = 5 s, height z), and arm
    1 (the rear one, base at x = -0.4) busy with apple 0 until t = 20 s.
    """
    import dataclasses

    from harvest.sim import PickRecord

    h = _Harvest(harvest.scene, harvest.windows, settings, (0, 1))
    h.drive_continuously()
    t = 5.0
    x_now = h.vx(t)
    fake = np.array([[x_now + x, 0.0, z] for x, z in apples])
    assert h.scene.row is not None
    h.scene = dataclasses.replace(h.scene, row=dataclasses.replace(h.scene.row, apples=fake))
    h.claims = {0: [PickRecord(1, 0, 0, 0, 10.0, 20.0, 1.0, 'picked', 22.0)]}
    later = x_now + 1.0  # last chance 33 s away: not urgent
    soon = x_now + 0.1  # 3 s away: urgent
    return h, t, later, soon


def test_keeping_out_skips_apples_near_a_neighbours_apple_unless_urgent(harvest):
    settings = RunSettings(speed=0.03, seed=4, spread_rule='keep out', spread_radius=0.4)
    # Arm 1 works at x = 0.2; apple 1 is 15 cm from it, apple 2 50 cm.
    h, t, later, soon = _spread_setup(harvest, settings, [(0.2, 1.5), (0.35, 1.5), (0.7, 1.5)])
    out = set()
    ranking = {1: later, 2: later}
    assert h.spread_out(0, ranking, t, out) == ranking  # ranks unchanged: skipped instead
    assert out == {1}
    out = set()
    h.spread_out(0, {1: soon, 2: later}, t, out)
    assert out == set()  # about to be lost: the rule lets it through


def test_no_crossing_skips_apples_the_arm_would_reach_across_its_neighbour_for(harvest):
    settings = RunSettings(speed=0.03, seed=4, spread_rule='no crossing', spread_radius=0.1)
    # Arm 1 (base -0.4) reaches forward to x = 0.2. Arm 0 (base +0.4):
    #   apple 1 at 0.25: its reach (0.25..0.4) comes within 10 cm of arm 1's (-0.4..0.2);
    #   apple 2 at 0.5: clear of it;
    #   apple 3 at -0.6: 80 cm from arm 1's apple, but reaching for it crosses arm 1.
    h, t, later, _ = _spread_setup(
        harvest, settings, [(0.2, 1.5), (0.25, 1.5), (0.5, 1.5), (-0.6, 1.5)]
    )
    out = set()
    h.spread_out(0, {1: later, 2: later, 3: later}, t, out)
    assert out == {1, 3}


def test_a_height_split_nudges_only_apples_near_in_height_too(harvest):
    settings = RunSettings(
        speed=0.03, seed=4, spread_radius=0.45, spread_penalty=15.0, spread_height=0.3
    )
    h, t, later, _ = _spread_setup(harvest, settings, [(0.2, 1.5), (0.3, 1.6), (0.3, 2.0)])
    spread = h.spread_out(0, {1: later, 2: later}, t, set())
    assert spread[1] == pytest.approx(later + 15.0 * 0.03)  # close along the row and in height
    assert spread[2] == later  # 50 cm higher: left alone


def test_an_unknown_spread_rule_is_refused(harvest):
    h, t, later, _ = _spread_setup(
        harvest, RunSettings(speed=0.03, spread_rule='sideways'), [(0.2, 1.5), (0.3, 1.5)]
    )
    with pytest.raises(ValueError):
        h.spread_out(0, {1: later}, t, set())
