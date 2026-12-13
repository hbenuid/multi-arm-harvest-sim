"""
Tests for arm-to-arm checks on timed motions and for commitments.

A missed clash between two arms invalidates every two-arm result, so the timed check is
tested where sampling would fail (a fast sweep through the other arm between two samples,
a graze by a few millimetres) and against a dense independent replay of random motions.
"""

import numpy as np
import pytest

from harvest.collision import (
    ArmGapChecker,
    CollisionChecker,
    parking_configuration,
    release_configuration,
)
from harvest.coordination import (
    MAX_DIP,
    Clash,
    ConflictError,
    Reservations,
    Timeline,
    closest_approach,
    first_clash,
    hold,
    reserved_pull_end,
)
from harvest.kinematics import branch_of, nearest_copy, pick_pose
from harvest.orchard import Row, RowConfig
from harvest.scene import HarvesterLayout, build_scene
from harvest.trips import JointTrajectory, MotionLimits, Segment, time_path

CLEARANCE = HarvesterLayout().clearance
PAN = np.array([1.0, 0, 0, 0, 0, 0])  # turning the first joint swings the arm sideways


def line(kind, qa, qb, t0, t1, *, n=2, apple=None, carrying=False):
    """
    A segment moving linearly in joint space from qa to qb (n samples).
    """
    ts = np.linspace(t0, t1, n)
    qs = np.array([qa + (qb - qa) * s for s in np.linspace(0, 1, n)])
    return Segment(kind, JointTrajectory(ts, qs), apple, carrying)


def dense_gaps(checker, a, b, t0, t1, *, dt=0.0005):
    ts = np.append(np.arange(t0, t1, dt), t1)
    return ts, np.array([checker.gap({a.arm: a.q(t), b.arm: b.q(t)}) for t in ts])


def assert_guarantee(checker, a, b, t0, t1, *, found):
    """
    first_clash's promise, checked against a dense replay of its own.
    """
    ts, gaps = dense_gaps(checker, a, b, t0, t1)
    floor = checker.clearance - MAX_DIP - 1e-9
    if found is None:
        assert gaps.min() >= floor
    else:
        assert checker.gap({a.arm: a.q(found), b.arm: b.q(found)}) < checker.clearance
        assert np.all(gaps[ts < found] >= floor)


# ------------------------------------------------------------------ timelines


def test_a_timeline_holds_still_before_and_after_its_segments():
    q0, q1 = np.zeros(6), np.full(6, 0.5)
    tl = Timeline(0, q0, 1.0, [line('move', q0, q1, 1.0, 2.0)])
    np.testing.assert_allclose(tl.q(0.0), q0)
    np.testing.assert_allclose(tl.q(1.5), 0.5 * q1)
    np.testing.assert_allclose(tl.q(9.0), q1)
    assert tl.end == 2.0
    empty = Timeline(1, q1, 3.0)
    assert empty.end == 3.0
    np.testing.assert_allclose(empty.q(10.0), q1)


def test_a_timeline_refuses_segments_that_do_not_join_up():
    q0, q1 = np.zeros(6), np.full(6, 0.5)
    tl = Timeline(0, q0, 0.0)
    with pytest.raises(ValueError):
        tl.append(line('late', q0, q1, 0.1, 1.0))  # a gap in time
    with pytest.raises(ValueError):
        tl.append(line('jump', q1, q0, 0.0, 1.0))  # not where the arm is
    tl.append(line('move', q0, q1, 0.0, 1.0))
    assert len(tl.segments) == 1


def test_cutting_a_timeline_keeps_the_past_exactly():
    q0, q1, q2 = np.zeros(6), np.full(6, 0.5), np.full(6, -0.5)
    tl = Timeline(0, q0, 0.0, [line('a', q0, q1, 0.0, 1.0, n=11), line('b', q1, q2, 1.0, 2.0)])
    cut = tl.until(1.25)
    assert cut.end == pytest.approx(1.25)
    for t in np.linspace(0, 1.25, 26):
        np.testing.assert_allclose(cut.q(t), tl.q(t), atol=1e-12)
    np.testing.assert_allclose(cut.q(5.0), tl.q(1.25))
    assert [s.kind for s in tl.until(1.0).segments] == ['a']
    # The trajectory cut itself, between samples and on one.
    traj = tl.segments[0].traj
    assert traj.until(0.55).end == pytest.approx(0.55)
    np.testing.assert_allclose(traj.until(0.55).q[-1], traj(0.55))
    assert len(traj.until(0.5).t) == 6
    with pytest.raises(ValueError):
        traj.until(0.0)


def test_a_timeline_knows_what_the_cup_carries_and_when_that_changes():
    q = np.zeros(6)
    tl = Timeline(
        0,
        q,
        0.0,
        [
            hold('pull', q, 0.0, 1.0, apple=3),
            hold('retreat', q, 1.0, 2.0, apple=3, carrying=True),
            hold('release', q, 2.0, 2.2, apple=3),
        ],
    )
    # The apple counts from the moment the cup lands on it: being pulled, it is already
    # at the cup, where another arm must not knock it.
    assert [tl.carried(t) for t in (0.5, 1.0, 1.5, 2.1, 9.0)] == [3, 3, 3, None, None]
    assert tl.carry_changes() == [2.0]
    landing = Timeline(0, q, 0.0, [hold('approach', q, 0.0, 1.0, apple=3)])
    landing.append(hold('pull', q, 1.0, 2.0, apple=3))
    assert landing.carried(0.5) is None and landing.carry_changes() == [1.0]


# ------------------------------------------------------------------ timed checks


@pytest.fixture(scope='module')
def gaps(bare_scene):
    return ArmGapChecker(bare_scene, strict=True)


def sweep_through(facing_cups, gap_at_middle, swing=0.4, duration=1.0):
    """
    Arm 0 swings sideways past arm 1's cup in one linear move (two samples only); at
    the middle of the move the two cups face each other `gap_at_middle` apart.
    """
    q = facing_cups(gap_at_middle)
    a = Timeline(0, q[0] - swing * PAN, 0.0)
    a.append(line('sweep', q[0] - swing * PAN, q[0] + swing * PAN, 0.0, duration))
    b = Timeline(1, q[1], 0.0)
    return a, b


def test_a_fast_sweep_through_a_still_arm_is_caught_between_two_samples(gaps, facing_cups):
    a, b = sweep_through(facing_cups, -0.01)
    for t in (0.0, 1.0):  # both samples are clear: sampling alone would miss this
        assert not gaps.in_conflict({0: a.q(t), 1: b.q(t)})
    found = first_clash(gaps, a, b, 0.0)
    assert found is not None and 0.0 < found < 0.5
    assert_guarantee(gaps, a, b, 0.0, 1.0, found=found)


def vertical_sweep(scene, facing_cups, gap, half=0.15, n=61):
    """
    Arm 0's cup slides straight up past arm 1's, facing it `gap` apart along the row:
    the gap is smallest (exactly `gap`) while the two lips overlap, around the middle.
    """
    q = facing_cups(gap)
    cup = scene.mount_pose(0, 0.0) @ scene.kinematics.fk(q[0])
    branch, q_prev, qs = branch_of(q[0]), q[0], []
    for dz in np.linspace(-half, half, n):
        pose = cup.copy()
        pose[2, 3] += dz
        solutions = scene.kinematics.ik(scene.to_mount(0, 0.0, pose), q_ref=q_prev)
        q_prev = next(s.q for s in solutions if s.branch == branch)
        qs.append(q_prev)
    a = Timeline(
        0, qs[0], 0.0, [Segment('sweep', JointTrajectory(np.linspace(0, 1, n), np.array(qs)))]
    )
    return a, Timeline(1, q[1], 0.0)


@pytest.mark.parametrize(('offset', 'clash'), [(0.004, False), (-0.004, True)])
def test_near_misses_pass_and_grazes_by_a_few_millimetres_are_caught(
    bare_scene, gaps, facing_cups, offset, clash
):
    a, b = vertical_sweep(bare_scene, facing_cups, CLEARANCE + offset)
    _, dense = dense_gaps(gaps, a, b, 0.0, 1.0)
    assert dense.min() == pytest.approx(CLEARANCE + offset, abs=1e-5)
    assert dense.max() > CLEARANCE + 0.03  # the sweep starts and ends well clear
    found = first_clash(gaps, a, b, 0.0)
    assert (found is not None) is clash
    assert_guarantee(gaps, a, b, 0.0, 1.0, found=found)


def random_motion(scene, arm, rng, t0):
    """
    Three random postures of one arm, timed at full speed. The cup reaches from the
    arm's own side into the space between the arms, where the two can meet.
    """
    alone = CollisionChecker(scene, arms=[arm], obstacles=False)
    side = scene.layout.outward(arm)
    lo, hi = sorted([-0.2 * side, 0.7 * side])
    qs = []
    while len(qs) < 3:
        point = rng.uniform([lo, -0.45, 1.35], [hi, -0.05, 2.0])
        direction = rng.choice([[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, 0, -1.0]])
        pose = pick_pose(point, 0.0, direction)
        solutions = scene.kinematics.ik(scene.to_mount(arm, 0.0, pose))
        solutions = [s for s in solutions if not alone.in_collision(0.0, {arm: s.q})]
        if solutions:
            qs.append(solutions[rng.integers(len(solutions))].q)
    traj = time_path(qs, MotionLimits(), t0)
    return Timeline(arm, qs[0], t0, [Segment('move', traj)])


@pytest.mark.parametrize('strict', [True, False])
def test_random_motions_agree_with_a_dense_replay(bare_scene, strict):
    checker = ArmGapChecker(bare_scene, strict=strict)
    outcomes = []
    for seed in range(16):
        rng = np.random.default_rng([seed, strict])
        a = random_motion(bare_scene, 0, rng, 0.0)
        b = random_motion(bare_scene, 1, rng, rng.uniform(-0.5, 0.5))
        found = first_clash(checker, a, b, 0.0)
        assert_guarantee(checker, a, b, 0.0, max(a.end, b.end), found=found)
        outcomes.append('clear' if found is None else 'start' if found == 0.0 else 'clash')
    # Both answers exercised, including clashes that only come about through motion.
    assert {'clear', 'clash'} <= set(outcomes)


def test_an_arm_that_has_finished_still_holds_its_place(gaps, meeting):
    (at0, away0), (at1, away1) = meeting[0], meeting[1]
    # Arm 1 stops at the meeting point at 0.5 s; arm 0 arrives there later.
    b = Timeline(1, away1, 0.0, [line('in', away1, at1, 0.0, 0.5, n=20)])
    a = Timeline(0, away0, 0.0, [hold('wait', away0, 0.0, 1.0), line('in', away0, at0, 1.0, 2.0)])
    found = first_clash(gaps, a, b, 0.0)
    assert found is not None and 1.0 < found <= 2.0
    assert_guarantee(gaps, a, b, 0.0, 2.0, found=found)
    # And the other way round: arm 0 has stopped there, and arm 1 comes in later.
    a = Timeline(0, at0, 0.0)
    b = Timeline(1, away1, 0.0, [hold('wait', away1, 0.0, 3.0), line('in', away1, at1, 3.0, 4.0)])
    found = first_clash(gaps, a, b, 0.0)
    assert found is not None and 3.0 < found <= 4.0


def test_a_carried_apple_counts_only_while_it_is_on_the_cup(facing_cups):
    # A row with one apple (far away) of radius 4 cm, so the timeline can name it.
    row = Row(
        config=RowConfig(),
        seed=-1,
        obstacles=(),
        apples=np.array([[5.0, 0.0, 1.5]]),
        apple_radii=np.array([0.04]),
        clusters=np.array([0]),
    )
    scene = build_scene(row)
    checker = ArmGapChecker(scene, strict=True)
    q = facing_cups(0.01, r0=0.04)  # the apple would be 1 cm from arm 1's cup lip
    b = Timeline(1, q[1], 0.0)
    empty = Timeline(0, q[0], 0.0, [hold('approach', q[0], 0.0, 1.0, apple=0)])
    assert first_clash(checker, empty, b, 0.0) is None
    carrying = empty.extended([hold('retreat', q[0], 1.0, 2.0, apple=0, carrying=True)])
    assert first_clash(checker, carrying, b, 0.0) == pytest.approx(1.0)
    assert checker.carried == {0: None, 1: None}  # left as found


def test_steps_are_long_when_the_arms_are_far_apart_and_short_when_close(bare_scene, facing_cups):
    class Counting(ArmGapChecker):
        calls = 0

        def gap(self, *args, **kwargs):
            Counting.calls += 1
            return super().gap(*args, **kwargs)

    checker = Counting(bare_scene, strict=True)
    # Far: arm 0 swings over its own side of the deck while arm 1 is parked.
    q_park = parking_configuration(CollisionChecker(bare_scene, arms=[0]), 0)
    q_rel = release_configuration(CollisionChecker(bare_scene, arms=[0]), 0)
    traj = time_path([q_park, q_park + 0.8 * PAN, q_park], MotionLimits())
    a = Timeline(0, q_park, 0.0, [Segment('swing', traj)])
    b = Timeline(1, parking_configuration(CollisionChecker(bare_scene, arms=[1]), 1), 0.0)
    assert checker.gap({0: q_rel, 1: b.q(0.0)}) > 0.3
    assert len(traj.t) > 200
    assert first_clash(checker, a, b, 0.0) is None
    far = Counting.calls
    assert far < 20
    # Close: the near miss above.
    Counting.calls = 0
    a, b = vertical_sweep(bare_scene, facing_cups, CLEARANCE + 0.004)
    assert first_clash(checker, a, b, 0.0) is None
    assert Counting.calls > 5 * far


def test_the_closest_approach_matches_a_dense_replay(gaps, bare_scene, facing_cups):
    a, b = vertical_sweep(bare_scene, facing_cups, 0.05)
    gap, t = closest_approach(gaps, a, b, 0.0, tolerance=0.001)
    _, dense = dense_gaps(gaps, a, b, 0.0, 1.0)
    # A real gap at one moment, so never below the true smallest; at most 1 mm above it.
    assert abs(gap - dense.min()) <= 0.001
    assert gaps.gap({0: a.q(t), 1: b.q(t)}) == pytest.approx(gap)
    a, b = sweep_through(facing_cups, -0.01)
    assert closest_approach(gaps, a, b, 0.0)[0] < 0


def test_the_dip_allowed_between_checks_fits_inside_the_planning_buffer():
    # So a plan checked with the planning clearance keeps the true clearance throughout.
    assert MAX_DIP < HarvesterLayout().planning_buffer


def test_the_two_arms_must_differ(gaps):
    tl = Timeline(0, np.zeros(6), 0.0)
    with pytest.raises(ValueError):
        first_clash(gaps, tl, tl, 0.0)


def test_the_pull_reservation_covers_the_longest_pull_unless_the_arm_must_let_go_first():
    assert reserved_pull_end(10.0, 20.0, 2.0) == 12.0
    assert reserved_pull_end(10.0, 11.0, 2.0) == 11.0
    assert reserved_pull_end(10.0, 9.0, 2.0) == 10.0  # never before contact


# ------------------------------------------------------------------ commitments


@pytest.fixture(scope='module')
def meeting(gaps, facing_cups):
    """
    Both arms' postures at a meeting point where they would overlap, and swung away.
    """
    q = facing_cups(-0.01)

    def away(arm, other):  # swing the first joint whichever way leads off from the other
        options = [q[arm] + sign * 0.6 * PAN for sign in (1.0, -1.0)]
        return max(options, key=lambda qa: gaps.gap({arm: qa, other: q[other]}))

    out = {0: (q[0], away(0, 1)), 1: (q[1], away(1, 0))}
    for arm, other in ((0, 1), (1, 0)):
        assert gaps.gap({arm: out[arm][1], other: out[other][0]}) > CLEARANCE + 0.03
    assert gaps.gap({0: out[0][1], 1: out[1][1]}) > CLEARANCE + 0.03
    return out


def visit(arm, meeting, t_in, t_stay, t_out):
    """
    Move to the meeting point, stay, and move back away.
    """
    at, away = meeting[arm]
    return [
        line('in', away, at, t_in, t_in + 1.0, n=20),
        hold('stay', at, t_in + 1.0, t_stay),
        line('out', at, away, t_stay, t_out, n=20),
    ]


def start(bare_scene, meeting, at=()):
    """
    Reservations with each arm holding away from the meeting point (or at it).
    """
    return Reservations(
        bare_scene,
        {arm: Timeline(arm, meeting[arm][0 if arm in at else 1], 0.0) for arm in (0, 1)},
    )


def test_a_plan_that_clashes_is_never_committed(bare_scene, meeting):
    res = start(bare_scene, meeting)
    res.commit(0, [hold('wait', meeting[0][1], 0.0, 1.0), *visit(0, meeting, 1.0, 3.0, 4.0)])
    before = res[1]
    plan = [hold('wait', meeting[1][1], 0.0, 1.0), *visit(1, meeting, 1.0, 3.0, 4.0)]
    found = res.clash_of(1, plan)
    assert isinstance(found, Clash) and found.other == 0 and 1.0 < found.t < 2.0
    with pytest.raises(ConflictError):
        res.commit(1, plan)
    assert res[1] is before and res[1].segments == []


def test_waiting_for_the_other_arm_to_leave_makes_the_same_visit_clear(bare_scene, meeting):
    res = start(bare_scene, meeting)
    res.commit(0, [hold('wait', meeting[0][1], 0.0, 1.0), *visit(0, meeting, 1.0, 3.0, 4.0)])
    committed = res[0]
    late = [hold('wait', meeting[1][1], 0.0, 4.0), *visit(1, meeting, 4.0, 6.0, 7.0)]
    assert res.clash_of(1, late) is None
    res.commit(1, late)
    assert res[1].end == 7.0
    assert res[0] is committed  # the first to plan keeps it


def test_an_arm_may_change_its_own_future_only_if_it_stays_clear(bare_scene, meeting):
    res = start(bare_scene, meeting, at=[0])
    at0, away0 = meeting[0]
    # Arm 0 holds the meeting point (a pull reserved until 3 s), then leaves.
    res.commit(0, [hold('pull', at0, 0.0, 3.0), line('retreat', at0, away0, 3.0, 4.0, n=20)])
    # Arm 1 comes in after arm 0 has left.
    res.commit(1, [hold('wait', meeting[1][1], 0.0, 4.5), *visit(1, meeting, 4.5, 6.0, 7.0)])
    other = res[1]
    past = [res[0].q(t) for t in np.linspace(0, 1.5, 7)]
    # Leaving early is clear, so it is taken; the motion before 1.5 s does not change.
    assert res.revise(0, 1.5, [line('retreat', at0, away0, 1.5, 2.5, n=20)])
    assert res[0].end == 2.5
    for t, q in zip(np.linspace(0, 1.5, 7), past, strict=True):
        np.testing.assert_allclose(res[0].q(t), q)
    # Staying until arm 1 is there would clash, so it is refused and nothing changes.
    current = res[0]
    late = [hold('pull', at0, 1.5, 6.5), line('retreat', at0, away0, 6.5, 7.5, n=20)]
    assert not res.revise(0, 1.5, late)
    assert res[0] is current and res[1] is other


def test_reservations_file_each_timeline_under_its_own_arm(bare_scene):
    with pytest.raises(ValueError):
        Reservations(bare_scene, {0: Timeline(1, np.zeros(6), 0.0)})


# ------------------------------------------------------------------ steering detours


def test_apart_agrees_with_the_exact_gap(bare_scene):
    gaps = ArmGapChecker(bare_scene)
    rng = np.random.default_rng(7)
    lo, hi = np.full(6, -np.pi), np.full(6, np.pi)
    for _ in range(150):
        q = {0: rng.uniform(lo, hi), 1: rng.uniform(lo, hi)}
        gap = gaps.gap(q)
        for d in (0.0, 0.023, 0.05, 0.2):
            assert gaps.apart(q, d) == (gap >= d), (gap, d)


def test_keep_clear_of_looks_only_at_the_time_window(bare_scene):
    # Arm 1 holds still at its release pose until t = 5, then parks. A pose of arm 0 right
    # next to arm 1's release pose fails the test for a window before 5 and passes for one
    # after arm 1 has parked.
    q_rel = release_configuration(CollisionChecker(bare_scene, arms=[1]), 1)
    q_park = parking_configuration(CollisionChecker(bare_scene, arms=[1]), 1)
    move = time_path([q_rel, nearest_copy(q_park, q_rel)], MotionLimits(), 5.0)
    timeline = Timeline(1, q_rel, 0.0, [Segment('wait', JointTrajectory.hold(q_rel, 0.0, 5.0))])
    timeline.append(Segment('park', move))
    res = Reservations(bare_scene, {0: Timeline(0, np.zeros(6)), 1: timeline})
    gaps = ArmGapChecker(bare_scene)
    alone = CollisionChecker(bare_scene, arms=[0])
    rng = np.random.default_rng(3)
    near = None
    for _ in range(20000):
        q = rng.uniform(np.full(6, -np.pi), np.full(6, np.pi))
        if alone.in_collision(0.0, {0: q}):
            continue
        if gaps.gap({0: q, 1: q_rel}) < 0.01 and gaps.gap({0: q, 1: q_park}) > 0.2:
            near = q
            break
    assert near is not None, 'test setup: a pose of arm 0 next to arm 1 at the bin'
    assert not res.keep_clear_of(0, [(1, 1.0, 3.0)])(near)
    assert res.keep_clear_of(0, [(1, move.end + 1.0, move.end + 2.0)])(near)
    assert not res.keep_clear_of(0, [(1, move.end + 1.0, move.end + 2.0), (1, 1.0, 3.0)])(near)


def test_clear_of_agrees_with_asking_each_posture(bare_scene):
    gaps = ArmGapChecker(bare_scene)
    rng = np.random.default_rng(11)
    lo, hi = np.full(6, -np.pi), np.full(6, np.pi)
    others = [(1, rng.uniform(lo, hi)) for _ in range(8)]
    for d in (0.023, 0.1):
        clear = gaps.clear_of(0, others, d)
        for _ in range(150):
            q = rng.uniform(lo, hi)
            expected = all(gaps.apart({0: q, 1: qo}, d) for _, qo in others)
            assert clear(q) == expected
