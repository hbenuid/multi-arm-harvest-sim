"""
Tests for timing, cup tracking, timed collision replays and transit planning.
"""

import numpy as np
import pytest

from harvest.collision import CollisionChecker, release_configuration
from harvest.kinematics import branch_of, pick_pose
from harvest.orchard import Capsule, Row, RowConfig
from harvest.scene import build_scene
from harvest.trips import (
    JointTrajectory,
    MotionLimits,
    TransitPlanner,
    approach_path,
    first_collision,
    quintic,
    retreat_path,
    stretch,
    time_path,
    track_cup,
    within_limits,
)

LIMITS = MotionLimits()


def finite_differences(traj: JointTrajectory, dt=0.004):
    ts = np.arange(traj.start, traj.end, dt)
    qs = np.array([traj(t) for t in ts])
    v = np.diff(qs, axis=0) / dt
    a = np.diff(v, axis=0) / dt
    return qs, v, a


def row_with(*capsules):
    return Row(RowConfig(), -1, tuple(capsules), np.zeros((0, 3)), np.zeros(0), np.zeros(0, int))


@pytest.fixture(scope='module')
def bare():
    return build_scene(row_with(), arms=[0])


# ------------------------------------------------------------------ timing


PATH = [
    np.zeros(6),
    np.array([1.0, -0.5, 0.8, 0.2, -1.0, 2.0]),
    np.array([1.5, 0.3, 1.2, -0.4, 0, 1]),
]


def test_timed_path_starts_and_ends_exactly_and_at_rest():
    traj = time_path(PATH, LIMITS, t0=2.0)
    assert traj.start == 2.0
    np.testing.assert_array_equal(traj.q[0], PATH[0])
    np.testing.assert_array_equal(traj.q[-1], PATH[-1])
    _, v, _ = finite_differences(traj)
    assert np.max(np.abs(v[0])) < 0.05 and np.max(np.abs(v[-1])) < 0.05


@pytest.mark.parametrize('scale', [1.0, 0.5])
def test_timed_path_respects_joint_speed_and_acceleration(scale):
    limits = MotionLimits(scale=scale)
    traj = time_path(PATH, limits)
    _, v, a = finite_differences(traj)
    assert np.max(np.abs(v)) <= limits.vmax[0] * 1.01
    assert np.max(np.abs(a)) <= limits.amax[0] * 1.01
    assert within_limits(traj.t, traj.q, limits)


@pytest.mark.parametrize('seed', range(10))
def test_random_timed_paths_stay_within_the_acceleration_limit(seed):
    rng = np.random.default_rng(seed)
    path = [rng.uniform(-2, 2, 6) for _ in range(rng.integers(2, 6))]
    traj = time_path(path, LIMITS)
    _, v, a = finite_differences(traj)
    assert np.max(np.abs(v)) <= LIMITS.vmax[0] * 1.01
    assert np.max(np.abs(a)) <= LIMITS.amax[0] * 1.01


def test_timed_path_stays_on_the_planned_segments():
    traj = time_path(PATH, LIMITS)
    seg_pts = np.concatenate(
        [
            a + np.linspace(0, 1, 2001)[:, None] * (b - a)
            for a, b in zip(PATH, PATH[1:], strict=False)
        ]
    )
    deviation = max(np.min(np.max(np.abs(seg_pts - q), axis=1)) for q in traj.q)
    assert deviation < 0.01  # radians, on the worst joint


def test_stretch_slows_down_but_never_speeds_up():
    traj = time_path(PATH, LIMITS)
    slow = stretch(traj, 2 * traj.duration)
    assert slow.duration == pytest.approx(2 * traj.duration)
    np.testing.assert_allclose(slow(slow.end), traj(traj.end))
    with pytest.raises(ValueError):
        stretch(traj, 0.5 * traj.duration)


def test_quintic_meets_its_boundary_conditions():
    p0, v0, p1, v1, t_end = [0, 1, 2], [0.1, 0, 0], [0.3, 0.8, 2.2], [0, 0, 0.2], 0.7
    f = quintic(p0, v0, p1, v1, t_end)
    h = 1e-5
    np.testing.assert_allclose(f(0), p0, atol=1e-12)
    np.testing.assert_allclose(f(t_end), p1, atol=1e-12)
    np.testing.assert_allclose((f(h) - f(0)) / h, v0, atol=1e-4)
    np.testing.assert_allclose((f(t_end) - f(t_end - h)) / h, v1, atol=1e-4)
    acc0 = (f(2 * h) - 2 * f(h) + f(0)) / h**2
    acc1 = (f(t_end) - 2 * f(t_end - h) + f(t_end - 2 * h)) / h**2
    np.testing.assert_allclose(acc0, 0, atol=1e-3)
    np.testing.assert_allclose(acc1, 0, atol=1e-3)


@pytest.mark.parametrize('speed', [0.02, 0.1])
def test_approach_and_retreat_follow_the_same_straight_line(speed):
    standoff, contact = np.array([0.3, -0.2, 1.4]), np.array([0.35, -0.08, 1.45])
    approach, start = approach_path(standoff, contact, speed, 0.3, 0.6)
    retreat = retreat_path(contact, standoff, speed, 0.3, 0.6)
    line = contact - standoff
    h = 1e-6
    # The approach starts moving with the vehicle and ends still on the apple.
    np.testing.assert_allclose(approach(0.0), start, atol=1e-12)
    np.testing.assert_allclose((approach(h) - approach(0)) / h, [speed, 0, 0], atol=1e-4)
    np.testing.assert_allclose(approach(0.9), contact, atol=1e-12)
    np.testing.assert_allclose((approach(0.9) - approach(0.9 - h)) / h, 0, atol=1e-4)
    # The retreat leaves the apple from rest and ends moving with the vehicle.
    np.testing.assert_allclose((retreat(h) - retreat(0)) / h, 0, atol=1e-4)
    np.testing.assert_allclose((retreat(0.9) - retreat(0.9 - h)) / h, [speed, 0, 0], atol=1e-4)
    # Between the easing phases both lie exactly on the line from standoff to apple.
    for t in np.linspace(0.3, 0.9, 25):
        for p in (approach(t), retreat(t - 0.3)):
            offset = p - standoff
            np.testing.assert_allclose(np.cross(offset, line), 0, atol=1e-12)


# ------------------------------------------------------------------ tracking the cup


def test_tracking_keeps_the_cup_exactly_on_its_world_path_while_the_vehicle_moves(bare):
    speed = 0.1
    contact = pick_pose([0.9, 0.0, 1.5], 0.04, [0, 1, 0])

    def vehicle_x(t):
        return 0.1 + speed * t

    start = bare.kinematics.ik(bare.to_mount(0, vehicle_x(0), contact))
    branch = start[0].branch
    traj = track_cup(
        bare,
        0,
        branch,
        lambda t: contact,
        0.0,
        t1=2.0,
        vehicle_x=vehicle_x,
        q_start=start[0].q,
        limits=LIMITS,
    )
    assert traj is not None
    for t, q in zip(traj.t, traj.q, strict=True):
        cup = bare.mount_pose(0, vehicle_x(t)) @ bare.kinematics.fk(q)
        np.testing.assert_allclose(cup, contact, atol=1e-8)
        assert branch_of(q) == branch
    assert np.max(np.abs(np.diff(traj.q, axis=0))) < 0.01, 'joints move smoothly'


def test_tracking_gives_up_when_the_branch_runs_out_of_reach(bare):
    contact = pick_pose([0.9, 0.0, 1.5], 0.04, [0, 1, 0])
    start = bare.kinematics.ik(bare.to_mount(0, 0.0, contact))

    def vehicle_x(t):  # drives 3 m away during the move
        return 3.0 * t

    traj = track_cup(
        bare,
        0,
        start[0].branch,
        lambda t: contact,
        0,
        t1=1,
        vehicle_x=vehicle_x,
        q_start=start[0].q,
        limits=LIMITS,
    )
    assert traj is None


def test_within_limits_rejects_motion_that_is_too_fast():
    ts = np.linspace(0, 0.1, 11)
    fast = np.outer(ts, np.full(6, 2 * np.pi))  # 2*pi rad/s on every joint
    assert not within_limits(ts, fast, LIMITS)
    slow = np.outer(ts, np.full(6, 0.5))
    assert within_limits(ts, slow, LIMITS)


# ------------------------------------------------------------------ timed replays


def sweep(bare_scene):
    """
    The first joint swings 1 rad while the vehicle stands still: the arm sweeps sideways.
    """
    q0 = release_configuration(CollisionChecker(bare_scene, arms=[0]), 0)
    q1 = q0 + np.array([1.0, 0, 0, 0, 0, 0])
    return time_path([q0, q1], LIMITS), q0


def test_a_timed_replay_finds_a_bar_in_the_way_and_only_then(bare):
    traj, q0 = sweep(bare)
    # Put a thin bar where the cup is halfway through the sweep.
    mid = traj((traj.start + traj.end) / 2)
    cup = bare.mount_pose(0, 0.0) @ bare.kinematics.fk(mid)
    bar = Capsule(cup[:3, 3] - [0, 0, 0.3], cup[:3, 3] + [0, 0, 0.3], 0.003, 'shoot')
    blocked = build_scene(row_with(bar), arms=[0])
    hit = first_collision(CollisionChecker(blocked, arms=[0]), 0, traj, lambda t: 0.0)
    assert hit is not None and traj.start < hit < traj.end
    assert first_collision(CollisionChecker(bare, arms=[0]), 0, traj, lambda t: 0.0) is None


def test_a_timed_replay_checks_densely(bare):
    traj, _ = sweep(bare)
    checker = CollisionChecker(bare, arms=[0])
    seen = []
    original = checker.arm_in_collision

    def record(vehicle_x, arm, q):
        seen.append((vehicle_x, np.array(q, copy=True)))
        return original(vehicle_x, arm, q)

    checker.arm_in_collision = record

    def vehicle_x(t):
        return 0.5 * t  # fast vehicle, so the 2 mm rule matters too

    first_collision(checker, 0, traj, vehicle_x)
    xs = np.array([x for x, _ in seen])
    qs = np.array([q for _, q in seen])
    assert np.max(np.abs(np.diff(qs, axis=0))) <= 0.01 + 1e-12
    assert np.max(np.abs(np.diff(xs))) <= 0.002 + 1e-12
    np.testing.assert_allclose(qs[0], traj.q[0])
    np.testing.assert_allclose(qs[-1], traj.q[-1])


# ------------------------------------------------------------------ transit planning


def test_transits_are_collision_free_in_the_vehicle_frame_and_reproducible(bare):
    planner = TransitPlanner(bare, 0)
    q0 = release_configuration(CollisionChecker(bare, arms=[0]), 0)
    goal_pose = pick_pose([0.75, -0.2, 1.3], 0.0, [0, 1, 0])
    goal = bare.kinematics.ik(bare.to_mount(0, 0.0, goal_pose), q_ref=q0)
    goal = [s for s in goal if not planner.checker(False).in_collision(0.0, {0: s.q})][0]
    a = planner.plan(q0, goal.q, 1.0, np.random.default_rng(3))
    b = planner.plan(q0, goal.q, 1.0, np.random.default_rng(3))
    np.testing.assert_array_equal(a.q, b.q)
    assert first_collision(CollisionChecker(bare, arms=[0]), 0, a, lambda t: 0.0) is None
    assert within_limits(a.t, a.q, LIMITS)


def test_the_snapshot_fallback_plans_around_the_row(bare):
    # A bar right across the straight-line path: the vehicle-frame planner goes through
    # it (it ignores the row); planning around a snapshot of the row avoids it.
    traj, q0 = sweep(bare)
    q1 = traj.q[-1]
    mid = traj((traj.start + traj.end) / 2)
    cup = bare.mount_pose(0, 0.0) @ bare.kinematics.fk(mid)
    bar = Capsule(cup[:3, 3] - [0, 0, 0.15], cup[:3, 3] + [0, 0, 0.15], 0.01, 'limb')
    scene = build_scene(row_with(bar), arms=[0])
    planner = TransitPlanner(scene, 0)
    checker = CollisionChecker(scene, arms=[0])
    plain = planner.plan(q0, q1, 0.0, np.random.default_rng(0))
    assert first_collision(checker, 0, plain, lambda t: 0.0) is not None
    around = planner.plan(q0, q1, 0.0, np.random.default_rng(0), snapshot_x=0.0)
    assert around is not None
    assert first_collision(checker, 0, around, lambda t: 0.0) is None


# ------------------------------------------------------------------ whole trips


def test_a_slowed_approach_still_starts_inside_the_window(monkeypatch):
    # When the approach at its usual speed is too fast for the joints, it is retried
    # slower. A slower approach starts earlier, so it must also land later: otherwise it
    # starts before the window opens, where the standoff pose can collide (here the rear
    # arm's wrist would hit the front arm's pedestal).
    from harvest import trips
    from harvest.orchard import generate_row
    from harvest.windows import compute_windows

    scene = build_scene(generate_row(RowConfig(length=2.0), seed=1))
    arm, apple = 1, 0
    windows = compute_windows(scene, arms=[arm], apples=[apple])
    window = next(w for w in windows.windows(apple, arm) if (w.direction, w.branch) == (3, 6))
    settings = trips.TripSettings()
    speed, x0 = 0.03, window.start - 0.3

    def vx(t):
        return x0 + speed * t

    usual = settings.approach_time + settings.sync_time
    real = trips.track_cup

    def too_fast_at_usual_speed(scene, arm, branch, cup_pose, t0, *, t1, **kwargs):
        if abs((t1 - t0) - usual) < 1e-9:
            return None
        return real(scene, arm, branch, cup_pose, t0, t1=t1, **kwargs)

    monkeypatch.setattr(trips, 'track_cup', too_fast_at_usual_speed)
    t_contact_min = (window.start + speed * settings.approach_time + 0.005 - x0) / speed
    q_start = release_configuration(CollisionChecker(scene, arms=[arm]), arm)
    out = trips.plan_outbound(
        scene,
        TransitPlanner(scene, arm),
        CollisionChecker(scene, arms=[arm]),
        apple,
        window.direction,
        branch=window.branch,
        q_start=q_start,
        t_ready=0.0,
        t_contact_min=t_contact_min,
        vehicle_x=vx,
        speed=speed,
        standoff=windows.settings.standoff,
        settings=settings,
        rng=np.random.default_rng(0),
    )
    assert out is not None
    slower = 0.5 * settings.approach_time  # the first slow-down is 1.5x
    assert out.t_contact >= t_contact_min + slower - 1e-9
    assert out.approach.duration == pytest.approx(1.5 * settings.approach_time + settings.sync_time)


def test_a_departure_a_fraction_of_a_microsecond_after_ready_still_joins_up():
    # Regression (sweep, 2026-12-02): the arm set off 0.78 us after it was ready; with no
    # wait in between, the trip did not join the arm's timeline (gaps over 1e-9 s are
    # refused) and the run stopped.
    from harvest import trips
    from harvest.coordination import TIME_TOLERANCE, Timeline
    from harvest.orchard import generate_row
    from harvest.windows import compute_windows

    scene = build_scene(generate_row(RowConfig(length=2.0), seed=1))
    arm, apple = 1, 0
    windows = compute_windows(scene, arms=[arm], apples=[apple])
    window = max(windows.windows(apple, arm), key=lambda w: w.length)
    settings = trips.TripSettings()
    speed, x0 = 0.03, window.start - 0.3

    def vx(t):
        return x0 + speed * t

    q_start = release_configuration(CollisionChecker(scene, arms=[arm]), arm)
    t_contact_min = (window.start + 0.05 - x0) / speed

    def outbound(t_ready):
        return trips.plan_outbound(
            scene,
            TransitPlanner(scene, arm),
            CollisionChecker(scene, arms=[arm]),
            apple,
            window.direction,
            branch=window.branch,
            q_start=q_start,
            t_ready=t_ready,
            t_contact_min=t_contact_min,
            vehicle_x=vx,
            speed=speed,
            standoff=windows.settings.standoff,
            settings=settings,
            rng=np.random.default_rng(0),
        )

    first = outbound(0.0)
    assert first is not None
    depart = first.transit.start
    for gap in (5e-7, 1e-8):
        out = outbound(depart - gap)
        assert out.transit.start == pytest.approx(depart, abs=1e-12)  # the same plan
        timeline = Timeline(arm, q_start, depart - gap)
        for traj in (out.wait, out.transit, out.approach):
            if traj is not None:
                timeline.append(trips.Segment('x', traj))
        assert abs(timeline.end - out.approach.end) < TIME_TOLERANCE
