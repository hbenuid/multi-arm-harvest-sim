"""
Arm motions for one pick: travel out, approach, pull, retreat, travel back.

A trip, in the order it happens:
  1. transit out   bin -> standoff (the cup 10 cm out from the apple, on the approach line).
                   Planned in the vehicle frame (vehicle, bin and arm only) with RRT-Connect,
                   timed with TOPP-RA. Starts and ends at rest relative to the vehicle.
  2. approach      first the cup, still moving with the vehicle, eases to a stop in the
                   world at the standoff point (`sync_time`); then it moves exactly along the
                   straight approach line onto the apple. Joint velocities stay continuous.
  3. pull          the cup holds the apple (still in the world) while the vehicle drives
                   on, for a random time unknown in advance.
  4. retreat       exactly back along the approach line with the apple, far enough (25 cm)
                   to clear the limbs along the wires, then eases back up to the vehicle's
                   speed (`sync_time`). The first 10 cm retrace poses the approach checked.
  5. transit back  to the release pose over the bin, carrying the apple (RRT + TOPP-RA).
Every timed motion is then replayed against the moving row (`first_collision`); a motion
that hits anything is rejected and planned again.

All trajectories are dense samples (a few ms apart) in absolute simulation time, linearly
interpolated in between.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline

from harvest import topp
from harvest.collision import CollisionChecker
from harvest.kinematics import (
    JOINT_LOWER,
    JOINT_UPPER,
    SingularityMargin,
    approach_directions,
    pick_pose,
)
from harvest.rrt import rrt_connect, shortcut
from harvest.scene import Scene

UR5E_SPEED = np.pi  # rad/s on every joint (UR5e datasheet: 180 deg/s)
DEFAULT_MARGIN = SingularityMargin()
ACCELERATION_SAFETY = 0.92  # TOPP-RA times against this share of the acceleration limit
RETREAT_MARGIN = SingularityMargin(wrist=0.02, elbow=0.02, shoulder=0.01)  # last resort


@dataclass(frozen=True)
class MotionLimits:
    """
    Joint limits for timing. `scale` slows everything down by one factor.
    """

    velocity: float = UR5E_SPEED
    # Moderate, so a held apple stays on the cup: about 3-5 m/s^2 at the cup.
    acceleration: float = 6.0
    scale: float = 1.0

    @property
    def vmax(self) -> np.ndarray:
        """
        The joint speed limits, scaled.
        """
        return np.full(6, self.velocity * self.scale)

    @property
    def amax(self) -> np.ndarray:
        """
        The joint acceleration limits, scaled.
        """
        return np.full(6, self.acceleration * self.scale**2)


@dataclass
class JointTrajectory:
    """
    Joint angles sampled densely over absolute time; linear between samples.
    """

    t: np.ndarray  # (n,) increasing
    q: np.ndarray  # (n, 6)

    def __post_init__(self):
        self.t = np.asarray(self.t, float)
        self.q = np.asarray(self.q, float)
        if len(self.t) < 2 or np.any(np.diff(self.t) <= 0):
            raise ValueError('a trajectory needs at least two samples at increasing times')

    @property
    def start(self) -> float:
        """
        When the trajectory starts.
        """
        return float(self.t[0])

    @property
    def end(self) -> float:
        """
        When the trajectory ends.
        """
        return float(self.t[-1])

    @property
    def duration(self) -> float:
        """
        How long the trajectory lasts.
        """
        return self.end - self.start

    def __call__(self, time: float) -> np.ndarray:
        """
        The joint angles at a time, interpolated linearly and held at the ends.
        """
        t = self.t
        time = min(max(float(time), t[0]), t[-1])  # (scalars: no numpy call)
        k = min(max(int(np.searchsorted(t, time)) - 1, 0), len(t) - 2)
        s = (time - self.t[k]) / (self.t[k + 1] - self.t[k])
        return self.q[k] + s * (self.q[k + 1] - self.q[k])

    def shifted(self, dt: float) -> JointTrajectory:
        """
        The same trajectory, dt later.
        """
        return JointTrajectory(self.t + dt, self.q)

    def until(self, time: float) -> JointTrajectory:
        """
        The motion up to `time` (which must be after the start), cut exactly there.
        """
        if time <= self.start:
            raise ValueError('can only cut a trajectory after its start')
        if time >= self.end:
            return self
        k = int(np.searchsorted(self.t, time, side='left'))  # t[k-1] < time <= t[k]
        if self.t[k] == time:
            return JointTrajectory(self.t[: k + 1], self.q[: k + 1])
        return JointTrajectory(np.append(self.t[:k], time), np.vstack([self.q[:k], self(time)]))

    def after(self, time: float) -> JointTrajectory:
        """
        The motion from `time` (which must be before the end) on, cut exactly there.
        """
        if time >= self.end:
            raise ValueError('can only cut a trajectory before its end')
        if time <= self.start:
            return self
        k = int(np.searchsorted(self.t, time, side='right'))  # t[k-1] <= time < t[k]
        if self.t[k - 1] == time:
            return JointTrajectory(self.t[k - 1 :], self.q[k - 1 :])
        return JointTrajectory(np.insert(self.t[k:], 0, time), np.vstack([self(time), self.q[k:]]))

    def between(self, t0: float, t1: float) -> JointTrajectory:
        """
        The part of the trajectory from t0 to t1.
        """
        return self.after(t0).until(t1)

    @staticmethod
    def hold(q, t0: float, t1: float) -> JointTrajectory:
        """
        Hold q still from t0 to t1.
        """
        return JointTrajectory(np.array([t0, t1]), np.array([q, q]))


@dataclass
class Segment:
    """
    One part of an arm's motion, for records, playback and arm-to-arm checks.
    """

    kind: str  # wait, park, transit out, approach, pull, hold, retreat, transit back, release
    traj: JointTrajectory
    apple: int | None = None
    carrying: bool = False  # the apple is off the tree and on the cup during this segment

    @property
    def on_cup(self) -> int | None:
        """
        The apple at the cup: being pulled, or carried. Another arm keeps clear of it.
        """
        if self.apple is not None and (self.carrying or self.kind == 'pull'):
            return self.apple
        return None

    def shifted(self, dt: float) -> Segment:
        """
        The same segment, dt later.
        """
        return Segment(self.kind, self.traj.shifted(dt), self.apple, self.carrying)


# ------------------------------------------------------------------ timing (TOPP-RA)


def _densify(path, max_step: float) -> np.ndarray:
    out = [np.asarray(path[0], float)]
    for p, q in zip(path, path[1:], strict=False):
        a, b = np.asarray(p, float), np.asarray(q, float)
        n = max(1, int(np.ceil(np.max(np.abs(b - a)) / max_step)))
        out.extend(a + (b - a) * (k / n) for k in range(1, n))
        out.append(b)  # exactly, not a + (b - a), which can be off in the last digit
    return np.array(out)


def time_path(path, limits: MotionLimits, t0: float = 0.0, dt: float = 0.004) -> JointTrajectory:
    """
    Fastest timing of a joint-space path within the limits, from rest to rest.

    The piecewise-linear path is sampled every 0.05 rad and passed through a cubic spline;
    TOPP-RA (topp.py: the algorithm specialized to box limits, ~3x faster than the toppra
    library with the same result) then finds the fastest timing along it. The spline stays
    within a few millimetres of the straight segments, and the timed result is checked
    again for collisions by the caller. TOPP-RA keeps the limits only at its grid points;
    between them the spline's bends can push the acceleration a few percent over, so it
    times against ACCELERATION_SAFETY of the limit (tests/test_trips.py checks the result).
    """
    q = _densify(path, 0.05)
    if len(q) < 2 or np.max(np.abs(q[-1] - q[0])) < 1e-9 and len(q) == 2:
        return JointTrajectory.hold(q[0], t0, t0 + dt)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    keep = np.concatenate([[True], np.diff(s) > 1e-12])
    q, s = q[keep], s[keep]
    if len(q) < 2:
        return JointTrajectory.hold(q[0], t0, t0 + dt)
    spline = CubicSpline(s / s[-1], q, bc_type='not-a-knot')  # as toppra builds it
    grid = np.linspace(0, 1, int(np.clip(12 * len(q), 1000, 5000)))
    x, u = topp.time_spline(spline, grid, limits.vmax, ACCELERATION_SAFETY * limits.amax)
    ts, samples = topp.sample(spline, grid, x, u, dt)
    samples[0], samples[-1] = q[0], q[-1]  # exact endpoints
    return JointTrajectory(ts + t0, samples)


def stretch(traj: JointTrajectory, duration: float) -> JointTrajectory:
    """
    The same motion, slowed down uniformly to take `duration` (never faster).
    """
    if duration < traj.duration - 1e-9:
        raise ValueError('can only slow a trajectory down')
    ratio = duration / traj.duration
    return JointTrajectory(traj.start + (traj.t - traj.start) * ratio, traj.q)


# ------------------------------------------------------------------ cup paths in the world


def quintic(p0, v0, p1, v1, duration: float) -> Callable[[float], np.ndarray]:
    """
    Position over time from (p0, v0) to (p1, v1), zero acceleration at both ends.
    """
    p0, v0, p1, v1 = (np.asarray(a, float) for a in (p0, v0, p1, v1))
    t_end = duration
    # Coefficients of p(s) = c0 + c1 s + ... + c5 s^5, s in [0, t_end].
    c0, c1, c2 = p0, v0, np.zeros_like(p0)
    d = p1 - p0 - v0 * t_end
    e = v1 - v0
    c3 = (10 * d - 4 * e * t_end) / t_end**3
    c4 = (-15 * d + 7 * e * t_end) / t_end**4
    c5 = (6 * d - 3 * e * t_end) / t_end**5

    def position(s: float) -> np.ndarray:
        s = min(max(float(s), 0.0), t_end)
        return c0 + c1 * s + c2 * s**2 + c3 * s**3 + c4 * s**4 + c5 * s**5

    return position


def smooth_step(u: float) -> float:
    """
    0 -> 1 with zero speed and acceleration at both ends (u clipped to [0, 1]).
    """
    u = min(max(float(u), 0.0), 1.0)
    return u**3 * (10 - 15 * u + 6 * u**2)


def approach_path(standoff_pt, contact_pt, speed: float, sync: float, duration: float):
    """
    Cup position over time (from 0) for the approach: ease to a stop at the standoff
    point (from the vehicle's speed), then the straight line onto the apple.
    """
    v = np.array([speed, 0.0, 0.0])
    start = standoff_pt - v * sync / 2
    ease = quintic(start, v, standoff_pt, np.zeros(3), sync)

    def position(t: float) -> np.ndarray:
        if t <= sync:
            return ease(t)
        return standoff_pt + smooth_step((t - sync) / duration) * (contact_pt - standoff_pt)

    return position, start


def retreat_path(contact_pt, end_pt, speed: float, sync: float, duration: float):
    """
    Cup position over time (from 0) for the retreat: the straight line back from the
    apple, then ease up to the vehicle's speed.
    """
    v = np.array([speed, 0.0, 0.0])
    ease = quintic(end_pt, np.zeros(3), end_pt + v * sync / 2, v, sync)

    def position(t: float) -> np.ndarray:
        if t <= duration:
            return contact_pt + smooth_step(t / duration) * (end_pt - contact_pt)
        return ease(t - duration)

    return position


def track_cup(
    scene: Scene,
    arm: int,
    branch: int,
    cup_pose: Callable[[float], np.ndarray],
    t0: float,
    *,
    t1: float,
    vehicle_x: Callable[[float], float],
    q_start,
    limits: MotionLimits,
    margin: SingularityMargin = DEFAULT_MARGIN,
    dt: float = 0.004,
) -> JointTrajectory | None:
    """
    Joint motion that keeps the cup on a world-frame path while the vehicle moves.

    Solved by IK at every sample, staying in one IK branch and following the nearest
    copy of each joint angle, so the motion is continuous. Returns None if the branch is
    lost (out of reach, joint range or too near a singularity) or the motion would exceed
    the joint velocity or acceleration limits.
    """
    n = max(2, int(np.ceil((t1 - t0) / dt)) + 1)
    ts = np.linspace(t0, t1, n)
    qs = np.empty((n, 6))
    q_prev = np.asarray(q_start, float)
    for k, t in enumerate(ts):
        pose = scene.to_mount(arm, vehicle_x(t), cup_pose(t))
        q = scene.kinematics.ik_branch(pose, branch, q_prev, margin)
        if q is None:
            return None
        qs[k] = q_prev = q
    if not within_limits(ts, qs, limits):
        return None
    return JointTrajectory(ts, qs)


def within_limits(ts, qs, limits: MotionLimits, slack: float = 1.02) -> bool:
    """
    Joint ranges, and velocity and acceleration from finite differences.
    """
    if np.any(qs < JOINT_LOWER) or np.any(qs > JOINT_UPPER):
        return False
    dt = np.diff(ts)
    v = np.diff(qs, axis=0) / dt[:, None]
    if np.any(np.abs(v) > limits.vmax * slack):
        return False
    if len(v) > 1:
        a = np.diff(v, axis=0) / (0.5 * (dt[1:] + dt[:-1]))[:, None]
        if np.any(np.abs(a) > limits.amax * slack):
            return False
    return True


# ------------------------------------------------------------------ checking timed motions


def first_collision(
    checker: CollisionChecker,
    arm: int,
    traj: JointTrajectory,
    vehicle_x: Callable[[float], float],
    *,
    carrying: bool = False,
    carried_radius: float | None = None,
    max_joint_step: float = 0.01,
    max_vehicle_step: float = 0.002,
) -> float | None:
    """
    Replay a timed motion against the moving row; the first unsafe time, or None.

    Samples are close enough that no joint moves more than `max_joint_step` radians and the
    vehicle no more than `max_vehicle_step` metres between checks.
    """
    t, q = traj.t, traj.q
    # Every sample at once: j/n of the way along each piece of the motion, n large enough
    # for both steps, and the very end; then only the checks run one by one.
    x = np.array([vehicle_x(float(ti)) for ti in t])
    dq = np.max(np.abs(np.diff(q, axis=0)), axis=1)
    n = np.ceil(np.maximum(dq / max_joint_step, np.abs(np.diff(x)) / max_vehicle_step))
    n = np.maximum(1, n).astype(int)
    piece = np.repeat(np.arange(len(n)), n)
    f = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) / n[piece]
    ts = np.append(t[piece] + (t[piece + 1] - t[piece]) * f, t[-1])
    qs = np.vstack([q[piece] + f[:, None] * (q[piece + 1] - q[piece]), q[-1:]])
    checker.set_carrying(arm, carrying, carried_radius)
    try:
        for ti, qi in zip(ts.tolist(), qs, strict=True):
            if checker.arm_in_collision(vehicle_x(ti), arm, qi):
                return float(ti)
        return None
    finally:
        checker.set_carrying(arm, False)


# ------------------------------------------------------------------ transits


@dataclass
class TransitPlanner:
    """
    Plans arm moves between two configurations, timed with TOPP-RA.

    By default in the vehicle frame: the vehicle, bin, ground and the arm itself. The row
    is left out on purpose (it moves past the vehicle), and every timed transit is replayed
    against the moving row afterwards. When that replay keeps failing, the fallback plans
    around a snapshot of the row at a given vehicle position (`snapshot_x`), then the
    replay checks the result again.
    """

    scene: Scene
    arm: int
    limits: MotionLimits = MotionLimits()
    max_iterations: int = 3000
    blind: bool = False  # never plan around the row, not even in the snapshot fallback
    # Planning a detour: configurations must also pass this test (where other arms will
    # be; coordination.Reservations.keep_clear_of). None: other arms are not considered.
    keep_clear: Callable[[np.ndarray], bool] | None = field(default=None, repr=False)
    _checkers: dict = field(default_factory=dict, repr=False)

    def checker(
        self, carrying: bool, radius: float | None = None, with_row: bool = False
    ) -> CollisionChecker:
        """
        A collision checker for this arm, carrying an apple or not, with or without
        the row. Checkers are made once and reused.
        """
        with_row = with_row and not self.blind
        key = (carrying, with_row)
        if key not in self._checkers:
            # Travel in the aisle never looks at the row: check it on the scene without one
            # (the same answers, much faster on long rows; Scene.without_row).
            scene = self.scene if with_row else self.scene.without_row()
            self._checkers[key] = CollisionChecker(scene, obstacles=with_row, arms=[self.arm])
        c = self._checkers[key]
        c.set_carrying(self.arm, carrying, radius)
        return c

    def path(
        self,
        q_start,
        q_goal,
        rng,
        *,
        carrying: bool = False,
        radius: float | None = None,
        snapshot_x: float | None = None,
    ):
        """
        A collision-free joint path from q_start to q_goal by RRT-Connect and
        shortcutting, or None. snapshot_x checks it against the row at that vehicle
        position; otherwise the row is left out.
        """
        checker = self.checker(carrying, radius, with_row=snapshot_x is not None)
        x = 0.0 if snapshot_x is None else snapshot_x
        keep_clear = self.keep_clear

        def valid(q):
            if checker.arm_in_collision(x, self.arm, q):
                return False
            return keep_clear is None or keep_clear(q)

        raw = rrt_connect(
            q_start,
            q_goal,
            valid,
            JOINT_LOWER,
            JOINT_UPPER,
            rng=rng,
            max_iterations=self.max_iterations,
        )
        if raw is None:
            return None
        return shortcut(raw, valid, rng)

    def plan(
        self,
        q_start,
        q_goal,
        t0: float,
        rng,
        *,
        carrying: bool = False,
        radius: float | None = None,
        snapshot_x: float | None = None,
    ):
        """
        A timed transit starting at t0, or None if no path was found.
        """
        path = self.path(
            q_start, q_goal, rng, carrying=carrying, radius=radius, snapshot_x=snapshot_x
        )
        if path is None:
            return None
        return time_path(path, self.limits, t0)


# ------------------------------------------------------------------ whole trips


@dataclass(frozen=True)
class TripSettings:
    """
    Timing and fallbacks for the straight parts of a trip.
    """

    approach_time: float = 0.6  # standoff -> on the apple, along the line (s)
    # Easing between moving with the vehicle and standing still in the world, at the far
    # end of the approach and of the retreat (s).
    sync_time: float = 0.3
    retreat_time: float = 0.8  # backing off the apple, carrying it (s)
    # How far the cup backs off along the approach line before turning for the bin: out of
    # the limbs along the wires. Shorter ones are tried if the arm cannot reach that far.
    retreat_distances: tuple[float, ...] = (0.25, 0.18, 0.10)
    # If a straight-line move would need joints faster than the limits (some postures turn
    # small cup motions into large joint motions), it is tried this many times slower.
    slow_downs: tuple[float, ...] = (1.0, 1.5, 2.0)
    attempts: int = 3  # transit plans tried (new random draws) before giving up
    limits: MotionLimits = MotionLimits()
    max_iterations: int = 3000  # RRT-Connect budget per plan


@dataclass
class Outbound:
    """
    Travel to an apple and the approach onto it.
    """

    wait: JointTrajectory | None  # holding still before setting off, if early
    transit: JointTrajectory
    approach: JointTrajectory
    t_contact: float
    direction: int
    branch: int


@dataclass
class Return:
    """
    Backing off an apple (carrying it or not) and travelling to the release pose.
    """

    retreat: JointTrajectory
    transit: JointTrajectory


def _poses(scene: Scene, apple: int, direction_vec, standoff: float):
    """
    World poses of the cup on the apple and at the standoff point.
    """
    row = scene.row
    assert row is not None
    contact = pick_pose(row.apples[apple], row.apple_radii[apple], direction_vec)
    back = contact.copy()
    back[:3, 3] -= standoff * contact[:3, 2]
    return contact, back


def _moving_pose(rotation_pose, path, t0):
    def pose(t):
        out = rotation_pose.copy()
        out[:3, 3] = path(t - t0)
        return out

    return pose


def plan_outbound(
    scene: Scene,
    planner: TransitPlanner,
    row_checker: CollisionChecker,
    apple: int,
    direction: int,
    *,
    branch: int,
    q_start,
    t_ready: float,
    t_contact_min: float,
    vehicle_x: Callable[[float], float],
    speed: float,
    standoff: float,
    settings: TripSettings,
    rng: np.random.Generator,
    margin: SingularityMargin = DEFAULT_MARGIN,
) -> Outbound | None:
    """
    Plan the trip from rest at q_start (from t_ready on) onto an apple, in one mode.

    The cup lands on the apple no earlier than t_contact_min, as early as the arm can make
    it otherwise. Returns None if the mode is unreachable at that time, no path is found,
    or every timed attempt hits something.
    """
    arm = planner.arm
    contact, back = _poses(scene, apple, approach_directions()[direction], standoff)
    for slow in settings.slow_downs:
        approach_time = settings.approach_time * slow
        # A slower approach starts earlier; land later by as much, so that it still starts
        # where the window guarantees the standoff pose (t_contact_min allows for the
        # approach at its usual speed).
        t_contact = t_contact_min + (slow - 1.0) * settings.approach_time
        # Vehicle-frame plans first; if their timed replays hit the row, plan around the
        # row as it stands halfway through the move.
        for attempt in range(2 * settings.attempts):
            snapshot = attempt >= settings.attempts
            transit = None
            for _ in range(4):  # the goal moves with time: settle the arrival time
                t_arrive = t_contact - approach_time - settings.sync_time
                path, start = approach_path(
                    back[:3, 3], contact[:3, 3], speed, settings.sync_time, approach_time
                )
                goal = back.copy()
                goal[:3, 3] = start
                goal_pose = scene.to_mount(arm, vehicle_x(t_arrive), goal)
                goals = [
                    s
                    for s in scene.kinematics.ik(goal_pose, q_ref=q_start, margin=margin)
                    if s.branch == branch
                ]
                if not goals:
                    return None
                snapshot_x = vehicle_x(t_arrive - 0.5) if snapshot else None
                transit = planner.plan(q_start, goals[0].q, 0.0, rng, snapshot_x=snapshot_x)
                if transit is None:
                    return None
                if t_ready + transit.duration <= t_arrive + 1e-9:
                    break
                t_contact = t_ready + transit.duration + approach_time + settings.sync_time + 0.02
            else:
                return None
            depart = t_arrive - transit.duration
            transit = transit.shifted(depart)
            # Hold until setting off whenever the gap is more than the tolerance timelines
            # allow between segments (coordination.TIME_TOLERANCE, 1e-9 s). It was 1e-6: a
            # departure 0.78 us after the arm was ready left a gap no timeline accepts, which
            # stopped an obstacle-blind stop-and-go run of the sweep (2026-12-02). Gaps that
            # small always failed, so no run that finished changes.
            wait = (
                JointTrajectory.hold(q_start, t_ready, depart) if depart > t_ready + 1e-9 else None
            )
            approach = track_cup(
                scene,
                arm,
                branch,
                _moving_pose(contact, path, t_arrive),
                t_arrive,
                t1=t_contact,
                vehicle_x=vehicle_x,
                q_start=transit.q[-1],
                limits=settings.limits,
                margin=margin,
            )
            if approach is None:
                break  # too fast for the joints here: try a slower approach
            hit = any(
                seg is not None and first_collision(row_checker, arm, seg, vehicle_x) is not None
                for seg in (wait, transit, approach)
            )
            if not hit:
                return Outbound(wait, transit, approach, t_contact, direction, branch)
    return None


def hold_on_apple(
    scene: Scene,
    arm: int,
    apple: int,
    direction: int,
    branch: int,
    *,
    q_start,
    t0: float,
    t1: float,
    vehicle_x,
    standoff: float,
    limits: MotionLimits,
) -> JointTrajectory | None:
    """
    The pull: the cup stays on the apple while the vehicle drives on.
    """
    contact, _ = _poses(scene, apple, approach_directions()[direction], standoff)
    if t1 - t0 < 1e-6:
        t1 = t0 + 1e-3
    return track_cup(
        scene,
        arm,
        branch,
        lambda _t: contact,
        t0,
        t1=t1,
        vehicle_x=vehicle_x,
        q_start=q_start,
        limits=limits,
    )


def plan_return(
    scene: Scene,
    planner: TransitPlanner,
    row_checker: CollisionChecker,
    apple: int,
    direction: int,
    *,
    branch: int,
    q_start,
    t_detach: float,
    carrying: bool,
    q_release,
    vehicle_x,
    speed: float,
    standoff: float,
    settings: TripSettings,
    rng: np.random.Generator,
    last_resort: bool = True,
) -> Return | None:
    """
    Back off the apple along the approach line, then travel to the release pose.

    last_resort  also try ten times the RRT budget and the posture closest to a
                 singularity. Needed when the arm already holds the apple and must get
                 back; when the way back is planned ahead (before committing to a trip),
                 failing just means not taking that trip.
    """
    arm = planner.arm
    assert scene.row is not None
    radius = float(scene.row.apple_radii[apple])
    contact, _ = _poses(scene, apple, approach_directions()[direction], standoff)
    # Near a singularity small cup motions need large joint motions; the joint limits
    # (checked by track_cup) still rule out anything the arm cannot do, so as a last resort
    # the retreat may pass closer to a singularity than other motions.
    margins = (DEFAULT_MARGIN, RETREAT_MARGIN) if last_resort else (DEFAULT_MARGIN,)
    options = itertools.product(margins, settings.retreat_distances, settings.slow_downs)
    for margin, distance, slow in options:
        duration = settings.retreat_time * slow
        t_back = t_detach + duration + settings.sync_time
        end = contact[:3, 3] - distance * contact[:3, 2]
        path = retreat_path(contact[:3, 3], end, speed, settings.sync_time, duration)
        retreat = track_cup(
            scene,
            arm,
            branch,
            _moving_pose(contact, path, t_detach),
            t_detach,
            t1=t_back,
            vehicle_x=vehicle_x,
            q_start=q_start,
            limits=settings.limits,
            margin=margin,
        )
        if retreat is None:
            continue
        if (
            first_collision(
                row_checker, arm, retreat, vehicle_x, carrying=carrying, carried_radius=radius
            )
            is not None
        ):
            continue
        # The arm must get back. Plan in the vehicle frame first; if every timed replay hits
        # the row, plan around the row as it stands when the move starts; and if no path is
        # found, try again with a larger budget.
        attempts = [(None, settings.max_iterations), (vehicle_x(t_back), settings.max_iterations)]
        if last_resort:
            attempts += [(snap, 10 * settings.max_iterations) for snap, _ in attempts]
        for snapshot_x, budget in attempts:
            planner.max_iterations = budget
            for _ in range(settings.attempts):
                transit = planner.plan(
                    retreat.q[-1],
                    q_release,
                    t_back,
                    rng,
                    carrying=carrying,
                    radius=radius,
                    snapshot_x=snapshot_x,
                )
                if transit is None:
                    continue
                if (
                    first_collision(
                        row_checker,
                        arm,
                        transit,
                        vehicle_x,
                        carrying=carrying,
                        carried_radius=radius,
                    )
                    is None
                ):
                    planner.max_iterations = settings.max_iterations
                    return Return(retreat, transit)
        planner.max_iterations = settings.max_iterations
    return None
