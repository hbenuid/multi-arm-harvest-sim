"""
Take turns: each arm plans whole trips around the other arms' commitments.

One decision for one arm (docs/plan.md, decided 2026-11-29):

1. Rank the apples the arm may try with the soonest-closing rule (soonest_closing.py),
   counting an apple's deadline as its last chance on any arm that may still try it.
2. For each of the first few apples, plan a whole trip in its best mode: travel out,
   approach, the pull (reserved for the longest pull, or until the arm must let go), the
   way back and the release. If the trip comes too close to another arm's commitments,
   find the earliest start that stays clear, in steps of `delay_step`, and plan it again
   from there. The release posture falls back to the arm's default one (elbow up) when the
   preferred one is what clashes: default postures never clash at the bin.
3. Choose by the soonest-closing rule, using the landing times the waits produce. An apple
   that needs no wait at all is taken at once (nothing can beat it under the rule).

The caller commits the chosen trip. If nothing can be planned and an idle arm is what
blocks every trip, the caller may ask that arm to park (`blocked_by`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from harvest.collision import CollisionChecker, wall_side_extent
from harvest.coordination import Clash, Reservations, reserved_pull_end
from harvest.kinematics import JOINT_LOWER, JOINT_UPPER, nearest_copy
from harvest.planners.soonest_closing import Candidate
from harvest.planners.zones import StripLock
from harvest.rrt import rrt_connect, shortcut
from harvest.scene import Scene
from harvest.trips import (
    JointTrajectory,
    Outbound,
    Segment,
    TransitPlanner,
    TripSettings,
    first_collision,
    hold_on_apple,
    plan_outbound,
    plan_return,
    time_path,
)
from harvest.windows import Window


@dataclass
class ArmKit:
    """
    One arm's planning tools.
    """

    arm: int
    planner: TransitPlanner
    row_checker: CollisionChecker  # this arm alone, planning clearance
    strict_checker: CollisionChecker  # this arm alone, true clearance (the way back)
    q_default: np.ndarray  # release posture, elbow up
    releases: dict[int, np.ndarray]  # release posture by IK branch
    q_park: np.ndarray
    idle_limit: float = -np.inf  # an arm holding still keeps behind this plane (y)
    park_after_trips: bool = True  # every way back ends with a move to the parking spot
    parks: dict[int, np.ndarray] = field(default_factory=dict)  # parking pose by IK branch
    # Replay the pull against the row too (check each trip: windows that ignore the
    # branches do not vouch for it; pick windows do, so other methods skip this).
    check_pull: bool = False
    park_paths: dict = field(default_factory=dict, repr=False)  # cached, by start posture


@dataclass(frozen=True)
class TripTiming:
    """
    What a trip needs to know about time and the vehicle.
    """

    vehicle_x: Callable[[float], float]
    t_at: Callable[[float], float]
    speed: float
    standoff: float
    longest_pull: float  # the pull reservation (s)
    retreat_reserve: float  # the slowest retreat, which must fit before a window closes (s)
    window_margin: float  # m
    release_time: float  # s


@dataclass
class TripPlan:
    """
    A planned trip: its timed segments and the times that matter for it.
    """

    arm: int
    apple: int
    window: Window
    segments: list[Segment]  # from the arm's current end to the end of the release
    t_contact: float
    t_reserved: float  # the pull reservation ends here (the planned way back starts)
    let_go_by: float  # a pull still going here makes the arm let go
    q_release: np.ndarray
    delay: float = 0.0  # added to the landing to stay clear of other arms (s)
    detoured: bool = False  # its travel was planned around another arm
    partial: bool = False  # turned down before the way back was planned

    @property
    def depart(self) -> float:
        """
        When the arm sets off (the end of any waiting first).
        """
        return next(s.traj.start for s in self.segments if s.kind != 'wait')

    @property
    def back_start(self) -> float:
        """
        When the arm starts backing off the apple.
        """
        return next((s.traj.start for s in self.segments if s.kind == 'retreat'), np.inf)


@dataclass
class Decision:
    """
    The trip an arm chose, if any, and what happened while choosing it.
    """

    plan: TripPlan | None
    tried: int = 0  # trips planned (including replans after a delay)
    clashed: bool = False  # some trip could not be made clear of the other arms
    locked: bool = False  # interlock: some trip needed the strip while another arm held it
    waited_outside: bool = False  # wait outside: some trip waited at the edge of the strip
    blocked_by: set[int] = field(default_factory=set)  # arms whose idle pose blocked a trip
    clashes: list[Clash] = field(default_factory=list)  # where trips met other arms first


def way_back(
    scene: Scene,
    kit: ArmKit,
    apple: int,
    window: Window,
    q_pull_end,
    *,
    t_leave: float,
    carrying: bool,
    q_release,
    timing: TripTiming,
    trip: TripSettings,
    rng,
) -> list[Segment] | None:
    """
    Retreat, transit back and release, leaving the apple at t_leave.

    The release posture is aimed at in its joint-angle copy nearest the arm's posture on
    the apple, so the way back is the short way round.
    """
    q_release = nearest_copy(q_release, q_pull_end)
    back = plan_return(
        scene,
        kit.planner,
        kit.strict_checker,
        apple,
        window.direction,
        branch=window.branch,
        q_start=q_pull_end,
        t_detach=t_leave,
        carrying=carrying,
        q_release=q_release,
        vehicle_x=timing.vehicle_x,
        speed=timing.speed,
        standoff=timing.standoff,
        settings=trip,
        rng=rng,
        last_resort=False,  # planned ahead: failing only means not taking this trip
    )
    if back is None:
        return None
    t_release = back.transit.end
    t_done = t_release + timing.release_time
    segments = [
        Segment('retreat', back.retreat, apple, carrying),
        Segment('transit back', back.transit, apple, carrying),
        Segment('release', JointTrajectory.hold(q_release, t_release, t_done), apple),
    ]
    park = park_move(kit, q_release, t_done, trip) if kit.park_after_trips else None
    if park is not None:
        segments.append(park)
    return segments


def park_move(kit: ArmKit, q_from, t0: float, trip: TripSettings) -> Segment | None:
    """
    From over the bin to the arm's parking spot, out of the other arms' way.

    Every trip ends with this move, so other arms never plan around an arm waiting over
    the bin; when the arm's next trip is ready in time, it is dropped and the arm goes
    straight on (decided 2026-11-30). The path keeps the whole arm out of the branches'
    reach (behind kit.idle_limit), so it is safe at any vehicle position without a
    replay, and it is planned once per starting posture and reused.

    The preferred parking posture first; if the arm cannot get there from its posture
    (changing some postures means stretching towards the row), the parking pose in
    another posture, nearest first (kit.parks).
    """
    key = tuple(np.round(q_from, 9))
    if key not in kit.park_paths:
        checker = kit.planner.checker(False)  # vehicle frame: vehicle, ground, the arm

        def valid(q):
            if checker.arm_in_collision(0.0, kit.arm, q):
                return False
            return wall_side_extent(checker, kit.arm, q) <= kit.idle_limit

        rng = np.random.default_rng([kit.arm, abs(hash(key)) % 2**63])  # same start, same path
        others = [nearest_copy(q, q_from) for q in kit.parks.values()]
        others.sort(key=lambda q: float(np.max(np.abs(q - q_from))))
        goals = [nearest_copy(kit.q_park, q_from), *others]
        kit.park_paths[key] = None
        for goal in goals:
            if any(np.allclose(g, q_from) for g in goals):
                break  # parked already
            raw = rrt_connect(
                q_from, goal, valid, JOINT_LOWER, JOINT_UPPER, rng=rng, max_iterations=3000
            )
            if raw is not None:
                kit.park_paths[key] = shortcut(raw, valid, rng)
                break
    path = kit.park_paths[key]
    if path is None:
        return None
    return Segment('park', time_path(path, trip.limits, t0))


def plan_trip(
    scene: Scene,
    kit: ArmKit,
    window: Window,
    q_start,
    t_end: float,
    *,
    t_ready: float,
    t_contact_min: float,
    q_release,
    timing: TripTiming,
    trip: TripSettings,
    rng,
    reject=None,
) -> TripPlan | None:
    """
    A whole trip in one mode, from the arm's current end (t_end, at q_start), setting
    off no earlier than t_ready and landing no earlier than t_contact_min.

    Other arms are not considered here, except that reject(segments) may turn the trip
    down once the way there and the pull are planned: it then comes back without a way
    back, marked `partial`, which saves planning a way back that would not be used.
    """
    apple = window.apple
    out: Outbound | None = plan_outbound(
        scene,
        kit.planner,
        kit.row_checker,
        apple,
        window.direction,
        branch=window.branch,
        q_start=q_start,
        t_ready=t_ready,
        t_contact_min=t_contact_min,
        vehicle_x=timing.vehicle_x,
        speed=timing.speed,
        standoff=timing.standoff,
        settings=trip,
        rng=rng,
    )
    if out is None:
        return None
    let_go_by = timing.t_at(window.end - timing.window_margin) - timing.retreat_reserve
    t_reserved = reserved_pull_end(out.t_contact, let_go_by, timing.longest_pull)
    pull = hold_on_apple(
        scene,
        kit.arm,
        apple,
        window.direction,
        window.branch,
        q_start=out.approach.q[-1],
        t0=out.t_contact,
        t1=t_reserved,
        vehicle_x=timing.vehicle_x,
        standoff=timing.standoff,
        limits=trip.limits,
    )
    if pull is None:
        return None
    if kit.check_pull:
        if first_collision(kit.row_checker, kit.arm, pull, timing.vehicle_x) is not None:
            return None
    segments = []
    if t_ready > t_end + 1e-9:
        segments.append(Segment('wait', JointTrajectory.hold(q_start, t_end, t_ready)))
    if out.wait is not None:
        segments.append(Segment('wait', out.wait))
    segments += [
        Segment('transit out', out.transit, apple),
        Segment('approach', out.approach, apple),
        Segment('pull', pull, apple),
    ]
    plan = TripPlan(kit.arm, apple, window, segments, out.t_contact, pull.end, let_go_by, q_release)
    if reject is not None and reject(segments):
        plan.partial = True
        return plan
    back = way_back(
        scene,
        kit,
        apple,
        window,
        pull.q[-1],
        t_leave=pull.end,
        carrying=True,
        q_release=q_release,
        timing=timing,
        trip=trip,
        rng=rng,
    )
    if back is None:
        return None
    plan.segments += back
    return plan


def shifted(plan: TripPlan, q_start, t_end: float, dt: float) -> list[Segment]:
    """
    The same trip dt later: holding at the start meanwhile.

    Only an estimate (the apple has moved by then), used to find how long to wait before
    planning the trip again for real.
    """
    k = next(i for i, s in enumerate(plan.segments) if s.kind != 'wait')
    depart = plan.segments[k].traj.start
    return [
        Segment('wait', JointTrajectory.hold(q_start, t_end, depart + dt)),
        *(s.shifted(dt) for s in plan.segments[k:]),
    ]


@dataclass(frozen=True)
class Detours:
    """
    Going around another arm instead of waiting for it (decided 2026-11-30).

    When a trip meets another arm while travelling (to the apple or back to the bin), its
    travel is planned again keeping clear of where that arm is from `window` seconds
    before to `window` seconds after the meeting, up to `tries` times per trip, each try
    adding the next meeting. Only if no detour clears it does the trip wait.
    """

    tries: int = 2
    window: float = 0.5  # s
    margin: float = 0.02  # m beyond the planning clearance


TRAVEL = ('transit out', 'transit back')


@dataclass(frozen=True)
class StripRules:
    """
    The shared strip as a lock (zones.StripLock): interlock, or wait outside.
    """

    lock: StripLock
    wait_outside: bool = False
    edge_q: dict[int, np.ndarray] = field(default_factory=dict)  # wait outside: per arm


def _to_edge(scene, kit, q_start, t_end, t_ready, *, q_edge, until, timing, rng):
    """
    Wait outside: from the start to the arm's waiting pose at the edge of the strip,
    and hold there until `until`. None if no safe way there is found.
    """
    goal = nearest_copy(q_edge, q_start)
    traj = kit.planner.plan(q_start, goal, t_ready, rng)
    if traj is None or first_collision(kit.row_checker, kit.arm, traj, timing.vehicle_x):
        return None
    out = []
    if t_ready > t_end + 1e-9:
        out.append(Segment('wait', JointTrajectory.hold(q_start, t_end, t_ready)))
    out.append(Segment('to edge', traj))
    if until > traj.end + 1e-9:
        out.append(Segment('wait at edge', JointTrajectory.hold(goal, traj.end, until)))
    return out


def clear_trip(
    scene: Scene,
    kit: ArmKit,
    reservations: Reservations,
    candidate: Candidate,
    t_ready: float,
    *,
    timing: TripTiming,
    trip: TripSettings,
    rng,
    delay_step: float,
    max_replans: int,
    decision: Decision,
    strip: StripRules | None = None,
    detours: Detours | None = None,
) -> TripPlan | None:
    """
    The earliest trip in this mode that stays clear of every other arm, or None.

    With `strip`, a trip must also keep out of the shared strip while another arm holds
    it: under interlock such a trip is not taken; under wait outside the arm goes to its
    edge of the strip first and waits there until the strip is free.

    With `detours`, a trip that meets another arm while travelling first tries to go
    around it (Detours); waiting comes after.
    """
    try:
        return _clear_trip(
            scene,
            kit,
            reservations,
            candidate,
            t_ready,
            timing=timing,
            trip=trip,
            rng=rng,
            delay_step=delay_step,
            max_replans=max_replans,
            decision=decision,
            strip=strip,
            detours=detours,
        )
    finally:
        kit.planner.keep_clear = None  # a detour test never outlives its trip


def _clear_trip(
    scene: Scene,
    kit: ArmKit,
    reservations: Reservations,
    candidate: Candidate,
    t_ready: float,
    *,
    timing: TripTiming,
    trip: TripSettings,
    rng,
    delay_step: float,
    max_replans: int,
    decision: Decision,
    strip: StripRules | None = None,
    detours: Detours | None = None,
) -> TripPlan | None:
    if strip is not None:
        detours = None  # the strip rules decide who goes where
    arm = kit.arm
    timeline = reservations[arm]
    q_start, t_end = timeline.final_q, timeline.end
    window = candidate.window
    deadline = timing.t_at(candidate.deadline_x)
    q_release = kit.releases.get(window.branch, kit.q_default)
    t_contact_min = timing.t_at(candidate.earliest_contact_x)
    delay = 0.0
    early: list = [None]
    prefix: list[Segment] = []  # the way to the edge of the strip (wait outside)

    def blocked(segments):
        """
        What stands in the way of these segments: a clash with another arm, or (as a
        Clash with other = -1, at the time the strip comes free) a held strip.
        """
        clash = reservations.clash_of(arm, segments)
        if clash is None and strip is not None:
            until = strip.lock.conflict(arm, segments, reservations)
            if until is not None:
                return Clash(-1, until)
        return clash

    def reject(segments):  # the way there or the pull is already blocked
        early[0] = blocked(prefix + segments)
        return early[0] is not None

    def make(t_contact_min):
        start_q, start_t, ready = q_start, t_end, t_ready
        if prefix:
            start_q, start_t = prefix[-1].traj.q[-1], prefix[-1].traj.end
            ready = start_t
        plan = plan_trip(
            scene,
            kit,
            window,
            start_q,
            start_t,
            t_ready=ready,
            t_contact_min=t_contact_min,
            q_release=q_release,
            timing=timing,
            trip=trip,
            rng=rng,
            reject=reject,
        )
        if plan is not None and prefix:
            plan.segments = prefix + plan.segments
        return plan

    if strip is not None:  # a quick look first: is the apple in the strip, and held?
        assert scene.row is not None
        apple_x = float(scene.row.apples[window.apple][0])
        until = strip.lock.pick_conflict(
            arm, apple_x, t_contact_min, timing.vehicle_x, reservations
        )
        if until is not None:
            if not strip.wait_outside:
                decision.locked = True
                return None
            prefix[:] = (
                _to_edge(
                    scene,
                    kit,
                    q_start,
                    t_end,
                    t_ready,
                    q_edge=strip.edge_q[arm],
                    until=until,
                    timing=timing,
                    rng=rng,
                )
                or []
            )
            if not prefix:
                return None

    around: list[tuple[int, float, float]] = []  # where to keep clear of other arms
    tries = detours.tries if detours is not None else 0
    before = None  # the plan a detour is trying to improve, and its clash
    for _ in range(max_replans + 1 + tries):
        plan = make(t_contact_min)
        decision.tried += 1
        if plan is None or plan.t_contact > deadline + 1e-9:
            if before is None:
                return None
            # No way around: wait with the plan the detour started from.
            plan, clash = before
            around.clear()
            kit.planner.keep_clear = None
            tries = 0
        else:
            clash = _check(plan, blocked, early)
        before = None
        if clash is not None and clash.other == -1:  # the strip is held
            assert strip is not None  # only the strip lock reports a clash with arm -1
            if strip.wait_outside and not prefix:
                prefix[:] = (
                    _to_edge(
                        scene,
                        kit,
                        q_start,
                        t_end,
                        t_ready,
                        q_edge=strip.edge_q[arm],
                        until=clash.t,
                        timing=timing,
                        rng=rng,
                    )
                    or []
                )
                if not prefix:
                    return None
                decision.waited_outside = True
                continue  # plan again from the edge
            if not strip.wait_outside:
                decision.locked = True
                return None
        if clash is not None and clash.t >= plan.back_start and q_release is not kit.q_default:
            # The way back or the release clashes: try the default release posture.
            pull = next(s for s in plan.segments if s.kind == 'pull')
            back = way_back(
                scene,
                kit,
                window.apple,
                window,
                pull.traj.q[-1],
                t_leave=pull.traj.end,
                carrying=True,
                q_release=kit.q_default,
                timing=timing,
                trip=trip,
                rng=rng,
            )
            if back is not None:
                keep = [s for s in plan.segments if s.traj.end <= pull.traj.end + 1e-12]
                alternative = TripPlan(
                    arm,
                    window.apple,
                    window,
                    keep + back,
                    plan.t_contact,
                    plan.t_reserved,
                    plan.let_go_by,
                    kit.q_default,
                )
                again = blocked(alternative.segments)
                if again is None or again.t > clash.t:
                    plan, clash = alternative, again
        if clash is None:
            plan.delay = delay
            plan.detoured = bool(around)
            return plan
        if clash.other >= 0:
            decision.clashes.append(clash)
        # Go around: plan the travel again, keeping clear of where that arm is then.
        travelling = any(
            s.kind in TRAVEL and s.traj.start <= clash.t <= s.traj.end for s in plan.segments
        )
        if tries > 0 and clash.other >= 0 and travelling:
            assert detours is not None  # tries > 0 only with detours
            around.append((clash.other, clash.t - detours.window, clash.t + detours.window))
            kit.planner.keep_clear = reservations.keep_clear_of(arm, around, detours.margin)
            tries -= 1
            before = (plan, clash)
            continue
        # Wait: the smallest delay at which the same trip, started later, would be clear.
        # Past the other arms' ends nothing they do changes any more.
        latest_other = max(
            (reservations[a].end for a in reservations.timelines if a != arm), default=t_end
        )
        # In steps: no later than the apple's deadline allows (rounded down), and far
        # enough that the other arms have done everything they committed to (rounded up:
        # stopping a fraction of a step short leaves the trip overlapping their last
        # moments, and the search would give up on a wait that works).
        steps_done = int(np.ceil((latest_other - plan.depart) / delay_step - 1e-9)) + 1
        steps_deadline = (  # a parked vehicle's windows never close: no deadline
            int(np.floor((deadline - plan.t_contact) / delay_step + 1e-9))
            if np.isfinite(deadline)
            else steps_done
        )
        dt = _first_clear_delay(
            blocked, plan, q_start, t_end, delay_step, k_max=min(steps_deadline, steps_done)
        )
        if dt is None:
            decision.clashed = True
            # Is it another arm's waiting pose that is in the way? Then the trip would
            # clash even once that arm has done everything it committed to.
            after = max(steps_done, 1) * delay_step
            idle = reservations.clash_of(arm, shifted(plan, q_start, t_end, after))
            if idle is not None and idle.t >= reservations[idle.other].end:
                decision.blocked_by.add(idle.other)
            return None
        delay += dt
        t_contact_min = plan.t_contact + dt
        prefix.clear()  # plan the whole trip again (the strip may be free by then)
        # Later, the other arms are elsewhere: plan without the detour (it can come back).
        around.clear()
        kit.planner.keep_clear = None
    return None


def _check(plan: TripPlan, blocked, early):
    """
    The first clash of a plan (for a partial plan, the one that turned it down).
    """
    return early[0] if plan.partial else blocked(plan.segments)


def _first_clear_delay(blocked, plan, q_start, t_end, step, *, k_max) -> float | None:
    """
    The earliest delay (a multiple of `step`, at most k_max steps) at which the trip,
    shifted in time, is clear: tries 1, 2, 4, 8, ... steps, then the steps in between.
    """
    if k_max < 1:
        return None

    def clear(k):
        return blocked(shifted(plan, q_start, t_end, k * step)) is None

    lo, k = 0, 1
    while True:
        k = min(k, k_max)
        if clear(k):
            break
        if k == k_max:
            return None
        lo, k = k, 2 * k
    for j in range(lo + 1, k):  # the earliest clear step after the last known clash
        if clear(j):
            return j * step
    return k * step


def choose(options: list[tuple[TripPlan, float]], ready_by: float, vehicle_x) -> TripPlan | None:
    """
    The soonest-closing rule over planned trips, using their actual landing times.

    options    (trip, ranking deadline as a vehicle position)
    ready_by   a landing up to this vehicle position counts as ready
    Ready trips: the one whose apple's deadline comes first. Otherwise the soonest landing.
    """
    if not options:
        return None
    ready = [(p, d) for p, d in options if vehicle_x(p.t_contact) <= ready_by]
    if ready:
        return min(ready, key=lambda pd: (pd[1], pd[0].apple))[0]
    return min(options, key=lambda pd: (pd[0].t_contact, pd[0].apple))[0]
