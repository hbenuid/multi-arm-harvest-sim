"""Take turns: each arm plans whole trips around the other arms' commitments.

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

from harvest.collision import CollisionChecker
from harvest.coordination import Reservations, reserved_pull_end
from harvest.kinematics import nearest_copy
from harvest.planners.soonest_closing import Candidate
from harvest.scene import Scene
from harvest.trips import (
    JointTrajectory,
    Outbound,
    Segment,
    TransitPlanner,
    TripSettings,
    hold_on_apple,
    plan_outbound,
    plan_return,
)
from harvest.windows import Window


@dataclass
class ArmKit:
    """One arm's planning tools."""

    arm: int
    planner: TransitPlanner
    row_checker: CollisionChecker  # this arm alone, planning clearance
    strict_checker: CollisionChecker  # this arm alone, true clearance (the way back)
    q_default: np.ndarray  # release posture, elbow up
    releases: dict[int, np.ndarray]  # release posture by IK branch
    q_park: np.ndarray


@dataclass(frozen=True)
class TripTiming:
    """What a trip needs to know about time and the vehicle."""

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
    arm: int
    apple: int
    window: Window
    segments: list[Segment]  # from the arm's current end to the end of the release
    t_contact: float
    t_reserved: float  # the pull reservation ends here (the planned way back starts)
    let_go_by: float  # a pull still going here makes the arm let go
    q_release: np.ndarray
    delay: float = 0.0  # added to the landing to stay clear of other arms (s)
    partial: bool = False  # turned down before the way back was planned

    @property
    def depart(self) -> float:
        return next(s.traj.start for s in self.segments if s.kind == "transit out")

    @property
    def back_start(self) -> float:
        return next((s.traj.start for s in self.segments if s.kind == "retreat"), np.inf)


@dataclass
class Decision:
    plan: TripPlan | None
    tried: int = 0  # trips planned (including replans after a delay)
    clashed: bool = False  # some trip could not be made clear of the other arms
    blocked_by: set[int] = field(default_factory=set)  # arms whose idle pose blocked a trip


def way_back(
    scene: Scene,
    kit: ArmKit,
    apple: int,
    window: Window,
    q_pull_end,
    t_leave: float,
    carrying: bool,
    q_release,
    timing: TripTiming,
    trip: TripSettings,
    rng,
) -> list[Segment] | None:
    """Retreat, transit back and release, leaving the apple at t_leave.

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
        window.branch,
        q_pull_end,
        t_leave,
        carrying,
        q_release,
        timing.vehicle_x,
        timing.speed,
        timing.standoff,
        trip,
        rng,
        last_resort=False,  # planned ahead: failing only means not taking this trip
    )
    if back is None:
        return None
    t_release = back.transit.end
    return [
        Segment("retreat", back.retreat, apple, carrying),
        Segment("transit back", back.transit, apple, carrying),
        Segment(
            "release",
            JointTrajectory.hold(q_release, t_release, t_release + timing.release_time),
            apple,
        ),
    ]


def plan_trip(
    scene: Scene,
    kit: ArmKit,
    window: Window,
    q_start,
    t_end: float,
    t_ready: float,
    t_contact_min: float,
    q_release,
    timing: TripTiming,
    trip: TripSettings,
    rng,
    reject=None,
) -> TripPlan | None:
    """A whole trip in one mode, from the arm's current end (t_end, at q_start), setting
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
        window.branch,
        q_start,
        t_ready,
        t_contact_min,
        timing.vehicle_x,
        timing.speed,
        timing.standoff,
        trip,
        rng,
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
        out.approach.q[-1],
        out.t_contact,
        t_reserved,
        timing.vehicle_x,
        timing.standoff,
        trip.limits,
    )
    if pull is None:
        return None
    segments = []
    if t_ready > t_end + 1e-9:
        segments.append(Segment("wait", JointTrajectory.hold(q_start, t_end, t_ready)))
    if out.wait is not None:
        segments.append(Segment("wait", out.wait))
    segments += [
        Segment("transit out", out.transit, apple),
        Segment("approach", out.approach, apple),
        Segment("pull", pull, apple),
    ]
    plan = TripPlan(kit.arm, apple, window, segments, out.t_contact, pull.end, let_go_by, q_release)
    if reject is not None and reject(segments):
        plan.partial = True
        return plan
    back = way_back(
        scene, kit, apple, window, pull.q[-1], pull.end, True, q_release, timing, trip, rng
    )
    if back is None:
        return None
    plan.segments += back
    return plan


def shifted(plan: TripPlan, q_start, t_end: float, dt: float) -> list[Segment]:
    """The same trip dt later: holding at the start meanwhile.

    Only an estimate (the apple has moved by then), used to find how long to wait before
    planning the trip again for real.
    """
    moving = [s for s in plan.segments if s.kind != "wait"]
    depart = moving[0].traj.start
    return [
        Segment("wait", JointTrajectory.hold(q_start, t_end, depart + dt)),
        *(s.shifted(dt) for s in moving),
    ]


def clear_trip(
    scene: Scene,
    kit: ArmKit,
    reservations: Reservations,
    candidate: Candidate,
    t_ready: float,
    timing: TripTiming,
    trip: TripSettings,
    rng,
    delay_step: float,
    max_replans: int,
    decision: Decision,
) -> TripPlan | None:
    """The earliest trip in this mode that stays clear of every other arm, or None."""
    arm = kit.arm
    timeline = reservations[arm]
    q_start, t_end = timeline.final_q, timeline.end
    window = candidate.window
    deadline = timing.t_at(candidate.deadline_x)
    q_release = kit.releases.get(window.branch, kit.q_default)
    t_contact_min = timing.t_at(candidate.earliest_contact_x)
    delay = 0.0
    early: list = [None]

    def reject(segments):  # the way there or the pull already clashes
        early[0] = reservations.clash_of(arm, segments)
        return early[0] is not None

    for _ in range(max_replans + 1):
        plan = plan_trip(
            scene,
            kit,
            window,
            q_start,
            t_end,
            t_ready,
            t_contact_min,
            q_release,
            timing,
            trip,
            rng,
            reject,
        )
        decision.tried += 1
        if plan is None or plan.t_contact > deadline + 1e-9:
            return None
        clash = early[0] if plan.partial else reservations.clash_of(arm, plan.segments)
        if clash is not None and clash.t >= plan.back_start and q_release is not kit.q_default:
            # The way back or the release clashes: try the default release posture.
            pull = next(s for s in plan.segments if s.kind == "pull")
            back = way_back(
                scene,
                kit,
                window.apple,
                window,
                pull.traj.q[-1],
                pull.traj.end,
                True,
                kit.q_default,
                timing,
                trip,
                rng,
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
                again = reservations.clash_of(arm, alternative.segments)
                if again is None or again.t > clash.t:
                    plan, clash = alternative, again
        if clash is None:
            plan.delay = delay
            return plan
        # Wait: the smallest delay at which the same trip, started later, would be clear.
        # Past the other arms' ends nothing they do changes any more.
        latest_other = max(
            (reservations[a].end for a in reservations.timelines if a != arm), default=t_end
        )
        limit = min(deadline - plan.t_contact, latest_other - plan.depart + delay_step)
        dt = _first_clear_delay(reservations, arm, plan, q_start, t_end, delay_step, limit)
        if dt is None:
            decision.clashed = True
            # Is it another arm's waiting pose that is in the way? Then the trip would
            # clash even once that arm has done everything it committed to.
            after = max(latest_other - plan.depart + delay_step, delay_step)
            idle = reservations.clash_of(arm, shifted(plan, q_start, t_end, after))
            if idle is not None and idle.t >= reservations[idle.other].end:
                decision.blocked_by.add(idle.other)
            return None
        delay += dt
        t_contact_min = plan.t_contact + dt
    return None


def _first_clear_delay(reservations, arm, plan, q_start, t_end, step, limit) -> float | None:
    """The earliest delay (a multiple of `step`, at most `limit`) at which the trip,
    shifted in time, is clear: tries 1, 2, 4, 8, ... steps, then the steps in between."""
    if limit < step:
        return None

    def clear(k):
        return reservations.clash_of(arm, shifted(plan, q_start, t_end, k * step)) is None

    k_max = int(np.floor(limit / step + 1e-9))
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
    """The soonest-closing rule over planned trips, using their actual landing times.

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
