"""Kinematic playback of arms harvesting a row while the vehicle drives on.

The vehicle drives at a constant speed. Each arm repeats: choose an apple, travel to it,
land the cup, pull for a random time (0.5-2 s, unknown until it ends), back off, travel to
its share of the bin and release. Everything is kinematic: the arms follow their planned
motion exactly and an apple sticks to the cup from the moment it comes off. One arm or
several run through the same loop, so their results compare directly.

Rules (docs/plan.md):
- Trips are planned whole and committed (coordination.Reservations): the first to plan
  keeps it, and every later plan stays clear of every earlier commitment. A trip reserves
  the longest pull, or until the arm must let go if that comes first.
- One planner makes one plan at a time, each charged `plan_budget` of simulation time.
  Requests are served in the order they were made, ties going to the front arm. The
  real planning time is recorded as well.
- The next trip is planned once the pull has ended (during the way back). If the pull
  ends early, the arm first plans a new way back from where it holds the apple (one more
  plan) and leaves early only if that is clear of the other arms; otherwise it keeps the
  reserved way back.
- The scheduler assumes a pull lasts `assumed_pull` seconds when it decides whether a
  pull fits in a window. The arm must be able to back off (even at its slowest retreat)
  before the window closes, so a pull still going then makes the arm let go: the apple is
  missed, but stays open to another arm.
- An apple is only considered once the front camera has seen it, `lookahead` metres of
  travel before the first window on it opens.
- An idle arm waits over its share of the bin; when that blocks every trip of another arm,
  it parks on its outer side.

Every random draw comes from generators derived from `seed`.
"""

from __future__ import annotations

import heapq
import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from harvest.collision import (
    ArmGapChecker,
    CollisionChecker,
    parking_configuration,
    release_configuration,
    release_configurations,
)
from harvest.coordination import Reservations, Timeline, closest_approach
from harvest.kinematics import nearest_copy
from harvest.planners.soonest_closing import Travel, first_seen, rank_candidates
from harvest.planners.take_turns import (
    ArmKit,
    Decision,
    StripRules,
    TripTiming,
    choose,
    clear_trip,
    way_back,
)
from harvest.planners.zones import METHODS, StripLock, clip_to_zones, edge_configuration
from harvest.scene import Scene
from harvest.trips import (
    JointTrajectory,
    Segment,
    TransitPlanner,
    TripSettings,
    first_collision,
)
from harvest.windows import RowWindows


@dataclass(frozen=True)
class RunSettings:
    speed: float = 0.02  # vehicle speed (m/s)
    pull_time: tuple[float, float] = (0.5, 2.0)  # drawn uniformly, unknown until it ends
    assumed_pull: float = 1.25  # what the scheduler plans for (s)
    lookahead: float = 1.5  # camera range ahead of the first window (m of travel)
    plan_budget: float = 0.3  # simulation time charged per plan (s)
    release_time: float = 0.2  # opening the suction over the bin (s)
    reach_estimate: float = 1.5  # time to set off and land on an apple, for ranking (s)
    ready_slack: float = 1.0  # an apple whose window opens this soon counts as ready (s)
    reconfigure_penalty: float = 2.0  # ranking penalty for a posture needing a flip back (s)
    lead: float = 0.3  # the run starts this far before the first window opens (m)
    # The arm lets go this far (plus its slowest retreat) before a window closes (m).
    window_margin: float = 0.02
    max_apples: int = 3  # apples tried per decision
    delay_step: float = 0.1  # waits for another arm come in steps of this (s)
    max_replans: int = 4  # a trip is planned again at most this often after a wait
    max_trip_plans: int = 10  # trips planned per decision, at most (a fixed number of tries)
    retry_after: float = 0.5  # an arm with nothing to do looks again this much later (s)
    # An arm whose trips all clash with other arms looks again when another arm's
    # commitments change, when a new apple or window comes, or after this long (s).
    clash_retry_after: float = 2.0
    early_exit_gain: float = 0.1  # leave early only if it saves at least this much (s)
    # How the arms share the wall: "take turns" (ours), or a baseline: "fixed zones",
    # "interlock", "wait outside" (planners/zones.py).
    method: str = "take turns"
    seed: int = 0
    trip: TripSettings = TripSettings()


@dataclass
class PickRecord:
    arm: int
    apple: int
    direction: int
    branch: int
    t_contact: float
    t_detach: float
    pull_time: float  # the drawn time the apple needed
    outcome: str  # "picked" or "let go"
    t_reserved: float  # the pull reservation ended here
    t_leave: float | None = None  # when the arm started backing off
    t_release: float | None = None  # when the apple was dropped over the bin


@dataclass
class PlanJob:
    arm: int
    kind: str  # "trip" or "exit"
    start: float  # simulation time on the planner
    end: float
    seconds: float  # real time it took


@dataclass
class RunResult:
    scene: Scene
    settings: RunSettings
    x0: float  # vehicle position at t = 0
    arms: tuple[int, ...]
    timelines: dict[int, Timeline]
    picks: list[PickRecord]
    reachable: set[int]  # apples with a window for some arm
    jobs: list[PlanJob] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)  # waits, early exits, parks, ...

    # ---- single-arm conveniences

    @property
    def arm(self) -> int:
        if len(self.arms) != 1:
            raise ValueError("this run has several arms; name one")
        return self.arms[0]

    @property
    def segments(self) -> list[Segment]:
        return self.timelines[self.arm].segments

    @property
    def plan_seconds(self) -> list[float]:
        return [j.seconds for j in self.jobs]

    # ---- state over time

    @property
    def end_time(self) -> float:
        return max(tl.end for tl in self.timelines.values())

    def vehicle_x(self, t: float) -> float:
        return self.x0 + self.settings.speed * t

    def arm_q(self, t: float, arm: int | None = None) -> np.ndarray:
        return self.timelines[self.arm if arm is None else arm].q(t)

    def segment_at(self, t: float, arm: int | None = None) -> Segment | None:
        return self.timelines[self.arm if arm is None else arm].segment_at(t)

    def cup_pose(self, t: float, arm: int | None = None) -> np.ndarray:
        arm = self.arm if arm is None else arm
        q = self.arm_q(t, arm)
        return self.scene.mount_pose(arm, self.vehicle_x(t)) @ self.scene.kinematics.fk(q)

    def apple_positions(self, t: float) -> np.ndarray:
        """Where every apple is at time t: on the tree, on a cup, or in the bin."""
        row = self.scene.row
        out = row.apples.copy()
        layout = self.scene.layout
        for k, p in enumerate(self.picks):
            if p.outcome != "picked" or t < p.t_detach:
                continue
            if p.t_release is None or t < p.t_release:
                cup = self.cup_pose(t, p.arm)
                out[p.apple] = cup[:3, 3] + row.apple_radii[p.apple] * cup[:3, 2]
            else:  # lying in the bin, which moves with the vehicle
                # Where it lands, below the arm's drop spot, on the arm's share of the bin.
                bx, by, bz = layout.bin_size
                share = bx / layout.n_arms
                rng = np.random.default_rng([self.settings.seed, p.apple])
                spot = rng.uniform(
                    [-share / 2 + 0.06, -by / 2 + 0.06], [share / 2 - 0.06, by / 2 - 0.06]
                )
                drop = layout.drop_point(p.arm)
                floor = layout.bin_center[2] - bz + 0.01 + row.apple_radii[p.apple]
                out[p.apple] = [
                    drop[0] + spot[0] + self.vehicle_x(t),
                    drop[1] + spot[1],
                    floor + 0.02 * (k % 3),
                ]
        return out

    # ---- summary

    def idle_time(self, arm: int) -> float:
        """Time the arm spends waiting: before trips, and after its last one."""
        tl = self.timelines[arm]
        waits = sum(s.traj.duration for s in tl.segments if s.kind.startswith("wait"))
        return waits + (self.end_time - tl.end)

    def closest_arm_gap(self) -> float:
        """The smallest gap between two arms over the whole run (to 1 mm), apples at the
        cup included; inf with one arm."""
        if len(self.arms) < 2:
            return float("inf")
        checker = ArmGapChecker(self.scene, strict=True, arms=self.arms)
        return min(
            closest_approach(checker, self.timelines[a], self.timelines[b], 0.0)[0]
            for i, a in enumerate(self.arms)
            for b in self.arms[i + 1 :]
        )

    def summary(self, arm_gap: bool = True) -> dict:
        picked = [p for p in self.picks if p.outcome == "picked"]
        tried = {p.apple for p in self.picks}
        out = {
            "speed": self.settings.speed,
            "arms": len(self.arms),
            "apples": self.scene.row.n_apples,
            "reachable": len(self.reachable),
            "picked": len(picked),
            "let go": sum(p.outcome == "let go" for p in self.picks),
            "never tried": len(self.reachable - tried),
            "picked share of reachable": len(picked) / max(1, len(self.reachable)),
            "duration": self.end_time,
            "idle share": float(
                np.mean([self.idle_time(a) for a in self.arms]) / max(self.end_time, 1e-9)
            ),
            "max planning seconds": max(self.plan_seconds, default=0.0),
            "plans over budget": sum(s > self.settings.plan_budget for s in self.plan_seconds),
            "plans": len(self.jobs),
        }
        if len(self.arms) > 1:
            for a in self.arms:
                out[f"picked by arm {a}"] = sum(p.arm == a for p in picked)
        out.update(sorted(self.counts.items()))
        if arm_gap and len(self.arms) > 1:
            out["closest arm gap"] = self.closest_arm_gap()
        return out


# ------------------------------------------------------------------ the run


class _Harvest:
    """The state of one run: commitments, claims on apples, and the planner's queue."""

    def __init__(self, scene: Scene, windows: RowWindows, settings: RunSettings, arms):
        self.scene, self.settings = scene, settings
        self.arms = tuple(arms)
        missing = set(self.arms) - set(windows.arms)
        if missing:
            raise ValueError(f"no pick windows for arms {sorted(missing)}")
        if settings.method not in METHODS:
            raise ValueError(f"unknown method {settings.method!r}; one of {METHODS}")
        # Apples any arm can reach, whatever the method allows (the fair denominator).
        self.reachable = {w.apple for w in windows.aware if w.arm in self.arms}
        if settings.method == "fixed zones":
            windows = clip_to_zones(windows, scene.row, scene.layout)
        self.windows = windows
        v = settings.speed
        trip = settings.trip
        own = {a: [w for w in windows.aware if w.arm == a] for a in self.arms}
        if not any(own.values()):
            raise ValueError("no arm has a pick window in this row")
        self.own = own
        self.x0 = min(w.start for ws in own.values() for w in ws) - settings.lead
        self.x_end = {a: max((w.end for w in own[a]), default=-np.inf) for a in self.arms}
        retreat_reserve = trip.retreat_time * max(trip.slow_downs) + trip.sync_time
        self.timing = TripTiming(
            vehicle_x=self.vx,
            t_at=self.t_at,
            speed=v,
            standoff=windows.settings.standoff,
            longest_pull=settings.pull_time[1],
            retreat_reserve=retreat_reserve,
            window_margin=settings.window_margin,
            release_time=settings.release_time,
        )
        self.travel = Travel(
            reach=v * settings.reach_estimate,
            approach=v * trip.approach_time + 0.005,
            hold=v * (settings.assumed_pull + retreat_reserve) + settings.window_margin,
            slack=v * settings.ready_slack,
            reconfigure=v * settings.reconfigure_penalty,
        )
        self.seen_at = {
            apple: first_seen(windows, apple, settings.lookahead)
            for apple in range(windows.n_apples)
        }
        # Each arm's last usable position on each apple, for "last chance on any arm".
        self.last_on = {
            a: {
                apple: max(w.end for w in windows.windows(apple, a)) - self.travel.hold
                for apple in range(windows.n_apples)
                if windows.windows(apple, a)
            }
            for a in self.arms
        }
        self.kits = {}
        for a in self.arms:
            alone = CollisionChecker(scene, arms=[a])
            self.kits[a] = ArmKit(
                arm=a,
                planner=TransitPlanner(scene, a, trip.limits, trip.max_iterations),
                row_checker=CollisionChecker(scene, arms=[a]),
                strict_checker=CollisionChecker(scene, arms=[a], strict=True),
                q_default=release_configuration(alone, a),
                releases=release_configurations(alone, a),
                q_park=parking_configuration(alone, a),
            )
        self.res = Reservations(
            scene, {a: Timeline(a, self.kits[a].q_default, 0.0) for a in self.arms}
        )
        self.strip = None
        if settings.method in ("interlock", "wait outside") and len(self.arms) > 1:
            lock = StripLock.for_scene(scene)
            edge = {}
            if settings.method == "wait outside":
                edge = {
                    a: edge_configuration(CollisionChecker(scene, arms=[a]), a, lock)
                    for a in self.arms
                }
            self.strip = StripRules(lock, settings.method == "wait outside", edge)
        self.claims: dict[int, list[PickRecord]] = {}  # apple -> attempts, in order
        self.picks: list[PickRecord] = []
        self.jobs: list[PlanJob] = []
        self.counts: Counter = Counter()
        self.queue: list = []
        self.trip_request: dict[int, int] = {}  # each arm's latest trip request
        self.waiting: set[int] = set()  # arms whose last decision clashed with other arms
        self.pulling: set[int] = set()  # arms with a trip whose pull has not ended yet
        self._seq = 0
        self._plans = 0
        self.planner_free = 0.0

    # ---------------------------------------------------------------- helpers

    def vx(self, t: float) -> float:
        return self.x0 + self.settings.speed * t

    def t_at(self, x: float) -> float:
        return (x - self.x0) / self.settings.speed

    def plan_rng(self) -> np.random.Generator:
        self._plans += 1
        return np.random.default_rng([self.settings.seed, 1, self._plans])

    def request(self, t: float, arm: int, kind: str, data=None) -> None:
        self._seq += 1
        if kind == "trip":
            self.trip_request[arm] = self._seq  # replaces any earlier one for this arm
        heapq.heappush(self.queue, (t, arm, self._seq, kind, data))

    def freed(self, arm: int, t: float) -> None:
        """Arm `arm` gave up some of the space it had committed to (it left early, let go
        or parked): arms waiting on it look again. A new commitment only takes space, so
        it wakes no one."""
        for other in sorted(self.waiting - {arm}):
            self.waiting.discard(other)
            self.request(t, other, "trip")

    def unavailable(self, arm: int, t: float) -> set[int]:
        """Apples the arm may not try at time t: picked, claimed by another arm whose pull
        has not ended by t, or tried by this arm before."""
        out = set()
        for apple, attempts in self.claims.items():
            for p in attempts:
                if p.arm == arm or p.t_detach > t or p.outcome == "picked":
                    out.add(apple)
        return out

    def last_chance(self, apples_out: set[int], t: float) -> dict[int, float]:
        """For each apple still open, its last chance on any arm that may still try it."""
        tried = {(p.arm, p.apple) for ps in self.claims.values() for p in ps if p.t_detach <= t}
        out: dict[int, float] = {}
        for a in self.arms:
            for apple, x in self.last_on[a].items():
                if apple not in apples_out and (a, apple) not in tried:
                    out[apple] = max(out.get(apple, -np.inf), x)
        return out

    # ---------------------------------------------------------------- the loop

    def run(self) -> RunResult:
        for a in self.arms:
            self.request(0.0, a, "trip")
        while self.queue:
            t_request, arm, seq, kind, data = heapq.heappop(self.queue)
            if kind == "trip" and seq != self.trip_request.get(arm):
                continue  # replaced by a later request
            start = max(t_request, self.planner_free)
            if kind == "exit":
                self.pull_ended(arm, data, start)
            else:
                self.next_trip(arm, start)
        return RunResult(
            scene=self.scene,
            settings=self.settings,
            x0=self.x0,
            arms=self.arms,
            timelines=dict(self.res.timelines),
            picks=self.picks,
            reachable=self.reachable,
            jobs=self.jobs,
            counts=self.counts,
        )

    def _job(self, arm: int, kind: str, start: float, wall: float) -> float:
        end = start + self.settings.plan_budget
        self.planner_free = end
        self.jobs.append(PlanJob(arm, kind, start, end, time.perf_counter() - wall))
        return end

    def next_trip(self, arm: int, start: float) -> None:
        settings = self.settings
        self.waiting.discard(arm)
        if arm in self.pulling:
            return  # its next trip is planned once the pull ends
        timeline = self.res[arm]
        if self.vx(max(timeline.end, start)) >= self.x_end[arm]:
            return  # past the last window this arm has: done
        wall = time.perf_counter()
        decided = start + settings.plan_budget  # the plan is ready (and the world seen) then
        t_ready = max(timeline.end, decided)
        out = self.unavailable(arm, decided)
        last_chance = self.last_chance(out, decided)
        kit = self.kits[arm]
        candidates = rank_candidates(
            self.windows,
            arm,
            out,
            self.vx(t_ready),
            self.travel,
            settings.lookahead,
            settings.max_apples,
            frozenset(kit.releases),
            x_seen=self.vx(decided),
            last_chance=last_chance,
        )
        decision = Decision(None)
        options = []
        by_apple: dict[int, list] = {}
        for c in candidates:
            by_apple.setdefault(c.apple, []).append(c)
        for apple, modes in by_apple.items():
            plan = None
            for c in modes:
                if decision.tried >= settings.max_trip_plans:
                    break
                plan = clear_trip(
                    self.scene,
                    kit,
                    self.res,
                    c,
                    t_ready,
                    self.timing,
                    settings.trip,
                    self.plan_rng(),
                    settings.delay_step,
                    settings.max_replans,
                    decision,
                    self.strip,
                )
                if plan is not None:
                    break
            if plan is None:
                continue
            options.append((plan, last_chance.get(apple, modes[0].deadline_x)))
            if plan.delay == 0.0 and len(options) == 1:
                break  # the best apple needs no wait: nothing beats it
        self.counts["trips planned"] += decision.tried
        ready_by = self.vx(t_ready) + self.travel.reach + self.travel.slack
        chosen = choose(options, ready_by, self.vx)
        end = self._job(arm, "trip", start, wall)
        if chosen is None:
            self.counts["decisions without a trip"] += 1
            if decision.blocked_by and self.park_idle(decision.blocked_by, end):
                self.request(end, arm, "trip")
                return
            # New chances: a window opening, or an apple coming into the camera's view.
            upcoming = [
                t
                for w in self.own[arm]
                if w.apple not in out
                for t in (self.t_at(w.start), self.t_at(self.seen_at[w.apple]))
                if t > end + 1e-6
            ]
            if decision.locked:
                self.counts["decisions locked out of the strip"] += 1
            if decision.clashed or decision.locked:
                self.waiting.add(arm)
                self.request(min([end + settings.clash_retry_after] + upcoming), arm, "trip")
            else:
                self.request(min([end + settings.retry_after] + upcoming), arm, "trip")
            return
        if chosen.delay > 0:
            self.counts["trips that wait for another arm"] += 1
        if any(s.kind == "to edge" for s in chosen.segments):
            self.counts["trips that wait at the strip's edge"] += 1
        self.commit(arm, chosen)

    def commit(self, arm: int, plan) -> None:
        settings = self.settings
        self.res.commit(arm, plan.segments)
        self.pulling.add(arm)
        rng = np.random.default_rng([settings.seed, 0, plan.apple, arm])
        pull_time = float(rng.uniform(*settings.pull_time))
        t_contact = plan.t_contact
        if t_contact + pull_time <= plan.let_go_by:
            t_detach, outcome = t_contact + pull_time, "picked"
        else:
            t_detach, outcome = max(plan.let_go_by, t_contact), "let go"
        if t_detach > plan.t_reserved + 1e-9:
            raise RuntimeError("a pull outlasted its reservation")
        w = plan.window
        record = PickRecord(
            arm,
            plan.apple,
            w.direction,
            w.branch,
            t_contact,
            t_detach,
            pull_time,
            outcome,
            plan.t_reserved,
        )
        self.picks.append(record)
        self.claims.setdefault(plan.apple, []).append(record)
        self.request(t_detach, arm, "exit", (record, plan))

    def pull_ended(self, arm: int, data, start: float) -> None:
        """The pull is over: leave early if possible, else keep the reserved way back;
        then plan the next trip."""
        record, plan = data
        settings = self.settings
        self.pulling.discard(arm)
        t_d = record.t_detach
        carrying = record.outcome == "picked"
        pull = next(
            s
            for s in self.res[arm].segments
            if s.kind == "pull" and s.traj.start <= t_d <= s.traj.end
        )
        early = start + settings.plan_budget  # holding the apple while the way is planned
        if carrying and early + settings.early_exit_gain <= record.t_reserved:
            wall = time.perf_counter()
            kit = self.kits[arm]
            for q_release in self._release_options(kit, plan.window.branch):
                back = way_back(
                    self.scene,
                    kit,
                    record.apple,
                    plan.window,
                    pull.traj(early),
                    early,
                    True,
                    q_release,
                    self.timing,
                    settings.trip,
                    self.plan_rng(),
                )
                if back is None:
                    continue
                held = Segment("hold", pull.traj.between(t_d, early), record.apple, True)
                if self.res.revise(arm, t_d, [held, *back]):
                    self.counts["early exits"] += 1
                    record.t_leave = early
                    break
            else:
                self.counts["early exits refused"] += 1
            end = self._job(arm, "exit", start, wall)
        else:
            end = max(t_d, start)
        if record.t_leave is None:
            self._relabel(arm, record, carrying)
            record.t_leave = record.t_reserved
        release = next(
            s for s in self.res[arm].segments if s.kind == "release" and s.traj.start >= t_d
        )
        record.t_release = release.traj.start if carrying else None
        if record.t_leave < record.t_reserved or not carrying:
            self.freed(arm, end)
        self.request(end, arm, "trip")

    @staticmethod
    def _release_options(kit: ArmKit, branch: int):
        preferred = kit.releases.get(branch)
        if preferred is None or preferred is kit.q_default:
            return [kit.q_default]
        return [preferred, kit.q_default]

    def _relabel(self, arm: int, record: PickRecord, carrying: bool) -> None:
        """Keep the reserved way back; record that the apple came off at t_detach (or did
        not come off at all)."""
        t_d = record.t_detach
        future = []
        for s in self.res[arm].segments:
            if s.traj.end <= t_d + 1e-12:
                continue
            traj = s.traj.after(t_d) if s.traj.start < t_d else s.traj
            if s.kind == "pull":
                future.append(Segment("hold", traj, s.apple, carrying))
            elif s.kind in ("retreat", "transit back"):
                future.append(Segment(s.kind, traj, s.apple, carrying))
            else:
                future.append(Segment(s.kind, traj, s.apple, s.carrying))
        if not self.res.revise(arm, t_d, future):
            raise RuntimeError("relabelling a committed way back made it clash")

    def park_idle(self, arms: set[int], t: float) -> bool:
        """Send arms whose waiting pose blocks another arm to their parking poses.

        An arm that is busy parks once its commitments end: what it committed to never
        changes, and waiting has no deadline, so the move only fills its idle time.
        """
        moved = False
        for b in sorted(arms):
            timeline = self.res[b]
            kit = self.kits[b]
            goal = nearest_copy(kit.q_park, timeline.final_q)
            if np.allclose(goal, timeline.final_q):
                continue  # parked already
            t_start = max(t, timeline.end)
            traj = kit.planner.plan(timeline.final_q, goal, t_start, self.plan_rng())
            if traj is None or first_collision(kit.strict_checker, b, traj, self.vx) is not None:
                continue
            segments = [Segment("park", traj)]
            if t_start > timeline.end + 1e-9:
                hold = JointTrajectory.hold(timeline.final_q, timeline.end, t_start)
                segments.insert(0, Segment("wait", hold))
            if self.res.clash_of(b, segments) is None:
                self.res.commit(b, segments)
                self.freed(b, t)
                self.counts["parks"] += 1
                moved = True
        return moved


def run_harvest(
    scene: Scene,
    windows: RowWindows,
    settings: RunSettings = RunSettings(),
    arms=None,
) -> RunResult:
    """Harvest the scene's row with the given arms (default: all in the scene)."""
    arms = tuple(scene.arms if arms is None else arms)
    return _Harvest(scene, windows, settings, arms).run()


def run_single_arm(
    scene: Scene, windows: RowWindows, arm: int = 0, settings: RunSettings = RunSettings()
) -> RunResult:
    """Harvest the scene's row with one arm."""
    return run_harvest(scene, windows, settings, arms=[arm])
