"""
Kinematic playback of arms harvesting a row while the vehicle drives on.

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
- Every trip ends with a move to the arm's parking spot, out of the other arms' way,
  unless the arm's next trip is ready in time; then it goes straight on. An idle arm that
  still blocks every trip of another arm parks too.
- Spread out: apples near another arm's current apple rank a little later, so the arms
  tend to work different stretches of the wall at the same time.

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
    idle_limit_y,
    parking_configuration,
    parking_configurations,
    release_configuration,
    release_configurations,
)
from harvest.coordination import Reservations, Timeline, closest_approach
from harvest.kinematics import nearest_copy
from harvest.planners.joint import Option, best_combination
from harvest.planners.soonest_closing import Travel, first_seen, rank_candidates
from harvest.planners.take_turns import (
    ArmKit,
    Decision,
    Detours,
    StripRules,
    TripTiming,
    choose,
    clear_trip,
    park_move,
    way_back,
)
from harvest.planners.zones import (
    METHODS,
    StripLock,
    clip_to_zones,
    edge_configuration,
    reach,
)
from harvest.scene import Scene
from harvest.trips import (
    JointTrajectory,
    Segment,
    TransitPlanner,
    TripSettings,
    first_collision,
)
from harvest.vehicle import ConstantSpeed, StopAndGo
from harvest.windows import RowWindows


@dataclass(frozen=True)
class RunSettings:
    """
    Everything a run needs besides the scene and the windows.
    """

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
    # Tuned 2026-12-01 (was 3 and 10), the same for every method; see docs/plan.md.
    max_apples: int = 5  # apples tried per decision
    delay_step: float = 0.1  # waits for another arm come in steps of this (s)
    max_replans: int = 4  # a trip is planned again at most this often after a wait
    max_trip_plans: int = 15  # trips planned per decision, at most (a fixed number of tries)
    retry_after: float = 0.5  # an arm with nothing to do looks again this much later (s)
    # An arm whose trips all clash with other arms looks again when another arm's
    # commitments change, when a new apple or window comes, or after this long (s).
    clash_retry_after: float = 2.0
    early_exit_gain: float = 0.1  # leave early only if it saves at least this much (s)
    # Spread out: an apple within spread_radius (along the row) of another arm's current
    # apple ranks as if its deadline came spread_penalty seconds later, so the arms tend to
    # work different stretches at once instead of queuing (decided 2026-11-30). Together
    # with spread_height this is the "height split" (tuned 2026-12-01, was 0.3 m, 5 s and
    # any height; the same for every method).
    spread_radius: float = 0.45  # m
    spread_penalty: float = 15.0  # s (0: off)
    # Stronger ways to keep neighbours apart (experiment, 2026-11-30):
    # "nudge" (the above), "keep out" (an apple within spread_radius of another arm's
    # current apple is not tried at all), or "no crossing" (nor an apple the arm would
    # reach across another arm's reach for: base-to-apple stretches along the row that
    # overlap, or come within spread_radius). Either hard rule lets an apple through when
    # its last chance comes within spread_urgent seconds, so it is not lost to the rule.
    spread_rule: str = 'nudge'
    spread_urgent: float = 10.0  # s
    # Nudge only apples also within this height of the other arm's apple (None: any).
    spread_height: float | None = 0.3  # m
    # Every way back ends at the parking spot, unless the next trip is ready in time.
    park_after_trips: bool = True
    # Plan together (experiment, 2026-11-30): when an arm's trip has to wait for the other
    # arms, or cannot be made at all, the next trips of the arms that have not set off yet
    # are planned again with this arm first, and the better of the two orders is kept.
    plan_together: bool = False
    # Go around another arm instead of waiting for it (decided 2026-11-30): a trip that
    # meets another arm while travelling plans its travel again around it, up to this many
    # times, before it waits (planners/take_turns.py, Detours). 0: always wait.
    detour_tries: int = 0
    # How the arms share the wall: "take turns" (ours), "joint schedule" (ours: the next
    # trips of all free arms chosen together, planners/joint.py), or a baseline: "fixed zones",
    # "interlock", "wait outside" (planners/zones.py), "obstacle blind" (ours, planned as
    # if there were no branches; an arm that touches one stops and backs out), "check each
    # trip" (take turns choosing apples by the windows that ignore the branches, with every
    # motion checked against them, as a planner without pick windows would).
    method: str = 'take turns'
    # Check each trip: a mode (apple, approach direction, posture) whose trip failed for
    # want of a way past the branches is not tried again until the vehicle has moved this
    # far (decided 2026-12-01: shorter than 90% of the open stretches a mode has between
    # branches, measured on 10 rows; most blocked stretches are longer, median 26 cm).
    retry_distance: float = 0.05  # m
    # "continuous" (at `speed`) or "stop and go" (vehicle.py; `speed` is then unused).
    vehicle: str = 'continuous'
    drive_speed: float = 0.3  # stop and go: between stops (m/s)
    drive_accel: float = 0.3  # stop and go: easing in and out (m/s^2)
    # Stop and go: stops this fraction of the covered stretch apart. 1 tiles the arms'
    # reach with no overlap (decided 2026-11-29); 0.5 is half steps, each apple seen from
    # two stops (added 2026-12-01; Liu 2026 steps 0.8 m).
    stop_step: float = 1.0
    seed: int = 0
    trip: TripSettings = TripSettings()


@dataclass
class PickRecord:
    """
    One pick attempt: who, which apple, when, and how it ended.
    """

    arm: int
    apple: int
    direction: int
    branch: int
    t_contact: float
    t_detach: float
    pull_time: float  # the drawn time the apple needed
    # "picked", "let go"; obstacle blind only: "hit" (touched a branch before the apple
    # came off), "dropped" (stopped while carrying it, and lost it) or "stopped" (stopped
    # because the other arm, stopped after a hit, was in its way)
    outcome: str
    t_reserved: float  # the pull reservation ended here
    t_depart: float = 0.0  # when the arm set off on this trip
    t_leave: float | None = None  # when the arm started backing off
    t_release: float | None = None  # when the apple was dropped over the bin
    # Obstacle blind: when the arm stopped (hit, dropped or stopped), and why: "touch" (it
    # touched a branch) or "other arm" (stopped for the other arm, after that arm's touch).
    # A "dropped" apple can be either.
    t_hit: float | None = None
    stop_cause: str | None = None
    t_planned: float | None = None  # when the trip was committed (its plan was ready)
    # How long the trip waited for other arms (s): its landing put off to stay clear of
    # them, plus any time held at the edge of the strip (wait outside).
    wait: float = 0.0


@dataclass
class PlanJob:
    """
    One planning decision: its simulated span and its real time.
    """

    arm: int
    kind: str  # "trip" or "exit"
    start: float  # simulation time on the planner
    end: float
    seconds: float  # real time it took


@dataclass
class RunResult:
    """
    What a run did: every arm timeline, every pick and every plan.
    """

    scene: Scene
    settings: RunSettings
    vehicle: ConstantSpeed | StopAndGo  # where the vehicle is when
    arms: tuple[int, ...]
    timelines: dict[int, Timeline]
    picks: list[PickRecord]
    reachable: set[int]  # apples with a window for some arm
    jobs: list[PlanJob] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)  # waits, early exits, parks, ...

    # ---- single-arm conveniences

    @property
    def arm(self) -> int:
        """
        The arm of a single-arm run.
        """
        if len(self.arms) != 1:
            raise ValueError('this run has several arms; name one')
        return self.arms[0]

    @property
    def segments(self) -> list[Segment]:
        """
        The segments of a single-arm run.
        """
        return self.timelines[self.arm].segments

    @property
    def plan_seconds(self) -> list[float]:
        """
        The real planning time of every decision.
        """
        return [j.seconds for j in self.jobs]

    # ---- state over time

    @property
    def end_time(self) -> float:
        """
        When the last arm finishes.
        """
        return max(tl.end for tl in self.timelines.values())

    def vehicle_x(self, t: float) -> float:
        """
        Where the vehicle is at time t.
        """
        return self.vehicle.x(t)

    def arm_q(self, t: float, arm: int | None = None) -> np.ndarray:
        """
        An arm's joint angles at time t.
        """
        return self.timelines[self.arm if arm is None else arm].q(t)

    def segment_at(self, t: float, arm: int | None = None) -> Segment | None:
        """
        The segment of an arm's timeline at time t.
        """
        return self.timelines[self.arm if arm is None else arm].segment_at(t)

    def cup_pose(self, t: float, arm: int | None = None) -> np.ndarray:
        """
        An arm's cup pose in the world at time t.
        """
        arm = self.arm if arm is None else arm
        q = self.arm_q(t, arm)
        return self.scene.mount_pose(arm, self.vehicle_x(t)) @ self.scene.kinematics.fk(q)

    def apple_positions(self, t: float) -> np.ndarray:
        """
        Where every apple is at time t: on the tree, on a cup, in the bin, or (dropped
        after an obstacle-blind arm touched a branch) on the ground.
        """
        row = self.scene.row
        assert row is not None
        out = row.apples.copy()
        layout = self.scene.layout
        for k, p in enumerate(self.picks):
            if p.outcome not in ('picked', 'dropped') or t < p.t_detach:
                continue
            if p.outcome == 'dropped' and p.t_hit is not None and t >= p.t_hit:
                cup = self.cup_pose(p.t_hit, p.arm)
                spot = cup[:3, 3] + row.apple_radii[p.apple] * cup[:3, 2]
                out[p.apple] = [spot[0], spot[1], row.apple_radii[p.apple]]
                continue
            if p.t_release is None or t < p.t_release:
                cup = self.cup_pose(t, p.arm)
                out[p.apple] = cup[:3, 3] + row.apple_radii[p.apple] * cup[:3, 2]
            else:  # lying in the bin, which moves with the vehicle
                # Where it lands, below the arm's drop spot, on the arm's share of the bin.
                bx, by, bz = layout.bin_size
                share = bx if layout.bin_per_arm else bx / layout.n_arms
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
        """
        Time the arm spends waiting: before trips, and after its last one.
        """
        tl = self.timelines[arm]
        waits = sum(s.traj.duration for s in tl.segments if s.kind.startswith('wait'))
        return waits + (self.end_time - tl.end)

    def closest_arm_gap(self) -> float:
        """
        The smallest gap between two arms over the whole run (to 1 mm), apples at the
        cup included; inf with one arm.
        """
        if len(self.arms) < 2:
            return float('inf')
        checker = ArmGapChecker(self.scene, strict=True, arms=self.arms)
        return min(
            closest_approach(checker, self.timelines[a], self.timelines[b], 0.0)[0]
            for i, a in enumerate(self.arms)
            for b in self.arms[i + 1 :]
        )

    def summary(self, arm_gap: bool = True) -> dict:
        """
        The numbers a record keeps about the run.
        """
        picked = [p for p in self.picks if p.outcome == 'picked']
        tried = {p.apple for p in self.picks}
        assert self.scene.row is not None
        out = {
            'speed': self.settings.speed,
            # The same for every method, continuous or stop-and-go: metres of fruit wall
            # harvested, and apples into the bin, per unit of the run's whole time. Both
            # include the row's two ends (arms waiting for the first apples, stops past the
            # last ones), so they approach the steady rates only on long rows.
            'row speed': self.scene.row.config.length / max(self.end_time, 1e-9),
            'apples per minute': 60.0 * len(picked) / max(self.end_time, 1e-9),
            'vehicle average speed': self.vehicle.average_speed(self.end_time),
            'arms': len(self.arms),
            'apples': self.scene.row.n_apples,
            'reachable': len(self.reachable),
            'picked': len(picked),
            'let go': sum(p.outcome == 'let go' for p in self.picks),
            'stopped (blind)': sum(p.outcome in ('hit', 'dropped', 'stopped') for p in self.picks),
            'never tried': len(self.reachable - tried),
            'picked share of reachable': len(picked) / max(1, len(self.reachable)),
            'duration': self.end_time,
            'idle share': float(
                np.mean([self.idle_time(a) for a in self.arms]) / max(self.end_time, 1e-9)
            ),
            'max planning seconds': max(self.plan_seconds, default=0.0),
            'plans over budget': sum(s > self.settings.plan_budget for s in self.plan_seconds),
            'plans': len(self.jobs),
        }
        if len(self.arms) > 1:
            for a in self.arms:
                out[f'picked by arm {a}'] = sum(p.arm == a for p in picked)
            for a in self.arms:
                out[f'idle share arm {a}'] = self.idle_time(a) / max(self.end_time, 1e-9)
        out.update(sorted(self.counts.items()))
        if arm_gap and len(self.arms) > 1:
            out['closest arm gap'] = self.closest_arm_gap()
        return out


# ------------------------------------------------------------------ the run


class _Harvest:
    """
    The state of one run: commitments, claims on apples, and the planner's queue.
    """

    def __init__(self, scene: Scene, windows: RowWindows, settings: RunSettings, arms):
        self.scene, self.settings = scene, settings
        self.arms = tuple(arms)
        missing = set(self.arms) - set(windows.arms)
        if missing:
            raise ValueError(f'no pick windows for arms {sorted(missing)}')
        if settings.method not in METHODS:
            raise ValueError(f'unknown method {settings.method!r}; one of {METHODS}')
        # Apples any arm can reach, whatever the method allows (the fair denominator).
        self.reachable = {w.apple for w in windows.aware if w.arm in self.arms}
        if settings.method == 'fixed zones':
            assert scene.row is not None
            windows = clip_to_zones(windows, scene.row, scene.layout)
        self.blind = settings.method == 'obstacle blind'
        # Check each trip: chooses apples by the windows that ignore the branches, like
        # obstacle blind, but plans and checks every motion against them (`sees` below).
        self.check_each = settings.method == 'check each trip'
        if self.blind or self.check_each:  # it believes the windows that ignore the branches
            windows = RowWindows(
                windows.n_apples, windows.arms, windows.settings, windows.blind, windows.blind
            )
        self.all_windows = windows
        if not any(w.arm in self.arms for w in windows.aware):
            raise ValueError('no arm has a pick window in this row')
        if settings.vehicle not in ('continuous', 'stop and go'):
            raise ValueError(f'unknown vehicle mode {settings.vehicle!r}')
        trip = settings.trip
        self.kits = {}
        sees = not self.blind  # does planning see the branches?
        for a in self.arms:
            alone = CollisionChecker(scene, arms=[a])
            self.kits[a] = ArmKit(
                arm=a,
                planner=TransitPlanner(
                    scene, a, trip.limits, trip.max_iterations, blind=self.blind
                ),
                row_checker=CollisionChecker(scene, arms=[a], obstacles=sees),
                strict_checker=CollisionChecker(scene, arms=[a], obstacles=sees, strict=True),
                q_default=release_configuration(alone, a),
                releases=release_configurations(alone, a),
                q_park=parking_configuration(alone, a),
                parks=parking_configurations(alone, a),
                idle_limit=idle_limit_y(scene),
                park_after_trips=settings.park_after_trips,
                # Its windows do not vouch for the pull (the cup on the apple while the
                # vehicle drives on), so the pull is replayed against the row as well.
                check_pull=self.check_each,
            )
        self.res = Reservations(
            scene, {a: Timeline(a, self.kits[a].q_default, 0.0) for a in self.arms}
        )
        # Obstacle blind: what really happens when a plan meets a branch.
        self.touch = {a: CollisionChecker(scene, arms=[a], touch=True) for a in self.arms}
        self.pending_hits: dict[int, dict[int, float]] = {a: {} for a in self.arms}
        # Check each trip: modes whose trip failed, with the vehicle position then.
        self.failed: dict[int, dict[tuple[int, int, int], float]] = {a: {} for a in self.arms}
        self._hit_tokens = 0
        # Parking moves are checked against the real row in every method: they are rare,
        # both their ends are out of the branches' reach, and a blind park would pass
        # through a branch unnoticed (it has no pick to fail).
        self.row_strict = {a: CollisionChecker(scene, arms=[a], strict=True) for a in self.arms}
        self.detours = None
        if settings.detour_tries > 0 and settings.method == 'take turns' and len(self.arms) > 1:
            self.detours = Detours(tries=settings.detour_tries)
        self.strip = None
        if settings.method in ('interlock', 'wait outside') and len(self.arms) > 1:
            lock = StripLock.for_scene(scene)
            edge = {}
            if settings.method == 'wait outside':
                edge = {
                    a: edge_configuration(CollisionChecker(scene, arms=[a]), a, lock)
                    for a in self.arms
                }
            self.strip = StripRules(lock, settings.method == 'wait outside', edge)
        self.claims: dict[int, list[PickRecord]] = {}  # apple -> attempts, in order
        self.picks: list[PickRecord] = []
        self.jobs: list[PlanJob] = []
        self.counts: Counter = Counter()
        self.queue: list = []
        self.trip_request: dict[int, int] = {}  # each arm's latest trip request
        self.waiting: set[int] = set()  # arms whose last decision clashed with other arms
        self.pulling: set[int] = set()  # arms with a trip whose pull has not ended yet
        self.planned_from: dict[int, float] = {}  # id(record) -> where its trip was appended
        self._seq = 0
        self._plans = 0
        self.planner_free = 0.0

    def use(self, vehicle, windows: RowWindows) -> None:
        """
        Plan with this vehicle motion and these windows from now on.
        """
        settings = self.settings
        trip = settings.trip
        self.vehicle = vehicle
        self.windows = windows
        v = vehicle.speed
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
        self.own = {a: [w for w in windows.aware if w.arm == a] for a in self.arms}
        self.x_end = {a: max((w.end for w in self.own[a]), default=-np.inf) for a in self.arms}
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

    # ---------------------------------------------------------------- helpers

    @property
    def parked(self) -> bool:
        return isinstance(self.vehicle, StopAndGo)

    def vx(self, t: float) -> float:
        return self.vehicle.x(t)

    def t_at(self, x: float) -> float:
        return self.vehicle.t_at(x)

    def plan_rng(self) -> np.random.Generator:
        self._plans += 1
        return np.random.default_rng([self.settings.seed, 1, self._plans])

    def request(self, t: float, arm: int, kind: str, data=None) -> None:
        self._seq += 1
        if kind == 'trip':
            self.trip_request[arm] = self._seq  # replaces any earlier one for this arm
        heapq.heappush(self.queue, (t, arm, self._seq, kind, data))

    def freed(self, arm: int, t: float) -> None:
        """
        Arm `arm` gave up some of the space it had committed to (it left early, let go
        or parked): arms waiting on it look again. A new commitment only takes space, so
        it wakes no one.
        """
        for other in sorted(self.waiting - {arm}):
            self.waiting.discard(other)
            self.request(t, other, 'trip')

    def unavailable(self, arm: int, t: float) -> set[int]:
        """
        Apples the arm may not try at time t: picked, claimed by another arm whose pull
        has not ended by t, or tried by this arm before.
        """
        out = set()
        for apple, attempts in self.claims.items():
            for p in attempts:
                if p.arm == arm or p.t_detach > t or p.outcome == 'picked':
                    out.add(apple)
        return out

    def spread_out(
        self, arm: int, ranking: dict[int, float], t: float, out: set[int] | None = None
    ) -> dict[int, float]:
        """
        Keep the arms working different stretches of the wall at the same time.

        Nudge: rank apples near another arm's current apple as if their deadline came
        later. Keep out / no crossing: add such apples to `out` (not tried) unless their
        last chance is close (RunSettings.spread_rule).
        """
        settings = self.settings
        assert self.scene.row is not None
        apples = self.scene.row.apples
        busy = [
            (p.arm, apples[p.apple])
            for ps in self.claims.values()
            for p in ps
            if p.arm != arm and p.t_detach > t  # heading to it, or still pulling
        ]
        if not busy:
            return ranking
        rule, radius = settings.spread_rule, settings.spread_radius
        if rule not in ('nudge', 'keep out', 'no crossing'):
            raise ValueError(f'unknown spread rule {rule!r}')
        v = self.vehicle.speed
        x_now = self.vx(t)
        mount_x = {a: self.scene.layout.arm_mount(a)[0] for a in self.arms}

        def stretch(a, x):  # along the row: from the arm's base to the apple (world x)
            base = x_now + mount_x[a]
            return min(base, x), max(base, x)

        result = dict(ranking)
        for apple, deadline_x in ranking.items():
            p = apples[apple]
            if rule == 'no crossing':
                lo, hi = stretch(arm, p[0])
                near = any(
                    lo < b_hi + radius and b_lo < hi + radius
                    for b_lo, b_hi in (stretch(o, b[0]) for o, b in busy)
                )
            else:
                height = np.inf if settings.spread_height is None else settings.spread_height
                near = any(abs(p[0] - b[0]) < radius and abs(p[2] - b[2]) < height for _, b in busy)
            if not near:
                continue
            if rule == 'nudge':
                result[apple] += settings.spread_penalty * v
                continue
            urgent = deadline_x - x_now <= v * settings.spread_urgent
            if out is not None and not self.parked and not urgent:
                out.add(apple)
        return result

    def last_chance(self, apples_out: set[int], t: float) -> dict[int, float]:
        """
        For each apple still open, its last chance on any arm that may still try it.
        """
        tried = {(p.arm, p.apple) for ps in self.claims.values() for p in ps if p.t_detach <= t}
        out: dict[int, float] = {}
        for a in self.arms:
            for apple, x in self.last_on[a].items():
                if apple not in apples_out and (a, apple) not in tried:
                    out[apple] = max(out.get(apple, -np.inf), x)
        return out

    # ---------------------------------------------------------------- the loop

    def run(self) -> RunResult:
        if self.settings.vehicle == 'stop and go':
            self.run_stop_and_go()
        else:
            self.drive_continuously()
            for a in self.arms:
                self.request(0.0, a, 'trip')
            self.loop()
        return RunResult(
            scene=self.scene,
            settings=self.settings,
            vehicle=self.vehicle,
            arms=self.arms,
            timelines=dict(self.res.timelines),
            picks=self.picks,
            reachable=self.reachable,
            jobs=self.jobs,
            counts=self.counts,
        )

    def drive_continuously(self) -> None:
        """
        The vehicle drives at `speed`, from `lead` before the first window opens.
        """
        windows = self.all_windows
        x0 = min(w.start for w in windows.aware if w.arm in self.arms) - self.settings.lead
        self.use(ConstantSpeed(x0, self.settings.speed), windows)

    def run_stop_and_go(self) -> None:
        """
        Park, pick everything in reach, drive one step on; repeat along the row.

        A step is the shortest stretch of wall the arms cover together at any fruit
        height, so the stops leave no gaps (planners/zones.py, Reach.covered_interval), or
        a fraction of it (RunSettings.stop_step: overlapping stops).
        """
        settings = self.settings
        lo, hi = reach(self.scene.layout).covered_interval()
        if not 0 < settings.stop_step <= 1:
            raise ValueError('stops may overlap, but never leave a gap')
        step = (hi - lo) * settings.stop_step
        assert self.scene.row is not None
        xs = [self.scene.row.apples[a][0] for a in self.reachable]
        x_first, x_last = min(xs) - hi, max(xs) - lo
        n_stops = int(np.ceil((x_last - x_first) / step - 1e-9)) + 1
        vehicle = StopAndGo(x_first, settings.drive_speed, settings.drive_accel)
        t = 0.0
        for k in range(n_stops):
            if k > 0:
                t = vehicle.drive_to(t, x_first + k * step)
            self.use(vehicle, self.open_at(vehicle.x_now))
            for a in self.arms:
                self.request(t, a, 'trip')
            self.loop()
            t = max([t, self.planner_free] + [tl.end for tl in self.res.timelines.values()])
        self.counts['stops'] = n_stops

    def open_at(self, x: float) -> RowWindows:
        """
        The windows a parked vehicle at x can use: open there, with room to land.
        """
        margin = self.settings.window_margin
        w = self.all_windows

        def keep(ws):
            return [o for o in ws if o.start + 0.005 <= x <= o.end - margin - 0.005]

        return RowWindows(w.n_apples, w.arms, w.settings, keep(w.aware), keep(w.blind))

    def loop(self) -> None:
        while self.queue:
            t_request, arm, seq, kind, data = heapq.heappop(self.queue)
            if kind == 'trip' and seq != self.trip_request.get(arm):
                continue  # replaced by a later request
            start = max(t_request, self.planner_free)
            if kind == 'exit':
                self.pull_ended(arm, data, start)
            elif kind == 'hit':
                self.hit(arm, data)
            else:
                self.next_trip(arm, start)

    def _job(self, arm: int, kind: str, start: float, wall: float, plans: int = 1) -> float:
        end = start + plans * self.settings.plan_budget
        self.planner_free = end
        self.jobs.append(PlanJob(arm, kind, start, end, time.perf_counter() - wall))
        return end

    def next_trip(self, arm: int, start: float) -> None:
        settings = self.settings
        self.waiting.discard(arm)
        if arm in self.pulling:
            return  # its next trip is planned once the pull ends
        timeline = self.res[arm]
        if not self.parked and self.vx(max(timeline.end, start)) >= self.x_end[arm]:
            return  # past the last window this arm has: done
        if settings.method == 'joint schedule' and not self.parked and len(self.arms) > 1:
            if self._joint_decision(arm, start):
                return
        wall = time.perf_counter()
        decided = start + settings.plan_budget  # the plan is ready (and the world seen) then
        committed = timeline
        chosen, decision, out = self._decide(arm, decided)
        end = self._job(arm, 'trip', start, wall)
        if settings.plan_together and (chosen is None or chosen.delay > 0):
            if self._plan_together(arm, chosen, decision, committed, end):
                return
        if chosen is None:
            self._no_trip(arm, decision, out, committed, end)
            return
        if self.res[arm] is not committed:
            self.counts['parking moves skipped'] += 1
        self._count_waits(chosen)
        self.commit(arm, chosen)

    def _no_trip(self, arm: int, decision: Decision, out: set[int], committed, end: float):
        """
        The arm's decision brought no trip: it keeps what it had committed (ending
        parked) and looks again when something changes.
        """
        settings = self.settings
        self.res.timelines[arm] = committed  # it parks, as committed
        self.counts['decisions without a trip'] += 1
        if decision.blocked_by and self.park_idle(decision.blocked_by, end):
            self.request(end, arm, 'trip')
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
            self.counts['decisions locked out of the strip'] += 1
        if self.parked:  # nothing changes at a stop but what the other arms do
            busy = [self.res[o].end for o in self.arms if o != arm and self.res[o].end > end]
            if (decision.clashed or decision.locked) and busy:
                self.waiting.add(arm)
                self.request(min(busy + [end + settings.clash_retry_after]), arm, 'trip')
            return  # otherwise done at this stop
        if decision.clashed or decision.locked:
            self.waiting.add(arm)
            self.request(min([end + settings.clash_retry_after] + upcoming), arm, 'trip')
        else:
            self.request(min([end + settings.retry_after] + upcoming), arm, 'trip')

    def _count_waits(self, plan) -> None:
        if plan.delay > 0:
            self.counts['trips that wait for another arm'] += 1
        if plan.detoured:
            self.counts['trips that go around another arm'] += 1
        if any(s.kind == 'to edge' for s in plan.segments):
            self.counts["trips that wait at the strip's edge"] += 1

    def _decide(self, arm: int, decided: float):
        """
        One decision for the arm, with its plan ready at `decided`: the trip it would
        take (or None), what stood in the way, and the apples it may not try.

        The arm's last trip ends with a move to its parking spot. If that move has not
        started when this plan is ready, the arm plans from over the bin instead and goes
        straight on: its commitments are left without the move (the caller puts it back if
        no trip comes of it).
        """
        options, decision, out, t_ready = self._plan_options(arm, decided)
        ready_by = self.vx(t_ready) + self.travel.reach + self.travel.slack
        return choose(options, ready_by, self.vx), decision, out

    def _plan_options(self, arm: int, decided: float, stop_early: bool = True):
        """
        The trips the arm could take (each with its ranking deadline), planned around
        every other arm's commitments; see _decide. With stop_early, planning stops at the
        best apple if it needs no wait.
        """
        settings = self.settings
        timeline = self.res[arm]
        last = timeline.segments[-1] if timeline.segments else None
        if last is not None and last.kind == 'park' and last.traj.start >= decided - 1e-9:
            timeline = timeline.until(last.traj.start)
            self.res.timelines[arm] = timeline
        t_ready = max(timeline.end, decided)
        out = self.unavailable(arm, decided)
        last_chance = self.spread_out(arm, self.last_chance(out, decided), decided, out)
        kit = self.kits[arm]
        x_ready = self.vx(t_ready)
        failed = self.failed[arm]

        def failed_lately(w):  # check each trip: a mode whose trip failed just now
            x = failed.get((w.apple, w.direction, w.branch))
            return x is not None and x_ready < x + settings.retry_distance - 1e-12

        candidates = rank_candidates(
            self.windows,
            arm,
            out,
            x_ready,
            self.travel,
            lookahead=settings.lookahead,
            max_apples=settings.max_apples,
            preferred_branches=frozenset(kit.releases),
            x_seen=self.vx(decided),
            last_chance=last_chance,
            skip=failed_lately if self.check_each else None,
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
                clashes = len(decision.clashes)
                plan = clear_trip(
                    self.scene,
                    kit,
                    self.res,
                    c,
                    t_ready,
                    timing=self.timing,
                    trip=settings.trip,
                    rng=self.plan_rng(),
                    delay_step=settings.delay_step,
                    max_replans=settings.max_replans,
                    decision=decision,
                    strip=self.strip,
                    detours=self.detours,
                )
                if plan is not None:
                    break
                if self.check_each and len(decision.clashes) == clashes:
                    # No other arm was in the way, so the branches (or reach) were: the
                    # next try at this mode waits until the vehicle has moved on a little.
                    failed[(c.apple, c.window.direction, c.window.branch)] = x_ready
            if plan is None:
                continue
            options.append((plan, last_chance.get(apple, modes[0].deadline_x)))
            if stop_early and plan.delay == 0.0 and len(options) == 1:
                break  # the best apple needs no wait: nothing beats it
        self.counts['trips planned'] += decision.tried
        return options, decision, out, t_ready

    def _plan_together(
        self, arm: int, chosen, decision: Decision, committed: Timeline, start: float
    ) -> bool:
        """
        Plan the next trips of this arm and of the arms that have not set off yet
        together: this arm first, then the others in the order they had planned, against
        the order they were planned in (the others first, then this arm's `chosen`). The
        planner thinks one plan's budget per arm, from `start`. Keeps the order with more
        trips, then the earlier landings in sum. Returns whether the new order was taken
        (then everything is committed and requested here).
        """
        settings = self.settings
        if self.blind or self.strip is not None or self.parked:
            return False
        wall = time.perf_counter()
        others = [o for o in self.arms if o != arm]
        latest = start + (1 + len(others)) * settings.plan_budget
        flex = []  # arms whose trip, not started yet, is what this arm's trips met
        for o in others:
            mine = [p for p in self.picks if p.arm == o]
            if not mine or mine[-1].t_depart <= latest + 1e-9:
                continue
            p = mine[-1]
            since = max(self.planned_from.get(id(p), np.inf), latest)
            if any(c.other == o and c.t >= since for c in decision.clashes):
                flex.append((p.t_depart, o, p))
        if not flex:
            return False
        flex.sort(key=lambda f: (f[0], f[1]))
        decided = start + (1 + len(flex)) * settings.plan_budget
        if chosen is not None and chosen.depart < decided - 1e-9:
            return False  # it sets off before the others could be planned again
        before = dict(self.res.timelines)
        option_1 = [(p.t_contact, o) for _, o, p in flex]
        if chosen is not None:
            option_1.append((chosen.t_contact, arm))

        # Take the others' trips back (they have not set off), keeping what comes before.
        for _, o, p in flex:
            cut = max(self.planned_from[id(p)], decided)
            self.res.timelines[o] = self.res[o].until(cut)
            self.claims[p.apple].remove(p)
        withdrawn = dict(self.res.timelines)
        withdrawn[arm] = committed
        self.res.timelines[arm] = committed
        order = [arm] + [o for _, o, _ in flex]
        plans, base, held = {}, {}, []
        for a in order:
            plan, _, _ = self._decide(a, decided)
            plans[a] = plan
            if plan is None:
                self.res.timelines[a] = withdrawn[a]
                continue
            base[a] = self.res[a]  # what it was planned from (without a parking move)
            self.res.commit(a, plan.segments)  # for now, so the next arm plans around it
            hold = PickRecord(
                a,
                plan.apple,
                0,
                0,
                plan.t_contact,
                plan.t_reserved,
                0.0,
                'picked',
                plan.t_reserved,
                t_depart=plan.depart,
            )
            self.claims.setdefault(plan.apple, []).append(hold)
            held.append(hold)
        for h in held:
            self.claims[h.apple].remove(h)
        option_2 = [(p.t_contact, a) for a, p in plans.items() if p is not None]

        def score(option):
            return (-len(option), sum(t for t, _ in option))

        self._job(arm, 'together', start, wall, plans=len(order))
        # Every arm whose trip was taken back must get a new one: an arm left standing
        # where its trip was cut off was never checked against the others.
        lost = any(plans[o] is None for _, o, _ in flex)
        if plans[arm] is None or lost or score(option_2) >= score(option_1):
            self.res.timelines.clear()
            self.res.timelines.update(before)  # the order they were planned in stands
            for _, _, p in flex:
                self.claims[p.apple].append(p)
            self.counts['plans together kept the order'] += 1
            return False

        # The new order: call off the others' trips, commit everyone's in the order planned.
        self.counts['plans together changed the order'] += 1
        self.res.timelines.clear()
        self.res.timelines.update(withdrawn)
        for _, o, p in flex:
            p.outcome = 'cancelled'
            self.picks.remove(p)
            self.pulling.discard(o)
            self.counts['trips planned again together'] += 1
        for a in order:
            plan = plans[a]
            if plan is None:
                continue
            if base[a] is not withdrawn[a]:
                self.counts['parking moves skipped'] += 1
            self.res.timelines[a] = base[a]
            self._count_waits(plan)
            self.commit(a, plan)
        for a in order:
            if plans[a] is None:  # its trip was taken back and none came instead: park
                timeline = self.res[a]
                move = park_move(self.kits[a], timeline.final_q, timeline.end, settings.trip)
                if move is not None and self.res.clash_of(a, [move]) is None:
                    self.res.commit(a, [move])
                self.request(decided + settings.retry_after, a, 'trip')
        for _, o, _ in flex:
            self.freed(o, decided)
        return True

    def _joint_decision(self, arm: int, start: float) -> bool:
        """
        Joint schedule (planners/joint.py): choose the next trip of every arm that has
        not set off yet, together. Returns False if no other arm can join (then the arm
        decides alone, as taking turns).

        Each arm's options are planned on their own, around the arms that are under way
        only: a trip to each of its best apples, the trip it already has (if not started),
        or nothing new. One option per arm is chosen (joint.best_combination); pairs are
        checked with the timed arm-to-arm check. An arm left without a trip then decides
        alone around everything committed (it may wait). The planner is charged one plan's
        budget per arm.
        """
        settings = self.settings
        budget = settings.plan_budget
        latest = start + len(self.arms) * budget
        joining = {arm: None}  # arm -> its trip not started yet (None: free)
        for o in self.arms:
            if o == arm or self.vx(max(self.res[o].end, start)) >= self.x_end[o]:
                continue
            if o not in self.pulling:
                joining[o] = None  # free: deciding (or about to) anyway
                continue
            mine = [p for p in self.picks if p.arm == o]
            p = mine[-1] if mine else None
            if p is not None and p.t_depart > latest + 1e-9 and id(p) in self.planned_from:
                joining[o] = p  # planned, not started: may be planned again
        if len(joining) == 1:
            return False
        wall = time.perf_counter()
        decided = start + len(joining) * budget
        before = dict(self.res.timelines)

        # Take back the trips not started, keeping what comes before them.
        cut_at = {}
        for o, p in joining.items():
            if p is not None:
                cut_at[o] = max(self.planned_from[id(p)], decided)
                self.res.timelines[o] = self.res[o].until(cut_at[o])
                self.claims[p.apple].remove(p)
        withdrawn = dict(self.res.timelines)
        rest = {a: t for a, t in withdrawn.items() if a not in joining}

        options: dict[int, list[Option]] = {}
        base, failed = {}, {}
        for a, trip in joining.items():
            self.res.timelines.clear()
            self.res.timelines.update(rest)
            self.res.timelines[a] = withdrawn[a]
            plans, decision, out, _ = self._plan_options(a, decided, stop_early=False)
            base[a] = self.res[a]  # what its trips were planned from
            failed[a] = (decision, out)
            opts = [
                Option(a, base[a].extended(p.segments), p.apple, p.t_contact, plan=p)
                for p, _ in plans
            ]
            p = trip
            if p is not None:  # the trip it has, as it was
                opts.append(Option(a, before[a], p.apple, p.t_contact, keep=True))
                # Nothing new: standing where its trip was cut off, if that is clear.
                if self.res.clash(withdrawn[a], cut_at[a]) is None:
                    opts.append(Option(a, withdrawn[a]))
            else:
                opts.append(Option(a, withdrawn[a]))
            options[a] = opts
        self.res.timelines.clear()
        self.res.timelines.update(withdrawn)

        def clear(x: Option, y: Option) -> bool:
            # Commitments that stay as they are were checked when they were made (an early
            # way back only against the true clearance, so not again here).
            if x.timeline is before[x.arm] and y.timeline is before[y.arm]:
                return True
            return self.res.pair_clear(x.timeline, y.timeline, start)

        chosen = best_combination(options, clear)
        # What clashes between the arms cost here: the most trips if arms could not meet.
        free = best_combination(options, lambda x, y: True)
        lost = sum(o.trip for o in free.values()) - sum(o.trip for o in chosen.values())
        if lost > 0:
            self.counts['joint decisions where a clash cost a trip'] += 1
            self.counts['trips lost to clashes in joint decisions'] += lost
        end = self._job(arm, 'joint', start, wall, plans=len(joining))
        self.counts['joint decisions'] += 1

        # Commit the choice. Every arm's chosen future goes in place first, so that each
        # new trip is checked (again, on commit) against what the others will really do.
        for a, opt in chosen.items():
            p = joining[a]
            self.res.timelines[a] = opt.timeline
            if opt.keep:
                assert p is not None  # only an arm with a trip can keep it
                self.claims[p.apple].append(p)
            elif p is not None:
                p.outcome = 'cancelled'
                self.picks.remove(p)
                self.pulling.discard(a)
                self.counts['trips planned again jointly'] += 1
        for a, opt in sorted(chosen.items()):
            if opt.plan is not None:
                if base[a] is not withdrawn[a]:
                    self.counts['parking moves skipped'] += 1
                self.res.timelines[a] = base[a]
                self._count_waits(opt.plan)
                # Checked against the other arms' choices with the planning clearance,
                # stepping through time from `start`; this re-check steps from where the
                # arm's commitments end, so near the limit the two can disagree by the
                # MAX_DIP they each allow between samples (a sweep run crashed on this,
                # 2026-12-01). The pair check already guarantees the planning clearance
                # less MAX_DIP, which is more than the true clearance, so the re-check
                # uses the true one: it can never refuse what the pair check passed, and
                # still guarantees the true clearance.
                self.commit(a, opt.plan, strict=True)
        busy = sum(o.trip for o in chosen.values())
        self.counts[f'joint decisions with {busy} arms going'] += 1
        # Arms left without a trip decide alone, around everything committed now.
        for a, opt in sorted(chosen.items()):
            if opt.trip:
                continue
            plan, decision, out = self._decide(a, decided)
            if plan is not None:
                if self.res[a] is not withdrawn[a]:
                    self.counts['parking moves skipped'] += 1
                self._count_waits(plan)
                self.commit(a, plan)
                continue
            self.res.timelines[a] = withdrawn[a]
            if joining[a] is not None:  # its trip was taken back: park if it can
                timeline = self.res[a]
                move = park_move(self.kits[a], timeline.final_q, timeline.end, settings.trip)
                if move is not None and self.res.clash_of(a, [move]) is None:
                    self.res.commit(a, [move])
            if a == arm:
                self._no_trip(a, decision, out, withdrawn[a], end)
            else:
                self.request(end + settings.retry_after, a, 'trip')
        for a, p in joining.items():
            if p is not None and not chosen[a].keep:
                self.freed(a, end)
        return True

    def commit(self, arm: int, plan, strict: bool = False) -> None:
        """
        Commit a planned trip. The reservations check it once more (with the planning
        clearance, or the true one when `strict`) and refuse it if it clashes.
        """
        settings = self.settings
        planned_from = self.res[arm].end
        self.res.commit(arm, plan.segments, strict)
        self.pulling.add(arm)
        rng = np.random.default_rng([settings.seed, 0, plan.apple, arm])
        pull_time = float(rng.uniform(*settings.pull_time))
        t_contact = plan.t_contact
        if t_contact + pull_time <= plan.let_go_by:
            t_detach, outcome = t_contact + pull_time, 'picked'
        else:
            t_detach, outcome = max(plan.let_go_by, t_contact), 'let go'
        if t_detach > plan.t_reserved + 1e-9:
            raise RuntimeError('a pull outlasted its reservation')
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
            t_depart=plan.depart,
            t_planned=self.planner_free,  # every commit follows the job that planned it
            wait=plan.delay
            + sum(s.traj.duration for s in plan.segments if s.kind == 'wait at edge'),
        )
        self.picks.append(record)
        self.planned_from[id(record)] = planned_from
        self.claims.setdefault(plan.apple, []).append(record)
        self.request(t_detach, arm, 'exit', (record, plan))
        if self.blind:
            self.check_hits(arm, record, plan.depart)

    def pull_ended(self, arm: int, data, start: float) -> None:
        """
        The pull is over: leave early if possible, else keep the reserved way back;
        then plan the next trip.
        """
        record, plan = data
        if record.outcome in ('hit', 'dropped', 'stopped', 'cancelled'):
            return  # stopped (or called off) before the pull ended; see hit()
        settings = self.settings
        self.pulling.discard(arm)
        t_d = record.t_detach
        carrying = record.outcome == 'picked'
        pull = next(
            s
            for s in self.res[arm].segments
            if s.kind == 'pull' and s.traj.start <= t_d <= s.traj.end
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
                    t_leave=early,
                    carrying=True,
                    q_release=q_release,
                    timing=self.timing,
                    trip=settings.trip,
                    rng=self.plan_rng(),
                )
                if back is None:
                    continue
                held = Segment('hold', pull.traj.between(t_d, early), record.apple, True)
                if self.res.revise(arm, t_d, [held, *back]):
                    self.counts['early exits'] += 1
                    record.t_leave = early
                    break
            else:
                self.counts['early exits refused'] += 1
            end = self._job(arm, 'exit', start, wall)
        else:
            end = max(t_d, start)
        if record.t_leave is None:
            self._relabel(arm, record, carrying)
            record.t_leave = record.t_reserved
        release = next(
            s for s in self.res[arm].segments if s.kind == 'release' and s.traj.start >= t_d
        )
        record.t_release = release.traj.start if carrying else None
        if record.t_leave < record.t_reserved or not carrying:
            self.freed(arm, end)
        if self.blind:  # the way back may have changed: where does it meet a branch?
            self.check_hits(arm, record, t_d)
        self.request(end, arm, 'trip')

    # ---------------------------------------------------------------- obstacle blind

    def check_hits(self, arm: int, record: PickRecord, t_from: float) -> None:
        """
        Replay the arm's committed motion from t_from against the real row, touch only
        (what sets off a protective stop), and schedule the first touch as a hit. Hits
        scheduled before at or after t_from are void (the motion from there may have
        changed); earlier ones stand.
        """
        pending = self.pending_hits[arm]
        for token in [k for k, t in pending.items() if t >= t_from - 1e-12]:
            del pending[token]
        for seg in self.res[arm].segments:
            if seg.traj.end <= t_from or seg.kind.startswith('wait') or seg.kind == 'release':
                continue
            traj = seg.traj.after(t_from) if seg.traj.start < t_from else seg.traj
            t = first_collision(self.touch[arm], arm, traj, self.vx)
            if t is not None:
                self._hit_tokens += 1
                pending[self._hit_tokens] = t
                self.request(t, arm, 'hit', (record, self._hit_tokens, t))
                return

    def hit(self, arm: int, data) -> None:
        """
        The arm touched a branch: it stops, backs out the way it came at the same pace,
        and the pick fails (an apple it carried is lost). Touches while it backs out are
        not counted again.

        The other arms planned around where this one was going to be, not where it
        stopped. A trip of theirs that has not set off yet is called off and planned again
        (_call_off_unstarted). If motion under way would now come too close, that arm stops
        too, just before, and backs out the same way (its pick fails as well): what a
        cell's safety system would do.

        If retracing stays blocked (another arm waits, or stands stopped, where the trip
        passed), the arm plans a new way to its parking pose instead (_recover).
        """
        record, token, t_hit = data
        if self.pending_hits[arm].pop(token, None) is None:
            return  # the motion it was found in has changed since
        self.counts['hits'] += 1
        self._stop(arm, record, t_hit, 'hit')
        self._call_off_unstarted(arm, t_hit)
        for _ in range(4 * len(self.arms)):
            clash = self.res.clash(self.res[arm], t_hit, strict=True)
            if clash is None:
                break
            other = clash.other
            if self.res[arm].end <= clash.t:  # this arm, back already, waits in the way
                if not self.park_idle({arm}, t_hit):
                    break
                continue
            if self.res[other].end <= clash.t:  # the other arm waits in the way
                self.park_idle({other}, t_hit)
            else:  # the other arm is moving into it: it stops and backs out too
                t_stop = max(t_hit, clash.t - 2 * self.settings.delay_step)
                current = self._trip_at(other, t_stop)
                if current is not None:
                    self.counts['trips stopped for the other arm'] += 1
                    self._stop(other, current, t_stop, 'stopped')
            self._back_out(arm, record, t_hit, max_wait=self._others_busy(arm, t_hit))
        if self.res.clash(self.res[arm], t_hit, strict=True) is not None:
            if not self._recover(arm, t_hit):
                raise RuntimeError(f'arm {arm} cannot back out after touching a branch')
        self.counts['time lost to hits'] += self.res[arm].end - record.t_depart

    def _trip_at(self, arm: int, t: float) -> PickRecord | None:
        """
        The arm's trip under way at time t (set off, not yet back over the bin).
        """
        for p in reversed(self.picks):
            if p.arm == arm and p.t_depart <= t:
                end = p.t_release if p.t_release is not None else self.res[arm].end
                return p if t < end and p.outcome not in ('hit', 'dropped', 'stopped') else None
        return None

    def _call_off_unstarted(self, arm: int, t_hit: float) -> None:
        """
        Arm `arm` touched a branch at t_hit, and the cell knows at once. Every other
        arm's trip that is planned but has not set off is called off (its apple is open
        again) and the arm plans again, instead of setting off on a plan made around
        motion that will not happen (decided 2026-12-01).

        The arm stands where its trip was cut off if that is clear of the others (an end
        pose counts as standing there for good), or else parks. If neither is clear it
        keeps its trip, as before, and the loop in hit() stops it if it comes too close.
        """
        for o in self.arms:
            if o == arm or o not in self.pulling:
                continue
            mine = [p for p in self.picks if p.arm == o]
            p = mine[-1] if mine else None
            if p is None or p.t_depart <= t_hit + 1e-9 or id(p) not in self.planned_from:
                continue
            before = self.res[o]
            cut = max(self.planned_from[id(p)], t_hit)
            self.res.timelines[o] = before.until(cut)
            if self.res.clash(self.res[o], cut) is not None:
                timeline = self.res[o]
                move = park_move(self.kits[o], timeline.final_q, timeline.end, self.settings.trip)
                if move is None or self.res.clash_of(o, [move]) is not None:
                    self.res.timelines[o] = before  # nowhere safe to wait: keep the trip
                    self.counts["trips kept after the other arm's touch"] += 1
                    continue
                self.res.commit(o, [move])
            p.outcome = 'cancelled'
            self.picks.remove(p)
            self.claims[p.apple].remove(p)
            self.pulling.discard(o)
            for token in [k for k, t in self.pending_hits[o].items() if t >= cut - 1e-12]:
                del self.pending_hits[o][token]  # hits found on the trip called off
            self.counts["trips called off after the other arm's touch"] += 1
            self.freed(o, t_hit)
            self.request(t_hit, o, 'trip')

    def _stop(self, arm: int, record: PickRecord, t_stop: float, why: str) -> None:
        """
        Stop the arm at t_stop: the trip fails, and it backs out the way it came.
        """
        carrying = record.outcome == 'picked' and t_stop >= record.t_detach
        record.outcome = 'dropped' if carrying else why
        record.t_hit, record.t_leave, record.t_release = t_stop, t_stop, None
        record.stop_cause = {'hit': 'touch', 'stopped': 'other arm'}[why]
        self.pulling.discard(arm)
        for token in [k for k, t in self.pending_hits[arm].items() if t >= t_stop - 1e-12]:
            del self.pending_hits[arm][token]  # any hit found further along is void now
        # A trip already committed to start later (planned during this one's way back) is
        # called off: the arm is backing out. Its apple is open again.
        for later in [p for p in self.picks if p.arm == arm and p is not record]:
            if later.t_depart >= t_stop - 1e-9 and later.outcome in ('picked', 'let go'):
                later.outcome = 'cancelled'
                self.picks.remove(later)
                self.claims[later.apple].remove(later)
                self.counts['trips called off'] += 1
        self._back_out(arm, record, t_stop, max_wait=self._others_busy(arm, t_stop))
        self.freed(arm, t_stop)
        self.request(t_stop, arm, 'trip')

    def _others_busy(self, arm: int, t: float) -> float:
        """
        How long after t the other arms' commitments run, plus a second: waiting that
        long, an arm only meets them where they wait.
        """
        ends = [self.res[o].end for o in self.arms if o != arm]
        return max(ends + [t]) - t + 1.0

    def _back_out(self, arm: int, record: PickRecord, t_stop: float, max_wait: float) -> None:
        """
        From t_stop, retrace the trip in reverse to where it started, at the same pace,
        after the shortest wait (in delay steps, up to max_wait) that keeps it clear of the
        other arms. If none does, it backs out after max_wait anyway: then the arm in its
        way is made to stop (see hit).
        """
        timeline = self.res[arm].until(t_stop)
        ts, qs = self.res[arm].arrays()
        keep = (ts >= record.t_depart) & (ts < t_stop - 1e-9)
        path_t = np.append(ts[keep], t_stop)
        path_q = np.vstack([qs[keep], self.res[arm].q(t_stop)])
        back_t = t_stop + (t_stop - path_t[::-1])
        q_stop = path_q[-1]
        steps = int(round(max_wait / self.settings.delay_step))
        for k in range(steps + 1):
            wait = k * self.settings.delay_step
            segments = []
            if wait > 0:
                hold = JointTrajectory.hold(q_stop, t_stop, t_stop + wait)
                segments.append(Segment('stopped', hold))
            segments.append(Segment('back out', JointTrajectory(back_t + wait, path_q[::-1])))
            candidate = timeline.extended(segments)
            if self.res.clash(candidate, t_stop, strict=True) is None:
                break
        self.res.timelines[arm] = candidate

    def _recover(self, arm: int, t_stop: float) -> bool:
        """
        Retracing the trip stays blocked after a touch: another arm waits, or stands
        stopped after a touch of its own, where the trip passed (found in the sweep,
        2026-12-02: two of 95 runs stopped here). The arm plans a new way from where it
        stopped to a parking pose instead, in the vehicle frame like everything obstacle
        blind plans, and sets off at the earliest delay step at which it stays clear of the
        other arms (true clearance). As for backing out, touches on the way are not counted.
        Only reached where the run used to stop with an error, so no finished run changes.
        """
        kit = self.kits[arm]
        timeline = self.res[arm].until(t_stop)
        q_stop = timeline.final_q
        goals = [nearest_copy(kit.q_park, q_stop)]
        goals += [nearest_copy(q, q_stop) for q in kit.parks.values()]
        steps = int(round(self._others_busy(arm, t_stop) / self.settings.delay_step))
        for goal in goals:
            for _ in range(self.settings.trip.attempts):
                traj = kit.planner.plan(q_stop, goal, 0.0, self.plan_rng())
                if traj is None:
                    continue
                for k in range(steps + 1):
                    wait = k * self.settings.delay_step
                    segments = []
                    if wait > 0:
                        hold = JointTrajectory.hold(q_stop, t_stop, t_stop + wait)
                        segments.append(Segment('stopped', hold))
                    segments.append(Segment('recover', traj.shifted(t_stop + wait)))
                    candidate = timeline.extended(segments)
                    if self.res.clash(candidate, t_stop, strict=True) is None:
                        self.res.timelines[arm] = candidate
                        self.counts['new ways back after a touch'] += 1
                        return True
        return False

    @staticmethod
    def _release_options(kit: ArmKit, branch: int):
        preferred = kit.releases.get(branch)
        if preferred is None or preferred is kit.q_default:
            return [kit.q_default]
        return [preferred, kit.q_default]

    def _relabel(self, arm: int, record: PickRecord, carrying: bool) -> None:
        """
        Keep the reserved way back; record that the apple came off at t_detach (or did
        not come off at all).
        """
        t_d = record.t_detach
        future = []
        for s in self.res[arm].segments:
            if s.traj.end <= t_d + 1e-12:
                continue
            traj = s.traj.after(t_d) if s.traj.start < t_d else s.traj
            if s.kind == 'pull':
                future.append(Segment('hold', traj, s.apple, carrying))
            elif s.kind in ('retreat', 'transit back'):
                future.append(Segment(s.kind, traj, s.apple, carrying))
            else:
                future.append(Segment(s.kind, traj, s.apple, s.carrying))
        # The motion is exactly the committed one, and the apple at the cup is the same
        # or gone: nothing can come closer to another arm than before, so this changes
        # the record without a new check (one could only disagree with the first by its
        # sampling, within MAX_DIP).
        before = self.res[arm]
        after = before.until(t_d).extended(future)
        for t in np.linspace(t_d, before.end, 25):
            if np.max(np.abs(after.q(t) - before.q(t))) > 1e-9 or (
                after.carried(t) not in (None, before.carried(t))
            ):
                raise RuntimeError('relabelling changed the committed motion')
        self.res.timelines[arm] = after

    def park_idle(self, arms: set[int], t: float) -> bool:
        """
        Send arms whose waiting pose blocks another arm to their parking poses.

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
            if traj is None or first_collision(self.row_strict[b], b, traj, self.vx) is not None:
                continue
            segments = [Segment('park', traj)]
            if t_start > timeline.end + 1e-9:
                hold = JointTrajectory.hold(timeline.final_q, timeline.end, t_start)
                segments.insert(0, Segment('wait', hold))
            if self.res.clash_of(b, segments) is None:
                self.res.commit(b, segments)
                self.freed(b, t)
                self.counts['parks'] += 1
                moved = True
        return moved


def run_harvest(
    scene: Scene,
    windows: RowWindows,
    settings: RunSettings = RunSettings(),
    arms=None,
) -> RunResult:
    """
    Harvest the scene's row with the given arms (default: all in the scene).
    """
    arms = tuple(scene.arms if arms is None else arms)
    return _Harvest(scene, windows, settings, arms).run()


def run_single_arm(
    scene: Scene, windows: RowWindows, arm: int = 0, settings: RunSettings = RunSettings()
) -> RunResult:
    """
    Harvest the scene's row with one arm.
    """
    return run_harvest(scene, windows, settings, arms=[arm])
