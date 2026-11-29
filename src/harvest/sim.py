"""Kinematic playback of one arm harvesting a row while the vehicle drives on.

The vehicle drives at a constant speed. The arm repeats: choose an apple (the scheduler),
travel to it, land the cup, pull for a random time (0.5-2 s, unknown until it ends), back
off, travel to the bin and release. Everything is kinematic: the arm follows its planned
motion exactly and the apple sticks to the cup from the moment it comes off.

Timing rules (docs/plan.md):
- Planning takes a fixed budget of simulation time. The next trip is planned while the
  arm returns to the bin, so planning only delays the arm when the return is shorter than
  the budget (and at the very start). The real planning time is recorded as well.
- The scheduler assumes a pull lasts `assumed_pull` seconds when it decides whether a pull
  fits in a window. The arm must be able to back off (even at its slowest retreat) before
  the window closes, so a pull still going at that point makes the arm let go: the apple
  is missed.
- An apple is only considered once the camera has seen it, `lookahead` metres of travel
  before its first window opens.

Every random draw comes from generators derived from `seed`.
"""

from __future__ import annotations

import bisect
import time
from dataclasses import dataclass, field

import numpy as np

from harvest.collision import CollisionChecker, release_configuration, release_configurations
from harvest.planners.soonest_closing import Travel, rank_candidates
from harvest.scene import Scene
from harvest.trips import (
    JointTrajectory,
    Segment,
    TransitPlanner,
    TripSettings,
    hold_on_apple,
    plan_outbound,
    plan_return,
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
    seed: int = 0
    trip: TripSettings = TripSettings()


@dataclass
class PickRecord:
    apple: int
    direction: int
    branch: int
    t_contact: float
    t_detach: float
    pull_time: float  # the drawn time the apple needed
    outcome: str  # "picked" or "let go"
    t_release: float | None = None


@dataclass
class RunResult:
    scene: Scene
    arm: int
    settings: RunSettings
    x0: float  # vehicle position at t = 0
    segments: list[Segment]
    picks: list[PickRecord]
    reachable: set[int]  # apples with a window for this arm
    plan_seconds: list[float] = field(default_factory=list)  # real time per planning step

    # ---- state over time

    @property
    def end_time(self) -> float:
        return self.segments[-1].traj.end

    def vehicle_x(self, t: float) -> float:
        return self.x0 + self.settings.speed * t

    def segment_at(self, t: float) -> Segment:
        starts = [seg.traj.start for seg in self.segments]
        k = max(0, bisect.bisect_right(starts, t) - 1)
        return self.segments[k]

    def arm_q(self, t: float) -> np.ndarray:
        return self.segment_at(t).traj(t)

    def cup_pose(self, t: float) -> np.ndarray:
        q = self.arm_q(t)
        return self.scene.mount_pose(self.arm, self.vehicle_x(t)) @ self.scene.kinematics.fk(q)

    def apple_positions(self, t: float) -> np.ndarray:
        """Where every apple is at time t: on the tree, on the cup, or in the bin."""
        row = self.scene.row
        out = row.apples.copy()
        layout = self.scene.layout
        for k, p in enumerate(self.picks):
            if p.outcome != "picked" or t < p.t_detach:
                continue
            if p.t_release is None or t < p.t_release:
                cup = self.cup_pose(t)
                out[p.apple] = cup[:3, 3] + row.apple_radii[p.apple] * cup[:3, 2]
            else:  # lying in the bin, which moves with the vehicle
                # Where it lands, below the arm's drop spot, on the arm's share of the bin.
                bx, by, bz = layout.bin_size
                share = bx / layout.n_arms
                rng = np.random.default_rng([self.settings.seed, p.apple])
                spot = rng.uniform(
                    [-share / 2 + 0.06, -by / 2 + 0.06], [share / 2 - 0.06, by / 2 - 0.06]
                )
                drop = layout.drop_point(self.arm)
                floor = layout.bin_center[2] - bz + 0.01 + row.apple_radii[p.apple]
                out[p.apple] = [
                    drop[0] + spot[0] + self.vehicle_x(t),
                    drop[1] + spot[1],
                    floor + 0.02 * (k % 3),
                ]
        return out

    # ---- summary

    def summary(self) -> dict:
        picked = [p for p in self.picks if p.outcome == "picked"]
        waits = sum(s.traj.duration for s in self.segments if s.kind in ("wait", "plan"))
        return {
            "speed": self.settings.speed,
            "apples": self.scene.row.n_apples,
            "reachable": len(self.reachable),
            "picked": len(picked),
            "let go": sum(p.outcome == "let go" for p in self.picks),
            "never tried": len(self.reachable - {p.apple for p in self.picks}),
            "picked share of reachable": len(picked) / max(1, len(self.reachable)),
            "duration": self.end_time,
            "idle share": waits / max(self.end_time, 1e-9),
            "max planning seconds": max(self.plan_seconds, default=0.0),
            "plans over budget": sum(s > self.settings.plan_budget for s in self.plan_seconds),
        }


def run_single_arm(
    scene: Scene,
    windows: RowWindows,
    arm: int = 0,
    settings: RunSettings = RunSettings(),
) -> RunResult:
    """Harvest the scene's row with one arm."""
    v = settings.speed
    trip = settings.trip
    standoff = windows.settings.standoff
    own = [w for w in windows.aware if w.arm == arm]
    if not own:
        raise ValueError(f"arm {arm} has no pick windows in this row")
    x0 = min(w.start for w in own) - settings.lead
    x_end = max(w.end for w in own)

    def vx(t):
        return x0 + v * t

    def t_at(x):
        return (x - x0) / v

    planner = TransitPlanner(scene, arm, trip.limits, trip.max_iterations)
    row_checker = CollisionChecker(scene, arms=[arm])  # planning clearance
    # The way back must not be refused for a hair's breadth: it needs only the true
    # clearance (the approach kept the planning clearance, so there is room to spare).
    strict_checker = CollisionChecker(scene, arms=[arm], strict=True)
    alone = CollisionChecker(scene, arms=[arm])
    q_default = release_configuration(alone, arm)
    releases = release_configurations(alone, arm)  # by branch
    preferred = frozenset(releases)
    q_now = q_default
    pull_rng = np.random.default_rng([settings.seed, 0])
    plan_count = 0

    def plan_rng():
        nonlocal plan_count
        plan_count += 1
        return np.random.default_rng([settings.seed, 1, plan_count])

    result = RunResult(
        scene=scene,
        arm=arm,
        settings=settings,
        x0=x0,
        segments=[Segment("plan", JointTrajectory.hold(q_now, 0.0, settings.plan_budget))],
        picks=[],
        reachable={w.apple for w in own},
    )
    done: set[int] = set()
    t = settings.plan_budget  # the first plan cannot overlap anything
    # The arm must be able to back off before its window closes, even at its slowest.
    retreat_reserve = trip.retreat_time * max(trip.slow_downs) + trip.sync_time
    travel = Travel(
        reach=v * settings.reach_estimate,
        approach=v * trip.approach_time + 0.005,
        hold=v * (settings.assumed_pull + retreat_reserve) + settings.window_margin,
        slack=v * settings.ready_slack,
        reconfigure=v * settings.reconfigure_penalty,
    )

    while vx(t) < x_end:
        wall = time.perf_counter()
        outbound = None
        for cand in rank_candidates(
            windows, arm, done, vx(t), travel, settings.lookahead, preferred_branches=preferred
        ):
            w = cand.window
            outbound = plan_outbound(
                scene,
                planner,
                row_checker,
                cand.apple,
                w.direction,
                w.branch,
                q_now,
                t,
                t_at(cand.earliest_contact_x),
                vx,
                v,
                standoff,
                trip,
                plan_rng(),
            )
            if outbound is not None and vx(outbound.t_contact) <= cand.deadline_x:
                apple, window = cand.apple, w
                break
            outbound = None
        result.plan_seconds.append(time.perf_counter() - wall)

        if outbound is None:  # nothing to pick yet: wait for the next window to open
            upcoming = [
                t_at(w.start) for w in own if w.apple not in done and t_at(w.start) > t + 1e-6
            ]
            t_next = min([t + 0.5] + upcoming)
            result.segments.append(Segment("wait", JointTrajectory.hold(q_now, t, t_next)))
            t = t_next
            continue

        done.add(apple)
        if outbound.wait is not None:
            result.segments.append(Segment("wait", outbound.wait))
        result.segments.append(Segment("transit out", outbound.transit, apple))
        result.segments.append(Segment("approach", outbound.approach, apple))

        # The pull: its length is only known when the apple comes off.
        pull_time = float(pull_rng.uniform(*settings.pull_time))
        t_contact = outbound.t_contact
        let_go_by = t_at(window.end - settings.window_margin) - retreat_reserve
        if t_contact + pull_time <= let_go_by:
            t_detach, outcome = t_contact + pull_time, "picked"
        else:
            t_detach, outcome = max(let_go_by, t_contact), "let go"
        pull = hold_on_apple(
            scene,
            arm,
            apple,
            window.direction,
            window.branch,
            outbound.approach.q[-1],
            t_contact,
            t_detach,
            vx,
            standoff,
            trip.limits,
        )
        if pull is None:
            raise RuntimeError(f"apple {apple}: the cup could not stay on it inside its window")
        result.segments.append(Segment("pull", pull, apple))
        record = PickRecord(
            apple,
            window.direction,
            window.branch,
            t_contact,
            t_detach,
            pull_time,
            outcome,
        )
        result.picks.append(record)

        wall = time.perf_counter()
        q_release = releases.get(window.branch, q_default)
        back = plan_return(
            scene,
            planner,
            strict_checker,
            apple,
            window.direction,
            window.branch,
            pull.q[-1],
            t_detach,
            outcome == "picked",
            q_release,
            vx,
            v,
            standoff,
            trip,
            plan_rng(),
        )
        result.plan_seconds.append(time.perf_counter() - wall)
        if back is None:
            raise RuntimeError(f"apple {apple}: no safe way back to the bin")
        carrying = outcome == "picked"
        result.segments.append(Segment("retreat", back.retreat, apple, carrying))
        result.segments.append(Segment("transit back", back.transit, apple, carrying))
        t = back.transit.end
        record.t_release = t if carrying else None
        result.segments.append(
            Segment("release", JointTrajectory.hold(q_release, t, t + settings.release_time), apple)
        )
        q_now = q_release
        t += settings.release_time
        # The next plan was made during the return; it only delays the arm if the return
        # was shorter than the planning budget.
        returning = back.retreat.duration + back.transit.duration + settings.release_time
        if returning < settings.plan_budget:
            extra = settings.plan_budget - returning
            result.segments.append(Segment("plan", JointTrajectory.hold(q_now, t, t + extra)))
            t += extra

    return result
