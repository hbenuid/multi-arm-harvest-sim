"""
Arms that share space: arm-to-arm checks on timed motions, and commitments.

Each arm's committed motion is a Timeline, consecutive segments in absolute time. The rules
(docs/plan.md, decided 2026-11-29):

- First to plan keeps it. A plan is committed only if it stays clear of every other arm's
  commitments (Reservations.commit), and nothing ever changes another arm's commitments.
  An arm may change its own future (Reservations.revise, for example to leave early after
  a short pull), again only if the new version is clear of every other arm.
- After its last segment an arm holds still, so a timeline always says where the arm is.
  Plans therefore end where the arm can wait: over its share of the bin, or parked.
- A pull's length is unknown until it ends, so a commitment reserves the longest pull
  (reserved_pull_end).

Timed checks (first_clash) step by conservative advancement. At each check the exact gap
between the two arms is known (collision.ArmGapChecker), and collision.lever_bounds caps
how far any point of either arm can move for a given joint motion, so the next check comes
just before the arms could have closed the spare gap. Far apart, the steps are long; close
together, they are short. Between checks the gap can dip below the clearance by at most
MAX_DIP, which is less than the planning buffer, so a plan checked with the planning
clearance keeps the true clearance all the way.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from harvest.collision import ArmGapChecker
from harvest.trips import JointTrajectory, Segment

MAX_DIP = 0.002  # m; below HarvesterLayout.planning_buffer (3 mm)
TIME_TOLERANCE = 1e-9  # s; consecutive segments must meet this closely
JOINT_TOLERANCE = 1e-6  # rad


class Timeline:
    """
    One arm's committed motion over absolute time.

    It starts at time t0 holding q0 and continues with consecutive segments, each starting
    where and when the previous one ended. Before t0 and after the last segment the arm
    holds still.
    """

    def __init__(self, arm: int, q0, t0: float = 0.0, segments: Iterable[Segment] = ()):
        self.arm = arm
        self.q0 = np.array(q0, dtype=float)
        self.t0 = float(t0)
        self.segments: list[Segment] = []
        self._arrays: tuple[np.ndarray, np.ndarray] | None = None
        for seg in segments:
            self.append(seg)

    # ---------------------------------------------------------------- building

    @property
    def end(self) -> float:
        """
        When the last committed segment ends, or t0 if there is none.
        """
        return self.segments[-1].traj.end if self.segments else self.t0

    @property
    def final_q(self) -> np.ndarray:
        """
        The joint angles at the end of the timeline.
        """
        return self.segments[-1].traj.q[-1] if self.segments else self.q0

    def append(self, seg: Segment) -> None:
        """
        Add a segment that starts where the timeline ends.
        """
        if abs(seg.traj.start - self.end) > TIME_TOLERANCE:
            raise ValueError(
                f'arm {self.arm}: a {seg.kind} segment starts at {seg.traj.start}, '
                f'but the timeline ends at {self.end}'
            )
        if np.max(np.abs(seg.traj.q[0] - self.final_q)) > JOINT_TOLERANCE:
            raise ValueError(
                f'arm {self.arm}: a {seg.kind} segment does not start where the arm is'
            )
        self.segments.append(seg)
        self._arrays = None

    def extended(self, segments: Iterable[Segment]) -> Timeline:
        """
        A copy with more segments at the end.
        """
        return Timeline(self.arm, self.q0, self.t0, [*self.segments, *segments])

    def until(self, t: float) -> Timeline:
        """
        The motion up to time t: later segments dropped, the one under way cut at t.
        """
        kept = []
        for seg in self.segments:
            if seg.traj.end <= t + TIME_TOLERANCE:
                kept.append(seg)
            elif seg.traj.start < t:
                kept.append(Segment(seg.kind, seg.traj.until(t), seg.apple, seg.carrying))
                break
            else:
                break
        return Timeline(self.arm, self.q0, self.t0, kept)

    # ---------------------------------------------------------------- queries

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """
        All samples as (times, joint angles), linear in between; held at both ends.
        """
        if self._arrays is None:
            ts, qs = [np.array([self.t0])], [self.q0[None, :]]
            for seg in self.segments:
                keep = seg.traj.t > ts[-1][-1] + TIME_TOLERANCE  # drop the shared joint
                ts.append(seg.traj.t[keep])
                qs.append(seg.traj.q[keep])
            self._arrays = (np.concatenate(ts), np.vstack(qs))
        return self._arrays

    def q(self, t: float) -> np.ndarray:
        """
        The joint angles at time t, held before the start and after the end.
        """
        ts, qs = self.arrays()
        if t <= ts[0]:
            return qs[0].copy()
        if t >= ts[-1]:
            return qs[-1].copy()
        k = int(np.searchsorted(ts, t, side='right'))  # ts[k-1] <= t < ts[k]
        s = (t - ts[k - 1]) / (ts[k] - ts[k - 1])
        return qs[k - 1] + s * (qs[k] - qs[k - 1])

    def segment_at(self, t: float) -> Segment | None:
        """
        The segment under way at t (the later one at a junction), None outside them.
        """
        if not self.segments or t < self.segments[0].traj.start or t > self.end:
            return None
        for seg in reversed(self.segments):
            if seg.traj.start <= t:
                return seg
        return None

    def carried(self, t: float) -> int | None:
        """
        The apple at the cup at time t (being pulled or carried), or None. After the
        end, as at the end. Another arm keeps the clearance from it.
        """
        seg = self.segment_at(min(t, self.end))
        return seg.on_cup if seg is not None else None

    def carry_changes(self) -> list[float]:
        """
        Times at which the apple at the cup changes (landing on it, releasing it).
        """
        return [
            b.traj.start
            for a, b in zip(self.segments, self.segments[1:], strict=False)
            if a.on_cup != b.on_cup
        ]


def _travel(timeline: Timeline, levers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    (times, W): W bounds how far any point of the arm has moved since the start.

    W grows by sum_j lever_j * |dq_j| over each piece; the motion is linear between
    samples, so W is too.
    """
    ts, qs = timeline.arrays()
    steps = np.abs(np.diff(qs, axis=0)) @ levers
    return ts, np.concatenate([[0.0], np.cumsum(steps)])


def _scan(checker: ArmGapChecker, a: Timeline, b: Timeline, t0: float, t1: float, *, visit) -> None:
    """
    Step through [t0, t1] by conservative advancement.

    At each check, visit(t, gap) returns how far (m) the arms may close in on each other
    before the next check, or None to stop. Every time a piece of the timelines changes
    what is at the cup, that time is checked under both states.
    """
    if a.arm == b.arm:
        raise ValueError('compare two different arms')
    radii = checker.apple_radii  # the checker measures on a scene without the row

    # Combined bound on how far the two arms can close in on each other, as a function of
    # time. Both are linear between their own samples, so the sum is linear between the
    # merged sample times.
    ta, wa = _travel(a, checker.levers[a.arm])
    tb, wb = _travel(b, checker.levers[b.arm])
    switches = [t for t in a.carry_changes() + b.carry_changes() if t0 < t < t1]
    times = np.unique(np.concatenate([[t0, t1], ta, tb, switches]))
    times = times[(times >= t0) & (times <= t1)]
    w = np.interp(times, ta, wa) + np.interp(times, tb, wb)

    def advance(t: float, budget: float, limit: float) -> float:
        target = float(np.interp(t, times, w)) + budget
        k = int(np.searchsorted(w, target, side='left'))
        if k >= len(w):
            return limit
        # w[k-1] < target <= w[k], so this piece moves.
        s = (target - w[k - 1]) / (w[k] - w[k - 1])
        return min(limit, float(times[k - 1] + s * (times[k] - times[k - 1])))

    def radius(apple):
        if apple is None:
            return None
        assert radii is not None  # an apple is carried only in a scene with a row
        return float(radii[apple])

    breaks = [t0, *sorted(set(switches)), t1]
    try:
        for s0, s1 in zip(breaks, breaks[1:], strict=False):
            mid = 0.5 * (s0 + s1)  # what each arm carries over this piece
            checker.set_carrying(a.arm, radius(a.carried(mid)))
            checker.set_carrying(b.arm, radius(b.carried(mid)))
            t = s0
            while True:
                budget = visit(t, checker.gap({a.arm: a.q(t), b.arm: b.q(t)}))
                if budget is None:
                    return
                if t >= s1:
                    break
                t = advance(t, budget, s1)
    finally:
        checker.set_carrying(a.arm, None)
        checker.set_carrying(b.arm, None)


def first_clash(
    checker: ArmGapChecker,
    a: Timeline,
    b: Timeline,
    t0: float,
    *,
    t1: float | None = None,
    max_dip: float = MAX_DIP,
) -> float | None:
    """
    The first time in [t0, t1] at which arms a and b are closer than the clearance.

    t1 defaults to the later of the two ends: after it neither arm moves again. Returns
    None if the arms stay clear. Either way, before the time returned (or anywhere, for
    None) the gap never dips below the clearance by more than max_dip. Apples at the cup
    (being pulled or carried) count at their true size.
    """
    end = max(a.end, b.end, t0) if t1 is None else max(t1, t0)
    found = []

    def visit(t, gap):
        if gap < checker.clearance:
            found.append(t)
            return None
        return gap - checker.clearance + max_dip

    _scan(checker, a, b, t0, end, visit=visit)
    return float(found[0]) if found else None


def closest_approach(
    checker: ArmGapChecker,
    a: Timeline,
    b: Timeline,
    t0: float,
    *,
    t1: float | None = None,
    tolerance: float = 0.001,
) -> tuple[float, float]:
    """
    (gap, time): the smallest gap between arms a and b over [t0, t1], and when.

    The true smallest gap is at most `tolerance` below the one returned.
    """
    end = max(a.end, b.end, t0) if t1 is None else max(t1, t0)
    best = [np.inf, t0]

    def visit(t, gap):
        if gap < best[0]:
            best[:] = [gap, t]
        return gap - best[0] + tolerance

    _scan(checker, a, b, t0, end, visit=visit)
    return float(best[0]), float(best[1])


def reserved_pull_end(t_contact: float, let_go_by: float, longest_pull: float) -> float:
    """
    Until when a commitment reserves a pull: the longest possible pull, cut short where
    the arm must let go anyway. Never before contact.
    """
    return max(t_contact, min(t_contact + longest_pull, let_go_by))


# ------------------------------------------------------------------ commitments


class ConflictError(RuntimeError):
    """
    A plan that would come too close to another arm's commitments was committed.
    """


@dataclass(frozen=True)
class Clash:
    """
    Where a candidate timeline first comes too close to another arm.
    """

    other: int  # the arm it would come too close to
    t: float  # the first time it would


class Reservations:
    """
    Every arm's committed motion. The first to plan keeps it (see the module docstring).

    Plans are checked with the planning clearance by default; `strict` uses the true
    clearance (for the way back from an apple, as for the row).
    """

    def __init__(self, scene, timelines: Mapping[int, Timeline], max_dip: float = MAX_DIP):
        self.scene = scene
        self.timelines: dict[int, Timeline] = dict(timelines)
        for arm, timeline in self.timelines.items():
            if timeline.arm != arm:
                raise ValueError(f'timeline for arm {timeline.arm} filed under arm {arm}')
        arms = list(self.timelines)
        self._checkers = {
            strict: ArmGapChecker(scene, strict=strict, arms=arms) for strict in (False, True)
        }
        self._steer = ArmGapChecker(scene, arms=arms)  # for keep_clear_of only
        self.max_dip = max_dip

    def __getitem__(self, arm: int) -> Timeline:
        return self.timelines[arm]

    def clash(self, candidate: Timeline, t_from: float, strict: bool = False) -> Clash | None:
        """
        Where a candidate timeline for one arm would first come too close to another
        arm's commitments, checked from t_from on; None if it stays clear.
        """
        checker = self._checkers[strict]
        first = None
        for arm, other in self.timelines.items():
            if arm == candidate.arm:
                continue
            t = first_clash(checker, candidate, other, t_from, max_dip=self.max_dip)
            if t is not None and (first is None or t < first.t):
                first = Clash(arm, t)
        return first

    def pair_clear(self, a: Timeline, b: Timeline, t_from: float) -> bool:
        """
        Whether two arms' timelines (not necessarily committed) stay the planning
        clearance apart from t_from on.
        """
        return first_clash(self._checkers[False], a, b, t_from, max_dip=self.max_dip) is None

    def clash_of(self, arm: int, segments: Iterable[Segment], strict: bool = False):
        """
        Where a plan appended to the arm's commitments would first clash, or None.
        """
        current = self.timelines[arm]
        return self.clash(current.extended(segments), current.end, strict)

    def keep_clear_of(
        self,
        arm: int,
        windows: Iterable[tuple[int, float, float]],
        margin: float = 0.02,
        step: float = 0.1,
    ):
        """
        A test for planning a detour: q -> whether the arm at q stays `margin` beyond
        the planning clearance from where each other arm is during its time window
        (other, t0, t1), sampled every `step` seconds.

        It only steers a path away from where a neighbour will be around the time the
        arm passes; it is not a safety check (the timed check of the finished plan is).
        """
        samples = []
        for other, t0, t1 in windows:
            timeline = self.timelines[other]
            for t in np.append(np.arange(t0, t1, step), t1):
                samples.append((other, timeline.q(t)))
        checker = self._steer
        for a in checker.arms:
            checker.set_carrying(a, None)
        return checker.clear_of(arm, samples, checker.clearance + margin)

    def commit(self, arm: int, segments: Iterable[Segment], strict: bool = False) -> None:
        """
        Append a plan to the arm's commitments.

        Raises ConflictError if it would come too close to another arm: callers check with
        clash_of first, and this check makes sure a clash can never slip through.
        """
        segments = list(segments)
        current = self.timelines[arm]
        candidate = current.extended(segments)
        found = self.clash(candidate, current.end, strict)
        if found is not None:
            raise ConflictError(
                f"arm {arm}'s plan comes too close to arm {found.other} at t = {found.t:.3f} s"
            )
        self.timelines[arm] = candidate

    def revise(
        self, arm: int, t_from: float, segments: Iterable[Segment], strict: bool = True
    ) -> bool:
        """
        Replace the arm's own commitments after t_from with new segments.

        Done only if the new version stays clear of every other arm; returns whether it
        was. Motion before t_from never changes.
        """
        candidate = self.timelines[arm].until(t_from).extended(segments)
        if self.clash(candidate, t_from, strict) is not None:
            return False
        self.timelines[arm] = candidate
        return True


def hold(kind: str, q, t0: float, t1: float, *, apple: int | None = None, carrying: bool = False):
    """
    A segment holding still from t0 to t1.
    """
    return Segment(kind, JointTrajectory.hold(q, t0, t1), apple, carrying)
