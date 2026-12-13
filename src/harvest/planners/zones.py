"""
Where the arms' reach overlaps, and the zone baselines built on it.

Reach. Without branches, each arm can pick an apple while the apple is within a stretch of
the row around the arm: in the vehicle frame, a range of apple positions along x, which
depends on the apple's height. The *shared strip* is where two neighbouring arms' ranges
overlap (widest over the fruit band): the stretch of wall both arms can reach. These are
properties of the machine, computed once per layout from pick windows on a branch-free
test row.

The baselines (docs/plan.md, decided 2026-11-29):
- fixed zones   each arm picks only on its side of the midpoint between the arms: its
                pick windows are cut where the apple crosses the midpoint. Apples the
                front arm misses pass to the rear arm. The arm-to-arm check still runs.
- interlock     an arm whose cup is in the shared strip holds the strip's lock, from
                `lock_pad` before its cup enters until `lock_pad` after it leaves. A trip
                that would need the strip while another arm holds it is not planned: the
                arm picks something else.
- wait outside  (Lu 2026) the arm sets off anyway, waits at its edge of the strip (back
                from the wall, out of the branches' reach) until the lock is free, then
                goes in.
The cup counts as in the strip when it is within the strip along the row and closer to
the wall than an idle arm may come (collision.idle_limit_y): so the bin, behind the arms,
is never part of it.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field

import numpy as np

from harvest.collision import CollisionChecker, idle_limit_y, safe_ik, wall_side_extent
from harvest.kinematics import pick_pose
from harvest.orchard import Row, RowConfig
from harvest.scene import HarvesterLayout, Scene, build_scene
from harvest.trips import Segment
from harvest.windows import RowWindows, Window, compute_windows, merge_intervals

FRUIT_HEIGHTS = tuple(np.round(np.linspace(0.9, 2.1, 7), 3))  # across the fruit band
APPLE_DEPTH = -0.05  # apple centres lie 0-10 cm in front of the wall plane
# How the arms share the wall. "obstacle blind" is ours, planned as if there were no
# branches (sim.py runs it).
METHODS = (
    'take turns',
    'joint schedule',
    'fixed zones',
    'interlock',
    'wait outside',
    'obstacle blind',
    'check each trip',
)


@dataclass(frozen=True)
class Reach:
    """
    For each arm and fruit height, the apple positions it can pick: (lo, hi) along x in
    the vehicle frame, without branches.
    """

    heights: tuple[float, ...]
    ranges: dict[int, tuple[tuple[float, float], ...]]  # arm -> one range per height

    def strip(self, a: int = 0, b: int = 1) -> tuple[float, float]:
        """
        Where arms a and b both reach, widest over the fruit band.
        """
        overlaps = [
            (max(ra[0], rb[0]), min(ra[1], rb[1]))
            for ra, rb in zip(self.ranges[a], self.ranges[b], strict=True)
        ]
        overlaps = [o for o in overlaps if o[0] < o[1]]
        if not overlaps:
            raise ValueError(f'arms {a} and {b} do not share any stretch of wall')
        return min(o[0] for o in overlaps), max(o[1] for o in overlaps)

    def covered_interval(self) -> tuple[float, float]:
        """
        Apple positions (vehicle frame) some arm reaches at every fruit height: the
        stretch a parked vehicle covers for certain.
        """
        lo, hi = -np.inf, np.inf
        for k in range(len(self.heights)):
            merged = merge_intervals(r[k] for r in self.ranges.values())
            a, b = max(merged, key=lambda ab: ab[1] - ab[0])
            lo, hi = max(lo, a), min(hi, b)
        return lo, hi

    def covered(self) -> float:
        """
        The shortest stretch of wall all arms together reach at any one fruit height.
        """
        lengths = []
        for k in range(len(self.heights)):
            merged = merge_intervals(r[k] for r in self.ranges.values())
            lengths.append(max(hi - lo for lo, hi in merged))
        return min(lengths)


@functools.cache
def reach(layout: HarvesterLayout) -> Reach:
    """
    The arms' reach for a layout, from pick windows on a branch-free test row: one apple
    per fruit height at x = 0, so a window [start, end] in vehicle position means the arm
    reaches apples from -end to -start in the vehicle frame.
    """
    heights = FRUIT_HEIGHTS
    apples = np.array([[0.0, APPLE_DEPTH, h] for h in heights])
    row = Row(RowConfig(), -1, (), apples, np.full(len(apples), 0.04), np.arange(len(apples)))
    scene = build_scene(row, layout)
    windows = compute_windows(scene)
    ranges = {}
    for arm in scene.arms:
        per_height = []
        for apple in range(len(heights)):
            union = windows.union(apple, arm)
            if not union:
                raise ValueError(f'arm {arm} cannot reach the fruit band at {heights[apple]} m')
            per_height.append((-max(hi for _, hi in union), -min(lo for lo, _ in union)))
        ranges[arm] = tuple(per_height)
    return Reach(heights, ranges)


# ------------------------------------------------------------------ fixed zones


def zone_boundaries(layout: HarvesterLayout) -> list[float]:
    """
    Midpoints between neighbouring arms along x (vehicle frame), front to back.
    """
    xs = [layout.arm_mount(a)[0] for a in range(layout.n_arms)]
    return [(xs[k] + xs[k + 1]) / 2 for k in range(len(xs) - 1)]


def clip_to_zones(windows: RowWindows, row: Row, layout: HarvesterLayout) -> RowWindows:
    """
    Each arm's windows cut to the vehicle positions at which the apple is in that arm's
    zone (between the midpoints to its neighbours). An apple at x = a is at a - x in the
    vehicle frame, so it is in front of a boundary m while the vehicle is behind a - m.
    """
    bounds = zone_boundaries(layout)

    def zone(arm):  # (lo, hi) in the vehicle frame: arm 0 is frontmost
        hi = np.inf if arm == 0 else bounds[arm - 1]
        lo = -np.inf if arm == layout.n_arms - 1 else bounds[arm]
        return lo, hi

    def clip(ws: list[Window]) -> list[Window]:
        out = []
        for w in ws:
            lo, hi = zone(w.arm)
            a = row.apples[w.apple][0]
            start, end = max(w.start, a - hi), min(w.end, a - lo)
            if start < end:
                out.append(Window(w.apple, w.arm, w.direction, w.branch, start, end))
        return out

    return RowWindows(
        windows.n_apples, windows.arms, windows.settings, clip(windows.aware), clip(windows.blind)
    )


# ------------------------------------------------------------------ the strip lock


@dataclass(frozen=True)
class StripLock:
    """
    The shared strips as locks (interlock and wait outside): one strip between each
    pair of neighbouring arms. Whichever arm has its cup in a strip holds that strip.
    """

    scene: Scene
    strips: tuple[tuple[float, float], ...]  # (lo, hi) along x, vehicle frame
    y_min: float  # the cup is in a strip only closer to the wall than this
    pad: float = 0.5  # a strip is held this long before entering and after leaving (s)
    dt: float = 0.02  # cup positions are sampled this often (s)
    # Holds per segment, kept with the segment itself so a reused id never matches.
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def for_scene(cls, scene: Scene, pad: float = 0.5) -> StripLock:
        """
        The strip lock for a scene's shared strips.
        """
        r = reach(scene.layout)
        strips = tuple(r.strip(a, a + 1) for a in range(scene.layout.n_arms - 1))
        return cls(scene, strips, idle_limit_y(scene), pad)

    @property
    def lo(self) -> float:  # the strip's extent, with two arms
        """
        Where the shared strips start along the row.
        """
        return min(s[0] for s in self.strips)

    @property
    def hi(self) -> float:
        """
        Where the shared strips end along the row.
        """
        return max(s[1] for s in self.strips)

    def inside(self, arm: int, qs: np.ndarray) -> np.ndarray:
        """
        For each posture (rows) and strip (columns), is the arm's cup in that strip?
        """
        mount = self.scene.layout.arm_mount(arm)
        kin = self.scene.kinematics
        cups = np.array([mount + kin.fk(q)[:3, 3] for q in qs])
        near = cups[:, 1] > self.y_min
        return np.stack(
            [(cups[:, 0] >= lo) & (cups[:, 0] <= hi) & near for lo, hi in self.strips], axis=1
        )

    def held(self, arm: int, segments, t_from: float = -np.inf) -> list[list[tuple[float, float]]]:
        """
        For each strip, the intervals during which these segments hold it (padded).
        """
        out: list[list] = [[] for _ in self.strips]
        for seg in segments:
            if seg.traj.end < t_from or seg.kind.startswith('wait') or seg.kind == 'release':
                continue
            for k, intervals in enumerate(self._held_by(arm, seg)):
                out[k] += intervals
        return [merge_intervals(o) for o in out]

    def _held_by(self, arm: int, seg: Segment) -> list[list[tuple[float, float]]]:
        entry = self._cache.get((arm, id(seg)))
        if entry is not None and entry[0] is seg:
            return entry[1]
        n = max(2, int(np.ceil(seg.traj.duration / self.dt)) + 1)
        ts = np.linspace(seg.traj.start, seg.traj.end, n)
        ins = self.inside(arm, np.array([seg.traj(t) for t in ts]))
        out = []
        for k in range(len(self.strips)):
            # A sample inside stands for the stretch to its neighbours.
            spans = [
                (ts[max(j - 1, 0)] - self.pad, ts[min(j + 1, n - 1)] + self.pad)
                for j in np.flatnonzero(ins[:, k])
            ]
            out.append(merge_intervals(spans))
        self._cache[(arm, id(seg))] = (seg, out)
        return out

    def held_by_others(self, arm: int, reservations, t_from: float) -> list[list]:
        """
        For each strip, when other arms hold it, from t_from on.
        """
        out: list[list] = [[] for _ in self.strips]
        for other, timeline in reservations.timelines.items():
            if other != arm:
                for k, intervals in enumerate(self.held(other, timeline.segments, t_from)):
                    out[k] += intervals
        return [merge_intervals(o) for o in out]

    def pick_conflict(
        self, arm: int, apple_x: float, t_contact: float, vehicle_x, reservations
    ) -> float | None:
        """
        A quick check before planning a trip: if the cup would be on the apple inside a
        strip (from landing through the shortest pull) while another arm holds it, when
        that hold ends. Trips this lets through are checked in full afterwards.
        """
        t1 = t_contact + 0.5
        held = None
        until = None
        for k, (lo, hi) in enumerate(self.strips):
            if not any(lo <= apple_x - vehicle_x(t) <= hi for t in (t_contact, t1)):
                continue
            if held is None:
                held = self.held_by_others(arm, reservations, t_contact - self.pad)
            for a, b in held[k]:
                if a < t1 + self.pad and t_contact - self.pad < b:
                    until = b if until is None else max(until, b)
        return until

    def conflict(self, arm: int, segments: list[Segment], reservations) -> float | None:
        """
        If these segments would need a strip while another arm holds it: when the last
        such hold ends. None if they never meet.
        """
        if not segments:
            return None
        mine = self.held(arm, segments)
        if not any(mine):
            return None
        others = self.held_by_others(arm, reservations, segments[0].traj.start)
        until = None
        for k in range(len(self.strips)):
            for lo, hi in others[k]:
                if any(lo < m_hi and m_lo < hi for m_lo, m_hi in mine[k]):
                    until = hi if until is None else max(until, hi)
        return until


def edge_configuration(checker: CollisionChecker, arm: int, lock: StripLock) -> np.ndarray:
    """
    Where an arm waits for a strip (wait outside): the cup pointing at the wall, with
    the whole arm out of the branches' reach (so it is outside every strip, which only
    starts closer to the wall). An end arm waits just past the outer edge of its strip; a
    middle arm, which shares a strip on each side, in front of its own base.

    Searched over a small grid, nearest the target and the wall first.
    """
    scene = checker.scene
    layout = scene.layout
    side = layout.outward(arm)
    mount_x = layout.arm_mount(arm)[0]
    if side > 0:
        x0 = max(hi for lo, hi in lock.strips if lo <= mount_x)
    elif side < 0:
        x0 = min(lo for lo, hi in lock.strips if hi >= mount_x)
    else:
        x0 = mount_x
    limit = idle_limit_y(scene)
    offsets = (0.05, 0.1, 0.15, 0.2) if side else (0.0, 0.1, -0.1, 0.2)
    for dx in offsets:
        for y in (-0.42, -0.45, -0.5, -0.55):
            for z in (1.5, 1.65, 1.8, 1.35):
                point = np.array([x0 + (side or 1.0) * dx, y, z])
                for s in safe_ik(checker, arm, 0.0, pick_pose(point, 0.0, [0.0, 1.0, 0.0])):
                    if wall_side_extent(checker, arm, s.q) <= limit:
                        return s.q
    raise RuntimeError(f'arm {arm} has no waiting pose at the edge of its strip')
