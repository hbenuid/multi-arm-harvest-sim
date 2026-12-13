"""
Obstacle-aware pick windows.

As the harvester drives past an apple, each arm can pick it only while the vehicle is in
certain stretches of the row: the apple's pick windows for that arm. A window is measured
in vehicle position (metres along the row), not in time, because it depends only on where
the vehicle is. At a constant speed v from position x0, position x is reached at time
(x - x0) / v, so windows are computed once per row and reused at every speed.

Modes
-----
An arm can pick an apple at vehicle position x in a *mode* (approach direction, IK branch)
when, with the vehicle at x,
  - the cup touches the apple from that direction (the contact pose), and
  - the cup sits `standoff` back along the same line (where the straight approach starts),
each with an IK solution in that branch that is within the joint ranges, away from
singularities and collision-free. A pull follows the apple while the vehicle moves, so it
must fit inside one mode's window: changing branch means a different arm posture, and
changing direction means letting go.

Obstacle-blind windows use the same test but ignore the row's capsules (they still check
the vehicle, the ground and the arm itself). They are what a planner that assumes no
branches would believe.

Sampling
--------
Every `step` (1 cm) of vehicle travel, then each window edge is refined by bisection to
`tolerance` (1 mm), keeping the side known to be feasible, so windows never include a
position known to be blocked. The thinnest obstacle (a 4 mm wire) with the 2 cm clearance
on both sides blocks over 4 cm of cup travel, so a 1 cm step does not step over blocked
stretches in practice; tests/test_windows.py checks windows against 2 mm sampling. Planned
trips are checked again, densely and with timing, when they are planned.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import cast

import numpy as np

from harvest.collision import CollisionChecker
from harvest.kinematics import SingularityMargin, approach_directions, pick_pose
from harvest.scene import Scene


@dataclass(frozen=True)
class WindowSettings:
    """
    How finely windows are sampled, and where the approach starts.
    """

    step: float = 0.01  # vehicle travel between samples (m)
    tolerance: float = 0.001  # window edges are accurate to this (m)
    standoff: float = 0.10  # where the straight approach starts, back from the apple (m)
    # Vehicle positions scanned on each side of the one that puts the arm base level with
    # the apple. UR5e reach (0.85 m) plus the tool (0.15 m) plus room to spare.
    scan_half_width: float = 1.3
    singularity: SingularityMargin = SingularityMargin()


@dataclass(frozen=True)
class Window:
    """
    One stretch of vehicle positions in which `arm` can pick `apple` in one mode.
    """

    apple: int
    arm: int
    direction: int  # index into kinematics.APPROACH_NAMES
    branch: int  # IK branch, see kinematics.branch_of
    start: float  # vehicle position where the window opens (m)
    end: float  # ... and where it closes

    @property
    def length(self) -> float:
        """
        How long the window is (m of vehicle travel).
        """
        return self.end - self.start

    def times(self, x0: float, speed: float) -> tuple[float, float]:
        """
        When the window opens and closes for a vehicle leaving x0 at a constant speed.
        """
        return (self.start - x0) / speed, (self.end - x0) / speed


def merge_intervals(intervals) -> list[tuple[float, float]]:
    """
    Union of closed intervals, as sorted disjoint intervals.
    """
    merged: list[list[float]] = []
    for lo, hi in sorted(intervals):
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return [(lo, hi) for lo, hi in merged]


@dataclass(frozen=True)
class WindowSummary:
    """
    How obstacles change the windows of one row (counts of apples).
    """

    n_apples: int
    reachable: int  # at least one arm has an obstacle-aware window
    reachable_blind: int  # ... an obstacle-blind window
    blocked: int  # some arm has a blind window but no aware one
    shrunk: int  # some arm's window is shorter because of obstacles
    split: int  # some arm's window is cut into more pieces by obstacles
    one_arm_only: int  # reachable by exactly one arm (with obstacles)


@dataclass
class RowWindows:
    """
    Pick windows of every apple of a row, for each arm, with and without obstacles.
    """

    n_apples: int
    arms: tuple[int, ...]
    settings: WindowSettings
    aware: list[Window]
    blind: list[Window]
    _index: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        for obstacles, windows in ((True, self.aware), (False, self.blind)):
            index = defaultdict(list)
            for w in windows:
                index[(w.apple, w.arm)].append(w)
            self._index[obstacles] = index

    def windows(self, apple: int, arm: int, obstacles: bool = True) -> list[Window]:
        """
        The windows of an apple for one arm, with or without branches.
        """
        return self._index[obstacles].get((apple, arm), [])

    def union(self, apple: int, arm: int, obstacles: bool = True) -> list[tuple[float, float]]:
        """
        Vehicle positions where the arm can pick the apple in some mode.
        """
        return merge_intervals((w.start, w.end) for w in self.windows(apple, arm, obstacles))

    def reachable(self, apple: int, obstacles: bool = True) -> bool:
        """
        Whether some arm has a window for the apple.
        """
        return any(self.windows(apple, arm, obstacles) for arm in self.arms)

    def summary(self, min_change: float = 0.01) -> WindowSummary:
        """
        Counts of apples whose windows obstacles block, shrink (by over `min_change`
        metres) or split.
        """
        blocked = shrunk = split = one_arm = 0
        for apple in range(self.n_apples):
            b = s = p = False
            arms_reaching = 0
            for arm in self.arms:
                aware, blind = self.union(apple, arm), self.union(apple, arm, obstacles=False)
                arms_reaching += bool(aware)
                if not blind:
                    continue
                b |= not aware
                lost = sum(hi - lo for lo, hi in blind) - sum(hi - lo for lo, hi in aware)
                s |= bool(aware) and lost > min_change
                p |= len(aware) > len(blind)
            blocked += b
            shrunk += s
            split += p
            one_arm += arms_reaching == 1
        return WindowSummary(
            n_apples=self.n_apples,
            reachable=sum(self.reachable(a) for a in range(self.n_apples)),
            reachable_blind=sum(self.reachable(a, obstacles=False) for a in range(self.n_apples)),
            blocked=blocked,
            shrunk=shrunk,
            split=split,
            one_arm_only=one_arm if len(self.arms) > 1 else 0,
        )


# ------------------------------------------------------------------ computing windows


class _ModeTest:
    """
    Answers "can `arm` pick this apple at vehicle position x in mode (d, b)?".
    """

    def __init__(self, scene: Scene, checker: CollisionChecker, arm: int, apple: int, settings):
        self.scene, self.checker, self.arm, self.settings = scene, checker, arm, settings
        assert scene.row is not None
        center, radius = scene.row.apples[apple], scene.row.apple_radii[apple]
        self.mount = scene.layout.arm_mount(arm)
        self.contact = []  # world poses, one per approach direction
        self.standoff = []
        for direction in approach_directions():
            pose = pick_pose(center, radius, direction)
            back = pose.copy()
            back[:3, 3] -= settings.standoff * pose[:3, 2]
            self.contact.append(pose)
            self.standoff.append(back)

    def _ik(self, pose_world, x):
        pose = pose_world.copy()
        pose[:3, 3] -= self.mount + np.array([x, 0.0, 0.0])
        solutions = self.scene.kinematics.ik(pose, margin=self.settings.singularity)
        return {s.branch: s.q for s in solutions}

    def states(self, x: float, direction: int) -> dict[int, tuple[bool, bool]]:
        """
        For each IK branch available at both poses: (aware ok, blind ok).
        """
        contact = self._ik(self.contact[direction], x)
        if not contact:
            return {}
        standoff = self._ik(self.standoff[direction], x)
        out = {}
        check = self.checker.unsafe_with_and_without_obstacles
        for branch in contact.keys() & standoff.keys():
            unsafe, unsafe_blind = check(x, {self.arm: contact[branch]})
            if unsafe_blind:  # blocked whether or not obstacles count
                out[branch] = (False, False)
                continue
            unsafe2, unsafe_blind2 = check(x, {self.arm: standoff[branch]})
            out[branch] = (not (unsafe or unsafe2), not unsafe_blind2)
        return out

    def ok(self, x: float, direction: int, branch: int, obstacles: bool) -> bool:
        state = self.states(x, direction).get(branch)
        return state is not None and state[0 if obstacles else 1]


def _refine(test, good: float, bad: float, tolerance: float) -> float:
    """
    Bisect between a feasible and an infeasible position; return the feasible end.
    """
    while abs(bad - good) > tolerance:
        mid = 0.5 * (good + bad)
        if test(mid):
            good = mid
        else:
            bad = mid
    return float(good)


def apple_windows(
    scene: Scene,
    checker: CollisionChecker,
    arm: int,
    apple: int,
    settings: WindowSettings = WindowSettings(),
) -> tuple[list[Window], list[Window]]:
    """
    Obstacle-aware and obstacle-blind windows of one apple for one arm.
    """
    test = _ModeTest(scene, checker, arm, apple, settings)
    assert scene.row is not None
    middle = scene.row.apples[apple][0] - test.mount[0]
    step = settings.step
    first = int(np.ceil((middle - settings.scan_half_width) / step))
    last = int(np.floor((middle + settings.scan_half_width) / step))
    xs: np.ndarray = np.arange(first, last + 1) * step  # on a fixed grid, so results never drift

    feasible = {True: {}, False: {}}  # obstacles -> (direction, branch) -> bool per sample
    for k, x in enumerate(xs):
        for direction in range(len(test.contact)):
            for branch, (aware, blind) in test.states(x, direction).items():
                for obstacles, ok in ((True, aware), (False, blind)):
                    mode = feasible[obstacles].setdefault(
                        (direction, branch), np.zeros(len(xs), dtype=bool)
                    )
                    mode[k] = ok

    result = {True: [], False: []}
    for obstacles, modes in feasible.items():
        for (direction, branch), ok in sorted(modes.items()):
            if ok[0] or ok[-1]:
                raise RuntimeError(
                    f'apple {apple}, arm {arm}: a window reaches the end of the scanned '
                    'stretch; increase scan_half_width'
                )
            edges = np.flatnonzero(np.diff(ok.astype(int)))  # sample k where ok[k] != ok[k+1]
            for k_open, k_close in zip(edges[::2], edges[1::2], strict=True):

                def inside(x, d=direction, b=branch, o=obstacles):
                    return test.ok(x, d, b, o)

                # (samples of xs are floats; cast only tells the type checker so)
                lo_in, lo_out = cast(float, xs[k_open + 1]), cast(float, xs[k_open])
                hi_in, hi_out = cast(float, xs[k_close]), cast(float, xs[k_close + 1])
                start = _refine(inside, lo_in, lo_out, settings.tolerance)
                end = _refine(inside, hi_in, hi_out, settings.tolerance)
                result[obstacles].append(Window(apple, arm, direction, branch, start, end))
    return result[True], result[False]


def compute_windows(
    scene: Scene,
    arms=None,
    apples=None,
    settings: WindowSettings = WindowSettings(),
) -> RowWindows:
    """
    Pick windows of every apple of the scene's row, for each arm, alone.

    Each arm is checked with the other arms switched off: keeping out of each other's way
    is the coordinator's job, not a property of the row.
    """
    if scene.row is None:
        raise ValueError('the scene has no row')
    arms = tuple(scene.arms if arms is None else arms)
    apples = range(scene.row.n_apples) if apples is None else apples
    aware, blind = [], []
    for arm in arms:
        checker = CollisionChecker(scene, arms=[arm])
        for apple in apples:
            a, b = apple_windows(scene, checker, arm, apple, settings)
            aware += a
            blind += b
    return RowWindows(scene.row.n_apples, arms, settings, aware, blind)
