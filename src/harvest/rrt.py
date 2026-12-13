"""
RRT-Connect path planning in joint space (Kuffner & LaValle, 2000), with shortcutting.

Our own implementation rather than OMPL's: OMPL's random seed can only be set once per
process, so a single plan could not be repeated on its own. Here every plan takes its own
numpy Generator, so the same seed always gives the same path (decided 2026-11-27).

The planner budget is a number of iterations, not wall-clock time, so results do not
depend on the speed of the computer.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import numpy as np

Valid = Callable[[np.ndarray], bool]


@lru_cache(maxsize=4096)
def check_order(n: int) -> tuple[int, ...]:
    """
    The points 1..n of an edge cut in n steps, in the order they are checked: the end
    first (a new node is the likeliest point to be blocked), then the midpoints of ever
    smaller halves. A blocked edge is found after a few checks instead of after walking
    to the obstacle from one end; a clear edge still checks every point.
    """
    order, spans = [n], [(0, n)]
    while spans:
        halves = []
        for lo, hi in spans:
            if hi - lo >= 2:
                mid = (lo + hi) // 2
                order.append(mid)
                halves += [(lo, mid), (mid, hi)]
        spans = halves
    return tuple(order)


def edge_is_valid(a: np.ndarray, b: np.ndarray, valid: Valid, resolution: float) -> bool:
    """
    Is the straight joint-space segment a -> b valid? Checked every `resolution` radians
    of the largest joint change (the same points in any order give the same answer; see
    check_order); `a` is assumed valid already, `b` is checked.
    """
    n = int(np.ceil(np.max(np.abs(b - a)) / resolution))
    if n == 0:
        return valid(b)
    for k in check_order(n):
        if not valid(a + (b - a) * (k / n)):
            return False
    return True


class _Tree:
    def __init__(self, root: np.ndarray, capacity: int):
        self.q = np.empty((capacity, len(root)))
        self.parent = np.empty(capacity, dtype=int)
        self.q[0], self.parent[0], self.n = root, -1, 1

    def nearest(self, q: np.ndarray) -> int:
        return int(np.argmin(np.sum((self.q[: self.n] - q) ** 2, axis=1)))

    def add(self, q: np.ndarray, parent: int) -> int:
        self.q[self.n], self.parent[self.n] = q, parent
        self.n += 1
        return self.n - 1

    def branch(self, i: int) -> list[np.ndarray]:
        """
        Configurations from node i back to the root.
        """
        out = []
        while i >= 0:
            out.append(self.q[i].copy())
            i = self.parent[i]
        return out


def rrt_connect(
    start,
    goal,
    valid: Valid,
    lower,
    upper,
    *,
    rng: np.random.Generator,
    max_iterations: int = 3000,
    step: float = 0.4,
    resolution: float = 0.02,
) -> list[np.ndarray] | None:
    """
    A collision-free joint-space path from start to goal, or None within the budget.

    step        largest joint-space move (Euclidean, radians) when growing a tree
    resolution  edges are checked every this many radians of the largest joint change
    """
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    if not (valid(start) and valid(goal)):
        return None
    if edge_is_valid(start, goal, valid, resolution):
        return [start, goal]

    trees = [_Tree(start, max_iterations + 2), _Tree(goal, max_iterations + 2)]
    start_tree = trees[0]

    def extend(tree: _Tree, target: np.ndarray) -> tuple[int | None, bool]:
        """
        Grow `tree` one step toward target: (new node or None, reached target).
        """
        i = tree.nearest(target)
        delta = target - tree.q[i]
        dist = np.linalg.norm(delta)
        reached = dist <= step
        new = target if reached else tree.q[i] + delta * (step / dist)
        if not edge_is_valid(tree.q[i], new, valid, resolution):
            return None, False
        return tree.add(new, i), reached

    for _ in range(max_iterations):
        a, b = trees
        new, _ = extend(a, rng.uniform(lower, upper))
        if new is not None:
            target = a.q[new]
            while True:  # connect: grow b toward the new node until blocked or joined
                j, reached = extend(b, target)
                if j is None:
                    break
                if reached:
                    path = a.branch(new)[::-1] + b.branch(j)[1:]
                    return path if a is start_tree else path[::-1]
        trees.reverse()
    return None


def shortcut(
    path: list[np.ndarray],
    valid: Valid,
    rng: np.random.Generator,
    iterations: int = 200,
    resolution: float = 0.02,
) -> list[np.ndarray]:
    """
    Shorten a path by replacing random stretches with straight segments where valid.
    """
    path = [np.asarray(q, float) for q in path]
    for _ in range(iterations):
        if len(path) < 3:
            break
        i, j = sorted(rng.choice(len(path), size=2, replace=False))
        if j - i < 2:
            continue
        if edge_is_valid(path[i], path[j], valid, resolution):
            path = path[: i + 1] + path[j:]
    return path


def path_length(path) -> float:
    """
    The length of a path in joint space.
    """
    return float(sum(np.linalg.norm(b - a) for a, b in zip(path, path[1:], strict=False)))
