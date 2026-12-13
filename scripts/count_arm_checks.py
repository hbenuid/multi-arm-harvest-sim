"""
How many arm-to-arm checks a timed motion takes (paper, Sec. "Keeping overlapping arms apart").

    uv run python scripts/count_arm_checks.py

Two neighbouring arms (0.8 m apart, as on the harvester) each move through three random
postures that reach into the space between them, timed at full speed: the generator of
tests/test_coordination.py (random_motion), so the motions last about 4 s. first_clash
steps through each pair by conservative advancement; only pairs that stay clear are
counted, since a clash ends the scan early. Seeded, so every run prints the same counts;
the times depend on the machine.
"""

import time

import numpy as np

from harvest.collision import ArmGapChecker, CollisionChecker
from harvest.coordination import Timeline, first_clash
from harvest.kinematics import pick_pose
from harvest.scene import build_scene
from harvest.trips import MotionLimits, Segment, time_path

PAIRS = 300
SEED = 99


def random_motion(scene, arm, rng, t0):
    """
    Three random postures of one arm, timed at full speed (as in the tests).
    """
    alone = CollisionChecker(scene, arms=[arm], obstacles=False)
    side = scene.layout.outward(arm)
    lo, hi = sorted([-0.2 * side, 0.7 * side])
    qs = []
    while len(qs) < 3:
        point = rng.uniform([lo, -0.45, 1.35], [hi, -0.05, 2.0])
        direction = rng.choice([[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, 0, -1.0]])
        pose = pick_pose(point, 0.0, direction)
        solutions = scene.kinematics.ik(scene.to_mount(arm, 0.0, pose))
        solutions = [s for s in solutions if not alone.in_collision(0.0, {arm: s.q})]
        if solutions:
            qs.append(solutions[rng.integers(len(solutions))].q)
    traj = time_path(qs, MotionLimits(), t0)
    return Timeline(arm, qs[0], t0, [Segment('move', traj)])


class CountingChecker(ArmGapChecker):
    """
    The planner's checker, counting the exact gap computations (one per check).
    """

    calls = 0

    def gap(self, *args, **kwargs):
        """
        Count one exact gap computation, then compute it.
        """
        self.calls += 1
        return super().gap(*args, **kwargs)


def main():
    """
    Time random motion pairs that stay clear and print how many checks each takes.
    """
    scene = build_scene(None)
    checker = CountingChecker(scene)  # planning clearance, as the planner uses it
    spans, counts, seconds = [], [], []
    for seed in range(PAIRS):
        rng = np.random.default_rng([seed, SEED])
        a = random_motion(scene, 0, rng, 0.0)
        b = random_motion(scene, 1, rng, rng.uniform(-0.5, 0.5))
        checker.calls = 0
        start = time.perf_counter()
        clash = first_clash(checker, a, b, 0.0)
        elapsed = time.perf_counter() - start
        if clash is None:
            spans.append(max(a.end, b.end))
            counts.append(checker.calls)
            seconds.append(elapsed)
    spans, counts, seconds = map(np.array, (spans, counts, seconds))
    p5, p50, p95 = np.percentile(counts, [5, 50, 95])
    print(
        f'{len(counts)} of {PAIRS} pairs stay clear; motions last '
        f'{spans.min():.1f}-{spans.max():.1f} s (median {np.median(spans):.2f} s)'
    )
    print(
        f'checks per motion: {counts.min()}-{counts.max()}, median {p50:.0f} '
        f'(5-95%: {p5:.0f}-{p95:.0f})'
    )
    print(
        f'time per motion: median {1e3 * np.median(seconds):.1f} ms, '
        f'max {1e3 * seconds.max():.1f} ms '
        f'({1e6 * np.median(seconds / counts):.0f} us per check)'
    )


if __name__ == '__main__':
    main()
