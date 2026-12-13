"""
Tests for our RRT-Connect and shortcutting.
"""

import numpy as np
import pytest

from harvest.rrt import edge_is_valid, path_length, rrt_connect, shortcut

LOW, HIGH = np.full(6, -3.0), np.full(6, 3.0)


def outside_box(q):
    """
    Free space: everything except a box in the middle of joint space.
    """
    return not np.all(np.abs(q[:3]) < 1.0)


def densely_valid(path, valid, step=0.002):
    for a, b in zip(path, path[1:], strict=False):
        n = max(1, int(np.ceil(np.max(np.abs(b - a)) / step)))
        if not all(valid(a + (b - a) * k / n) for k in range(n + 1)):
            return False
    return True


START, GOAL = np.full(6, -2.0), np.full(6, 2.0)


def test_finds_a_valid_path_around_an_obstacle():
    path = rrt_connect(START, GOAL, outside_box, LOW, HIGH, rng=np.random.default_rng(0))
    assert path is not None
    np.testing.assert_array_equal(path[0], START)
    np.testing.assert_array_equal(path[-1], GOAL)
    # Edges are checked every 0.02 rad; re-check them every 0.002 rad. The box is wide,
    # so nothing can hide between checks.
    assert densely_valid(path, outside_box)


def test_the_same_seed_gives_the_same_path_and_other_seeds_differ():
    a = rrt_connect(START, GOAL, outside_box, LOW, HIGH, rng=np.random.default_rng(7))
    b = rrt_connect(START, GOAL, outside_box, LOW, HIGH, rng=np.random.default_rng(7))
    c = rrt_connect(START, GOAL, outside_box, LOW, HIGH, rng=np.random.default_rng(8))
    assert a is not None and b is not None and c is not None
    assert len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert len(a) != len(c) or not all(np.array_equal(x, y) for x, y in zip(a, c, strict=True))


def test_connects_directly_when_nothing_is_in_the_way():
    path = rrt_connect(START, START + 0.5, lambda q: True, LOW, HIGH, rng=np.random.default_rng(0))
    assert path is not None and len(path) == 2


def test_gives_up_on_invalid_ends_or_a_walled_off_goal():
    rng = np.random.default_rng(0)
    assert rrt_connect(np.zeros(6), GOAL, outside_box, LOW, HIGH, rng=rng) is None  # start inside

    def walled(q):  # a wall at q0 = 0 splits the space in two
        return abs(q[0]) > 0.1

    assert rrt_connect(START, GOAL, walled, LOW, HIGH, rng=rng, max_iterations=300) is None


def test_edge_check_catches_a_thin_wall_and_checks_the_end():
    def thin(q):
        return not (0.49 < q[0] < 0.51)

    assert not edge_is_valid(np.zeros(6), np.ones(6), thin, 0.02)
    assert edge_is_valid(np.zeros(6), np.full(6, 0.4), thin, 0.02)
    assert not edge_is_valid(np.zeros(6), np.zeros(6), lambda q: False, 0.02)


@pytest.mark.parametrize('seed', range(5))
def test_shortcutting_keeps_the_path_valid_and_never_longer(seed):
    rng = np.random.default_rng(seed)
    path = rrt_connect(START, GOAL, outside_box, LOW, HIGH, rng=rng)
    assert path is not None
    short = shortcut(path, outside_box, np.random.default_rng(seed))
    np.testing.assert_array_equal(short[0], START)
    np.testing.assert_array_equal(short[-1], GOAL)
    assert path_length(short) <= path_length(path) + 1e-12
    assert densely_valid(short, outside_box)


def test_every_point_of_an_edge_is_checked_once_with_the_end_first():
    from harvest.rrt import check_order

    for n in range(1, 300):
        order = check_order(n)
        assert order[0] == n and sorted(order) == list(range(1, n + 1))


def test_the_check_order_changes_no_answer_and_finds_walls_sooner():
    rng = np.random.default_rng(3)
    for _ in range(300):
        # A random thin wall somewhere in joint space; walk an edge through or past it.
        c, w = rng.uniform(-2, 2), rng.uniform(0.005, 0.1)
        calls = []

        def valid(q, c=c, w=w, calls=calls):
            calls.append(1)
            return not abs(q[0] - c) < w

        a = rng.uniform(-3, 3, 6)
        while not valid(a):
            a = rng.uniform(-3, 3, 6)
        b = rng.uniform(-3, 3, 6)
        n = int(np.ceil(np.max(np.abs(b - a)) / 0.02))
        walked = all(valid(a + (b - a) * (k / n)) for k in range(1, n + 1)) if n else valid(b)
        calls.clear()
        assert edge_is_valid(a, b, valid, 0.02) == walked
        assert len(calls) <= max(n, 1)
