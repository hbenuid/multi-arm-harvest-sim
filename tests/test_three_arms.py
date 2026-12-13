"""
Three arms in a row: the layout, the bin, parking, the two shared strips, and
end-to-end runs checked by the same independent replays as two arms.
"""

import itertools

import numpy as np
import pytest

from conftest import first_row_contact, joins_up, smallest_arm_gap
from harvest.collision import (
    ArmGapChecker,
    CollisionChecker,
    idle_limit_y,
    parking_configuration,
    release_configurations,
    wall_side_extent,
)
from harvest.coordination import MAX_DIP
from harvest.orchard import RowConfig, generate_row
from harvest.planners.zones import StripLock, edge_configuration, reach
from harvest.scene import HarvesterLayout, build_scene
from harvest.sim import RunSettings, run_harvest
from harvest.windows import compute_windows

LAYOUT = HarvesterLayout(n_arms=3)
CLEARANCE = LAYOUT.clearance
ARMS = (0, 1, 2)


@pytest.fixture(scope='module')
def bare():
    return build_scene(None, LAYOUT)


def test_the_bin_gives_each_of_three_arms_a_30_cm_share():
    assert LAYOUT.bin_size[0] == pytest.approx(0.9)
    assert HarvesterLayout().bin_size[0] == pytest.approx(0.6)  # two arms, as before
    xs = [LAYOUT.drop_point(a)[0] for a in ARMS]
    np.testing.assert_allclose(xs, [0.3, 0.0, -0.3], atol=1e-12)


def test_neighbours_can_release_at_once_in_any_posture(bare):
    gaps = ArmGapChecker(bare, strict=True)
    releases = {a: release_configurations(CollisionChecker(bare, arms=[a]), a) for a in ARMS}
    for a, b in ((0, 1), (1, 2), (0, 2)):
        worst = min(
            gaps.gap({a: qa, b: qb})
            for qa, qb in itertools.product(releases[a].values(), releases[b].values())
        )
        assert worst > CLEARANCE + 0.03, (a, b, worst)


def test_a_parked_arm_is_out_of_every_other_arms_way(bare):
    gaps = ArmGapChecker(bare)
    parked = {a: parking_configuration(CollisionChecker(bare, arms=[a]), a) for a in ARMS}
    releases = {a: release_configurations(CollisionChecker(bare, arms=[a]), a) for a in ARMS}
    limit = idle_limit_y(bare)
    for a in ARMS:
        checker = CollisionChecker(bare, arms=[a])
        assert wall_side_extent(checker, a, parked[a]) <= limit
        for b in ARMS:
            if b == a:
                continue
            others = [*releases[b].values(), parked[b]]
            assert min(gaps.gap({a: parked[a], b: q}) for q in others) > CLEARANCE + 0.02
    # The middle arm, with no outer side, parks straight back and high.
    cup = bare.mount_pose(1, 0.0) @ bare.kinematics.fk(parked[1])
    np.testing.assert_allclose(cup[:3, 3], LAYOUT.park_point(1), atol=1e-9)


def test_three_arms_share_two_strips(bare):
    r = reach(LAYOUT)
    (lo01, hi01), (lo12, hi12) = r.strip(0, 1), r.strip(1, 2)
    assert lo01 == pytest.approx(-hi12, abs=0.003) and hi01 == pytest.approx(-lo12, abs=0.003)
    middle = LAYOUT.arm_mount(1)[0]
    assert lo01 < middle < hi01 and lo12 < middle < hi12  # the middle arm shares both
    lock = StripLock.for_scene(bare)
    assert lock.strips == ((lo01, hi01), (lo12, hi12))
    assert r.covered() > 2 * LAYOUT.arm_spacing


def test_wait_outside_poses_for_three_arms(bare):
    lock = StripLock.for_scene(bare)
    for a in ARMS:
        checker = CollisionChecker(bare, arms=[a], strict=True)
        q = edge_configuration(CollisionChecker(bare, arms=[a]), a, lock)
        assert not checker.in_collision(0.0, {a: q})
        assert wall_side_extent(checker, a, q) <= idle_limit_y(bare)
        assert not lock.inside(a, np.array([q])).any()  # outside every strip


# ------------------------------------------------------------------ end to end


@pytest.fixture(scope='module', params=['take turns', 'interlock'])
def run(request):
    scene = build_scene(generate_row(RowConfig(length=0.6), seed=4), LAYOUT)
    settings = RunSettings(speed=0.03, seed=4, method=request.param)
    return request.param, run_harvest(scene, compute_windows(scene), settings)


def test_three_arms_pick_and_stay_safe(run):
    method, result = run
    s = result.summary(arm_gap=False)
    assert sum(s[f'picked by arm {a}'] > 0 for a in ARMS) >= 2, method
    assert smallest_arm_gap(result) >= CLEARANCE - MAX_DIP
    for a in ARMS:
        assert joins_up(result, a)
        assert first_row_contact(result, a) is None, (method, a)


def test_no_trip_sets_off_before_its_plan_was_ready(run):
    method, result = run
    ends = [j.end for j in result.jobs]
    for p in result.picks:
        assert p.t_planned is not None and p.t_planned <= p.t_depart + 1e-9, method
        assert any(abs(e - p.t_planned) < 1e-9 for e in ends), method


def test_with_three_arms_no_strip_ever_has_two_cups(run):
    method, result = run
    if method != 'interlock':
        pytest.skip('interlock only')
    lock = StripLock.for_scene(result.scene)
    ts = np.arange(0.0, result.end_time, 0.01)
    inside = {a: lock.inside(a, np.array([result.arm_q(t, a) for t in ts])) for a in ARMS}
    for k in range(len(lock.strips)):
        count = np.sum([inside[a][:, k].astype(int) for a in ARMS], axis=0)
        assert count.max() <= 1, f'strip {k} held by two cups at once'


def test_a_gap_query_measures_only_the_arms_it_is_given(bare):
    # With three arms, a query about two of them must not see the third wherever an
    # earlier query left it.
    gaps = ArmGapChecker(bare, strict=True)
    releases = {a: release_configurations(CollisionChecker(bare, arms=[a]), a) for a in ARMS}
    q = {a: next(iter(releases[a].values())) for a in ARMS}
    alone = gaps.gap({0: q[0], 1: q[1]})
    # Leave arm 2 jammed into arm 1's space, then ask about arms 0 and 1 again.
    gaps.set_state({2: q[1] * 0 + np.array([np.pi, -1.2, 1.0, 0.0, 0.0, 0.0])})
    assert gaps.gap({0: q[0], 1: q[1]}) == pytest.approx(alone)
    assert len(gaps.pairs([0, 1])) < len(gaps.pairs())
