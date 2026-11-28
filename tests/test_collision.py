"""Tests for collision checks.

A collision check that silently misses contacts invalidates every result, so the checker
is compared against (1) hand-placed obstacles at exactly known gaps and (2) MuJoCo's
separate pairwise distance function on many random configurations.
"""

import itertools

import mujoco
import numpy as np
import pytest

from harvest.collision import CollisionChecker, release_configuration, safe_ik
from harvest.kinematics import JOINT_LOWER, JOINT_UPPER, approach_directions, pick_pose
from harvest.orchard import Capsule, Row, RowConfig
from harvest.scene import HarvesterLayout, build_scene

CLEARANCE = HarvesterLayout().clearance


def row_with(*capsules, apples=()):
    apples = np.array(apples, dtype=float).reshape(-1, 3)
    return Row(
        config=RowConfig(),
        seed=-1,
        obstacles=tuple(capsules),
        apples=apples,
        apple_radii=np.full(len(apples), 0.04),
        clusters=np.arange(len(apples)),
    )


# A reachable cup pose for arm 0 at vehicle x = 0: straight at the wall, mid-band.
VEHICLE_X = 0.0
CUP_TIP = np.array([0.7, -0.10, 1.5])
STRAIGHT = np.array([0.0, 1.0, 0.0])


def cup_config(scene):
    pose = pick_pose(CUP_TIP, 0.0, STRAIGHT)
    checker = CollisionChecker(scene, obstacles=False, arms=[0])
    solutions = safe_ik(checker, 0, VEHICLE_X, pose)
    assert solutions, "test setup: the cup pose should be reachable"
    return solutions[0].q


def bar_across_the_cup(gap, radius=0.005):
    """A thin vertical bar crossing the cup's axis, `gap` in front of the cup lip."""
    center = CUP_TIP + STRAIGHT * (gap + radius)
    return Capsule(center - [0, 0, 0.2], center + [0, 0, 0.2], radius, "shoot")


# ------------------------------------------------------------------ the clearance


PLANNING = HarvesterLayout().planning_clearance


@pytest.mark.parametrize(
    ("strict", "gap", "expected"),
    [
        (True, CLEARANCE - 0.0005, True),
        (True, CLEARANCE + 0.0005, False),
        (False, PLANNING - 0.0005, True),
        (False, PLANNING + 0.0005, False),
        (True, 0.0, True),
        (True, 0.2, False),
    ],
)
def test_an_obstacle_counts_exactly_when_closer_than_the_clearance(strict, gap, expected):
    # Strict checkers use the true clearance; planning ones keep a few millimetres more.
    scene = build_scene(row_with(bar_across_the_cup(gap)), arms=[0])
    q = cup_config(scene)
    checker = CollisionChecker(scene, strict=strict)
    assert checker.in_collision(VEHICLE_X, {0: q}) is expected


def test_the_obstacle_blind_checker_ignores_the_row_but_not_the_vehicle():
    scene = build_scene(row_with(bar_across_the_cup(0.0)), arms=[0])
    q = cup_config(scene)
    aware, blind = CollisionChecker(scene), CollisionChecker(scene, obstacles=False)
    assert aware.in_collision(VEHICLE_X, {0: q})
    assert not blind.in_collision(VEHICLE_X, {0: q})
    deck_hit = np.array([0.0, 0.7, 0.0, 0.0, 0.0, 0.0])  # upper arm swung down into the deck
    names = {n for c in blind.contacts(VEHICLE_X, {0: deck_hit}) for n in (c.geom1, c.geom2)}
    assert "deck" in names or "pedestal0" in names
    # Switching obstacles off in one checker must not affect another.
    assert aware.in_collision(VEHICLE_X, {0: q})


def test_apples_are_never_obstacles():
    apple_on_the_cup = CUP_TIP + STRAIGHT * 0.02  # overlapping the cup
    scene = build_scene(row_with(apples=[apple_on_the_cup]), arms=[0])
    q = cup_config(scene)
    assert not CollisionChecker(scene).in_collision(VEHICLE_X, {0: q})


def test_a_new_checker_starts_with_no_apple_carried(scene):
    checker = CollisionChecker(scene)
    for g in scene.carried_geom.values():
        assert checker.model.geom_contype[g] == 0 and checker.model.geom_conaffinity[g] == 0


def test_mujoco_adds_the_two_margins_of_a_pair():
    # scene.py relies on this to turn margins into clearances. A future MuJoCo that used the
    # larger margin instead would silently halve every clearance.
    xml = """<mujoco><worldbody>
      <geom type="sphere" size="0.1" margin="0.02"/>
      <body pos="0.3 0 0"><freejoint/><geom type="sphere" size="0.1" margin="0.01"/></body>
    </worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    for gap, expected in ((0.029, 1), (0.031, 0)):
        d.qpos[0] = 0.2 + gap
        mujoco.mj_forward(m, d)
        assert d.ncon == expected


@pytest.mark.parametrize("radius", [0.035, 0.0425])
@pytest.mark.parametrize(("gap", "expected"), [(-0.0005, True), (0.0005, False)])
def test_a_carried_apple_counts_only_when_its_real_surface_touches(radius, gap, expected):
    # A thin bar across the cup axis, `gap` beyond the far side of the carried apple.
    far_side = CUP_TIP + STRAIGHT * 2 * radius
    bar = Capsule(
        far_side + STRAIGHT * (gap + 0.003) - [0, 0, 0.2],
        far_side + STRAIGHT * (gap + 0.003) + [0, 0, 0.2],
        0.003,
        "shoot",
    )
    scene = build_scene(row_with(bar), arms=[0])
    q = cup_config(scene)
    checker = CollisionChecker(scene)
    checker.set_carrying(0, True, radius)
    assert checker.in_collision(VEHICLE_X, {0: q}) is expected
    with pytest.raises(ValueError):
        checker.set_carrying(0, True, 0.05)  # larger than the sphere was built for


def test_a_carried_apple_is_checked_only_while_carrying():
    # 5 cm in front of the cup: clear of the bare tool, but inside a held apple.
    scene = build_scene(row_with(bar_across_the_cup(0.05)), arms=[0])
    q = cup_config(scene)
    checker = CollisionChecker(scene)
    assert not checker.in_collision(VEHICLE_X, {0: q})
    checker.set_carrying(0, True)
    contacts = checker.contacts(VEHICLE_X, {0: q})
    assert any("carried_apple" in c.geom1 + c.geom2 for c in contacts)
    checker.set_carrying(0, False)
    assert not checker.in_collision(VEHICLE_X, {0: q})


def test_the_ground_is_an_obstacle():
    low = HarvesterLayout(base_height=0.5, pedestal_height=0.2, chassis_clearance=0.1)
    scene = build_scene(None, low, arms=[0])
    checker = CollisionChecker(scene)
    # Cup pointing down, lip 1 cm above the ground, beside the vehicle.
    pose = pick_pose([0.4, -0.1, 0.01], 0.0, [0, 0, -1])
    solutions = scene.kinematics.ik(scene.to_mount(0, 0.0, pose))
    assert solutions
    for s in solutions:
        names = {n for c in checker.contacts(0.0, {0: s.q}) for n in (c.geom1, c.geom2)}
        assert "ground" in names


# ------------------------------------------------------------------ arms


def test_an_arm_hitting_itself_is_caught(bare_scene):
    # Cup jammed against the arm's own shoulder: every way of getting there collides.
    checker = CollisionChecker(bare_scene, arms=[0])
    mount = bare_scene.layout.arm_mount(0)
    pose = pick_pose(mount + [0.05, 0.0, 0.15], 0.0, [-1.0, 0.0, 0.0])
    solutions = bare_scene.kinematics.ik(bare_scene.to_mount(0, 0.0, pose))
    assert solutions
    for s in solutions:
        contacts = checker.contacts(0.0, {0: s.q})
        assert any(c.geom1.startswith("arm0/") and c.geom2.startswith("arm0/") for c in contacts)


def test_two_arms_at_the_bin_at_once_collide(bare_scene):
    q = {
        arm: release_configuration(CollisionChecker(bare_scene, arms=[arm]), arm) for arm in (0, 1)
    }
    both = CollisionChecker(bare_scene)
    contacts = both.contacts(0.0, q)
    assert any(
        c.geom1.startswith("arm0/")
        and c.geom2.startswith("arm1/")
        or c.geom1.startswith("arm1/")
        and c.geom2.startswith("arm0/")
        for c in contacts
    )
    for arm in (0, 1):  # each alone is fine
        assert not CollisionChecker(bare_scene, arms=[arm]).in_collision(0.0, {arm: q[arm]})


def test_switched_off_arms_are_ignored(bare_scene):
    q = {
        arm: release_configuration(CollisionChecker(bare_scene, arms=[arm]), arm) for arm in (0, 1)
    }
    assert not CollisionChecker(bare_scene, arms=[0]).in_collision(0.0, q)
    with pytest.raises(ValueError):
        CollisionChecker(bare_scene, arms=[2])
    with pytest.raises(ValueError):
        CollisionChecker(bare_scene, arms=[0]).set_carrying(1, True)


def test_release_configuration_reaches_the_drop_point_elbow_up(bare_scene):
    for arm in bare_scene.arms:
        checker = CollisionChecker(bare_scene, arms=[arm])
        q = release_configuration(checker, arm)
        assert not checker.in_collision(0.0, {arm: q})
        pose = bare_scene.mount_pose(arm, 0.0) @ bare_scene.kinematics.fk(q)
        np.testing.assert_allclose(pose, bare_scene.release_pose(0.0), atol=1e-9)
        elbow = checker.data.xpos[bare_scene.model.body(f"arm{arm}/forearm_link").id]
        assert elbow[2] > bare_scene.layout.base_height + 0.3


def test_safe_ik_returns_only_safe_exact_solutions(scene, row):
    checker = CollisionChecker(scene, arms=[0])
    found = 0
    for center, radius in zip(row.apples[:40], row.apple_radii[:40], strict=True):
        vehicle_x = center[0] - scene.layout.arm_mount(0)[0]  # arm right in front of the apple
        pose = pick_pose(center, radius, STRAIGHT)
        for s in safe_ik(checker, 0, vehicle_x, pose):
            found += 1
            assert not checker.in_collision(vehicle_x, {0: s.q})
            np.testing.assert_allclose(
                scene.mount_pose(0, vehicle_x) @ scene.kinematics.fk(s.q), pose, atol=1e-9
            )
    assert found > 0


# ------------------------------------------------------------------ against brute force


def mujoco_skips(m, g1, g2):
    """MuJoCo's own rule for pairs it never checks (filterparent, documented in the manual).

    Two geoms are skipped when their bodies are welded together (no joint between them), or
    when one welded body is the welded parent of the other, unless one of them is the world.
    """
    w1, w2 = m.body_weldid[m.geom_bodyid[g1]], m.body_weldid[m.geom_bodyid[g2]]
    if w1 == w2:
        return True
    if w1 == 0 or w2 == 0:
        return False
    p1, p2 = m.body_weldid[m.body_parentid[w1]], m.body_weldid[m.body_parentid[w2]]
    return w1 == p2 or w2 == p1


def brute_force_gap(scene, checker, carrying=()):
    """Smallest gap below the allowed one, from MuJoCo's pairwise distance function.

    Negative means unsafe. Every pair the checker should look at is measured on its own,
    with no broadphase or bounding boxes involved.
    """
    m, d = checker.model, checker.data
    mujoco.mj_kinematics(m, d)
    arm_geoms = [g for a in checker.arms for g in scene.arm_geoms[a]]
    arm_geoms += [scene.carried_geom[a] for a in carrying]
    world = list(scene.obstacle_geoms if checker.obstacles else []) + [scene.ground_geom]
    world += list(scene.vehicle_geoms)
    fromto = np.zeros(6)
    closest = np.inf
    pairs = [(a, w) for a in arm_geoms for w in world]
    pairs += list(itertools.combinations(arm_geoms, 2))
    for a, b in pairs:
        if not mujoco_skips(m, a, b):
            dist = mujoco.mj_geomDistance(m, d, a, b, 1.0, fromto)
            closest = min(closest, dist - m.geom_margin[a] - m.geom_margin[b])
    return closest


def test_pairs_mujoco_skips_beyond_joint_neighbours_never_change_their_gap(scene):
    # MuJoCo skips neighbouring links (joined by a joint; they touch there by design) and
    # also some pairs that are not neighbours, because a body without a joint is welded to
    # its parent. Skipping those is only safe if their gap can never change.
    m = scene.model
    arm_geoms = [g for a in scene.arms for g in scene.arm_geoms[a]]
    arm_geoms += [scene.carried_geom[a] for a in scene.arms]
    others = arm_geoms + list(scene.vehicle_geoms)
    neighbours = lambda g1, g2: (  # noqa: E731
        m.body_parentid[m.geom_bodyid[g1]] == m.geom_bodyid[g2]
        or m.body_parentid[m.geom_bodyid[g2]] == m.geom_bodyid[g1]
        or m.geom_bodyid[g1] == m.geom_bodyid[g2]
    )
    extra = [
        (a, b)
        for a, b in itertools.combinations(sorted(set(others)), 2)
        if (a in arm_geoms or b in arm_geoms) and mujoco_skips(m, a, b) and not neighbours(a, b)
    ]
    names = {(m.geom(a).name, m.geom(b).name) for a, b in extra}
    assert ("arm0/shoulder1", "pedestal0") in names or ("pedestal0", "arm0/shoulder1") in names
    assert any("tool" in a + b and "wrist_2" in a + b for a, b in names)

    rng = np.random.default_rng(3)
    data = mujoco.MjData(m)
    fromto = np.zeros(6)
    gaps = []
    for _ in range(50):
        data.qpos[:] = scene.qpos(
            rng.uniform(0, 5), {a: rng.uniform(JOINT_LOWER, JOINT_UPPER) for a in scene.arms}
        )
        mujoco.mj_kinematics(m, data)
        gaps.append([mujoco.mj_geomDistance(m, data, a, b, 10.0, fromto) for a, b in extra])
    gaps = np.array(gaps)
    np.testing.assert_allclose(gaps, np.broadcast_to(gaps[0], gaps.shape), atol=1e-6)


@pytest.mark.parametrize("obstacles", [True, False])
def test_checker_agrees_with_pairwise_distances_near_the_wall(scene, row, obstacles):
    # Configurations reaching for real apples, so branches are close by.
    rng = np.random.default_rng(7)
    checker = CollisionChecker(scene, obstacles=obstacles, arms=[0])
    tried = disagreements = unsafe_count = 0
    for i in rng.choice(row.n_apples, size=30, replace=False):
        vehicle_x = row.apples[i, 0] - scene.layout.arm_mount(0)[0] + rng.uniform(-0.5, 0.5)
        for direction in rng.choice(5, size=2, replace=False):
            pose = pick_pose(row.apples[i], row.apple_radii[i], approach_directions()[direction])
            for s in scene.kinematics.ik(scene.to_mount(0, vehicle_x, pose)):
                unsafe = checker.in_collision(vehicle_x, {0: s.q})
                gap = brute_force_gap(scene, checker)
                if abs(gap) < 1e-4:
                    continue  # too close to the threshold to call either way
                tried += 1
                unsafe_count += unsafe
                disagreements += unsafe != (gap < 0)
    assert tried > 100 and 0 < unsafe_count < tried  # both answers actually exercised
    assert disagreements == 0


def test_checker_agrees_with_pairwise_distances_for_random_two_arm_configurations(scene):
    rng = np.random.default_rng(11)
    checker = CollisionChecker(scene)
    checker.set_carrying(0, True)
    tried = disagreements = unsafe_count = 0
    for _ in range(300):
        q = {arm: rng.uniform(JOINT_LOWER, JOINT_UPPER) for arm in (0, 1)}
        vehicle_x = rng.uniform(0, 6)
        unsafe = checker.in_collision(vehicle_x, q)
        gap = brute_force_gap(scene, checker, carrying=[0])
        if abs(gap) < 1e-4:
            continue
        tried += 1
        unsafe_count += unsafe
        disagreements += unsafe != (gap < 0)
    assert tried > 250 and 0 < unsafe_count < tried
    assert disagreements == 0
