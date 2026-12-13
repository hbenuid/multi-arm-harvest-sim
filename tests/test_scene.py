"""
Tests for the MuJoCo scene: geometry, indices and collision bits.
"""

import mujoco
import numpy as np
import pytest

from harvest.orchard import RowConfig
from harvest.scene import ARM, OBSTACLE, VEHICLE, HarvesterLayout, build_scene


def geom_endpoints(model, data, g):
    """
    Segment ends of a capsule geom from MuJoCo's own pose and size.
    """
    axis = data.geom_xmat[g].reshape(3, 3)[:, 2]
    half = model.geom_size[g, 1]
    return data.geom_xpos[g] - half * axis, data.geom_xpos[g] + half * axis


@pytest.fixture(scope='module')
def data(scene):
    d = mujoco.MjData(scene.model)
    mujoco.mj_kinematics(scene.model, d)
    return d


def test_qpos_holds_the_vehicle_and_six_joints_per_arm():
    for arms in ([0], [1], [0, 1]):
        s = build_scene(None, arms=arms)
        assert s.model.nq == 1 + 6 * len(arms)
        assert s.arms == tuple(arms)
        all_q = np.concatenate([[s.vehicle_qadr], *s.arm_qadr.values()])
        assert sorted(all_q) == list(range(s.model.nq))
    three = build_scene(None, HarvesterLayout(n_arms=3))
    assert three.model.nq == 19


def test_arm_mounts_are_spaced_along_the_row_with_arm_0_in_front():
    layout = HarvesterLayout(n_arms=3, arm_spacing=0.7)
    mounts = np.array([layout.arm_mount(a) for a in range(3)])
    np.testing.assert_allclose(mounts[:, 0], [0.7, 0.0, -0.7])
    np.testing.assert_allclose(mounts[:, 1], -layout.base_distance)
    np.testing.assert_allclose(mounts[:, 2], layout.base_height)
    with pytest.raises(ValueError):
        layout.arm_mount(3)


def test_row_capsules_appear_in_mujoco_exactly_as_generated(scene, data, row):
    assert len(scene.obstacle_geoms) == len(row.obstacles)
    for g, c in zip(scene.obstacle_geoms, row.obstacles, strict=True):
        assert scene.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE
        assert scene.model.geom_size[g, 0] == pytest.approx(c.radius)
        a, b = geom_endpoints(scene.model, data, g)
        # MuJoCo may flip the capsule's axis; either orientation is the same capsule.
        same = np.allclose(a, c.p0, atol=1e-9) and np.allclose(b, c.p1, atol=1e-9)
        flipped = np.allclose(a, c.p1, atol=1e-9) and np.allclose(b, c.p0, atol=1e-9)
        assert same or flipped


def test_apples_appear_where_generated(scene, data, row):
    assert len(scene.apple_mocap) == row.n_apples
    np.testing.assert_allclose(data.mocap_pos[scene.apple_mocap], row.apples, atol=1e-12)
    for i, radius in enumerate(row.apple_radii):
        body = scene.model.body(f'apple{i}').id
        (g,) = np.flatnonzero(scene.model.geom_bodyid == body)
        assert scene.model.geom_size[g, 0] == pytest.approx(radius)


def test_driving_moves_the_vehicle_and_arms_but_not_the_row(scene):
    d0, d1 = mujoco.MjData(scene.model), mujoco.MjData(scene.model)
    d1.qpos[scene.vehicle_qadr] = 1.7
    mujoco.mj_kinematics(scene.model, d0)
    mujoco.mj_kinematics(scene.model, d1)
    shift = np.array([1.7, 0, 0])
    for g in np.concatenate([scene.vehicle_geoms, *scene.arm_geoms.values()]):
        np.testing.assert_allclose(d1.geom_xpos[g], d0.geom_xpos[g] + shift, atol=1e-12)
    np.testing.assert_allclose(
        d1.geom_xpos[scene.obstacle_geoms], d0.geom_xpos[scene.obstacle_geoms]
    )
    for arm in scene.arms:
        np.testing.assert_allclose(
            scene.mount_pose(arm, 1.7)[:3, 3], scene.layout.arm_mount(arm) + shift
        )


def test_the_deck_stays_clear_of_anything_the_row_can_grow():
    # The vehicle is never checked against the row: that is only safe because the deck's
    # wall-side edge (and everything else on the vehicle) stays out of the row's reach.
    layout = HarvesterLayout()
    reach = RowConfig().aisle_reach
    assert layout.deck_edge_y < -(reach + layout.clearance)
    s = build_scene(None, layout)
    d = mujoco.MjData(s.model)
    mujoco.mj_kinematics(s.model, d)
    for g in s.vehicle_geoms:
        kind = int(s.model.geom_type[g])
        assert kind in (int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_CYLINDER))
        # Boxes are axis-aligned; cylinders (the pedestals) stand upright.
        half_y = s.model.geom_size[g, 1 if kind == int(mujoco.mjtGeom.mjGEOM_BOX) else 0]
        assert d.geom_xpos[g][1] + half_y <= layout.deck_edge_y + 1e-9


def test_each_arm_releases_over_its_own_share_of_the_bin(scene):
    layout = scene.layout
    rim = layout.bin_center
    bx = layout.bin_size[0]
    for arm in scene.arms:
        drop = layout.drop_point(arm)
        assert drop[2] == pytest.approx(rim[2] + layout.drop_height)
        assert drop[1] == pytest.approx(rim[1])
        pose = scene.release_pose(arm, vehicle_x=3.0)
        np.testing.assert_allclose(pose[:3, 2], [0, 0, -1])
        np.testing.assert_allclose(pose[:3, 3], drop + [3.0, 0, 0])
    # Front arm frontmost, 15 cm either side of the centre.
    np.testing.assert_allclose(
        [layout.drop_point(a)[0] - rim[0] for a in (0, 1)], [bx / 4, -bx / 4], atol=1e-12
    )
    with pytest.raises(ValueError):
        layout.drop_point(2)


@pytest.mark.parametrize('n_arms', [1, 2, 3])
def test_drop_spots_split_the_bin_evenly_and_stay_inside_it(n_arms):
    layout = HarvesterLayout(n_arms=n_arms)
    xs = np.array([layout.drop_point(a)[0] for a in range(n_arms)]) - layout.bin_center[0]
    share = layout.bin_size[0] / n_arms
    assert np.all(np.diff(xs) < 0)  # front to back, like the arms
    np.testing.assert_allclose(np.diff(xs), -share)
    apple = layout.tool.carried_apple_radius
    assert np.all(np.abs(xs) + apple < layout.bin_size[0] / 2)


def test_parking_points_lie_on_each_arms_outer_side(scene):
    layout = scene.layout
    for arm in scene.arms:
        mount = layout.arm_mount(arm)
        park = layout.park_point(arm)
        assert np.sign(park[0] - mount[0]) == np.sign(mount[0]) == layout.outward(arm)
        assert park[1] < layout.deck_edge_y  # over the deck, not toward the wall
        np.testing.assert_allclose(scene.park_pose(arm, 2.0)[:3, 3], park + [2.0, 0, 0])
    assert HarvesterLayout(n_arms=3).outward(1) == 0.0


# ------------------------------------------------------------------ collision bits


def collides(model, g1, g2):
    return bool(
        (model.geom_contype[g1] & model.geom_conaffinity[g2])
        or (model.geom_contype[g2] & model.geom_conaffinity[g1])
    )


def test_collision_bits_only_pair_arms_with_things(scene):
    m = scene.model
    arm_geoms = set(np.concatenate(list(scene.arm_geoms.values())).tolist())
    world_geoms = list(scene.obstacle_geoms) + [scene.ground_geom] + list(scene.vehicle_geoms)
    for g in world_geoms:
        assert m.geom_contype[g] in (OBSTACLE, VEHICLE)
        assert m.geom_conaffinity[g] == 0
        assert m.geom_margin[g] == pytest.approx(scene.layout.planning_clearance)
    for i, g1 in enumerate(world_geoms):  # obstacles, ground and vehicle never pair up
        for g2 in world_geoms[i + 1 :]:
            assert not collides(m, g1, g2)
    for g in arm_geoms:
        assert m.geom_contype[g] == ARM and m.geom_margin[g] == 0
        for w in world_geoms:
            assert collides(m, g, w)


def test_only_arm_and_world_geoms_can_collide(scene):
    m = scene.model
    known = set(np.concatenate(list(scene.arm_geoms.values())).tolist())
    known |= set(scene.obstacle_geoms.tolist()) | {scene.ground_geom}
    known |= set(scene.vehicle_geoms.tolist()) | set(scene.carried_geom.values())
    for g in range(m.ngeom):
        if g not in known:
            assert m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0, m.geom(g).name
    # The carried apple is compiled as collidable (see scene.py) like any arm geom.
    for g in scene.carried_geom.values():
        assert m.geom_contype[g] == ARM and m.geom_conaffinity[g] == OBSTACLE | VEHICLE | ARM


def test_each_arm_has_its_links_and_tool_as_collision_geoms(scene):
    for arm in scene.arms:
        names = {scene.model.geom(g).name for g in scene.arm_geoms[arm]}
        assert f'arm{arm}/tool' in names
        for link in ('shoulder', 'upper_arm', 'forearm', 'wrist_1', 'wrist_2', 'wrist_3'):
            assert any(n.startswith(f'arm{arm}/{link}') for n in names), link


def test_offscreen_render_of_the_scene(scene):
    data = mujoco.MjData(scene.model)
    mujoco.mj_forward(scene.model, data)
    with mujoco.Renderer(scene.model, 120, 160) as renderer:
        renderer.update_scene(data, camera=scene.camera['chase'])
        image = renderer.render()
    assert image.shape == (120, 160, 3) and image.std() > 5.0


def test_the_collision_model_keeps_every_index_and_every_answer(scene):
    # Checkers copy a model without the display meshes (to save memory) or the apples
    # (display only, and slow to recompute): every other geom, body and joint must keep its
    # index, and collision answers must not change.
    import dataclasses

    from harvest.collision import CollisionChecker
    from harvest.kinematics import JOINT_LOWER, JOINT_UPPER

    full, light = scene.model, scene.collision_model
    n_apples = scene.row.n_apples
    assert light.nbuffer < full.nbuffer / 10
    assert (light.ngeom, light.nbody, light.njnt, light.nq) == (
        full.ngeom - n_apples,
        full.nbody - n_apples,
        full.njnt,
        full.nq,
    )
    # What is left out is exactly the apples, which come last and collide with nothing.
    assert [full.body(b).name for b in range(light.nbody, full.nbody)] == [
        f'apple{i}' for i in range(n_apples)
    ]
    assert not full.geom_contype[light.ngeom :].any()
    assert not full.geom_conaffinity[light.ngeom :].any()
    for b in range(light.nbody):
        assert light.body(b).name == full.body(b).name
    for g in range(light.ngeom):
        assert light.geom(g).name == full.geom(g).name
        if full.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            assert light.geom_type[g] == full.geom_type[g]
            np.testing.assert_array_equal(light.geom_size[g], full.geom_size[g])
        assert light.geom_contype[g] == full.geom_contype[g]
        assert light.geom_conaffinity[g] == full.geom_conaffinity[g]
    with_meshes = dataclasses.replace(scene, collision_model=None)
    a, b = CollisionChecker(scene), CollisionChecker(with_meshes)
    rng = np.random.default_rng(29)
    row_x = scene.row.apples[:, 0]
    for _ in range(200):
        q = {arm: rng.uniform(JOINT_LOWER, JOINT_UPPER) for arm in scene.arms}
        x = rng.uniform(row_x.min() - 1.0, row_x.max())
        assert [(c.geom1, c.geom2) for c in a.contacts(x, q)] == [
            (c.geom1, c.geom2) for c in b.contacts(x, q)
        ]
