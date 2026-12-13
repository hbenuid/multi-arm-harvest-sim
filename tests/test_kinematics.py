"""
Tests for kinematics: frames shared with MuJoCo, IK, branches and pick poses.

A wrong frame here would silently put every planned pick in the wrong place, so the MuJoCo
model is checked against the closed-form kinematics to 1e-9 m.
"""

import mujoco
import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from ur_analytic_ik import ur5e

from harvest.kinematics import (
    APPROACH_NAMES,
    APPROACH_TILT,
    JOINT_LOWER,
    JOINT_UPPER,
    UR5E_DH,
    ArmKinematics,
    SingularityMargin,
    approach_directions,
    branch_of,
    near_singularity,
    nearest_copy,
    nearest_equivalent,
    pick_pose,
    wrap_angle,
)

joint_angles = st.lists(
    st.floats(min_value=-np.pi, max_value=np.pi, allow_nan=False), min_size=6, max_size=6
).map(np.array)


def site_pose(data, site):
    pose = np.eye(4)
    pose[:3, :3] = data.site_xmat[site].reshape(3, 3)
    pose[:3, 3] = data.site_xpos[site]
    return pose


def away_from_singularities(q, kin=None):
    """
    Skip poses near the three UR singularities, where IK solutions merge.
    """
    if abs(np.sin(q[4])) < 0.1 or abs(np.sin(q[2])) < 0.1:
        return False
    flange = ur5e.forward_kinematics(*q)
    wrist = flange[:3, 3] - UR5E_DH['d6'] * flange[:3, 2]
    return np.hypot(wrist[0], wrist[1]) > UR5E_DH['d4'] + 0.05


# ------------------------------------------------------------------ MuJoCo vs closed form


def test_dh_constants_are_the_ones_the_ik_library_uses():
    # At q = 0 the UR5e flange sits at (a2 + a3, -(d4 + d6), d1 - d5).
    dh = UR5E_DH
    expected = [dh['a2'] + dh['a3'], -(dh['d4'] + dh['d6']), dh['d1'] - dh['d5']]
    np.testing.assert_allclose(
        ur5e.forward_kinematics(0, 0, 0, 0, 0, 0)[:3, 3], expected, atol=1e-12
    )


def test_joint_ranges_match_the_mujoco_model(scene):
    for arm in scene.arms:
        joint_ids = [
            scene.model.joint(f'arm{arm}/{n}').id
            for n in (
                'shoulder_pan_joint',
                'shoulder_lift_joint',
                'elbow_joint',
                'wrist_1_joint',
                'wrist_2_joint',
                'wrist_3_joint',
            )
        ]
        ranges = scene.model.jnt_range[joint_ids]
        np.testing.assert_allclose(ranges[:, 0], JOINT_LOWER, rtol=1e-6)
        np.testing.assert_allclose(ranges[:, 1], JOINT_UPPER, rtol=1e-6)
        assert np.all(scene.model.jnt_limited[joint_ids])


@settings(max_examples=150, deadline=None)
@given(
    q=st.lists(st.floats(-6.2, 6.2), min_size=6, max_size=6).map(np.array),
    vehicle_x=st.floats(-2.0, 8.0),
    arm=st.sampled_from([0, 1]),
)
def test_mujoco_flange_and_cup_poses_match_the_closed_form(scene, q, vehicle_x, arm):
    q[2] = np.clip(q[2], -3.14, 3.14)
    data = mujoco.MjData(scene.model)
    data.qpos[:] = scene.qpos(vehicle_x, {arm: q})
    mujoco.mj_kinematics(scene.model, data)
    mount = scene.mount_pose(arm, vehicle_x)
    np.testing.assert_allclose(
        site_pose(data, scene.flange_site[arm]), mount @ scene.kinematics.fk_flange(q), atol=1e-9
    )
    np.testing.assert_allclose(
        site_pose(data, scene.tcp_site[arm]), mount @ scene.kinematics.fk(q), atol=1e-9
    )


def test_to_mount_inverts_mount_pose(scene):
    pose = pick_pose([1.0, 0.05, 1.5], 0.04, approach_directions()[1], roll=0.3)
    for arm in scene.arms:
        back = scene.mount_pose(arm, 2.5) @ scene.to_mount(arm, 2.5, pose)
        np.testing.assert_allclose(back, pose, atol=1e-12)


# ------------------------------------------------------------------ inverse kinematics


@settings(max_examples=300, deadline=None)
@given(q=joint_angles)
def test_ik_recovers_the_configuration_and_every_answer_is_exact(q):
    assume(away_from_singularities(q))
    kin = ArmKinematics(tool_length=0.15)
    target = kin.fk(q)
    solutions = kin.ik(target)
    assert solutions
    for s in solutions:
        np.testing.assert_allclose(kin.fk(s.q), target, atol=1e-8)
        assert np.all(s.q >= JOINT_LOWER) and np.all(s.q <= JOINT_UPPER)
        assert s.branch == branch_of(s.q)
    matches = [s for s in solutions if np.allclose(wrap_angle(s.q - q), 0, atol=1e-6)]
    assert len(matches) == 1
    assert matches[0].branch == branch_of(q)
    branches = [s.branch for s in solutions]
    assert branches == sorted(set(branches)), 'one solution per branch, sorted'


@settings(max_examples=200, deadline=None)
@given(q=joint_angles, q_ref=st.lists(st.floats(-6.0, 6.0), min_size=6, max_size=6))
def test_ik_picks_the_copy_of_each_joint_nearest_the_reference(q, q_ref):
    assume(away_from_singularities(q))
    q_ref = np.array(q_ref)
    q_ref[2] = np.clip(q_ref[2], -3.0, 3.0)
    kin = ArmKinematics(tool_length=0.15)
    for s in kin.ik(kin.fk(q), q_ref=q_ref):
        np.testing.assert_allclose(kin.fk(s.q), kin.fk(q), atol=1e-8)
        assert np.all(s.q >= JOINT_LOWER) and np.all(s.q <= JOINT_UPPER)
        for j in (0, 1, 3, 4, 5):
            # The nearest copy, unless that copy is outside the joint range.
            other = s.q[j] + (2 * np.pi if s.q[j] < q_ref[j] else -2 * np.pi)
            if JOINT_LOWER[j] <= other <= JOINT_UPPER[j]:
                assert abs(s.q[j] - q_ref[j]) <= abs(other - q_ref[j]) + 1e-9


def test_nearest_equivalent_stays_in_range_and_equivalent():
    rng = np.random.default_rng(0)
    for _ in range(2000):
        q = rng.uniform(-np.pi, np.pi, 6)
        ref = rng.uniform(JOINT_LOWER, JOINT_UPPER)
        out = nearest_equivalent(q, ref)
        assert np.all(out >= JOINT_LOWER) and np.all(out <= JOINT_UPPER)
        np.testing.assert_allclose(wrap_angle(out - q), 0, atol=1e-9)


def test_branches_are_continuous_while_tracking_a_moving_apple():
    # While the vehicle drives on, the cup follows an apple. Within one branch the joints
    # must move smoothly, or a tracked pull could jump between arm postures.
    kin = ArmKinematics(tool_length=0.15)
    apple = np.array([0.15, 0.55, 0.2])  # in the mount frame, at the start
    previous = {}
    for dx in np.linspace(0.0, 0.6, 601):  # 1 mm steps of vehicle travel
        pose = pick_pose(apple - [dx, 0, 0], 0.04, [0.0, 1.0, 0.0])
        current = {s.branch: s.q for s in kin.ik(pose, q_ref=None)}
        for branch, q in current.items():
            if branch in previous:
                step = np.abs(wrap_angle(q - previous[branch]))
                assert step.max() < 0.05, f'branch {branch} jumped by {step.max():.3f} rad'
        previous = current
    assert len(previous) >= 4


# ------------------------------------------------------------------ pick poses


@pytest.mark.parametrize('direction', list(approach_directions()))
@pytest.mark.parametrize('roll', [0.0, 0.7, -2.0])
def test_pick_pose_puts_the_cup_on_the_apple_surface(direction, roll):
    center, radius = np.array([1.0, 0.03, 1.4]), 0.04
    pose = pick_pose(center, radius, direction, roll)
    rot = pose[:3, :3]
    np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-12)
    assert np.linalg.det(rot) == pytest.approx(1.0)
    np.testing.assert_allclose(rot[:, 2], direction, atol=1e-12)
    np.testing.assert_allclose(pose[:3, 3] + radius * direction, center, atol=1e-12)


def test_cup_roll_only_turns_the_last_joint():
    kin = ArmKinematics(tool_length=0.15)
    apple = np.array([0.2, 0.5, 0.3])
    plain = {s.branch: s.q for s in kin.ik(pick_pose(apple, 0.04, [0, 1, 0], roll=0.0))}
    rolled = {s.branch: s.q for s in kin.ik(pick_pose(apple, 0.04, [0, 1, 0], roll=0.8))}
    assert plain and plain.keys() == rolled.keys()
    for b in plain:
        np.testing.assert_allclose(rolled[b][:5], plain[b][:5], atol=1e-9)
        assert abs(wrap_angle(rolled[b][5] - plain[b][5])) == pytest.approx(0.8, abs=1e-9)


def test_approach_directions_tilt_by_the_stated_angle_toward_the_named_side():
    dirs = approach_directions()
    assert dirs.shape == (5, 3) and len(APPROACH_NAMES) == 5
    np.testing.assert_allclose(np.linalg.norm(dirs, axis=1), 1.0)
    straight = dirs[APPROACH_NAMES.index('straight')]
    np.testing.assert_array_equal(straight, [0, 1, 0])  # into the wall
    for name, sign_axis in (
        ('up', (2, 1)),
        ('down', (2, -1)),
        ('forward', (0, 1)),
        ('back', (0, -1)),
    ):
        d = dirs[APPROACH_NAMES.index(name)]
        assert np.degrees(np.arccos(d @ straight)) == pytest.approx(np.degrees(APPROACH_TILT))
        axis, sign = sign_axis
        assert np.sign(d[axis]) == sign
    assert np.all(dirs[:, 1] > 0), 'every direction pushes into the wall'


@settings(max_examples=300, deadline=None)
@given(q=joint_angles)
def test_the_singularity_margin_drops_exactly_the_near_singular_solutions(q):
    kin = ArmKinematics(tool_length=0.15)
    margin = SingularityMargin()
    target = kin.fk(q)
    plain = kin.ik(target)
    filtered = kin.ik(target, margin=margin)
    expected = [s for s in plain if not near_singularity(s.q, margin)]
    assert [s.branch for s in filtered] == [s.branch for s in expected]
    for a, b in zip(filtered, expected, strict=True):
        np.testing.assert_array_equal(a.q, b.q)


def test_near_singularity_flags_each_of_the_three_singularities():
    margin = SingularityMargin()
    fine = np.array([0.3, -1.2, 1.4, -1.0, 1.2, 0.0])
    assert not near_singularity(fine, margin)
    wrist = fine.copy()
    wrist[4] = 0.05  # joints 4 and 6 nearly lined up
    elbow = fine.copy()
    elbow[2] = 0.05  # arm nearly stretched out
    assert near_singularity(wrist, margin) and near_singularity(elbow, margin)
    # Shoulder: put the wrist centre right next to the base axis.
    kin = ArmKinematics(tool_length=0.15)
    solutions = kin.ik(pick_pose([0.0, -0.15, 0.6], 0.0, [0, 0, 1.0]))
    assert solutions
    for s in solutions:
        assert near_singularity(s.q, margin)


def test_nearest_copy_is_the_same_posture_taken_the_short_way_round():
    rng = np.random.default_rng(23)
    kin = ArmKinematics(0.15)
    for _ in range(200):
        q = rng.uniform(JOINT_LOWER, JOINT_UPPER)
        ref = rng.uniform(JOINT_LOWER, JOINT_UPPER)
        near = nearest_copy(q, ref)
        np.testing.assert_allclose(kin.fk(near), kin.fk(q), atol=1e-9)  # same posture
        assert np.all(near >= JOINT_LOWER) and np.all(near <= JOINT_UPPER)
        assert near[2] == q[2]  # the elbow has only one copy
        for j in (0, 1, 3, 4, 5):  # no other copy in range is nearer
            for k in (-1, 1):
                other = near[j] + 2 * np.pi * k
                if JOINT_LOWER[j] <= other <= JOINT_UPPER[j]:
                    assert abs(near[j] - ref[j]) <= abs(other - ref[j]) + 1e-12


def test_the_one_branch_ik_answers_exactly_as_the_full_ik():
    # Following a moving apple asks ik_branch for one branch at every 4 ms sample; it must
    # give exactly what filtering ik() gives, or None when that does.
    from harvest.trips import DEFAULT_MARGIN

    kin = ArmKinematics(tool_length=0.15)
    rng = np.random.default_rng(5)
    found = 0
    for _ in range(3000):
        q = rng.uniform(-np.pi, np.pi, 6)
        target = kin.fk(q)
        target[:3, 3] += rng.normal(0, 0.05, 3) * (rng.random() < 0.3)  # some out of reach
        q_ref = q + rng.normal(0, 0.5, 6) + 2 * np.pi * rng.integers(-1, 2, 6)
        for branch in range(8):
            for margin in (DEFAULT_MARGIN, SingularityMargin(0.0, 0.0, 0.0)):
                every = kin.ik(target, q_ref=q_ref, margin=margin)
                full = [s.q for s in every if s.branch == branch]
                lean = kin.ik_branch(target, branch, q_ref, margin)
                if not full:
                    assert lean is None
                else:
                    np.testing.assert_array_equal(lean, full[0])
                    found += 1
    assert found > 10000
