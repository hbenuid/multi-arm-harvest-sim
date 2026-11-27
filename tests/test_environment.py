"""Checks that every library the project relies on works, not just that it imports.

If one of these fails after an upgrade, fix it before trusting any result.
"""

import mujoco
import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from harvest.paths import UR5E_SCENE_XML, UR5E_XML

UR5E_JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]


# ---------------------------------------------------------------- MuJoCo + UR5e


@pytest.fixture(scope="module")
def ur5e_model():
    return mujoco.MjModel.from_xml_path(str(UR5E_XML))


def test_ur5e_has_six_named_joints(ur5e_model):
    names = [mujoco.mj_id2name(ur5e_model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(6)]
    assert ur5e_model.nq == 6
    assert names == UR5E_JOINTS


def test_ur5e_collision_shapes_are_cheap_primitives(ur5e_model):
    # Collision geoms are the ones that can collide (contype or conaffinity set).
    colliding = [
        i
        for i in range(ur5e_model.ngeom)
        if ur5e_model.geom_contype[i] or ur5e_model.geom_conaffinity[i]
    ]
    assert len(colliding) >= 8
    allowed = {int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_CYLINDER)}
    assert {int(ur5e_model.geom_type[i]) for i in colliding} <= allowed


def test_offscreen_render_produces_an_image():
    model = mujoco.MjModel.from_xml_path(str(UR5E_SCENE_XML))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, 120, 160) as renderer:
        renderer.update_scene(data)
        image = renderer.render()
    assert image.shape == (120, 160, 3)
    assert image.std() > 1.0  # not a blank frame


# ------------------------------------------------------------- analytic IK


def _angle_diff(a, b):
    return np.mod(a - b + np.pi, 2 * np.pi) - np.pi


joint_angles = st.lists(
    st.floats(min_value=-np.pi, max_value=np.pi, allow_nan=False), min_size=6, max_size=6
).map(np.array)


@settings(max_examples=200, deadline=None)
@given(q=joint_angles)
def test_analytic_ik_inverts_forward_kinematics(q):
    from ur_analytic_ik import ur5e

    # Stay away from the three UR singularities, where IK solutions merge or vanish.
    assume(abs(np.sin(q[4])) > 0.1)  # wrist
    assume(abs(np.sin(q[2])) > 0.1)  # elbow fully stretched or folded
    pose = ur5e.forward_kinematics(*q)
    assume(np.hypot(pose[0, 3], pose[1, 3]) > 0.15)  # wrist above the shoulder axis

    solutions = ur5e.inverse_kinematics(pose)
    assert len(solutions) >= 1
    for solution in solutions:
        np.testing.assert_allclose(ur5e.forward_kinematics(*solution), pose, atol=1e-6)
    assert any(np.allclose(_angle_diff(s, q), 0, atol=1e-5) for s in solutions)


# ------------------------------------------------------------------- OMPL


def test_ompl_rrt_connect_plans_around_an_obstacle():
    from ompl import base as ob
    from ompl import geometric as og
    from ompl import util as ou

    ou.setLogLevel(ou.LOG_WARN)
    dim = 6
    space = ob.RealVectorStateSpace(dim)
    bounds = ob.RealVectorBounds(dim)
    bounds.setLow(-np.pi)
    bounds.setHigh(np.pi)
    space.setBounds(bounds)

    def outside_box(state):  # a box obstacle in the middle of joint space
        return not all(abs(state[i]) < 0.5 for i in range(dim))

    setup = og.SimpleSetup(space)
    setup.setStateValidityChecker(outside_box)
    start, goal = space.allocState(), space.allocState()
    for i in range(dim):
        start[i], goal[i] = -1.0, 1.0
    setup.setStartAndGoalStates(start, goal)
    setup.setPlanner(og.RRTConnect(setup.getSpaceInformation()))

    assert setup.solve(2.0)
    path = setup.getSolutionPath()
    path.interpolate(200)
    states = [[path.getState(k)[i] for i in range(dim)] for k in range(path.getStateCount())]
    assert np.allclose(states[0], -1.0) and np.allclose(states[-1], 1.0)
    assert all(outside_box(s) for s in states)


# ---------------------------------------------------------------- TOPP-RA


def test_toppra_timing_respects_joint_limits():
    import toppra as ta
    import toppra.algorithm as algo
    import toppra.constraint as constraint

    ta.setup_logging("WARNING")
    waypoints = np.array([[0, 0, 0, 0, 0, 0], [1, 0.5, -0.5, 0.2, 0, 1], [1.5, 1, 0, 0, 0.5, 0]])
    path = ta.SplineInterpolator(np.linspace(0, 1, len(waypoints)), waypoints)
    vmax, amax = np.full(6, np.pi), np.full(6, 8.0)
    instance = algo.TOPPRA(
        [
            constraint.JointVelocityConstraint(np.column_stack([-vmax, vmax])),
            constraint.JointAccelerationConstraint(np.column_stack([-amax, amax])),
        ],
        path,
        parametrizer="ParametrizeConstAccel",
    )
    trajectory = instance.compute_trajectory()
    assert trajectory is not None and trajectory.duration > 0

    t = np.linspace(0, trajectory.duration, 500)
    np.testing.assert_allclose(trajectory(t[0]), waypoints[0], atol=1e-6)
    np.testing.assert_allclose(trajectory(t[-1]), waypoints[-1], atol=1e-6)
    assert np.all(np.abs(trajectory(t, 1)) <= vmax * 1.01)
