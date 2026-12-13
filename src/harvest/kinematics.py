"""
UR5e kinematics in the frames of our MuJoCo model, and suction-cup pick poses.

Frames
------
mount   The frame an arm is bolted to, and the base frame of `ur_analytic_ik`. In the
        MuJoCo scene, Menagerie's `base` body sits in this frame turned 180 degrees about z
        (UR's `base` vs `base_link` convention); scene.py attaches it that way.
flange  Menagerie's `attachment_site`: z points out of the tool flange.
tcp     The lip of the suction cup, `tool_length` along the flange z axis. Its z axis is the
        direction the cup pushes into the apple.

tests/test_kinematics.py checks that MuJoCo's flange and cup poses match this module to
1e-9 m, so IK answers can be trusted inside the simulation.

IK branches
-----------
The closed-form IK has up to 8 solutions, one per combination of three binary choices
(shoulder, elbow, wrist). `branch_of` labels a configuration with those choices. Inside a
branch the solution changes smoothly with the target pose (away from singularities), so a
pull that tracks a moving apple must stay in one branch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from ur_analytic_ik import ur5e

# Official UR5e Denavit-Hartenberg parameters (Universal Robots), the ones ur_analytic_ik
# uses. Menagerie rounds some of them to the millimetre; scene.py sets the exact values.
UR5E_DH = {'d1': 0.1625, 'a2': -0.425, 'a3': -0.3922, 'd4': 0.1333, 'd5': 0.0997, 'd6': 0.0996}

# Joint ranges of the Menagerie model: +-360 degrees on every joint as on the real UR5e,
# except the elbow, which is limited to +-180 degrees (as in UR's own ROS description).
# tests/test_kinematics.py checks these against the MuJoCo model.
JOINT_LOWER = np.array([-6.28319, -6.28319, -3.1415, -6.28319, -6.28319, -6.28319])
JOINT_UPPER = -JOINT_LOWER
_WRAPPABLE = np.array([True, True, False, True, True, True])  # joints with a 2*pi choice
# The same, as Python floats, for ArmKinematics.ik_branch.
_LOWER, _UPPER, _WRAP = JOINT_LOWER.tolist(), JOINT_UPPER.tolist(), _WRAPPABLE.tolist()
_TWO_PI = 2 * math.pi
_D4 = UR5E_DH['d4']

# Approach directions for the suction cup. "straight" pushes straight into the wall (+y);
# the others tilt it by APPROACH_TILT so the cup points up, down, forward (+x, the driving
# direction) or back.
APPROACH_TILT = np.deg2rad(25.0)
APPROACH_NAMES = ('straight', 'up', 'down', 'forward', 'back')


def approach_directions(tilt: float = APPROACH_TILT) -> np.ndarray:
    """
    Unit vectors (5, 3) in the world frame, in the order of APPROACH_NAMES.
    """
    c, s = np.cos(tilt), np.sin(tilt)
    return np.array(
        [
            [0.0, 1.0, 0.0],
            [0.0, c, s],
            [0.0, c, -s],
            [s, c, 0.0],
            [-s, c, 0.0],
        ]
    )


def wrap_angle(a):
    """
    Wrap to [-pi, pi).
    """
    return np.mod(np.asarray(a) + np.pi, 2 * np.pi) - np.pi


def pick_pose(center, radius: float, direction, roll: float = 0.0) -> np.ndarray:
    """
    Pose (4x4) of the cup lip touching an apple, pushing along `direction`.

    The cup lip sits on the apple surface, on the line through the apple centre. `roll`
    turns the cup about its own axis; since the cup lies on the last joint's axis this only
    changes the last joint angle, never reachability or collisions.
    """
    z = np.asarray(direction, dtype=float)
    z = z / np.linalg.norm(z)
    down = np.array([0.0, 0.0, -1.0])
    x = down - (down @ z) * z
    if np.linalg.norm(x) < 1e-9:  # pushing straight up or down
        x = np.array([1.0, 0.0, 0.0]) - z[0] * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    cr, sr = np.cos(roll), np.sin(roll)
    x, y = cr * x + sr * y, -sr * x + cr * y
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2] = x, y, z
    pose[:3, 3] = np.asarray(center, dtype=float) - radius * z
    return pose


def translation(p) -> np.ndarray:
    """
    A 4x4 pose that moves by p without turning.
    """
    pose = np.eye(4)
    pose[:3, 3] = p
    return pose


def invert_pose(pose: np.ndarray) -> np.ndarray:
    """
    The inverse of a 4x4 rigid pose.
    """
    inv = np.eye(4)
    inv[:3, :3] = pose[:3, :3].T
    inv[:3, 3] = -pose[:3, :3].T @ pose[:3, 3]
    return inv


def wrist_center(flange_pose: np.ndarray) -> np.ndarray:
    """
    Centre of the wrist-2 joint for a flange pose; the same for every IK solution.
    """
    return flange_pose[:3, 3] - UR5E_DH['d6'] * flange_pose[:3, 2]


def _branches(q: np.ndarray, wrist: np.ndarray) -> np.ndarray:
    """
    Branch labels of configurations q (n, 6) that all put the wrist centre at `wrist`.
    """
    shoulder = wrap_angle(q[:, 0] - np.arctan2(wrist[0], -wrist[1])) >= 0
    elbow = q[:, 2] >= 0
    wrist_flip = np.sin(q[:, 4]) >= 0
    return 4 * shoulder.astype(int) + 2 * elbow.astype(int) + wrist_flip.astype(int)


def branch_of(q) -> int:
    """
    IK branch label 0-7 of a configuration: 4*shoulder + 2*elbow + wrist.

    Each bit is the sign choice the closed-form IK makes (Hawkins' UR derivation, the one
    ur_analytic_ik implements): shoulder = which side of the wrist centre the first joint
    takes, elbow = sign of joint 3, wrist = sign of sin(joint 5).
    """
    q = np.asarray(q, dtype=float)
    wrist = wrist_center(ur5e.forward_kinematics(*q))
    return int(_branches(q[None, :], wrist)[0])


@dataclass(frozen=True)
class SingularityMargin:
    """
    How far a configuration must stay from the UR5e's three singularities.

    Near a singularity, following a target that moves smoothly takes very fast joint
    motion, which a real arm cannot do; the arm must keep away from these poses.
    """

    wrist: float = 0.1  # |sin(joint 5)| at least this: joints 4 and 6 not lined up
    elbow: float = 0.1  # |sin(joint 3)| at least this: arm not fully stretched or folded
    shoulder: float = 0.05  # wrist centre at least this far beyond d4 from the base axis


def near_singularity(q, margin: SingularityMargin = SingularityMargin()) -> bool:
    """
    Whether q is within the margins of a wrist, elbow or shoulder singularity.
    """
    q = np.asarray(q, dtype=float)
    if abs(np.sin(q[4])) < margin.wrist or abs(np.sin(q[2])) < margin.elbow:
        return True
    wrist = wrist_center(ur5e.forward_kinematics(*q))
    return bool(np.hypot(wrist[0], wrist[1]) < UR5E_DH['d4'] + margin.shoulder)


@dataclass(frozen=True)
class IKSolution:
    """
    One inverse kinematics solution: joint angles and the branch they are in.
    """

    q: np.ndarray  # (6,) joint angles within the joint ranges
    branch: int  # see branch_of


class ArmKinematics:
    """
    Forward and inverse kinematics of one UR5e with a suction tool, in its mount frame.
    """

    def __init__(self, tool_length: float):
        self.tool_length = float(tool_length)
        self._flange_to_tcp = translation([0.0, 0.0, self.tool_length])
        self._tcp_to_flange = translation([0.0, 0.0, -self.tool_length])

    def fk_flange(self, q) -> np.ndarray:
        """
        The pose of the flange in the arm base frame.
        """
        return ur5e.forward_kinematics(*np.asarray(q, dtype=float))

    def fk(self, q) -> np.ndarray:
        """
        Cup-lip pose in the mount frame.
        """
        return self.fk_flange(q) @ self._flange_to_tcp

    def ik(
        self,
        tcp_pose: np.ndarray,
        q_ref=None,
        margin: SingularityMargin | None = None,
    ) -> list[IKSolution]:
        """
        All IK solutions for a cup-lip pose (mount frame) that lie within the joint ranges.

        A joint with a +-360 degree range can reach every angle in two ways; the one nearest
        `q_ref` is used (or the one in [-pi, pi) without a reference). With a `margin`,
        solutions near a singularity are dropped. Solutions are sorted by branch.
        """
        flange = np.ascontiguousarray(tcp_pose @ self._tcp_to_flange)
        raw = ur5e.inverse_kinematics(flange)
        if not raw:
            return []
        q = np.array(raw)
        wrist = wrist_center(flange)
        if margin is not None and np.hypot(wrist[0], wrist[1]) < UR5E_DH['d4'] + margin.shoulder:
            return []
        branches = _branches(q, wrist)
        q = wrap_angle(q)
        if q_ref is not None:  # the elbow keeps its only copy, in [-pi, pi)
            q = np.where(_WRAPPABLE, nearest_equivalent(q, q_ref), q)
        keep = np.all((q >= JOINT_LOWER) & (q <= JOINT_UPPER), axis=1)
        if margin is not None:
            keep &= np.abs(np.sin(q[:, 4])) >= margin.wrist
            keep &= np.abs(np.sin(q[:, 2])) >= margin.elbow
        order = np.argsort(branches, kind='stable')
        return [IKSolution(q=q[i], branch=int(branches[i])) for i in order if keep[i]]

    def ik_branch(
        self, tcp_pose: np.ndarray, branch: int, q_ref, margin: SingularityMargin
    ) -> np.ndarray | None:
        """
        The solution in one branch, as `ik(tcp_pose, q_ref, margin)` would give it (its
        first in that branch), or None: following a moving apple asks for one branch at
        every 4 ms sample, so the rest is skipped. The same arithmetic in plain Python
        floats (tests/test_kinematics.py checks it against `ik`).
        """
        flange = np.ascontiguousarray(tcp_pose @ self._tcp_to_flange)
        raw = ur5e.inverse_kinematics(flange)
        if not raw:
            return None
        wx, wy = wrist_center(flange)[:2].tolist()
        if math.hypot(wx, wy) < _D4 + margin.shoulder:
            return None
        heading = math.atan2(wx, -wy)
        ref = q_ref.tolist() if isinstance(q_ref, np.ndarray) else [float(a) for a in q_ref]
        for solution in raw:
            q = solution.tolist()
            shoulder = ((q[0] - heading + math.pi) % _TWO_PI - math.pi) >= 0
            if 4 * shoulder + 2 * (q[2] >= 0) + (math.sin(q[4]) >= 0) != branch:
                continue
            out = []
            for j in range(6):
                a = (q[j] + math.pi) % _TWO_PI - math.pi  # wrap_angle
                if _WRAP[j]:  # nearest_equivalent
                    a = ref[j] + ((a - ref[j] + math.pi) % _TWO_PI - math.pi)
                    if a > _UPPER[j]:
                        a -= _TWO_PI
                    if a < _LOWER[j]:
                        a += _TWO_PI
                out.append(a)
            if all(_LOWER[j] <= out[j] <= _UPPER[j] for j in range(6)) and (
                abs(math.sin(out[4])) >= margin.wrist and abs(math.sin(out[2])) >= margin.elbow
            ):
                return np.array(out)
        return None


def nearest_copy(q, q_ref) -> np.ndarray:
    """
    The same arm posture as q, with each joint angle that has a second copy within its
    range (all but the elbow) taken nearest to q_ref.

    A goal far from the arm in joint angles can be the same posture as one close by: moving
    to the near copy is the short way round, and the far one can be blocked (a full turn
    of the shoulder sweeps the upper arm through the deck).
    """
    return np.where(_WRAPPABLE, nearest_equivalent(q, q_ref), np.asarray(q, dtype=float))


def nearest_equivalent(q, q_ref) -> np.ndarray:
    """
    q shifted by multiples of 2*pi to lie nearest q_ref, kept inside the joint ranges.
    """
    q = np.asarray(q, dtype=float)
    q_ref = np.asarray(q_ref, dtype=float)
    shifted = q_ref + wrap_angle(q - q_ref)
    # The nearest copy can fall just outside a range when q_ref is near a limit.
    shifted = np.where(shifted > JOINT_UPPER, shifted - 2 * np.pi, shifted)
    shifted = np.where(shifted < JOINT_LOWER, shifted + 2 * np.pi, shifted)
    return shifted
