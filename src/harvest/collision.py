"""Collision queries through MuJoCo.

A configuration is "in collision" when any arm geom (links, suction tool) comes closer than
the clearance to an obstacle (row capsule or ground) or to the vehicle (deck, pedestals,
bin), or touches another arm geom (its own arm's included), or when a carried apple
touches an obstacle or the vehicle (see scene.py for how margins make this so). scene.py sets the
contact bits and margins that make MuJoCo report exactly those pairs, so a query is one
`mj_kinematics` plus one `mj_collision`, and the answer is whether any contact was found.

Each checker works on its own copy of the model, so switching obstacles or arms off in one
checker (for the obstacle-blind planner, or to look at one arm alone) never leaks into
another.

Geoms are only ever switched *off* or shrunk at run time, never switched on or grown:
MuJoCo's per-body bounding boxes cover only the geoms that could collide when the model was
compiled, at their compiled size, so anything larger later could be missed. (The carried
apple is compiled on, at the largest apple size, and starts switched off here.)

A carried apple is checked at its true size with no clearance: it may come right up to a
branch, the vehicle or an arm, but not into it. The arm and tool keep the full clearance.

MuJoCo skips pairs whose bodies are rigidly welded to each other or to each other's parent.
Besides neighbouring links (which touch at their joint by design), that skips the shoulder
against the vehicle and the tool against wrist 2. Both shapes are round about the joint that
turns them, so those gaps never change; tests/test_collision.py checks this.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import mujoco
import numpy as np

from harvest.kinematics import IKSolution
from harvest.scene import ARM, OBSTACLE, VEHICLE, Scene


@dataclass(frozen=True)
class Contact:
    geom1: str
    geom2: str
    distance: float  # signed gap between the surfaces; below the pair's margin by definition


class CollisionChecker:
    """Answers "is this configuration safe?" for one scene.

    obstacles  False ignores the row's capsules (branches, trunks, wires) but still checks
               the ground, the vehicle and the arms: what the obstacle-blind planner sees.
    arms       which arms take part (default: all in the scene). Arms left out are switched
               off, so pick windows can be computed for one arm alone.
    strict     check the true clearance instead of the planning clearance (which keeps a
               few millimetres more): for the way back from an apple and safety replays.
    """

    def __init__(
        self,
        scene: Scene,
        *,
        obstacles: bool = True,
        arms: Iterable[int] | None = None,
        strict: bool = False,
    ):
        self.scene = scene
        self.model = copy.deepcopy(scene.model)
        self.data = mujoco.MjData(self.model)
        self.arms = tuple(scene.arms if arms is None else arms)
        unknown = set(self.arms) - set(scene.arms)
        if unknown:
            raise ValueError(f"arms {sorted(unknown)} are not in the scene")
        for arm in scene.arms:
            if arm not in self.arms:
                self.model.geom_contype[scene.arm_geoms[arm]] = 0
                self.model.geom_conaffinity[scene.arm_geoms[arm]] = 0
        if not obstacles:
            self.model.geom_contype[scene.obstacle_geoms] = 0
        self.obstacles = obstacles
        # Planning checkers keep the planning clearance the model was compiled with; strict
        # ones shrink obstacle and vehicle margins to the true clearance (see scene.py).
        self.strict = strict
        self.clearance = scene.layout.clearance if strict else scene.layout.planning_clearance
        world = np.concatenate([scene.obstacle_geoms, [scene.ground_geom], scene.vehicle_geoms])
        self.model.geom_margin[world.astype(int)] = self.clearance
        self._is_row = np.zeros(self.model.ngeom, dtype=bool)
        self._is_row[scene.obstacle_geoms] = True
        self.carrying: dict[int, bool] = {}
        for arm in scene.arms:
            self._switch(scene.carried_geom[arm], False)
        self._names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"
            for g in range(self.model.ngeom)
        ]

    # ---------------------------------------------------------------- state

    def _switch(self, geom: int, on: bool) -> None:
        self.model.geom_contype[geom] = ARM if on else 0
        self.model.geom_conaffinity[geom] = (OBSTACLE | VEHICLE | ARM) if on else 0

    def set_carrying(self, arm: int, carrying: bool, radius: float | None = None) -> None:
        """Include (or drop) the apple held in front of an arm's cup in the checks.

        radius  the carried apple's radius (default: the largest the tool may carry)
        """
        if arm not in self.arms:
            raise ValueError(f"arm {arm} is switched off in this checker")
        g = self.scene.carried_geom[arm]
        self._switch(g, carrying)
        self.carrying[arm] = carrying
        if carrying:
            tool = self.scene.layout.tool
            radius = tool.carried_apple_radius if radius is None else radius
            if not 0 < radius <= tool.carried_apple_radius:
                raise ValueError(
                    f"apple radius {radius} is outside (0, {tool.carried_apple_radius}]"
                )
            # A clearance smaller than the apple: obstacles and the vehicle have the
            # clearance as margin, so a contact means the apple's surface touches them.
            self.model.geom_size[g, 0] = max(radius - self.clearance, 1e-4)
            self.model.geom_pos[g, 2] = tool.length + radius

    def set_state(self, vehicle_x: float | None = None, arm_q: Mapping[int, np.ndarray] = {}):
        """Set the vehicle position and any arms' joints. Anything not given keeps its value."""
        if vehicle_x is not None:
            self.data.qpos[self.scene.vehicle_qadr] = vehicle_x
        for arm, q in arm_q.items():
            self.data.qpos[self.scene.arm_qadr[arm]] = q

    # ---------------------------------------------------------------- queries

    def _collide(self) -> None:
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_collision(self.model, self.data)

    def in_collision(
        self, vehicle_x: float | None = None, arm_q: Mapping[int, np.ndarray] = {}
    ) -> bool:
        """True if the configuration (after applying the given changes) is unsafe."""
        self.set_state(vehicle_x, arm_q)
        self._collide()
        return self.data.ncon > 0

    def unsafe_with_and_without_obstacles(
        self, vehicle_x: float | None = None, arm_q: Mapping[int, np.ndarray] = {}
    ) -> tuple[bool, bool]:
        """Two answers from one MuJoCo call: (unsafe, unsafe if the row were ignored).

        The second answer is what an obstacle-blind checker (obstacles=False) would say: only
        contacts that involve none of the row's capsules count. Needs obstacles switched on.
        """
        if not self.obstacles:
            raise ValueError("this checker already ignores the row")
        self.set_state(vehicle_x, arm_q)
        self._collide()
        n = self.data.ncon
        if n == 0:
            return False, False
        touches_row = self._is_row[self.data.contact.geom[:n]].any(axis=1)
        return True, bool(not touches_row.all())

    def contacts(
        self, vehicle_x: float | None = None, arm_q: Mapping[int, np.ndarray] = {}
    ) -> list[Contact]:
        """Every unsafe pair, for debugging and tests."""
        self.set_state(vehicle_x, arm_q)
        self._collide()
        out = []
        for c in self.data.contact[: self.data.ncon]:
            out.append(Contact(self._names[c.geom1], self._names[c.geom2], float(c.dist)))
        return out


# ------------------------------------------------------------------ helpers


def safe_ik(
    checker: CollisionChecker,
    arm: int,
    vehicle_x: float,
    tcp_world: np.ndarray,
    q_ref: np.ndarray | None = None,
) -> list[IKSolution]:
    """IK solutions for a cup pose (world frame) that are collision-free in `checker`.

    Other arms stay where the checker last put them.
    """
    scene = checker.scene
    solutions = scene.kinematics.ik(scene.to_mount(arm, vehicle_x, tcp_world), q_ref)
    return [s for s in solutions if not checker.in_collision(vehicle_x, {arm: s.q})]


def release_configurations(checker: CollisionChecker, arm: int) -> dict[int, np.ndarray]:
    """Collision-free joint angles for the release pose, one per IK branch that has one.

    Releasing in the same branch (arm posture) the apple was picked in saves the arm a
    large reconfiguration, such as flipping its elbow, on the way back.
    """
    scene = checker.scene
    return {s.branch: s.q for s in safe_ik(checker, arm, 0.0, scene.release_pose(0.0))}


def release_configuration(checker: CollisionChecker, arm: int) -> np.ndarray:
    """Joint angles for releasing an apple: cup over the bin, pointing down, elbow up.

    Of the IK solutions for the release pose that are collision-free in `checker`, the one
    with the highest elbow. The pose is fixed to the vehicle, so the vehicle position does
    not matter. (Two arms cannot both be here at once; they share the bin.)
    """
    scene = checker.scene
    elbow_body = scene.model.body(f"arm{arm}/forearm_link").id
    best, best_z = None, -np.inf
    for s in safe_ik(checker, arm, 0.0, scene.release_pose(0.0)):
        checker.set_state(0.0, {arm: s.q})
        mujoco.mj_kinematics(checker.model, checker.data)
        z = checker.data.xpos[elbow_body][2]
        if z > best_z:
            best, best_z = s.q, z
    if best is None:
        raise RuntimeError(f"arm {arm} cannot reach the release pose without a collision")
    return best
