"""
Collision queries through MuJoCo.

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
from harvest.orchard import RowConfig
from harvest.scene import ARM, JOINT_NAMES, OBSTACLE, VEHICLE, Scene

SPHERE = int(mujoco.mjtGeom.mjGEOM_SPHERE)
CAPSULE = int(mujoco.mjtGeom.mjGEOM_CAPSULE)
CYLINDER = int(mujoco.mjtGeom.mjGEOM_CYLINDER)


@dataclass(frozen=True)
class Contact:
    """
    Two geoms closer than their margin, and the signed gap between them.
    """

    geom1: str
    geom2: str
    distance: float  # signed gap between the surfaces; below the pair's margin by definition


class CollisionChecker:
    """
    Answers "is this configuration safe?" for one scene.

    obstacles  False ignores the row's capsules (branches, trunks, wires) but still checks
               the ground, the vehicle and the arms: what the obstacle-blind planner sees.
    arms       which arms take part (default: all in the scene). Arms left out are switched
               off, so pick windows can be computed for one arm alone.
    strict     check the true clearance instead of the planning clearance (which keeps a
               few millimetres more): for the way back from an apple and safety replays.
    touch      no clearance at all: only actual contact counts. What sets off a real arm's
               protective stop; used to find where an obstacle-blind plan hits something.
    """

    def __init__(
        self,
        scene: Scene,
        *,
        obstacles: bool = True,
        arms: Iterable[int] | None = None,
        strict: bool = False,
        touch: bool = False,
    ):
        self.scene = scene
        self.model = copy.deepcopy(scene.collision_model or scene.model)
        self.data = mujoco.MjData(self.model)
        self.arms = tuple(scene.arms if arms is None else arms)
        unknown = set(self.arms) - set(scene.arms)
        if unknown:
            raise ValueError(f'arms {sorted(unknown)} are not in the scene')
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
        if touch:
            self.clearance = 0.0
        world = np.concatenate([scene.obstacle_geoms, [scene.ground_geom], scene.vehicle_geoms])
        self.model.geom_margin[world.astype(int)] = self.clearance
        self._is_row = np.zeros(self.model.ngeom, dtype=bool)
        self._is_row[scene.obstacle_geoms] = True
        self.carrying: dict[int, bool] = {}
        for arm in scene.arms:
            self._switch(scene.carried_geom[arm], False)
        self._names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) or f'geom{g}'
            for g in range(self.model.ngeom)
        ]

    # ---------------------------------------------------------------- state

    def _switch(self, geom: int, on: bool) -> None:
        self.model.geom_contype[geom] = ARM if on else 0
        self.model.geom_conaffinity[geom] = (OBSTACLE | VEHICLE | ARM) if on else 0

    def set_carrying(self, arm: int, carrying: bool, radius: float | None = None) -> None:
        """
        Include (or drop) the apple held in front of an arm's cup in the checks.

        radius  the carried apple's radius (default: the largest the tool may carry)
        """
        if arm not in self.arms:
            raise ValueError(f'arm {arm} is switched off in this checker')
        if carrying and self.clearance == 0.0:
            # Its sphere would have to grow past its compiled size, which MuJoCo's bounding
            # boxes may miss. A carried apple may brush past branches anyway.
            raise ValueError('a touch checker does not check carried apples')
        g = self.scene.carried_geom[arm]
        self._switch(g, carrying)
        self.carrying[arm] = carrying
        if carrying:
            tool = self.scene.layout.tool
            radius = tool.carried_apple_radius if radius is None else radius
            if not 0 < radius <= tool.carried_apple_radius:
                raise ValueError(
                    f'apple radius {radius} is outside (0, {tool.carried_apple_radius}]'
                )
            # A clearance smaller than the apple: obstacles and the vehicle have the
            # clearance as margin, so a contact means the apple's surface touches them.
            self.model.geom_size[g, 0] = max(radius - self.clearance, 1e-4)
            self.model.geom_pos[g, 2] = tool.length + radius

    def set_state(self, vehicle_x: float | None = None, arm_q: Mapping[int, np.ndarray] = {}):
        """
        Set the vehicle position and any arms' joints. Anything not given keeps its value.
        """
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
        """
        True if the configuration (after applying the given changes) is unsafe.
        """
        self.set_state(vehicle_x, arm_q)
        self._collide()
        return self.data.ncon > 0

    def arm_in_collision(self, vehicle_x: float, arm: int, q) -> bool:
        """
        in_collision for one arm's joints at one vehicle position, without the general
        bookkeeping: the call planning and replays make millions of times.
        """
        qpos = self.data.qpos
        qpos[self.scene.vehicle_qadr] = vehicle_x
        qpos[self.scene.arm_qadr[arm]] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_collision(self.model, self.data)
        return self.data.ncon > 0

    def unsafe_with_and_without_obstacles(
        self, vehicle_x: float | None = None, arm_q: Mapping[int, np.ndarray] = {}
    ) -> tuple[bool, bool]:
        """
        Two answers from one MuJoCo call: (unsafe, unsafe if the row were ignored).

        The second answer is what an obstacle-blind checker (obstacles=False) would say: only
        contacts that involve none of the row's capsules count. Needs obstacles switched on.
        """
        if not self.obstacles:
            raise ValueError('this checker already ignores the row')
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
        """
        Every unsafe pair, for debugging and tests.
        """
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
    """
    IK solutions for a cup pose (world frame) that are collision-free in `checker`.

    Other arms stay where the checker last put them.
    """
    scene = checker.scene
    solutions = scene.kinematics.ik(scene.to_mount(arm, vehicle_x, tcp_world), q_ref)
    return [s for s in solutions if not checker.in_collision(vehicle_x, {arm: s.q})]


def release_configurations(checker: CollisionChecker, arm: int) -> dict[int, np.ndarray]:
    """
    Collision-free joint angles for the arm's release pose, one per IK branch that has one.

    Releasing in the same branch (arm posture) the apple was picked in saves the arm a
    large reconfiguration, such as flipping its elbow, on the way back.
    """
    scene = checker.scene
    return {s.branch: s.q for s in safe_ik(checker, arm, 0.0, scene.release_pose(arm, 0.0))}


def _highest_elbow(checker: CollisionChecker, arm: int, solutions) -> np.ndarray | None:
    elbow_body = checker.scene.model.body(f'arm{arm}/forearm_link').id
    best, best_z = None, -np.inf
    for s in solutions:
        checker.set_state(0.0, {arm: s.q})
        mujoco.mj_kinematics(checker.model, checker.data)
        z = checker.data.xpos[elbow_body][2]
        if z > best_z:
            best, best_z = s.q, z
    return best


def release_configuration(checker: CollisionChecker, arm: int) -> np.ndarray:
    """
    Joint angles for releasing an apple: cup over the arm's share of the bin, pointing
    down, elbow up.

    Of the IK solutions for the release pose that are collision-free in `checker`, the one
    with the highest elbow. The pose is fixed to the vehicle, so the vehicle position does
    not matter. Each arm has its own drop spot (HarvesterLayout.drop_point), so two arms
    can release at the same time in most postures; the arm-to-arm check decides.
    """
    best = _highest_elbow(
        checker, arm, safe_ik(checker, arm, 0.0, checker.scene.release_pose(arm, 0.0))
    )
    if best is None:
        raise RuntimeError(f'arm {arm} cannot reach the release pose without a collision')
    return best


def wall_side_extent(checker: CollisionChecker, arm: int, q) -> float:
    """
    How close to the wall (largest y, vehicle frame) any part of the arm comes at q.

    Exact for the capsules and spheres the arm is built from, and an upper bound for its
    two cylinders (measured as the capsule around them). The carried apple counts, at its
    true size, while the checker has it switched on. Vehicle position does not matter.
    """
    scene = checker.scene
    checker.set_state(0.0, {arm: q})
    mujoco.mj_kinematics(checker.model, checker.data)
    geoms = list(scene.arm_geoms[arm])
    if checker.carrying.get(arm):
        geoms.append(scene.carried_geom[arm])
    m, d = checker.model, checker.data
    out = -np.inf
    for g in geoms:
        kind = int(m.geom_type[g])
        r = m.geom_size[g, 0]
        if g == scene.carried_geom[arm]:
            r += checker.clearance  # its sphere is a clearance smaller (see set_carrying)
        if kind == SPHERE:
            h = 0.0
        elif kind in (CAPSULE, CYLINDER):
            h = m.geom_size[g, 1]
        else:
            raise ValueError(f'geom {m.geom(g).name}: type {kind} is not handled')
        axis_y = d.geom_xmat[g].reshape(3, 3)[1, 2]
        out = max(out, d.geom_xpos[g][1] + h * abs(axis_y) + r)
    return float(out)


def idle_limit_y(scene) -> float:
    """
    An arm that waits still must stay behind this plane (vehicle frame y).

    The row slides past an arm that holds still on the vehicle. Behind this plane nothing
    the row can grow comes within the planning clearance (orchard.RowConfig.aisle_reach),
    so a pose behind it is safe at every vehicle position, in every row.
    """
    config = scene.row.config if scene.row is not None else RowConfig()
    return -(config.aisle_reach + scene.layout.planning_clearance)


def _parking_solutions(checker: CollisionChecker, arm: int):
    scene = checker.scene
    limit = idle_limit_y(scene)
    return [
        s
        for s in safe_ik(checker, arm, 0.0, scene.park_pose(arm, 0.0))
        if wall_side_extent(checker, arm, s.q) <= limit
    ]


def parking_configuration(checker: CollisionChecker, arm: int) -> np.ndarray:
    """
    Joint angles for parking an idle arm out of the other arms' way.

    The cup points down over the deck on the arm's outer side (HarvesterLayout.park_point).
    Of the IK solutions that are collision-free in `checker` and keep the whole arm behind
    idle_limit_y (so the row can slide past it), the one with the highest elbow.
    """
    best = _highest_elbow(checker, arm, _parking_solutions(checker, arm))
    if best is None:
        raise RuntimeError(f'arm {arm} cannot reach its parking pose safely')
    return best


def parking_configurations(checker: CollisionChecker, arm: int) -> dict[int, np.ndarray]:
    """
    The parking pose in every IK branch (arm posture) that reaches it safely.

    An arm cannot change some postures (flip its elbow, say) without stretching out
    towards the row, so an arm that picked in another posture than the preferred parking
    one parks in its own posture instead.
    """
    return {s.branch: s.q for s in _parking_solutions(checker, arm)}


# ------------------------------------------------------------------ arm to arm


def lever_bounds(scene: Scene, arm: int) -> np.ndarray:
    """
    For each of the arm's six joints, a bound on how far any part of the arm beyond it
    (links, tool, and a carried apple of the largest size) can be from its axis.

    When joint j turns by dq_j, no point of the arm moves farther than
    sum_j bound_j * |dq_j|, in any posture: each joint swings a point about its axis, at a
    distance of at most bound_j. Built from the model's fixed offsets with the triangle
    inequality, so it holds in every posture (tests/test_collision.py checks it).
    """
    m = scene.model
    tool = scene.layout.tool
    reach = {
        g: float(np.linalg.norm(m.geom_pos[g]) + m.geom_rbound[g]) for g in scene.arm_geoms[arm]
    }
    # The carried apple sits on the cup axis, its centre one radius past the lip.
    reach[scene.carried_geom[arm]] = tool.length + 2 * tool.carried_apple_radius
    out = np.zeros(6)
    for k, name in enumerate(JOINT_NAMES):
        joint = m.joint(f'arm{arm}/{name}').id
        body = m.jnt_bodyid[joint]
        for g, r in reach.items():
            path, b = 0.0, m.geom_bodyid[g]
            while b != body and b > 0:
                path += float(np.linalg.norm(m.body_pos[b]))
                b = m.body_parentid[b]
            if b == body:  # the geom is on this joint's body or beyond it
                out[k] = max(out[k], float(np.linalg.norm(m.jnt_pos[joint])) + path + r)
    return out


class ArmGapChecker:
    """
    The arm-to-arm check: how far apart different arms, and the apples they carry, are.

    Two arms must stay the clearance apart (2 cm, the margin for sensing and timing error;
    strict) or the planning clearance (a few millimetres more; for choosing what to try),
    and so must an apple one of them carries, at its true size. An arm's own parts are the
    CollisionChecker's job, as are obstacles and the vehicle.

    Every pair of geoms on two different arms is measured on its own with MuJoCo's pairwise
    distance function (mj_geomDistance): no broadphase, bounding box or skipped pair can
    hide a contact, and the gap comes out exactly, which tells timed checks how far they
    may step (coordination.first_clash). All arms ride on the vehicle, so its position
    never matters here.
    """

    def __init__(self, scene, *, strict: bool = False, arms: Iterable[int] | None = None):
        # Arm to arm never involves the row: measure on the scene without it (the same gaps,
        # much faster on long rows; Scene.without_row), keeping the row's apple sizes for
        # apples at a cup.
        self.apple_radii = None if scene.row is None else scene.row.apple_radii
        scene = scene.without_row()
        self.scene = scene
        self.model = copy.deepcopy(scene.collision_model or scene.model)
        self.data = mujoco.MjData(self.model)
        self.arms = tuple(scene.arms if arms is None else arms)
        unknown = set(self.arms) - set(scene.arms)
        if unknown:
            raise ValueError(f'arms {sorted(unknown)} are not in the scene')
        self.strict = strict
        self.clearance = scene.layout.clearance if strict else scene.layout.planning_clearance
        self.carried: dict[int, float | None] = {arm: None for arm in self.arms}
        self._pair_arrays: dict = {}  # (arms, involving, which carry) -> pairs, as an array
        self.levers = {arm: lever_bounds(scene, arm) for arm in self.arms}
        self._fromto = np.zeros(6)
        self._names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) or f'geom{g}'
            for g in range(self.model.ngeom)
        ]

    def set_carrying(self, arm: int, radius: float | None) -> None:
        """
        The apple held in front of an arm's cup: its radius, or None for none.
        """
        if arm not in self.arms:
            raise ValueError(f'arm {arm} is not checked here')
        if radius is not None:
            tool = self.scene.layout.tool
            if not 0 < radius <= tool.carried_apple_radius:
                raise ValueError(
                    f'apple radius {radius} is outside (0, {tool.carried_apple_radius}]'
                )
            g = self.scene.carried_geom[arm]
            # True size (no shrinking: this pair check has no margins and no bounding boxes).
            self.model.geom_size[g, 0] = radius
            self.model.geom_rbound[g] = radius
            self.model.geom_pos[g, 2] = tool.length + radius
        self.carried[arm] = radius

    def set_state(self, arm_q: Mapping[int, np.ndarray]) -> None:
        """
        Put each named arm at its joint angles.
        """
        for arm, q in arm_q.items():
            self.data.qpos[self.scene.arm_qadr[arm]] = q

    def _geoms(self, arm: int) -> list[int]:
        out = list(self.scene.arm_geoms[arm])
        if self.carried[arm] is not None:
            out.append(self.scene.carried_geom[arm])
        return out

    def pairs(
        self, among: Iterable[int] | None = None, involving: int | None = None
    ) -> list[tuple[int, int]]:
        """
        Every geom pair measured: one geom on each of two different arms (of `among`,
        default all; with `involving`, only pairs that include that arm).
        """
        arms = self.arms if among is None else tuple(a for a in self.arms if a in set(among))
        out = []
        for i, a in enumerate(arms):
            for b in arms[i + 1 :]:
                if involving is None or involving in (a, b):
                    out += [(ga, gb) for ga in self._geoms(a) for gb in self._geoms(b)]
        return out

    def closest(
        self, arm_q: Mapping[int, np.ndarray] = {}, involving: int | None = None
    ) -> tuple[float, str, str]:
        """
        (gap, geom, geom): the smallest gap between two of the given arms (all arms if
        none are given) and the pair it is between.

        Negative when they overlap. Gaps above 10 m are reported as 10 m.
        """
        self.set_state(arm_q)
        mujoco.mj_kinematics(self.model, self.data)
        best, pair = 10.0, (-1, -1)
        # Only the arms whose postures were given: any other arm is wherever an earlier
        # query left it, so measuring it would answer a question nobody asked.
        among = tuple(sorted(arm_q)) if arm_q else None
        key = (among, involving, tuple(self.carried[a] is not None for a in self.arms))
        p = self._pair_arrays.get(key)
        if p is None:  # the same few sets of pairs come up again and again
            p = self._pair_arrays[key] = np.array(self.pairs(among, involving), dtype=int)
        if not len(p):
            return best, '', ''
        # A cheap first pass: two parts cannot be closer than their bounding spheres. Pairs
        # are measured from the smallest such bound up, and the rest skipped once no bound
        # is below the best gap found: the answer is still exact.
        centers, radii = self.data.geom_xpos, self.model.geom_rbound
        bound = (
            np.linalg.norm(centers[p[:, 0]] - centers[p[:, 1]], axis=1)
            - radii[p[:, 0]]
            - radii[p[:, 1]]
        )
        for k in np.argsort(bound):
            if bound[k] >= best:
                break
            ga, gb = int(p[k, 0]), int(p[k, 1])
            gap = mujoco.mj_geomDistance(self.model, self.data, ga, gb, 10.0, self._fromto)
            if gap < best:
                best, pair = gap, (ga, gb)
        names = tuple(self._names[g] if g >= 0 else '' for g in pair)
        return float(best), names[0], names[1]

    def gap(self, arm_q: Mapping[int, np.ndarray] = {}, involving: int | None = None) -> float:
        """
        The smallest gap between the arms, or between one arm and the rest.
        """
        return self.closest(arm_q, involving)[0]

    def clear_of(self, arm: int, others, at_least: float):
        """
        A test q -> whether `arm` at q is at least `at_least` from each other arm in
        each of the given postures (`others`: (other arm, q) pairs). The same answer as
        apart({arm: q, other: q_other}, at_least) for every pair, but much faster when
        asked often: the other arms' parts are placed once, every bounding-sphere bound
        against all of them is one array operation, and only parts whose bounds come
        closer than `at_least` are measured exactly.
        """
        m, d = self.model, self.data
        mine = np.array(self._geoms(arm))
        r_mine = m.geom_rbound[mine]
        placed = []  # per other arm: its geoms, and their poses in each posture given
        by_arm: dict[int, list] = {}
        for other, q in others:
            by_arm.setdefault(other, []).append(q)
        for other, qs in by_arm.items():
            geoms = np.array(self._geoms(other))
            pos = np.empty((len(qs), len(geoms), 3))
            rot = np.empty((len(qs), len(geoms), 9))
            for k, q in enumerate(qs):
                self.set_state({other: q})
                mujoco.mj_kinematics(m, d)
                pos[k], rot[k] = d.geom_xpos[geoms], d.geom_xmat[geoms]
            placed.append((geoms, pos, rot, m.geom_rbound[geoms]))

        def clear(q) -> bool:
            self.set_state({arm: q})
            mujoco.mj_kinematics(m, d)
            centers = d.geom_xpos[mine].copy()
            for geoms, pos, rot, radii in placed:
                gap = centers[None, :, None, :] - pos[:, None, :, :]
                bound = np.linalg.norm(gap, axis=-1) - r_mine[None, :, None] - radii[None, None, :]
                current = -1
                for k, i, j in np.argwhere(bound < at_least):
                    if k != current:  # put the other arm in posture k
                        d.geom_xpos[geoms], d.geom_xmat[geoms] = pos[k], rot[k]
                        current = k
                    ga, gb = int(mine[i]), int(geoms[j])
                    if mujoco.mj_geomDistance(m, d, ga, gb, 10.0, self._fromto) < at_least:
                        return False
            return True

        return clear

    def apart(self, arm_q: Mapping[int, np.ndarray], at_least: float) -> bool:
        """
        Whether the given arms are at least `at_least` apart: the same answer as
        gap(arm_q) >= at_least, but it stops at the first pair that is closer, and never
        measures a pair whose bounding spheres are that far apart.
        """
        self.set_state(arm_q)
        mujoco.mj_kinematics(self.model, self.data)
        pairs = self.pairs(arm_q.keys())
        if not pairs:
            return True
        p = np.array(pairs)
        centers, radii = self.data.geom_xpos, self.model.geom_rbound
        bound = (
            np.linalg.norm(centers[p[:, 0]] - centers[p[:, 1]], axis=1)
            - radii[p[:, 0]]
            - radii[p[:, 1]]
        )
        for k in np.flatnonzero(bound < at_least):
            ga, gb = int(p[k, 0]), int(p[k, 1])
            if mujoco.mj_geomDistance(self.model, self.data, ga, gb, 10.0, self._fromto) < at_least:
                return False
        return True

    def in_conflict(self, arm_q: Mapping[int, np.ndarray] = {}) -> bool:
        """
        True if two arms (or a carried apple) are closer than the clearance.
        """
        return self.gap(arm_q) < self.clearance
