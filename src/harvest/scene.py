"""
Builds the MuJoCo model: an orchard row, and a harvester carrying UR5e arms and a bin.

The simulation is kinematic: nothing is integrated, and poses are set directly. The vehicle
is a body with one slide joint along the row (qpos `vehicle_x`); each arm adds six joints.

Vehicle frame: x along the row (the driving direction), y = 0 on the wall plane, z = 0 on
the ground. It moves with the vehicle: world = vehicle frame shifted by vehicle_x along x.

Collision classes (MuJoCo contype / conaffinity bits):
    OBSTACLE  row capsules and the ground: collide with arms only
    VEHICLE   deck and bin: collide with arms only
    ARM       arm links, the suction tool, a carried apple: collide with obstacles, the
              vehicle and arms (the arm's own links included; MuJoCo skips parent-child
              link pairs, which touch at every joint by construction)
Apples on the tree collide with nothing.

Clearance. MuJoCo reports a contact when two geoms are closer than the *sum* of their
margins (tests/test_collision.py pins this down). Obstacles, the ground and the vehicle
carry the clearance as their margin and arm geoms none, so a contact between an arm and
those means the gap is below the clearance, while arm parts (the arm's own, or another
arm's) only count when they touch. A carried apple is checked with no clearance: its sphere
has no margin and is a clearance smaller than the apple, so a contact with an obstacle or
the vehicle means the apple's real surface touches it. (Against an arm part this is
lenient: the apple could overlap it by up to the clearance. Only another arm can come
there, and collision.ArmGapChecker keeps another arm, and the apple it carries, the full
clearance away.)

Planning buffer. The model is compiled with `planning_clearance` (the clearance plus a few
millimetres) as the margin: everything that decides what to try (pick windows, travel to
an apple) keeps that much room. A strict CollisionChecker shrinks the margins to the true
clearance for checks that must not be refused for a hair's breadth: the way back from an
apple, and independent safety replays. Without the buffer, a motion planned right at the
clearance could fail a replay sampled at slightly different points.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import mujoco
import numpy as np

from harvest.kinematics import UR5E_DH, ArmKinematics, pick_pose, translation
from harvest.orchard import Row
from harvest.paths import UR5E_XML

OBSTACLE = 1
VEHICLE = 2
ARM = 4

JOINT_NAMES = (
    'shoulder_pan_joint',
    'shoulder_lift_joint',
    'elbow_joint',
    'wrist_1_joint',
    'wrist_2_joint',
    'wrist_3_joint',
)


@dataclass(frozen=True)
class ToolConfig:
    """
    Suction tool: a tube from the flange ending in a cup. Lengths in metres.
    """

    length: float = 0.15  # flange to cup lip
    radius: float = 0.03
    # Largest apple the cup may carry (the row generator's largest). The carried-apple
    # sphere is built at this size and shrunk to the real apple at run time.
    carried_apple_radius: float = 0.0425


@dataclass(frozen=True)
class HarvesterLayout:
    """
    Where the arms, deck and bin sit on the vehicle. Lengths in metres, vehicle frame.
    """

    n_arms: int = 2
    arm_spacing: float = 0.8  # between neighbouring arm bases, along the row
    base_distance: float = 0.55  # wall plane to the arm base axis
    base_height: float = 1.35  # ground to the bottom of each arm base
    pedestal_height: float = 0.4  # each arm stands on a riser this tall above the deck
    pedestal_radius: float = 0.08
    deck_inset: float = 0.12  # base axis to the deck's wall-side edge
    deck_width: float = 1.4  # deck extent across the row
    deck_overhang: float = 0.5  # deck extends this far past the outer arms along the row
    chassis_clearance: float = 0.45  # ground to the underside of the chassis
    # The bin gives each arm a 30 cm share along the row (0.6 m for two arms, 0.9 m for
    # three), so drop spots stay 30 cm apart (decided 2026-11-30).
    bin_share: float = 0.3  # along the row, per arm
    bin_depth: float = 0.5  # across the row
    bin_height: float = 0.35
    bin_offset: float = 0.6  # base axis to bin centre, away from the wall
    drop_height: float = 0.15  # cup lip above the bin rim when releasing
    # Where an idle arm parks when it is in another arm's way: the cup, pointing down, this
    # far from its base (outward along the row, away from the wall, up). Outward is away
    # from the other arms; see park_point.
    park_offset: tuple[float, float, float] = (0.4, -0.35, 0.15)
    # A middle arm has no outer side: it parks straight back and high, clear of both
    # neighbours at the bin (3 arms; decided 2026-11-30).
    park_rise_middle: float = 0.6
    clearance: float = 0.02  # required gap between arm and obstacles / vehicle
    planning_buffer: float = 0.003  # extra room kept when choosing what to try
    tool: ToolConfig = ToolConfig()
    # A bin of its own behind each arm, one share long (separated arms, docs/plan.md, added
    # 2026-12-01): arms too far apart to share a bin, as on a machine built that way. With
    # arms 2 m apart the shared bin in the middle is out of the outer arms' reach.
    bin_per_arm: bool = False

    @property
    def bin_size(self) -> tuple[float, float, float]:
        """
        One bin: along the row, across, height (m).
        """
        along = self.bin_share if self.bin_per_arm else self.bin_share * self.n_arms
        return (along, self.bin_depth, self.bin_height)

    def bin_centers(self) -> list[np.ndarray]:
        """
        Centre of each bin's opening (the rim) in the vehicle frame: the shared bin, or
        one behind each arm, front arm first.
        """
        if not self.bin_per_arm:
            return [self.bin_center]
        return [
            self.bin_center + np.array([self.arm_mount(a)[0], 0.0, 0.0]) for a in range(self.n_arms)
        ]

    def arm_mount(self, arm: int) -> np.ndarray:
        """
        Base position of arm `arm` in the vehicle frame. Arm 0 is the front one (+x).
        """
        if not 0 <= arm < self.n_arms:
            raise ValueError(f'arm {arm} not in layout with {self.n_arms} arms')
        x = ((self.n_arms - 1) / 2 - arm) * self.arm_spacing
        return np.array([x, -self.base_distance, self.base_height])

    @property
    def planning_clearance(self) -> float:
        """
        The clearance plans keep: the true clearance plus a small buffer.
        """
        return self.clearance + self.planning_buffer

    @property
    def deck_height(self) -> float:
        """
        The height of the deck the arm pedestals stand on.
        """
        return self.base_height - self.pedestal_height

    @property
    def deck_edge_y(self) -> float:
        """
        y of the deck's wall-side edge (the part of the vehicle closest to the row).
        """
        return -self.base_distance + self.deck_inset

    @property
    def bin_center(self) -> np.ndarray:
        """
        Centre of the bin's opening (the rim) in the vehicle frame. With a bin per arm,
        the middle of the line of bins (each bin is at this height and distance from the
        wall; see bin_centers).
        """
        return np.array(
            [0.0, -self.base_distance - self.bin_offset, self.deck_height + self.bin_size[2]]
        )

    def drop_point(self, arm: int) -> np.ndarray:
        """
        Where the cup lip is when arm `arm` releases an apple (vehicle frame).

        Each arm drops over its own share of the bin: the bin's length is split evenly
        between the arms, front arm frontmost, and the arm drops over the middle of its
        share. With two arms that is 15 cm either side of the bin's centre, so the arms
        rarely meet at the bin (the arm-to-arm check covers the times they do). With a bin
        per arm, over the middle of its own bin, straight behind its base.
        """
        mount = self.arm_mount(arm)  # validates the index
        if self.bin_per_arm:
            return self.bin_center + np.array([mount[0], 0.0, self.drop_height])
        share = self.bin_size[0] / self.n_arms
        x = ((self.n_arms - 1) / 2 - arm) * share
        return self.bin_center + np.array([x, 0.0, self.drop_height])

    def outward(self, arm: int) -> float:
        """
        +1 for arms in the front half, -1 in the rear half, 0 for a middle arm.
        """
        return float(np.sign(self.arm_mount(arm)[0]))

    def park_point(self, arm: int) -> np.ndarray:
        """
        Where the cup lip is when the arm is parked out of the other arms' way.
        """
        dx, dy, dz = self.park_offset
        side = self.outward(arm)
        if side == 0:
            dz = self.park_rise_middle
        return self.arm_mount(arm) + np.array([side * dx, dy, dz])


@dataclass
class Scene:
    """
    A compiled model plus the indices other modules need.
    """

    model: mujoco.MjModel
    layout: HarvesterLayout
    row: Row | None
    arms: tuple[int, ...]
    kinematics: ArmKinematics
    vehicle_qadr: int
    arm_qadr: dict[int, np.ndarray]  # qpos indices of each arm's six joints
    tcp_site: dict[int, int]
    flange_site: dict[int, int]
    obstacle_geoms: np.ndarray  # row capsules (same order as row.obstacles)
    ground_geom: int
    vehicle_geoms: np.ndarray
    arm_geoms: dict[int, np.ndarray]  # collision geoms of each arm, tool included
    carried_geom: dict[int, int]  # each arm's carried-apple sphere (see CollisionChecker)
    apple_mocap: np.ndarray  # mocap index of each apple
    camera: dict[str, int] = field(default_factory=dict)
    # The same model without display meshes, same indices: what collision checkers copy.
    collision_model: mujoco.MjModel | None = None
    _without_row: Scene | None = field(default=None, repr=False, compare=False)

    def without_row(self) -> Scene:
        """
        The same vehicle and arms with no row, built once and kept: for checks that never
        look at the row (travel in the aisle, arm to arm). MuJoCo recomputes every body at
        every check, so a row's hundreds of branch bodies would only slow those checks down
        (2.6x on a 10 m row). Its joint and site numbers are this scene's; its geom numbers
        are not (the row's geoms come first here).
        """
        if self.row is None:
            return self
        if self._without_row is None:
            self._without_row = build_scene(None, self.layout, self.arms)
        return self._without_row

    def mount_pose(self, arm: int, vehicle_x: float) -> np.ndarray:
        """
        Pose (4x4) of an arm's mount frame in the world when the vehicle is at vehicle_x.
        """
        return translation(self.layout.arm_mount(arm) + np.array([vehicle_x, 0.0, 0.0]))

    def to_mount(self, arm: int, vehicle_x: float, pose_world: np.ndarray) -> np.ndarray:
        """
        A world pose (4x4) expressed in an arm's mount frame.
        """
        out = np.array(pose_world, dtype=float)
        out[:3, 3] -= self.layout.arm_mount(arm) + np.array([vehicle_x, 0.0, 0.0])
        return out

    def release_pose(self, arm: int, vehicle_x: float) -> np.ndarray:
        """
        World pose (4x4) of an arm's cup lip over its share of the bin, pointing down.
        """
        pose = pick_pose(self.layout.drop_point(arm), 0.0, [0.0, 0.0, -1.0])
        pose[0, 3] += vehicle_x
        return pose

    def park_pose(self, arm: int, vehicle_x: float) -> np.ndarray:
        """
        World pose (4x4) of an arm's cup lip when parked, pointing down.
        """
        pose = pick_pose(self.layout.park_point(arm), 0.0, [0.0, 0.0, -1.0])
        pose[0, 3] += vehicle_x
        return pose

    def qpos(self, vehicle_x: float, arm_q: dict[int, np.ndarray]) -> np.ndarray:
        """
        Full qpos vector. Arms not given are left at zero.
        """
        q = np.zeros(self.model.nq)
        q[self.vehicle_qadr] = vehicle_x
        for arm, qa in arm_q.items():
            q[self.arm_qadr[arm]] = qa
        return q


# ------------------------------------------------------------------ building


def _ur5e_spec(tool: ToolConfig, clearance: float) -> mujoco.MjSpec:
    """
    Menagerie UR5e with UR's exact link lengths, a suction tool and our collision bits.
    """
    spec = mujoco.MjSpec.from_file(str(UR5E_XML))
    spec.meshdir = str(UR5E_XML.parent / spec.meshdir)  # absolute, so attaching keeps it

    # Menagerie rounds these offsets to the millimetre; use the official DH values so MuJoCo
    # and the closed-form IK describe the same robot. The three lateral offsets along the
    # parallel joint axes only matter through their sum, d4.
    dh = UR5E_DH
    spec.body('shoulder_link').pos = [0.0, 0.0, dh['d1']]
    spec.body('forearm_link').pos = [0.0, -0.131, -dh['a2']]
    spec.body('wrist_1_link').pos = [0.0, 0.0, -dh['a3']]
    spec.body('wrist_2_link').pos = [0.0, dh['d4'] - (0.138 - 0.131), 0.0]
    spec.body('wrist_3_link').pos = [0.0, 0.0, dh['d5']]
    flange = spec.site('attachment_site')
    flange.pos = [0.0, dh['d6'], 0.0]
    flange.name = 'flange'

    for key in list(spec.keys):  # a kinematic sim needs neither keyframes nor motors
        spec.delete(key)
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER  # match the parent; unused

    count: dict[str, int] = {}
    for geom in spec.geoms:
        if geom.contype or geom.conaffinity:
            body = geom.parent.name.removesuffix('_link')
            count[body] = count.get(body, 0) + 1
            geom.name = f'{body}{count[body]}'  # e.g. "forearm2"
            geom.contype = ARM
            geom.conaffinity = OBSTACLE | VEHICLE | ARM
            geom.margin = 0.0

    tool_body = spec.body('wrist_3_link').add_body(name='tool', pos=flange.pos, quat=flange.quat)
    tool_body.add_geom(
        name='tool',
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[tool.radius, tool.length / 2, 0],
        pos=[0, 0, tool.length / 2],
        rgba=[0.15, 0.15, 0.15, 1],
        contype=ARM,
        conaffinity=OBSTACLE | VEHICLE | ARM,
        group=3,
    )
    tool_body.add_geom(  # visual copy, drawn in the default groups
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[tool.radius, tool.length / 2, 0],
        pos=[0, 0, tool.length / 2],
        rgba=[0.15, 0.15, 0.15, 1],
        contype=0,
        conaffinity=0,
        group=2,
    )
    # A carried apple may come right up to an obstacle or the vehicle but not into it: no
    # clearance. The sphere has no margin and is a clearance smaller than the apple
    # (obstacles and the vehicle have the clearance as margin), so a contact means the
    # apple's real surface touches. CollisionChecker.set_carrying sizes it to the apple.
    tool_body.add_geom(
        name='carried_apple',
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[tool.carried_apple_radius - clearance, 0, 0],
        pos=[0, 0, tool.length + tool.carried_apple_radius],
        margin=0.0,
        rgba=[0.8, 0.1, 0.1, 0],
        # Compiled as collidable on purpose: MuJoCo's per-body bounding boxes only cover
        # geoms that can collide at compile time, so a geom switched on later would be
        # silently missed. The collision checker switches it off until the arm carries.
        contype=ARM,
        conaffinity=OBSTACLE | VEHICLE | ARM,
        group=3,
    )
    tool_body.add_site(name='tcp', pos=[0, 0, tool.length], size=[0.005, 0, 0])
    return spec


def _look_at(pos, target) -> np.ndarray:
    """
    Quaternion of a MuJoCo camera at pos looking at target, with world z up.
    """
    forward = np.asarray(target, float) - np.asarray(pos, float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    mat = np.column_stack([right, up, -forward])  # camera looks along its -z
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, mat.flatten())
    return quat


def build_scene(
    row: Row | None,
    layout: HarvesterLayout = HarvesterLayout(),
    arms: Sequence[int] | None = None,
) -> Scene:
    """
    Compile the scene. `arms` picks which of the layout's arms to include (default: all).

    M1 uses `arms=[0]`: the front arm alone, where it sits in the two-arm layout.
    """
    arms = tuple(range(layout.n_arms)) if arms is None else tuple(arms)
    clearance = layout.planning_clearance  # compiled margin; strict checkers shrink it

    spec = mujoco.MjSpec()
    spec.modelname = 'harvest'
    spec.option.gravity = [0, 0, 0]  # kinematic: nothing falls
    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1080
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.5, 0.5, 0.5]
    spec.add_texture(
        name='sky',
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.55, 0.72, 0.90],
        rgb2=[0.95, 0.97, 1.0],
        width=256,
        height=1536,
    )
    world = spec.worldbody

    world.add_light(
        pos=[0, -3, 6],
        dir=[0, 0.4, -1],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.6, 0.6, 0.6],
    )
    world.add_geom(
        name='ground',
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.05],
        rgba=[0.42, 0.45, 0.30, 1],
        contype=OBSTACLE,
        conaffinity=0,
        margin=clearance,
    )

    # ---- the row (static)
    colors = {
        'wire': [0.6, 0.6, 0.65, 1],
        'trunk': [0.36, 0.25, 0.16, 1],
        'limb': [0.42, 0.30, 0.19, 1],
        'shoot': [0.45, 0.50, 0.22, 1],
    }
    if row is not None:
        for i, c in enumerate(row.obstacles):
            world.add_geom(
                name=f'{c.kind}{i}',
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                fromto=np.concatenate([c.p0, c.p1]),
                size=[c.radius, 0, 0],
                rgba=colors[c.kind],
                contype=OBSTACLE,
                conaffinity=0,
                margin=clearance,
            )

    # ---- the vehicle
    vehicle = world.add_body(name='vehicle')
    vehicle.add_joint(name='vehicle_x', type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0])
    mounts = np.array([layout.arm_mount(a) for a in range(layout.n_arms)])
    x_lo = mounts[:, 0].min() - layout.deck_overhang
    x_hi = mounts[:, 0].max() + layout.deck_overhang
    y_hi = layout.deck_edge_y
    y_lo = y_hi - layout.deck_width
    z_lo, z_hi = layout.chassis_clearance, layout.deck_height
    vehicle.add_geom(
        name='deck',
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[(x_hi - x_lo) / 2, (y_hi - y_lo) / 2, (z_hi - z_lo) / 2],
        pos=[(x_hi + x_lo) / 2, (y_hi + y_lo) / 2, (z_hi + z_lo) / 2],
        rgba=[0.85, 0.55, 0.12, 1],
        contype=VEHICLE,
        conaffinity=0,
        margin=clearance,
    )
    for wx in (x_lo + 0.35, x_hi - 0.35):  # wheels, for looks only
        for wy in (y_lo + 0.15, y_hi - 0.15):
            vehicle.add_geom(
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[0.3, 0.12, 0],
                pos=[wx, wy, 0.3],
                quat=[np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0],
                rgba=[0.1, 0.1, 0.1, 1],
                contype=0,
                conaffinity=0,
            )
    bx, by, bz = layout.bin_size
    wall = 0.01
    bin_parts = {
        'floor': ([bx / 2, by / 2, wall / 2], [0, 0, -bz + wall / 2]),
        'front': ([bx / 2, wall / 2, bz / 2], [0, by / 2 - wall / 2, -bz / 2]),
        'back': ([bx / 2, wall / 2, bz / 2], [0, -by / 2 + wall / 2, -bz / 2]),
        'left': ([wall / 2, by / 2, bz / 2], [bx / 2 - wall / 2, 0, -bz / 2]),
        'right': ([wall / 2, by / 2, bz / 2], [-bx / 2 + wall / 2, 0, -bz / 2]),
    }
    rims = layout.bin_centers()
    for k, rim in enumerate(rims):
        prefix = 'bin' if len(rims) == 1 and not layout.bin_per_arm else f'bin{k}'
        for part, (size, offset) in bin_parts.items():
            vehicle.add_geom(
                name=f'{prefix}_{part}',
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=size,
                pos=rim + np.array(offset),
                rgba=[0.55, 0.40, 0.25, 1],
                contype=VEHICLE,
                conaffinity=0,
                margin=clearance,
            )
    cam_pos = np.array([0.0, -3.4, 2.6])
    vehicle.add_camera(name='chase', pos=cam_pos, quat=_look_at(cam_pos, [0.0, 0.0, 1.4]), fovy=55)
    cam_pos = np.array([1.2, -2.2, 3.2])
    vehicle.add_camera(
        name='overview', pos=cam_pos, quat=_look_at(cam_pos, [0.0, -0.3, 1.3]), fovy=60
    )
    front = layout.arm_mount(0)
    cam_pos = front + np.array([0.9, -1.9, 0.9])
    vehicle.add_camera(
        name='front arm', pos=cam_pos, quat=_look_at(cam_pos, front + [0.0, 0.45, 0.2]), fovy=55
    )

    # ---- the arms
    for arm in arms:
        mount = layout.arm_mount(arm)
        vehicle.add_geom(
            name=f'pedestal{arm}',
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[layout.pedestal_radius, layout.pedestal_height / 2, 0],
            pos=mount - np.array([0.0, 0.0, layout.pedestal_height / 2]),
            rgba=[0.3, 0.3, 0.32, 1],
            contype=VEHICLE,
            conaffinity=0,
            margin=clearance,
        )
        frame = vehicle.add_frame(pos=mount)
        # Menagerie's base body is turned 180 degrees about z inside this frame, which makes
        # the frame itself the ur_analytic_ik base frame (see kinematics.py).
        frame.attach_body(_ur5e_spec(layout.tool, clearance).body('base'), f'arm{arm}/', '')

    # ---- the apples, for display only (they collide with nothing). Added last, so the
    # collision model can leave them out and every other index stays the same.
    if row is not None:
        for i, (center, radius) in enumerate(zip(row.apples, row.apple_radii, strict=True)):
            apple = world.add_body(name=f'apple{i}', mocap=True, pos=center)
            apple.add_geom(
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=[radius, 0, 0],
                rgba=[0.78, 0.08, 0.08, 1],
                contype=0,
                conaffinity=0,
            )

    model = spec.compile()
    scene = _index(model, layout, row, arms)
    scene.collision_model = _collision_model(spec)
    return scene


def _collision_model(spec: mujoco.MjSpec) -> mujoco.MjModel:
    """
    The same model without the arms' display meshes or the apples, for collision
    checkers.

    Each checker works on its own copy of the model, and the UR5e's display meshes are
    almost all of it (about 60 MB of a 64 MB model with a 2 m row). Collisions only involve
    primitive shapes, so the mesh geoms become tiny spheres that collide with nothing. The
    apples collide with nothing either, but each is a body MuJoCo would recompute at every
    check (300 on a 10 m row), so they are left out: they come last, so every other geom,
    body and joint keeps its index, and collision answers do not change (tests/test_scene.py
    checks both).
    """
    for geom in spec.geoms:
        if geom.type == mujoco.mjtGeom.mjGEOM_MESH:
            if geom.contype or geom.conaffinity:
                raise ValueError(f'mesh geom {geom.name!r} takes part in collisions')
            geom.type = mujoco.mjtGeom.mjGEOM_SPHERE
            geom.size = [0.001, 0.0, 0.0]
            geom.meshname = ''
    for mesh in list(spec.meshes):
        spec.delete(mesh)
    for body in [b for b in spec.bodies if b.name.startswith('apple')]:
        if any(g.contype or g.conaffinity for g in body.geoms):
            raise ValueError(f'{body.name} takes part in collisions')
        spec.delete(body)
    return spec.compile()


def _index(model, layout, row, arms) -> Scene:
    def gid(name):
        i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if i < 0:
            raise KeyError(name)
        return i

    def body_subtree(root: int) -> set[int]:
        out = {root}
        for b in range(model.nbody):
            p = b
            while p > 0:
                if p == root:
                    out.add(b)
                    break
                p = model.body_parentid[p]
        return out

    arm_qadr, tcp_site, flange_site, arm_geoms, carried = {}, {}, {}, {}, {}
    for arm in arms:
        p = f'arm{arm}/'
        arm_qadr[arm] = np.array(
            [model.jnt_qposadr[model.joint(p + j).id] for j in JOINT_NAMES], dtype=int
        )
        tcp_site[arm] = model.site(p + 'tcp').id
        flange_site[arm] = model.site(p + 'flange').id
        bodies = body_subtree(model.body(p + 'base').id)
        carried[arm] = gid(p + 'carried_apple')
        arm_geoms[arm] = np.array(
            [
                g
                for g in range(model.ngeom)
                if model.geom_bodyid[g] in bodies
                and g != carried[arm]
                and (model.geom_contype[g] or model.geom_conaffinity[g])
            ],
            dtype=int,
        )

    n_obstacles = 0 if row is None else len(row.obstacles)
    obstacle_geoms = np.array(
        [gid(f'{row.obstacles[i].kind}{i}') for i in range(n_obstacles)], dtype=int
    )
    vehicle_body = model.body('vehicle').id
    vehicle_geoms = np.array(
        [
            g
            for g in range(model.ngeom)
            if model.geom_bodyid[g] == vehicle_body and model.geom_contype[g] == VEHICLE
        ],
        dtype=int,
    )
    n_apples = 0 if row is None else row.n_apples
    apple_mocap = np.array(
        [model.body_mocapid[model.body(f'apple{i}').id] for i in range(n_apples)], dtype=int
    )
    cameras = {name: model.camera(name).id for name in ('chase', 'overview', 'front arm')}

    return Scene(
        model=model,
        layout=layout,
        row=row,
        arms=arms,
        kinematics=ArmKinematics(layout.tool.length),
        vehicle_qadr=int(model.jnt_qposadr[model.joint('vehicle_x').id]),
        arm_qadr=arm_qadr,
        tcp_site=tcp_site,
        flange_site=flange_site,
        obstacle_geoms=obstacle_geoms,
        ground_geom=gid('ground'),
        vehicle_geoms=vehicle_geoms,
        arm_geoms=arm_geoms,
        carried_geom=carried,
        apple_mocap=apple_mocap,
        camera=cameras,
    )
