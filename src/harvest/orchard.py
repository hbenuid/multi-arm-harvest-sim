"""
Random orchard rows: a flat apple fruit wall with trellis wires, trunks, limbs and shoots.

World frame (shared by every module):
    x  along the row, the direction the harvester drives;
    y  across the row; the wall is the plane y = 0 and the harvester drives on the y < 0 side;
    z  up, with the ground at z = 0.

Obstacles are capsules (a segment with a radius), which keeps collision checks cheap and
exact. Apples are spheres and are *not* obstacles: neighbouring apples may be nudged, as in
real orchards.

The geometry numbers are chosen by eye to look like a trellised fruiting-wall orchard
(tree spacing, wire spacing and fruit size are typical values); they are not fitted to
measurements. Every random draw comes from a generator seeded by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ------------------------------------------------------------------ settings


@dataclass(frozen=True)
class BranchDensity:
    """
    How cluttered a row is. One of the experiment settings (sparse / typical / dense).
    """

    name: str
    limb_probability: float  # chance that a tree has a limb along a given wire, per side
    shoots_per_m: float  # side shoots per metre of row, near the fruit band


SPARSE = BranchDensity('sparse', limb_probability=0.4, shoots_per_m=1.0)
TYPICAL = BranchDensity('typical', limb_probability=0.7, shoots_per_m=3.0)
DENSE = BranchDensity('dense', limb_probability=1.0, shoots_per_m=6.0)
BRANCH_DENSITIES = {d.name: d for d in (SPARSE, TYPICAL, DENSE)}


@dataclass(frozen=True)
class RowConfig:
    """
    Everything that shapes a random row. Lengths in metres.
    """

    length: float = 6.0  # stretch of row that carries fruit, from x = 0 to x = length
    margin: float = 1.5  # trees and wires continue this far past both ends (no fruit there)
    tree_spacing: float = 0.9
    trunk_radius: float = 0.035
    wall_height: float = 3.2
    wire_heights: tuple[float, ...] = (0.6, 1.1, 1.6, 2.1, 2.6, 3.1)
    wire_radius: float = 0.002
    # Apples are generated only in the band the arms can reach (the rest of the tree is
    # another level's job). scene.HarvesterLayout is sized to reach this band.
    fruit_band: tuple[float, float] = (0.9, 2.1)
    fruit_depth: float = 0.10  # apple centres lie within this distance of the wall plane
    # Roughly what a commercial fruiting wall carries in the band the arms reach: more
    # than two or three arms can pick (decided 2026-11-30; was 12).
    apples_per_m: float = 30.0
    cluster_size: tuple[int, int] = (2, 5)  # apples per cluster, inclusive
    apple_radius: tuple[float, float] = (0.035, 0.0425)  # 7-8.5 cm apples
    limb_length: tuple[float, float] = (0.25, 0.45)
    limb_radius: tuple[float, float] = (0.008, 0.018)
    shoot_length: tuple[float, float] = (0.10, 0.30)
    shoot_radius: tuple[float, float] = (0.003, 0.008)
    branches: BranchDensity = TYPICAL

    @property
    def x_range(self) -> tuple[float, float]:
        """
        Extent of the obstacles along the row (fruit region plus margins).
        """
        return (-self.margin, self.length + self.margin)

    @property
    def aisle_reach(self) -> float:
        """
        How far any obstacle can stick out from the wall toward the harvester (y < 0).

        The harvester's deck stays farther away than this, so the vehicle body never has to
        be checked against the row (tests/test_scene.py checks the layout keeps this gap).
        """
        return self.shoot_length[1] + self.shoot_radius[1] + 0.05


# ------------------------------------------------------------------ row data


@dataclass(frozen=True)
class Capsule:
    """
    A segment from p0 to p1 swept by a sphere of the given radius.
    """

    p0: np.ndarray
    p1: np.ndarray
    radius: float
    kind: str  # "wire", "trunk", "limb" or "shoot"


@dataclass(frozen=True)
class Row:
    """
    A generated row: its obstacles and the centres and radii of its apples.
    """

    config: RowConfig
    seed: int
    obstacles: tuple[Capsule, ...]
    apples: np.ndarray  # (n, 3) centres
    apple_radii: np.ndarray  # (n,)
    clusters: np.ndarray  # (n,) cluster index of each apple
    meta: dict = field(default_factory=dict, compare=False)

    @property
    def n_apples(self) -> int:
        """
        The number of apples in the row.
        """
        return len(self.apples)

    def obstacles_of(self, kind: str) -> list[Capsule]:
        """
        The obstacles of one kind, such as "wire" or "trunk".
        """
        return [c for c in self.obstacles if c.kind == kind]

    def segments(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Obstacle endpoints and radii as arrays: (n, 3), (n, 3), (n,).
        """
        p0 = np.array([c.p0 for c in self.obstacles]).reshape(-1, 3)
        p1 = np.array([c.p1 for c in self.obstacles]).reshape(-1, 3)
        r = np.array([c.radius for c in self.obstacles])
        return p0, p1, r


# ------------------------------------------------------------------ geometry helpers


def point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Distance from point p (3,) to each segment a[i]-b[i] (arrays of shape (n, 3)).
    """
    a = np.atleast_2d(a)
    b = np.atleast_2d(b)
    ab = b - a
    denom = np.einsum('ij,ij->i', ab, ab)
    t = np.where(denom > 0, np.einsum('ij,ij->i', p - a, ab) / np.where(denom > 0, denom, 1), 0)
    closest = a + np.clip(t, 0.0, 1.0)[:, None] * ab
    return np.linalg.norm(p - closest, axis=1)


def _clearance_to_obstacles(center, radius, p0, p1, r) -> float:
    """
    Gap between a sphere and the nearest obstacle surface (negative if they overlap).
    """
    if len(r) == 0:
        return np.inf
    return float(np.min(point_segment_distance(center, p0, p1) - r - radius))


# ------------------------------------------------------------------ generation


def generate_row(config: RowConfig = RowConfig(), seed: int = 0) -> Row:
    """
    Draw one random row. The same (config, seed) always gives the same row.
    """
    rng = np.random.default_rng(seed)
    x_lo, x_hi = config.x_range

    obstacles: list[Capsule] = []

    for h in config.wire_heights:
        obstacles.append(
            Capsule(np.array([x_lo, 0.0, h]), np.array([x_hi, 0.0, h]), config.wire_radius, 'wire')
        )

    # Trunks: one tree every tree_spacing, starting at a random phase, slightly leaning.
    phase = rng.uniform(0, config.tree_spacing)
    trunk_x = np.arange(x_lo + phase, x_hi, config.tree_spacing)
    trunk_x = trunk_x + rng.uniform(-0.05, 0.05, len(trunk_x))
    trunks = []
    for x in trunk_x:
        bottom = np.array([x, rng.uniform(-0.02, 0.02), 0.0])
        top = np.array([x + rng.uniform(-0.05, 0.05), rng.uniform(-0.03, 0.03), config.wall_height])
        trunks.append(Capsule(bottom, top, config.trunk_radius, 'trunk'))
    obstacles.extend(trunks)

    # Limbs: trained along the wires, one per side of the trunk with some probability.
    limbs = []
    for trunk in trunks:
        for h in config.wire_heights:
            if h > config.wall_height:
                continue
            s = (h - trunk.p0[2]) / (trunk.p1[2] - trunk.p0[2])
            start = trunk.p0 + s * (trunk.p1 - trunk.p0)
            for side in (-1.0, 1.0):
                if rng.random() >= config.branches.limb_probability:
                    continue
                radius = rng.uniform(*config.limb_radius)
                length = rng.uniform(*config.limb_length)
                start_z = h + config.wire_radius + radius  # resting on the wire
                end = np.array(
                    [
                        start[0] + side * length,
                        rng.uniform(-0.03, 0.03),
                        start_z + rng.uniform(-0.05, 0.05),
                    ]
                )
                limbs.append(Capsule(np.array([start[0], start[1], start_z]), end, radius, 'limb'))
    obstacles.extend(limbs)

    # Shoots: short side shoots growing from limbs and trunks out toward the aisle.
    band_lo, band_hi = config.fruit_band
    parents = [c for c in limbs if band_lo - 0.3 <= c.p0[2] <= band_hi + 0.3]
    parents += [
        Capsule(
            t.p0 + (band_lo - 0.3) / config.wall_height * (t.p1 - t.p0),
            t.p0 + (band_hi + 0.3) / config.wall_height * (t.p1 - t.p0),
            t.radius,
            'trunk',
        )
        for t in trunks
    ]
    lengths = np.array([np.linalg.norm(c.p1 - c.p0) for c in parents])
    n_shoots = rng.poisson(config.branches.shoots_per_m * (x_hi - x_lo))
    for _ in range(n_shoots):
        parent = parents[rng.choice(len(parents), p=lengths / lengths.sum())]
        base = parent.p0 + rng.uniform() * (parent.p1 - parent.p0)
        azimuth = np.deg2rad(rng.uniform(-50, 50))  # sideways spread, from straight at the aisle
        elevation = np.deg2rad(rng.uniform(-20, 60))  # shoots mostly grow upward
        direction = np.array(
            [
                np.cos(elevation) * np.sin(azimuth),
                -np.cos(elevation) * np.cos(azimuth),
                np.sin(elevation),
            ]
        )
        base = base + direction * parent.radius * 0.5  # start at the parent's surface
        end = base + rng.uniform(*config.shoot_length) * direction
        obstacles.append(Capsule(base, end, rng.uniform(*config.shoot_radius), 'shoot'))

    apples, radii, clusters, n_rejected = _place_apples(config, rng, obstacles, limbs)
    return Row(
        config=config,
        seed=seed,
        obstacles=tuple(obstacles),
        apples=apples,
        apple_radii=radii,
        clusters=clusters,
        meta={'rejected_apple_draws': n_rejected},
    )


def _place_apples(config: RowConfig, rng, obstacles, limbs):
    """
    Apples in clusters that hang below a limb or wire, inside the fruit band.

    An apple may not overlap another apple or any obstacle; draws that do are retried.
    """
    band_lo, band_hi = config.fruit_band
    p0 = np.array([c.p0 for c in obstacles])
    p1 = np.array([c.p1 for c in obstacles])
    r = np.array([c.radius for c in obstacles])

    # Anchors the clusters hang from: limbs in the band, and the band's wires.
    anchors = [c for c in limbs if band_lo <= c.p0[2] <= band_hi + 0.1]
    anchors += [
        Capsule(
            np.array([0.0, 0.0, h]), np.array([config.length, 0.0, h]), config.wire_radius, 'wire'
        )
        for h in config.wire_heights
        if band_lo <= h <= band_hi + 0.1
    ]
    if not anchors:
        raise ValueError('no limbs or wires inside the fruit band to hang apples from')
    weights = np.array([np.linalg.norm(c.p1 - c.p0) for c in anchors])
    weights /= weights.sum()

    target = int(round(config.apples_per_m * config.length))
    centers: list[np.ndarray] = []
    radii: list[float] = []
    clusters: list[int] = []
    rejected = 0
    cluster_id = 0
    max_clusters = 50 * max(target, 1)
    while len(centers) < target and cluster_id < max_clusters:
        anchor = anchors[rng.choice(len(anchors), p=weights)]
        point = anchor.p0 + rng.uniform() * (anchor.p1 - anchor.p0)
        # The cluster hangs on fruiting wood somewhere between this wire and the next one down.
        cluster_z = point[2] - anchor.radius - rng.uniform(0.04, 0.40)
        size = rng.integers(config.cluster_size[0], config.cluster_size[1] + 1)
        placed = 0
        for _ in range(10 * size):
            if placed == size or len(centers) == target:
                break
            radius = rng.uniform(*config.apple_radius)
            center = np.array(
                [
                    point[0] + rng.normal(0, 0.04),
                    rng.uniform(-config.fruit_depth, config.fruit_depth),
                    cluster_z + rng.normal(0, 0.03),
                ]
            )
            ok = (
                0.0 <= center[0] <= config.length
                and band_lo <= center[2] <= band_hi
                and _clearance_to_obstacles(center, radius, p0, p1, r) >= 0.003
                and all(
                    np.linalg.norm(center - c) >= radius + rc
                    for c, rc in zip(centers, radii, strict=True)
                )
            )
            if ok:
                centers.append(center)
                radii.append(radius)
                clusters.append(cluster_id)
                placed += 1
            else:
                rejected += 1
        cluster_id += 1

    if len(centers) < target:
        raise RuntimeError(f'placed only {len(centers)} of {target} apples; the row is too crowded')
    order = np.lexsort((np.array(centers)[:, 2], np.array(centers)[:, 0]))  # sort along the row
    clusters_arr = np.array(clusters)[order]
    _, clusters_arr = np.unique(clusters_arr, return_inverse=True)  # renumber 0..k-1
    return np.array(centers)[order], np.array(radii)[order], clusters_arr, rejected
