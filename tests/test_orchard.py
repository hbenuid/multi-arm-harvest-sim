"""
Tests for the random orchard rows.
"""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from harvest.orchard import (
    BRANCH_DENSITIES,
    DENSE,
    SPARSE,
    TYPICAL,
    RowConfig,
    generate_row,
    point_segment_distance,
)

SEEDS = range(8)


@pytest.fixture(scope='module', params=SEEDS)
def row(request):
    return generate_row(RowConfig(), seed=request.param)


# ------------------------------------------------------------------ geometry helper


@settings(max_examples=200, deadline=None)
@given(
    p=st.lists(st.floats(-2, 2), min_size=3, max_size=3),
    a=st.lists(st.floats(-2, 2), min_size=3, max_size=3),
    b=st.lists(st.floats(-2, 2), min_size=3, max_size=3),
)
def test_point_segment_distance_matches_dense_sampling(p, a, b):
    p, a, b = map(np.array, (p, a, b))
    samples = a + np.linspace(0, 1, 20001)[:, None] * (b - a)
    brute = np.min(np.linalg.norm(samples - p, axis=1))
    got = point_segment_distance(p, a[None], b[None])[0]
    assert got <= brute + 1e-12
    assert got >= brute - np.linalg.norm(b - a) / 20000 - 1e-12


def test_point_segment_distance_handles_a_zero_length_segment():
    d = point_segment_distance(np.array([1.0, 2.0, 2.0]), np.zeros((1, 3)), np.zeros((1, 3)))
    assert d[0] == pytest.approx(3.0)


# ------------------------------------------------------------------ reproducibility


def test_same_seed_gives_the_same_row():
    a, b = generate_row(RowConfig(), seed=3), generate_row(RowConfig(), seed=3)
    np.testing.assert_array_equal(a.apples, b.apples)
    np.testing.assert_array_equal(a.apple_radii, b.apple_radii)
    assert len(a.obstacles) == len(b.obstacles)
    for ca, cb in zip(a.obstacles, b.obstacles, strict=True):
        np.testing.assert_array_equal(ca.p0, cb.p0)
        np.testing.assert_array_equal(ca.p1, cb.p1)
        assert ca.radius == cb.radius and ca.kind == cb.kind


def test_different_seeds_give_different_rows():
    a, b = generate_row(RowConfig(), seed=1), generate_row(RowConfig(), seed=2)
    assert a.apples.shape != b.apples.shape or not np.allclose(a.apples, b.apples)


# ------------------------------------------------------------------ apples


def test_apple_count_matches_density(row):
    cfg = row.config
    assert row.n_apples == round(cfg.apples_per_m * cfg.length)
    assert row.apples.shape == (row.n_apples, 3)
    assert row.apple_radii.shape == row.clusters.shape == (row.n_apples,)


def test_apples_lie_in_the_fruit_band_near_the_wall(row):
    cfg = row.config
    x, y, z = row.apples.T
    assert np.all((x >= 0) & (x <= cfg.length))
    assert np.all(np.abs(y) <= cfg.fruit_depth)
    assert np.all((z >= cfg.fruit_band[0]) & (z <= cfg.fruit_band[1]))
    assert np.all(
        (row.apple_radii >= cfg.apple_radius[0]) & (row.apple_radii <= cfg.apple_radius[1])
    )


def test_apples_are_sorted_along_the_row(row):
    assert np.all(np.diff(row.apples[:, 0]) >= 0)


def test_apples_do_not_overlap_each_other(row):
    diff = row.apples[:, None, :] - row.apples[None, :, :]
    dist = np.linalg.norm(diff, axis=2)
    min_gap = dist - row.apple_radii[:, None] - row.apple_radii[None, :]
    np.fill_diagonal(min_gap, np.inf)
    assert min_gap.min() >= -1e-12


def test_apples_do_not_overlap_obstacles(row):
    p0, p1, r = row.segments()
    for center, radius in zip(row.apples, row.apple_radii, strict=True):
        gaps = point_segment_distance(center, p0, p1) - r - radius
        assert gaps.min() >= 0.003 - 1e-12


def test_clusters_are_small_and_compact(row):
    lo, hi = row.config.cluster_size
    ids, counts = np.unique(row.clusters, return_counts=True)
    assert np.array_equal(ids, np.arange(len(ids)))
    assert counts.max() <= hi
    for k in ids:
        members = row.apples[row.clusters == k]
        spread = np.ptp(members[:, [0, 2]], axis=0) if len(members) > 1 else np.zeros(2)
        assert np.all(spread < 0.4), 'apples of one cluster should hang close together'


def test_a_row_that_cannot_hold_its_apples_raises():
    crowded = RowConfig(length=1.0, apples_per_m=400, fruit_band=(1.0, 1.15))
    with pytest.raises(RuntimeError, match='too crowded'):
        generate_row(crowded, seed=0)


# ------------------------------------------------------------------ obstacles


def test_wires_run_the_whole_row_at_the_configured_heights(row):
    cfg = row.config
    wires = row.obstacles_of('wire')
    assert sorted(c.p0[2] for c in wires) == sorted(cfg.wire_heights)
    for c in wires:
        assert c.p0[0] == pytest.approx(cfg.x_range[0]) and c.p1[0] == pytest.approx(cfg.x_range[1])
        assert c.p0[1] == c.p1[1] == 0.0 and c.p0[2] == c.p1[2]
        assert c.radius == cfg.wire_radius


def test_trunks_stand_one_tree_spacing_apart_from_the_ground_up(row):
    cfg = row.config
    trunks = row.obstacles_of('trunk')
    xs = np.array([c.p0[0] for c in trunks])
    gaps = np.diff(xs)
    assert np.all(np.abs(gaps - cfg.tree_spacing) <= 0.1 + 1e-12)
    assert xs[0] - cfg.x_range[0] <= cfg.tree_spacing + 0.05
    assert cfg.x_range[1] - xs[-1] <= cfg.tree_spacing + 0.05
    for c in trunks:
        assert c.p0[2] == 0.0 and c.p1[2] == cfg.wall_height


def test_limbs_and_shoots_have_sizes_within_the_configured_ranges(row):
    cfg = row.config
    for c in row.obstacles_of('limb'):
        assert cfg.limb_radius[0] <= c.radius <= cfg.limb_radius[1]
        assert np.linalg.norm(c.p1 - c.p0) <= cfg.limb_length[1] + 0.1
    for c in row.obstacles_of('shoot'):
        assert cfg.shoot_radius[0] <= c.radius <= cfg.shoot_radius[1]
        length = np.linalg.norm(c.p1 - c.p0)
        assert cfg.shoot_length[0] - 1e-9 <= length <= cfg.shoot_length[1] + 1e-9


def test_shoots_grow_toward_the_aisle(row):
    for c in row.obstacles_of('shoot'):
        assert c.p1[1] < c.p0[1]


def test_nothing_sticks_out_farther_than_aisle_reach(row):
    # scene.py relies on this to never check the vehicle body against the row.
    p0, p1, r = row.segments()
    closest_to_vehicle = np.minimum(p0[:, 1], p1[:, 1]) - r
    assert closest_to_vehicle.min() >= -row.config.aisle_reach


def test_more_branches_in_denser_settings():
    def mean_count(density, kind):
        return np.mean(
            [
                len(generate_row(RowConfig(branches=density), seed=s).obstacles_of(kind))
                for s in SEEDS
            ]
        )

    for kind in ('limb', 'shoot'):
        assert mean_count(SPARSE, kind) < mean_count(TYPICAL, kind) < mean_count(DENSE, kind)
    assert set(BRANCH_DENSITIES) == {'sparse', 'typical', 'dense'}
