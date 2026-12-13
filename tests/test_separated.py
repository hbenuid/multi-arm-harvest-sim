"""
Separated arms (docs/plan.md, "Separated arms"): the same three arms 2 m apart, too far
to reach each other, each with a bin of its own behind it. Checked: the bins and drop
spots, that the default layout keeps its one shared bin, that neighbours' reaches do not
overlap, and an end-to-end run checked by the independent replays.
"""

from typing import Any

import mujoco
import numpy as np
import pytest

from conftest import first_row_contact, joins_up, smallest_arm_gap
from harvest.collision import CollisionChecker, parking_configuration, release_configurations
from harvest.experiments import SEPARATED_SPACING, Job, separated
from harvest.orchard import RowConfig, generate_row
from harvest.planners.zones import reach
from harvest.scene import HarvesterLayout, build_scene
from harvest.sim import RunSettings, run_harvest
from harvest.windows import compute_windows

LAYOUT = HarvesterLayout(n_arms=3, arm_spacing=SEPARATED_SPACING, bin_per_arm=True)
ARMS = (0, 1, 2)
BIN_PARTS = ('floor', 'front', 'back', 'left', 'right')


def geom_names(model):
    return {model.geom(g).name for g in range(model.ngeom)}


def test_each_arm_has_a_bin_of_its_own_straight_behind_it():
    assert LAYOUT.bin_size[0] == pytest.approx(LAYOUT.bin_share)  # one share long
    centres = LAYOUT.bin_centers()
    assert len(centres) == 3
    for arm, centre in zip(ARMS, centres, strict=True):
        mount = LAYOUT.arm_mount(arm)
        assert centre[0] == pytest.approx(mount[0])
        np.testing.assert_allclose(centre[1:], LAYOUT.bin_center[1:])
        drop = LAYOUT.drop_point(arm)
        assert drop[0] == pytest.approx(mount[0])
        np.testing.assert_allclose(drop[1:], LAYOUT.bin_center[1:] + [0.0, LAYOUT.drop_height])
        # The drop spot is over its own bin, an apple's width inside its walls.
        apple = LAYOUT.tool.carried_apple_radius
        assert abs(drop[0] - centre[0]) + apple < LAYOUT.bin_size[0] / 2
    with pytest.raises(ValueError):
        LAYOUT.drop_point(3)


def test_the_model_has_one_bin_per_arm_and_the_default_keeps_its_shared_bin():
    names = geom_names(build_scene(None, LAYOUT).model)
    for k in ARMS:
        assert {f'bin{k}_{p}' for p in BIN_PARTS} <= names
    assert not {f'bin_{p}' for p in BIN_PARTS} & names
    default = HarvesterLayout(n_arms=3)
    assert not default.bin_per_arm and default.bin_size[0] == pytest.approx(0.9)
    assert len(default.bin_centers()) == 1
    np.testing.assert_allclose(default.bin_centers()[0], default.bin_center)
    names = geom_names(build_scene(None, default).model)
    assert {f'bin_{p}' for p in BIN_PARTS} <= names
    assert not any(n.startswith('bin0') for n in names)


def test_the_bins_sit_where_the_layout_says():
    scene = build_scene(None, LAYOUT)
    data = mujoco.MjData(scene.model)
    mujoco.mj_forward(scene.model, data)
    for k, centre in enumerate(LAYOUT.bin_centers()):
        floor = data.geom(f'bin{k}_floor').xpos
        assert floor[0] == pytest.approx(centre[0])  # the vehicle starts at x = 0
        assert floor[2] < centre[2] - LAYOUT.bin_height / 2


def test_neighbours_reaches_do_not_overlap():
    r = reach(LAYOUT)
    for a, b in ((0, 1), (1, 2)):
        with pytest.raises(ValueError, match='do not share'):
            r.strip(a, b)
        # Along the row, at every fruit height: the rear end of the front arm's reach is
        # well ahead of the front end of the rear arm's (the cups never meet at the wall).
        for ra, rb in zip(r.ranges[a], r.ranges[b], strict=True):
            assert ra[0] - rb[1] > 0.15


def test_each_arm_can_release_over_its_bin_and_park():
    scene = build_scene(None, LAYOUT)
    for arm in ARMS:
        alone = CollisionChecker(scene, arms=[arm])
        assert release_configurations(alone, arm)
        assert parking_configuration(alone, arm) is not None


def test_the_experiment_runs_the_joint_schedule_with_bins_per_arm():
    jobs = separated()
    assert len(jobs) == len({j.name for j in jobs}) == 10
    for j in jobs:
        assert j.method == 'joint schedule' and j.bin_per_arm and j.n_arms == 3
        assert j.layout() == LAYOUT
        assert 'bin-per-arm' in j.name
    plain = Job('joint schedule', 100, 0.03, spacing=SEPARATED_SPACING)
    fields: dict[str, Any] = {**plain.__dict__, 'bin_per_arm': True}
    assert plain.name != Job(**fields).name


@pytest.fixture(scope='module')
def run():
    row = generate_row(RowConfig(length=1.0), seed=2)
    scene = build_scene(row, LAYOUT, arms=list(ARMS))
    windows = compute_windows(scene)
    return run_harvest(scene, windows, RunSettings(speed=0.05, seed=2, method='joint schedule'))


def test_separated_arms_harvest_and_never_come_near_each_other(run):
    picked = [p for p in run.picks if p.outcome == 'picked']
    assert len(picked) > 5
    assert {p.arm for p in picked} == set(ARMS)  # every arm works
    assert all(p.wait == 0.0 for p in run.picks)  # nobody waits for anyone
    assert smallest_arm_gap(run) > 0.3
    for arm in ARMS:
        assert joins_up(run, arm)
        assert first_row_contact(run, arm) is None
