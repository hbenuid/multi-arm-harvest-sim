"""
Going around another arm instead of waiting (planners/take_turns.py, Detours), end to
end: on a row where trips do go around, the run stays as safe as taking turns by the same
independent replays, and the detour's test never leaks out of the decision that set it.
"""

import pytest

from conftest import first_row_contact, joins_up, smallest_arm_gap
from harvest.coordination import MAX_DIP
from harvest.orchard import RowConfig, generate_row
from harvest.scene import HarvesterLayout, build_scene
from harvest.sim import RunSettings, _Harvest
from harvest.windows import compute_windows

SETTINGS = RunSettings(speed=0.03, seed=3, detour_tries=2)
CLEARANCE = HarvesterLayout().clearance


@pytest.fixture(scope='module')
def run():
    scene = build_scene(generate_row(RowConfig(length=0.6), seed=3))
    h = _Harvest(scene, compute_windows(scene), SETTINGS, (0, 1))
    return h, h.run()


def test_some_trips_go_around_the_other_arm(run):
    _, result = run
    assert result.counts['trips that go around another arm'] > 0
    assert result.summary(arm_gap=False)['picked'] > 0


def test_going_around_is_as_safe_as_waiting(run):
    _, result = run
    assert smallest_arm_gap(result) >= CLEARANCE - MAX_DIP
    for a in result.arms:
        assert joins_up(result, a)
        assert first_row_contact(result, a) is None


def test_the_detour_test_is_gone_after_every_decision(run):
    h, _ = run
    assert all(kit.planner.keep_clear is None for kit in h.kits.values())


def test_detours_are_off_for_the_baselines():
    scene = build_scene(generate_row(RowConfig(length=0.3), seed=3))
    windows = compute_windows(scene)
    for method in ('fixed zones', 'interlock', 'wait outside', 'obstacle blind'):
        h = _Harvest(scene, windows, RunSettings(method=method, detour_tries=2), (0, 1))
        assert h.detours is None, method
    assert _Harvest(scene, windows, SETTINGS, (0, 1)).detours is not None
