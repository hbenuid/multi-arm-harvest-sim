"""
Planning together (experiment): when an arm's trips meet a neighbour's trip that has not
set off yet, both are planned again with this arm first, and the better order is kept.

Checked here: a changed order never alters motion that has happened or is under way, the
trips it takes back had not set off, the planner is charged for every plan it makes, and
the run as a whole stays as safe as taking turns (the same independent replays).
"""

import numpy as np
import pytest

from conftest import first_row_contact, joins_up, smallest_arm_gap
from harvest.coordination import MAX_DIP
from harvest.orchard import RowConfig, generate_row
from harvest.scene import HarvesterLayout, build_scene
from harvest.sim import RunSettings, _Harvest
from harvest.windows import compute_windows

LAYOUT = HarvesterLayout(n_arms=3)
SETTINGS = RunSettings(speed=0.03, seed=2, plan_together=True)


@pytest.fixture(scope='module')
def run():
    scene = build_scene(generate_row(RowConfig(length=0.6), seed=2), LAYOUT)
    h = _Harvest(scene, compute_windows(scene), SETTINGS, (0, 1, 2))
    changes = []
    plan_together = h._plan_together

    def watched(arm, chosen, decision, committed, start):
        before = {a: h.res[a] for a in h.arms}
        before[arm] = committed  # its own first decision may have dropped its parking move
        picks = list(h.picks)
        changed = plan_together(arm, chosen, decision, committed, start)
        if changed:
            job = h.jobs[-1]
            gone = [p for p in picks if p not in h.picks]
            changes.append((job, before, {a: h.res[a] for a in h.arms}, gone))
        return changed

    h._plan_together = watched
    return h.run(), changes


def test_the_order_changes_in_this_row(run):
    result, changes = run
    assert changes, 'no change of order: the checks below would be empty'
    assert result.counts['plans together changed the order'] == len(changes)


def test_a_new_order_changes_no_motion_before_the_plans_are_ready(run):
    _, changes = run
    for job, before, after, gone in changes:
        assert job.kind == 'together'
        for a in before:
            for t in np.linspace(0.0, job.end, 400):
                np.testing.assert_allclose(after[a].q(t), before[a].q(t), atol=1e-9)
        for p in gone:  # only trips that had not set off are taken back
            assert p.t_depart > job.end and p.outcome == 'cancelled'


def test_the_planner_is_charged_for_every_plan(run):
    result, _ = run
    budget = SETTINGS.plan_budget
    jobs = sorted(result.jobs, key=lambda j: j.start)
    for a, b in zip(jobs, jobs[1:], strict=False):
        assert b.start >= a.end - 1e-9, 'one plan at a time'
    together = [j for j in jobs if j.kind == 'together']
    assert together
    for j in together:  # this arm and at least one other, planned again
        n = round((j.end - j.start) / budget)
        assert n >= 2 and j.end - j.start == pytest.approx(n * budget)


def test_planning_together_is_as_safe_as_taking_turns(run):
    result, _ = run
    assert smallest_arm_gap(result) >= LAYOUT.clearance - MAX_DIP
    for a in result.arms:
        assert joins_up(result, a)
        assert first_row_contact(result, a) is None


def test_every_apple_is_picked_once_and_no_called_off_trip_counts(run):
    result, _ = run
    assert all(p.outcome != 'cancelled' for p in result.picks)
    picked = [p.apple for p in result.picks if p.outcome == 'picked']
    assert picked and len(picked) == len(set(picked))
