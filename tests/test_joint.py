"""
Joint schedule: the next trips of all free arms chosen together (planners/joint.py).

The choice itself is tested on made-up options; a run on a short row is checked by the same
independent replays as taking turns, plus the rules of the choice: nothing already done or
under way changes, only trips not yet started are taken back, and the planner is charged
one plan's budget per arm it plans.
"""

import numpy as np
import pytest

from conftest import first_row_contact, joins_up, smallest_arm_gap
from harvest.coordination import MAX_DIP, Timeline
from harvest.orchard import RowConfig, generate_row
from harvest.planners.joint import Option, best_combination
from harvest.scene import HarvesterLayout, build_scene
from harvest.sim import RunSettings, _Harvest
from harvest.windows import compute_windows

# ------------------------------------------------------------------ the choice


def opt(arm, apple=None, t=0.0):
    return Option(arm, Timeline(arm, np.zeros(6)), apple, t)


def test_the_most_trips_win_then_the_earliest_landings():
    options = {
        0: [opt(0, 1, 5.0), opt(0, 2, 3.0), opt(0)],
        1: [opt(1, 3, 4.0), opt(1)],
    }
    best = best_combination(options, lambda a, b: True)
    assert (best[0].apple, best[1].apple) == (2, 3)  # both go, landing soonest in sum


def test_two_arms_never_take_the_same_apple():
    options = {0: [opt(0, 7, 1.0), opt(0)], 1: [opt(1, 7, 1.0), opt(1, 8, 9.0), opt(1)]}
    best = best_combination(options, lambda a, b: True)
    assert {best[0].apple, best[1].apple} == {7, 8}


def test_options_that_clash_are_never_chosen_together():
    a0, a1 = opt(0, 1, 1.0), opt(0, 2, 5.0)
    b0 = opt(1, 3, 1.0)
    nothing = [opt(0), opt(1)]
    clashes = {(id(a0), id(b0))}
    asked = []

    def clear(x, y):
        asked.append((id(x), id(y)))
        return (id(x), id(y)) not in clashes

    best = best_combination({0: [a0, a1, nothing[0]], 1: [b0, nothing[1]]}, clear)
    assert best[0] is a1 and best[1] is b0  # the later apple, so that both can go
    assert len(asked) == len(set(asked))  # each pair asked at most once


def test_more_trips_beat_earlier_landings():
    # One arm alone lands sooner, but two arms going at once is more picks.
    options = {0: [opt(0, 1, 1.0), opt(0, 2, 10.0), opt(0)], 1: [opt(1, 3, 10.0), opt(1)]}
    clear = {(1, 3): False}  # apple 1 clashes with apple 3

    def check(x, y):
        return clear.get((x.apple, y.apple), True)

    best = best_combination(options, check)
    assert (best[0].apple, best[1].apple) == (2, 3)


def test_with_nothing_clear_the_choice_fails_loudly():
    with pytest.raises(ValueError):
        best_combination({0: [opt(0)], 1: [opt(1)]}, lambda a, b: False)


# ------------------------------------------------------------------ a run

LAYOUT = HarvesterLayout(n_arms=3)
SETTINGS = RunSettings(speed=0.03, seed=2, method='joint schedule')


@pytest.fixture(scope='module')
def run():
    scene = build_scene(generate_row(RowConfig(length=0.6), seed=2), LAYOUT)
    h = _Harvest(scene, compute_windows(scene), SETTINGS, (0, 1, 2))
    decisions = []
    joint = h._joint_decision

    def watched(arm, start):
        before = {a: h.res[a] for a in h.arms}
        picks = list(h.picks)
        jobs = len(h.jobs)
        done = joint(arm, start)
        if done:
            job = h.jobs[jobs]
            gone = [p for p in picks if p not in h.picks]
            decisions.append((job, before, {a: h.res[a] for a in h.arms}, gone))
        return done

    h._joint_decision = watched
    return h.run(), decisions


def test_several_arms_set_off_together(run):
    result, decisions = run
    assert decisions
    together = sum(v for k, v in result.counts.items() if k.startswith('joint decisions with'))
    assert together == len(decisions)
    assert (
        result.counts['joint decisions with 2 arms going']
        + result.counts['joint decisions with 3 arms going']
        > 0
    )


def test_a_joint_decision_changes_nothing_done_or_under_way(run):
    _, decisions = run
    for job, before, after, gone in decisions:
        assert job.kind == 'joint'
        for a in before:
            for t in np.linspace(0.0, job.end, 300):
                np.testing.assert_allclose(after[a].q(t), before[a].q(t), atol=1e-9)
        for p in gone:  # only trips that had not set off are taken back
            assert p.t_depart > job.end and p.outcome == 'cancelled'


def test_the_planner_is_charged_for_every_arm_it_plans(run):
    result, _ = run
    jobs = sorted(result.jobs, key=lambda j: j.start)
    for a, b in zip(jobs, jobs[1:], strict=False):
        assert b.start >= a.end - 1e-9, 'one plan at a time'
    for j in jobs:
        if j.kind == 'joint':
            n = round((j.end - j.start) / SETTINGS.plan_budget)
            assert 2 <= n <= 3 and j.end - j.start == pytest.approx(n * SETTINGS.plan_budget)


def test_the_joint_schedule_is_as_safe_as_taking_turns(run):
    result, _ = run
    assert smallest_arm_gap(result) >= LAYOUT.clearance - MAX_DIP
    for a in result.arms:
        assert joins_up(result, a)
        assert first_row_contact(result, a) is None


def test_no_trip_sets_off_before_its_plan_was_ready(run):
    result, _ = run
    jobs = sorted(result.jobs, key=lambda j: j.end)
    for p in result.picks:
        assert p.t_planned is not None and p.t_planned <= p.t_depart + 1e-9
        # It was committed when a planning job ended (planning time is on the clock).
        assert any(abs(j.end - p.t_planned) < 1e-9 for j in jobs)


def test_every_apple_is_picked_once(run):
    result, _ = run
    assert all(p.outcome != 'cancelled' for p in result.picks)
    picked = [p.apple for p in result.picks if p.outcome == 'picked']
    assert picked and len(picked) == len(set(picked))


def test_what_was_committed_is_always_a_choice(monkeypatch):
    # Even if every new or changed option looked unclear, the arms keep what they had
    # committed (checked when it was made), and the run goes on.
    from harvest.coordination import Reservations

    monkeypatch.setattr(Reservations, 'pair_clear', lambda self, a, b, t: False)
    scene = build_scene(generate_row(RowConfig(length=0.3), seed=2))
    settings = RunSettings(speed=0.03, seed=2, method='joint schedule')
    h = _Harvest(scene, compute_windows(scene), settings, (0, 1))
    result = h.run()
    assert result.counts['joint decisions'] > 0
    assert smallest_arm_gap(result) >= HarvesterLayout().clearance - MAX_DIP


def test_joint_trips_are_rechecked_against_the_true_clearance(monkeypatch):
    # The pair check passes a joint choice with the planning clearance, stepping through
    # time from the decision; the commit's re-check steps from where each arm's
    # commitments end, so near the limit the two could disagree by the MAX_DIP each allows
    # between samples (a sweep run crashed on that, 2026-12-01). The re-check therefore
    # uses the true clearance, which the pair check already guarantees with room to spare.
    from harvest.coordination import Reservations

    scene = build_scene(generate_row(RowConfig(length=0.3), seed=2))
    settings = RunSettings(speed=0.03, seed=2, method='joint schedule')
    h = _Harvest(scene, compute_windows(scene), settings, (0, 1))
    inside, flags = [False], []
    original_commit, joint = Reservations.commit, h._joint_decision

    def spy(self, arm, segments, strict=False):
        if inside[0]:
            flags.append(strict)
        return original_commit(self, arm, segments, strict)

    def watched(arm, start):
        inside[0] = True
        try:
            return joint(arm, start)
        finally:
            inside[0] = False

    monkeypatch.setattr(Reservations, 'commit', spy)
    h._joint_decision = watched
    result = h.run()
    assert result.counts['joint decisions'] > 0 and flags
    # New trips chosen jointly are re-checked strictly; trips an arm then plans alone
    # (planned and re-checked from the same start) keep the planning clearance.
    assert any(flags)
    assert smallest_arm_gap(result) >= HarvesterLayout().clearance - MAX_DIP
