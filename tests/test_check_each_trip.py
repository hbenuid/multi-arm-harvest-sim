"""
Check each trip (docs/plan.md, "Methods compared"): take turns choosing apples by the
windows that ignore the branches, with every motion, the pull included, checked against
them. Safety is what matters here: its windows do not vouch for anything, so a motion the
checks miss would reach the branches. Checked by the independent replays of every arm's
whole run, against the take-turns run on the same row.
"""

import numpy as np
import pytest

from conftest import first_row_contact, joins_up
from harvest.orchard import RowConfig, generate_row
from harvest.planners.soonest_closing import Travel, rank_candidates
from harvest.scene import HarvesterLayout, build_scene
from harvest.sim import RunSettings, run_harvest
from harvest.windows import compute_windows

ARMS = (0, 1)


@pytest.fixture(scope='module')
def runs():
    row = generate_row(RowConfig(length=1.0), seed=7)
    scene = build_scene(row, HarvesterLayout(n_arms=2), arms=list(ARMS))
    windows = compute_windows(scene)
    out = {}
    for method in ('check each trip', 'take turns'):
        out[method] = run_harvest(scene, windows, RunSettings(speed=0.03, seed=7, method=method))
    return windows, out


def test_check_each_trip_never_comes_closer_than_the_clearance_to_a_branch(runs):
    _, out = runs
    run = out['check each trip']
    assert sum(p.outcome == 'picked' for p in run.picks) > 3
    for arm in ARMS:
        assert joins_up(run, arm)
        assert first_row_contact(run, arm) is None


def test_it_schedules_by_the_windows_without_branches(tiny, monkeypatch):
    """
    The scheduler is handed the windows that ignore the branches (check each trip), or
    the pick windows (take turns): what the two methods differ in.
    """
    from harvest import sim

    scene, windows = tiny
    assert windows.aware != windows.blind  # the branches close some windows on this row
    seen = []
    real = sim.rank_candidates

    def rank(w, *args, **kwargs):
        seen.append(w)
        return real(w, *args, **kwargs)

    monkeypatch.setattr(sim, 'rank_candidates', rank)
    for method, believed in (('check each trip', windows.blind), ('take turns', windows.aware)):
        seen.clear()
        run_harvest(scene, windows, RunSettings(speed=0.05, seed=5, method=method))
        assert seen and all(w.aware == believed for w in seen)


def test_take_turns_lands_only_inside_its_pick_windows(runs):
    windows, out = runs
    turns = out['take turns']
    for p in turns.picks:
        x = turns.vehicle_x(p.t_contact)
        assert any(
            w.start - 1e-6 <= x <= w.end + 1e-6
            for w in windows.windows(p.apple, p.arm)
            if (w.direction, w.branch) == (p.direction, p.branch)
        )


def test_waits_for_other_arms_are_recorded(runs):
    _, out = runs
    run = out['take turns']
    assert all(p.wait >= 0.0 for p in run.picks)
    assert all(np.isfinite(p.wait) for p in run.picks)


def test_a_mode_that_failed_lately_is_left_out_of_the_ranking(runs):
    windows, _ = runs
    travel = Travel(reach=0.03, approach=0.02, hold=0.06, slack=0.03, reconfigure=0.06)
    x = min(w.start for w in windows.blind) + 0.2
    every = rank_candidates(windows, 0, set(), x, travel, lookahead=10.0, max_apples=100)
    assert every
    first = every[0].window
    skipped = rank_candidates(
        windows,
        0,
        set(),
        x,
        travel,
        lookahead=10.0,
        max_apples=100,
        skip=lambda w: (
            (w.apple, w.direction, w.branch) == (first.apple, first.direction, first.branch)
        ),
    )
    key = (first.apple, first.direction, first.branch)
    assert all((c.apple, c.window.direction, c.window.branch) != key for c in skipped)
    kept = [c for c in every if (c.apple, c.window.direction, c.window.branch) != key]
    # Nothing else changes (the ranking of apples by deadline keeps its order).
    assert [c.window for c in skipped if c.apple != first.apple] == [
        c.window for c in kept if c.apple != first.apple
    ]


@pytest.fixture(scope='module')
def tiny():
    row = generate_row(RowConfig(length=0.3), seed=5)
    scene = build_scene(row, HarvesterLayout(n_arms=2), arms=list(ARMS))
    return scene, compute_windows(scene)


def _pull_replays(monkeypatch, scene, windows, method, always_hit=False):
    """
    Run with the pull replay (take_turns.first_collision) counted, or made to report a
    hit every time; the number of pull replays and the run.
    """
    import harvest.planners.take_turns as tt

    calls = []
    real = tt.first_collision

    def replay(*args, **kwargs):
        calls.append(1)
        return 0.0 if always_hit else real(*args, **kwargs)

    monkeypatch.setattr(tt, 'first_collision', replay)
    run = run_harvest(scene, windows, RunSettings(speed=0.05, seed=5, method=method))
    return len(calls), run


def test_check_each_trip_replays_every_pull_and_a_hit_turns_the_trip_down(tiny, monkeypatch):
    scene, windows = tiny
    n, run = _pull_replays(monkeypatch, scene, windows, 'check each trip')
    picks = [p for p in run.picks if p.outcome in ('picked', 'let go')]
    assert picks and n >= len(picks)  # every committed trip had its pull replayed
    # A pull that meets the row is never taken: with every replay a hit, nothing is picked.
    _, blocked = _pull_replays(monkeypatch, scene, windows, 'check each trip', always_hit=True)
    assert not blocked.picks


def test_methods_with_pick_windows_do_not_replay_the_pull(tiny, monkeypatch):
    scene, windows = tiny
    n, run = _pull_replays(monkeypatch, scene, windows, 'take turns', always_hit=True)
    assert n == 0 and any(p.outcome == 'picked' for p in run.picks)
