"""
Tests for the experiment runner: jobs, the code fingerprint, which jobs still need to
run, the pick-window cache, run records, and that a job gives the same record every time
(also when run in parallel).
"""

import json
from typing import Any

import pytest

import harvest.experiments as ex
from harvest.experiments import Job, code_fingerprint, pending, record_path, run_job, windows_for
from harvest.metrics import middle_rates

# A tiny row so a run takes well under a minute.
TINY: dict[str, Any] = dict(n_arms=2, row_length=0.3)


def test_a_job_needs_a_speed_exactly_when_driving_continuously():
    Job('take turns', 1, 0.02)
    Job('take turns', 1, None, 'stop and go')
    with pytest.raises(ValueError):
        Job('take turns', 1, None)
    with pytest.raises(ValueError):
        Job('take turns', 1, 0.02, 'stop and go')
    with pytest.raises(ValueError):
        Job('teleport', 1, 0.02)
    with pytest.raises(ValueError):
        Job('take turns', 1, 0.02, branches='jungle')
    with pytest.raises(ValueError):
        Job('take turns', 1, 0.02, vehicle='hover')


def test_half_steps_are_a_stop_and_go_job_of_their_own():
    half = Job('take turns', 1, None, 'stop and go', stop_step=0.5)
    assert half.name != Job('take turns', 1, None, 'stop and go').name
    assert 'stops0.5' in half.name and half.settings().stop_step == 0.5
    with pytest.raises(ValueError, match='stop step'):
        Job('take turns', 1, 0.02, stop_step=0.5)


def test_a_job_draws_with_its_row_seed_unless_told_otherwise():
    assert Job('take turns', 7, 0.02).run_seed == 7
    assert Job('take turns', 7, 0.02, run_seed=107).run_seed == 107
    assert Job('take turns', 7, 0.02).settings().seed == 7


def test_every_job_name_is_different_and_says_what_runs():
    jobs = [
        Job(m, r, s, row_length=6.0)
        for m in ('take turns', 'joint schedule')
        for r in (1, 2)
        for s in (0.01, 0.015)
    ] + [Job('take turns', 1, None, 'stop and go'), Job('take turns', 1, 0.01, spacing=0.6)]
    names = [j.name for j in jobs]
    assert len(set(names)) == len(names)
    assert Job('joint schedule', 3, 0.015, row_length=6.0).name == (
        'joint-schedule_0.015mps_3arms_0.8m_typical_6m_row3_draw3'
    )
    for name, jobs in ex.EXPERIMENTS.items():
        names = [j.name for j in jobs()]
        assert len(set(names)) == len(names), name


def test_the_settings_and_layout_follow_the_job():
    job = Job('fixed zones', 4, 0.03, n_arms=2, spacing=1.0, branches='dense', row_length=3.0)
    assert job.layout().n_arms == 2 and job.layout().arm_spacing == 1.0
    assert job.row_config().branches.name == 'dense' and job.row_config().length == 3.0
    s = job.settings()
    assert (s.method, s.speed, s.seed, s.vehicle) == ('fixed zones', 0.03, 4, 'continuous')
    assert Job('take turns', 4, None, 'stop and go').settings().vehicle == 'stop and go'


def test_the_code_fingerprint_follows_every_source_file(tmp_path, monkeypatch):
    (tmp_path / 'a.py').write_text('x = 1\n')
    (tmp_path / 'sub').mkdir()
    (tmp_path / 'sub' / 'b.py').write_text('y = 2\n')
    monkeypatch.setattr(ex, 'SOURCE_DIR', tmp_path)
    first = code_fingerprint()
    assert code_fingerprint() == first
    (tmp_path / 'sub' / 'b.py').write_text('y = 3\n')
    assert code_fingerprint() != first
    only_a = code_fingerprint(['a.py'])
    (tmp_path / 'sub' / 'b.py').write_text('y = 4\n')
    assert code_fingerprint(['a.py']) == only_a  # windows ignore files they do not use


def test_only_jobs_without_a_record_from_this_code_are_pending(tmp_path):
    jobs = [Job('take turns', r, 0.02) for r in (1, 2, 3)]
    for job, code in ((jobs[0], code_fingerprint()), (jobs[1], 'old')):
        path = record_path(tmp_path, job)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'code': code}))
    with pytest.raises(RuntimeError, match='other code'):
        pending(jobs, tmp_path)
    assert pending(jobs, tmp_path, rerun_stale=True) == jobs[1:]
    with pytest.raises(ValueError, match='same name'):
        pending([jobs[2], jobs[2]], tmp_path)


def test_the_windows_key_changes_with_everything_windows_depend_on():
    base = Job('take turns', 1, 0.02)
    same = [Job('joint schedule', 1, 0.04), Job('take turns', 1, None, 'stop and go')]
    other = [
        Job('take turns', 2, 0.02),
        Job('take turns', 1, 0.02, spacing=1.0),
        Job('take turns', 1, 0.02, n_arms=2),
        Job('take turns', 1, 0.02, branches='dense'),
        Job('take turns', 1, 0.02, row_length=7.0),
    ]
    assert all(ex.windows_key(j) == ex.windows_key(base) for j in same)
    keys = {ex.windows_key(j) for j in other}
    assert len(keys) == len(other) and ex.windows_key(base) not in keys


@pytest.fixture(scope='module')
def tiny(tmp_path_factory):
    """
    A tiny job, its pick-window cache, and its record (run directly).
    """
    cache = tmp_path_factory.mktemp('windows')
    job = Job('take turns', 5, 0.05, **TINY)
    return job, cache, run_job(job, cache)


def test_pick_windows_are_computed_once_per_row(tiny):
    job, cache, record = tiny
    assert record['windows_seconds'] > 0  # computed for the first run
    windows, seconds = windows_for(job, cache_dir=cache)
    assert seconds == 0.0 and len(list(cache.glob('*.pkl'))) == 1
    fresh = ex.compute_windows(job.scene())
    assert windows.aware == fresh.aware and windows.blind == fresh.blind


def test_a_record_holds_every_apple_and_agrees_with_the_run(tiny):
    job, _, record = tiny
    record = json.loads(json.dumps(record))  # it is plain JSON
    n = len(record['apple_x'])
    assert n == len(record['reachable']) == len(record['picked']) == len(record['picked_by'])
    assert record['code'] == code_fingerprint() and record['job']['row_seed'] == 5
    summary = record['summary']
    assert sum(record['picked']) == summary['picked'] > 0
    assert sum(record['reachable']) == summary['reachable']
    assert all(r for r, p in zip(record['reachable'], record['picked'], strict=True) if p)
    picks = [p for p in record['picks'] if p['outcome'] == 'picked']
    assert sorted(p['apple'] for p in picks) == [a for a in range(n) if record['picked'][a]]
    # Each trip keeps its mode (approach direction, IK posture) and its wait for other arms.
    for p in record['picks']:
        assert 0 <= p['direction'] < 5 and 0 <= p['branch'] < 8
        assert p['wait'] >= 0.0
    assert summary['closest arm gap'] >= job.layout().clearance - 0.002
    whole = middle_rates(record, -1.0, job.row_length + 1.0)
    assert whole is not None
    assert whole.picked == summary['picked'] and whole.reachable == summary['reachable']


def _without_timing(record):
    out = dict(record)
    for key in ('wall_seconds', 'windows_seconds', 'plan_seconds'):
        out.pop(key)
    summary = dict(out.pop('summary'))
    for key in ('max planning seconds', 'plans over budget'):
        summary.pop(key)
    return out, summary


def test_a_job_gives_the_same_record_every_time_also_in_parallel(tiny, tmp_path):
    job, cache, record = tiny
    other = Job('joint schedule', 5, 0.05, **TINY)
    failed = ex.run_jobs([job, other], tmp_path, workers=2, cache_dir=cache, log=lambda s: None)
    assert failed == []
    again = json.loads(record_path(tmp_path, job).read_text())
    assert _without_timing(again) == _without_timing(json.loads(json.dumps(record)))
    assert record_path(tmp_path, other).exists()
    assert pending([job, other], tmp_path) == []  # a second call has nothing to run
    assert len(ex.load_records(tmp_path)) == 2


def test_a_failed_run_leaves_its_traceback_and_no_record(tmp_path):
    blocked = tmp_path / 'a file'
    blocked.write_text('not a directory')
    job = Job('take turns', 5, 0.05, **TINY)
    failed = ex.run_jobs([job], tmp_path, workers=1, cache_dir=blocked / 'cache', log=print)
    assert failed == [job.name]
    assert not record_path(tmp_path, job).exists()
    assert 'Error' in record_path(tmp_path, job).with_suffix('.error.txt').read_text()


def test_workers_run_with_one_math_library_thread_each(tmp_path, monkeypatch):
    for var in ex.SINGLE_THREADED:
        monkeypatch.delenv(var, raising=False)
    job = Job('take turns', 5, 0.05, **TINY)
    blocked = tmp_path / 'a file'
    blocked.write_text('')  # the run fails fast; only the environment matters here
    ex.run_jobs([job], tmp_path, workers=1, cache_dir=blocked / 'cache', log=lambda s: None)
    import os

    assert all(os.environ[var] == '1' for var in ex.SINGLE_THREADED)
