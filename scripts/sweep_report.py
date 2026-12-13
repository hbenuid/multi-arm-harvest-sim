"""
What the sweep says (M3b): the results tables, from the records in
results/experiments/{main,stop-and-go,separated,side}/runs/ (whatever has landed so far).

    uv run python scripts/sweep_report.py                 # prints the tables
    uv run python scripts/sweep_report.py --json out.json # and saves the numbers

Every number is over the middle of the row (1 m to 9 m of a 10 m row; docs/plan.md,
"Metrics"). Methods are compared on the same rows and draws, so differences are paired by
row; intervals are 95% t-intervals over rows.
"""

import argparse
import collections
import json
import math
import os
from typing import Any

os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from harvest.experiments import EXPERIMENTS_DIR, MIDDLE  # noqa: E402
from harvest.metrics import middle_rates, stretch  # noqa: E402
from harvest.planners.zones import METHODS  # noqa: E402

FAILED = ('hit', 'dropped', 'stopped')  # obstacle blind: planned, then lost
RERUN_METHODS = ('obstacle blind',)  # rerun after a fix to its own code (docs/plan.md)


def load(name):
    """
    Load an experiment's records and failed runs, and check that each method's
    records come from one version of the code.
    """
    runs = EXPERIMENTS_DIR / name / 'runs'
    if not runs.exists():
        return [], []
    records = [json.loads(p.read_text()) for p in sorted(runs.glob('*.json'))]
    errors = sorted(p.name for p in runs.glob('*.error.txt'))
    # Every method's records come from one version of the code, and every method but
    # those rerun after a fix to their own code from the same one (docs/plan.md: obstacle
    # blind, rerun 2026-12-02 after a fix to what it does after a touch).
    codes = {}
    for r in records:
        codes.setdefault(r['job']['method'], set()).add(r['code'])
    if any(len(c) > 1 for c in codes.values()):
        raise RuntimeError(f"{name}: one method's records from several versions: {codes}")
    rest = {c for m, cs in codes.items() if m not in RERUN_METHODS for c in cs}
    if len(rest) > 1:
        raise RuntimeError(f'{name}: records from {len(rest)} versions of the code')
    for m in RERUN_METHODS:
        if m in codes and codes[m] != rest:
            print(f'   ({name}: {m} from code {min(codes[m])}, the rest from {min(rest)})')
    return records, errors


def rates(record):
    """
    Picked apples, reachable apples and time over the middle of the row.
    """
    return middle_rates(record, *stretch(record, *MIDDLE))


def promised(record):
    """
    The record as obstacle blind saw it when planning: every apple it set off for and
    would have picked (picked, or lost to a touch) counts as picked.
    """
    flags = list(record['picked'])
    for p in record['picks']:
        if p['outcome'] in FAILED:
            flags[p['apple']] = True
    return dict(record, picked=flags)


def interval(values):
    """
    Mean and the half-width of its 95% t-interval.
    """
    v = np.asarray(values, float)
    if len(v) < 2:
        return float(v.mean()) if len(v) else math.nan, math.nan
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))
    return float(v.mean()), float(half)


def fmt(mean, half, digits=1, unit=''):
    """
    Format a mean and its 95% half width as "mean +- half".
    """
    if math.isnan(mean):
        return '-'
    if math.isnan(half):
        return f'{mean:.{digits}f}{unit}'
    return f'{mean:.{digits}f}{unit} ±{half:.{digits}f}'


def main_tables(records, out):
    """
    Print the main tables: every method at every speed, paired by row.
    """
    records = [r for r in records if r['job']['vehicle'] == 'continuous']
    by = {(r['job']['method'], r['job']['speed'], r['job']['row_seed']): r for r in records}
    speeds = sorted({r['job']['speed'] for r in records})
    rows = sorted({r['job']['row_seed'] for r in records})
    methods = [m for m in METHODS if any(k[0] == m for k in by)]
    print(f'MAIN: {len(records)} runs, {len(rows)} rows, speeds {speeds}\n')

    print('Apples per minute (mean over rows ±95%), middle of the row')
    print('  ' + ' ' * 16 + ''.join(f'{v * 100:>16g} cm/s' for v in speeds))
    table: dict[tuple, dict[str, Any]] = {}
    for m in methods:
        cells = []
        for v in speeds:
            got = [rates(by[(m, v, r)]) for r in rows if (m, v, r) in by]
            apm = interval([g.apples_per_minute for g in got])
            share = interval([g.picked_share for g in got])
            table[(m, v)] = dict(apm=apm, share=share, n=len(got))
            cells.append(f'{fmt(*apm):>15s} ({len(got)})')
        print(f'  {m:16s}' + ''.join(f'{c:>21s}' for c in cells))
    print('\nPicked share of reachable apples (mean over rows)')
    for m in methods:
        shares = [table[(m, v)]['share'][0] * 100 for v in speeds]
        print(f'  {m:16s}' + ''.join(f'{x:>20.0f}%' for x in shares))

    def paired(ref, others, title):
        if ref not in methods:
            return
        print(f'\n{title}: apples per minute against {ref}, paired by row (mean ±95%, rows better)')
        for m in others:
            if m not in methods or m == ref:
                continue
            cells = []
            for v in speeds:
                both = [r for r in rows if (m, v, r) in by and (ref, v, r) in by]
                d = [
                    rates(by[(m, v, r)]).apples_per_minute
                    - rates(by[(ref, v, r)]).apples_per_minute
                    for r in both
                ]
                mean, half = interval(d)
                better = sum(x > 0 for x in d)
                cells.append(f'{fmt(mean, half)} ({better}/{len(d)})')
            print(f'  {m:16s}' + ''.join(f'{c:>21s}' for c in cells))

    paired('joint schedule', methods, 'Coordination')
    # Claim 1: the same coordination (take turns), with and without pick windows.
    paired('take turns', ['check each trip', 'obstacle blind'], 'Pick windows')

    print('\nObstacle blind: apples per minute it set off for (as if every trip had worked)')
    print('against what it picked (mean over rows)')
    blind = {}
    for v in speeds:
        got = [by[('obstacle blind', v, r)] for r in rows if ('obstacle blind', v, r) in by]
        if not got:
            continue
        promised_apm = np.mean([rates(promised(x)).apples_per_minute for x in got])
        real_apm = np.mean([rates(x).apples_per_minute for x in got])
        failed = sum(p['outcome'] in FAILED for x in got for p in x['picks'])
        blind[v] = dict(promised=float(promised_apm), real=float(real_apm), failed=failed)
        print(
            f'  {v * 100:g} cm/s: promised {promised_apm:5.1f}, picked {real_apm:5.1f} '
            f'({failed} picks failed in {len(got)} rows)'
        )

    print('\nShare of arm time spent waiting for other arms (mean over rows)')
    waiting = {}
    for m in methods:
        cells = []
        for v in speeds:
            got = [by[(m, v, r)] for r in rows if (m, v, r) in by]
            share = np.mean([waiting_share(x) for x in got]) if got else math.nan
            waiting[f'{m}@{v}'] = float(share)
            cells.append(f'{share * 100:19.1f}%')
        print(f'  {m:16s}' + ''.join(cells))
    out['main'] = dict(
        table={f'{m}@{v}': t for (m, v), t in table.items()}, blind=blind, waiting=waiting
    )


def waiting_share(record):
    """
    Time the arms waited for each other on trips to apples in the middle stretch, over
    the arms' time passing that stretch.
    """
    lo, hi = stretch(record, *MIDDLE)
    x = record['apple_x']
    wait = sum(p.get('wait', 0.0) for p in record['picks'] if lo <= x[p['apple']] < hi)
    n_arms = record['job']['n_arms']
    return wait / (n_arms * rates(record).seconds)


def separated_tables(records, main_records, out):
    """
    Print separated arms against the joint schedule, paired by row.
    """
    if not records:
        return
    print(f'\nSEPARATED ARMS: {len(records)} runs (3 arms 2 m apart, a bin each)')
    print('  apples per minute and picked share; paired by row against the joint schedule')
    print('  with the arms overlapping (0.8 m apart)')
    overlap = {
        (r['job']['speed'], r['job']['row_seed']): r
        for r in main_records
        if r['job']['method'] == 'joint schedule' and r['job']['vehicle'] == 'continuous'
    }
    res = {}
    for v in sorted({r['job']['speed'] for r in records}):
        got = [r for r in records if r['job']['speed'] == v]
        apm = interval([rates(r).apples_per_minute for r in got])
        share = np.mean([rates(r).picked_share for r in got])
        d = [
            rates(r).apples_per_minute - rates(overlap[(v, r['job']['row_seed'])]).apples_per_minute
            for r in got
            if (v, r['job']['row_seed']) in overlap
        ]
        diff = interval(d)
        res[v] = dict(apm=apm, share=float(share), against_overlap=diff, n=len(got))
        print(
            f'  {v * 100:g} cm/s: {fmt(*apm)} apples/min ({share * 100:.0f}%), '
            f'separated - overlapping {fmt(*diff)} ({sum(x > 0 for x in d)}/{len(d)} rows)'
        )
    out['separated'] = res


def stop_and_go_tables(records, out):
    """
    Print the stop-and-go results by method.
    """
    records = [r for r in records if r['job']['vehicle'] == 'stop and go']
    if not records:
        return
    print(f'\nSTOP-AND-GO: {len(records)} runs')
    print('  method            step   apples/min       picked share   vehicle speed')
    res = {}
    for m in METHODS:
        for step in (1.0, 0.5):
            got = [
                rates(r)
                for r in records
                if r['job']['method'] == m and r['job'].get('stop_step', 1.0) == step
            ]
            got = [g for g in got if g is not None]
            if not got:
                continue
            apm = interval([g.apples_per_minute for g in got])
            share = interval([g.picked_share for g in got])
            speed = interval([g.metres_per_minute / 60 * 100 for g in got])
            res[f'{m}@{step}'] = dict(apm=apm, share=share, speed=speed, n=len(got))
            speed_text = fmt(*speed, 2, ' cm/s')
            apm_text = fmt(*apm)
            pct = share[0] * 100
            print(f'  {m:16s} {step:5g}  {apm_text:>14s}  {pct:12.0f}%  {speed_text:>16s}')
    out['stop_and_go'] = res


def side_tables(records, out):
    """
    Print the side sweeps, if any ran.
    """
    if not records:
        return
    print(f'\nSIDE SWEEPS: {len(records)} runs (5 rows each); apples/min (picked share)')
    groups = collections.defaultdict(list)
    for r in records:
        j = r['job']
        change = (
            f'{j["n_arms"]} arms'
            if j['n_arms'] != 3
            else f'{j["branches"]} branches'
            if j['branches'] != 'typical'
            else f'spacing {j["spacing"]:g} m'
        )
        groups[(change, j['method'], j['speed'])].append(rates(r))
    res = {}
    for change in sorted({k[0] for k in groups}):
        print(f'  {change}')
        for m in METHODS:
            cells = []
            for v in sorted({k[2] for k in groups}):
                got = groups.get((change, m, v))
                if not got:
                    continue
                apm = interval([g.apples_per_minute for g in got])
                share = np.mean([g.picked_share for g in got])
                res[f'{change}|{m}@{v}'] = dict(apm=apm, share=float(share), n=len(got))
                cells.append(f'{v * 100:g} cm/s: {fmt(*apm):>11s} ({share * 100:.0f}%)')
            if cells:
                print(f'    {m:16s}  ' + '   '.join(cells))
    out['side'] = res


def safety_and_cost(all_records, out):
    """
    Print the closest arm gap, branch touches and planning time of each method.
    """
    print('\nSAFETY AND COST')
    res = {}
    for m in METHODS:
        recs = [r for r in all_records if r['job']['method'] == m]
        if not recs:
            continue
        gap = min(float(r['summary']['closest arm gap']) for r in recs)
        hits = sum(r['summary'].get('hits', 0) for r in recs)
        wall = np.median([r['wall_seconds'] / 60 for r in recs])
        plan = np.median([r['plan_seconds']['median'] for r in recs])
        res[m] = dict(closest_gap=gap, hits=hits, wall_minutes=float(wall), plan_median=float(plan))
        print(
            f'  {m:16s} closest arm gap {gap * 100:4.1f} cm   branch touches {hits:4d}   '
            f'median run {wall:5.0f} min   median real planning time {plan:5.2f} s'
        )
    out['safety'] = res


def main():
    """
    Print every table, and save the numbers as JSON if asked.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--json', default=None)
    args = parser.parse_args()
    out = {}
    main_records, errors = load('main')
    sg_records, sg_errors = load('stop-and-go')
    sep_records, sep_errors = load('separated')
    side_records, side_errors = load('side')
    named = (
        ('main', errors),
        ('stop-and-go', sg_errors),
        ('separated', sep_errors),
        ('side', side_errors),
    )
    for name, errs in named:
        if errs:
            print(f'!! {name}: {len(errs)} failed runs: {errs[:5]}')
    if main_records:
        main_tables(main_records, out)
    stop_and_go_tables(sg_records, out)
    separated_tables(sep_records, main_records, out)
    side_tables(side_records, out)
    safety_and_cost(main_records + sg_records + sep_records + side_records, out)
    if args.json:
        with open(args.json, 'w') as f:
            json.dump(out, f, indent=1, default=float)


if __name__ == '__main__':
    main()
