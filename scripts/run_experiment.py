"""
Run a named experiment (harvest/experiments.py) in parallel; records go to
results/experiments/<name>/runs/.

    uv run python scripts/run_experiment.py pilot --dry-run    # the jobs and a rough cost
    uv run python scripts/run_experiment.py pilot              # 22 runs at once
    uv run python scripts/run_experiment.py pilot --workers 8
    uv run python scripts/run_experiment.py main --snapshot    # from a frozen copy

Runs that already have a record from today's code are skipped, so a stopped experiment
picks up where it left off. A record from other code stops the script (--rerun-stale runs
those jobs again).

--method runs only that method's jobs (repeatable), e.g. to rerun one method after a fix
that touches only it (with --rerun-stale its records are replaced; docs/plan.md).

--snapshot runs the experiment from a frozen copy of the last commit (a git worktree in
.cache/sweeps/), writing to this checkout's results/, so editing the code while a
two-day experiment runs cannot reach it. Without it, every run checks that the code has
not changed since the start, and fails if it has.
"""

import argparse
import os
import subprocess
import sys
from collections import Counter

os.environ.setdefault('MUJOCO_GL', 'egl')
# One thread per run for numpy's and scipy's math libraries (set before they load): with
# ~22 runs on 24 hardware threads, their helper threads only spin and steal CPU from the
# runs (found 2026-12-01: load 91, a third of each worker's CPU in helpers).
for _var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

from harvest.experiments import (  # noqa: E402
    EXPERIMENTS,
    EXPERIMENTS_DIR,
    estimated_cost,
    pending,
    run_jobs,
)
from harvest.paths import REPO_ROOT, RESULTS_DIR  # noqa: E402


def git(*args) -> str:
    """
    Run a git command in the repository and return its output.
    """
    return subprocess.run(
        ['git', *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def run_from_snapshot(args) -> int:
    """
    Run this script again from a git worktree of the last commit.
    """
    if git('status', '--porcelain', '--', 'src', 'scripts', 'pyproject.toml', 'uv.lock'):
        sys.exit('commit the changes to src/ and scripts/ first: the snapshot is the last commit')
    commit = git('rev-parse', '--short=12', 'HEAD')
    tree = REPO_ROOT / '.cache' / 'sweeps' / commit
    if not tree.exists():
        git('worktree', 'add', '--detach', str(tree), commit)
    print(f'running from a snapshot of {commit} in {tree}', flush=True)
    command = ['uv', 'run', '--project', str(tree), 'python', 'scripts/run_experiment.py']
    command += [args.name, '--workers', str(args.workers)]
    command += ['--rerun-stale'] if args.rerun_stale else []
    for method in args.method or []:
        command += ['--method', method]
    env = dict(os.environ, HARVEST_RESULTS_DIR=str(RESULTS_DIR))
    return subprocess.run(command, cwd=tree, env=env, check=False).returncode


def main():
    """
    Run the named experiment, skipping jobs that already have a record.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('name', choices=sorted(EXPERIMENTS))
    parser.add_argument('--workers', type=int, default=22)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--rerun-stale', action='store_true')
    parser.add_argument('--snapshot', action='store_true', help='run from a frozen copy')
    parser.add_argument('--method', action='append', help="only this method's jobs")
    args = parser.parse_args()
    if args.snapshot and not args.dry_run:
        sys.exit(run_from_snapshot(args))

    out_dir = EXPERIMENTS_DIR / args.name
    jobs = EXPERIMENTS[args.name]()
    if args.method:
        jobs = [j for j in jobs if j.method in args.method]
        if not jobs:
            sys.exit(f'no {args.name} jobs for {args.method}')
    todo = pending(jobs, out_dir, args.rerun_stale or args.dry_run)
    hours = sum(estimated_cost(j) for j in todo) / 3600
    longest = max((estimated_cost(j) for j in todo), default=0.0) / 3600
    print(f'{args.name}: {len(jobs)} jobs, {len(todo)} to run')
    if args.dry_run and not args.rerun_stale:
        try:
            pending(jobs, out_dir)
        except RuntimeError:
            print('  (some records come from other code: running needs --rerun-stale)')
    for key, n in sorted(Counter((j.method, j.vehicle) for j in todo).items()):
        print(f'  {n:4d}  {key[0]}, {key[1]}')
    # The ratios behind estimated_cost were measured with ~20 runs at once, so they
    # already include the machine being shared.
    print(
        f'rough cost: {hours:.0f} core-hours; with {args.workers} at once about '
        f'{max(hours / args.workers, longest):.1f} h (the longest run alone: {longest:.1f} h)'
    )
    if args.dry_run or not todo:
        return
    failed = run_jobs(jobs, out_dir, workers=args.workers, rerun_stale=args.rerun_stale)
    if failed:
        print(f'{len(failed)} runs failed; see the .error.txt files in {out_dir / "runs"}')
        sys.exit(1)


if __name__ == '__main__':
    main()
