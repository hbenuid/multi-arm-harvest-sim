"""Run a named experiment (harvest/experiments.py) in parallel; records go to
results/experiments/<name>/runs/.

    uv run python scripts/run_experiment.py pilot --dry-run    # the jobs and a rough cost
    uv run python scripts/run_experiment.py pilot              # 22 runs at once
    uv run python scripts/run_experiment.py pilot --workers 8

Runs that already have a record from today's code are skipped, so a stopped experiment
picks up where it left off. A record from other code stops the script (--rerun-stale runs
those jobs again).
"""

import argparse
import os
import sys
from collections import Counter

os.environ.setdefault("MUJOCO_GL", "egl")

from harvest.experiments import (  # noqa: E402
    EXPERIMENTS,
    EXPERIMENTS_DIR,
    estimated_cost,
    pending,
    run_jobs,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", choices=sorted(EXPERIMENTS))
    parser.add_argument("--workers", type=int, default=22)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--rerun-stale", action="store_true")
    args = parser.parse_args()

    out_dir = EXPERIMENTS_DIR / args.name
    jobs = EXPERIMENTS[args.name]()
    todo = pending(jobs, out_dir, args.rerun_stale)
    hours = sum(estimated_cost(j) for j in todo) / 3600
    longest = max((estimated_cost(j) for j in todo), default=0.0) / 3600
    print(f"{args.name}: {len(jobs)} jobs, {len(todo)} to run")
    for key, n in sorted(Counter((j.method, j.vehicle) for j in todo).items()):
        print(f"  {n:4d}  {key[0]}, {key[1]}")
    # The ratios behind estimated_cost were measured with ~20 runs at once, so they
    # already include the machine being shared.
    print(
        f"rough cost: {hours:.0f} core-hours; with {args.workers} at once about "
        f"{max(hours / args.workers, longest):.1f} h (the longest run alone: {longest:.1f} h)"
    )
    if args.dry_run or not todo:
        return
    failed = run_jobs(jobs, out_dir, args.workers, args.rerun_stale)
    if failed:
        print(f"{len(failed)} runs failed; see the .error.txt files in {out_dir / 'runs'}")
        sys.exit(1)


if __name__ == "__main__":
    main()
