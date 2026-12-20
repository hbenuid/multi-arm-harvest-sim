"""
Make every figure of the paper, with its tables and quoted numbers, into paper/figures/.

    uv run python main_results.py              # every figure
    uv run python main_results.py --no-render  # skip the two MuJoCo pictures (fast)

The figures are made from the run records of the paper's 95 runs, in
results/experiments/{main,stop-and-go,separated}/runs/. They are in run-records.zip of the
repository's v1.0 release on GitHub, to be unzipped in the repository's root. If an
experiment's records are missing, this script runs that experiment first, which takes hours
(about 13 hours for all three on a 24-thread desktop).
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ('main', 'stop-and-go', 'separated')  # the 95 runs behind the paper


def run(script, *args):
    """
    Run one of the scripts in scripts/ with this Python, and stop if it fails.
    """
    command = [sys.executable, str(ROOT / 'scripts' / script), *args]
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    """
    Run any experiment whose records are missing, then make the figures.
    """
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument('--no-render', action='store_true', help='skip the MuJoCo pictures')
    args = parser.parse_args()
    for name in EXPERIMENTS:
        runs = ROOT / 'results' / 'experiments' / name / 'runs'
        if not any(runs.glob('*.json')):
            print(f'no records for the {name} experiment: running it first (hours)')
            run('run_experiment.py', name)
    run('make_figures.py', *(['--no-render'] if args.no_render else []))
    print(f'figures written to {ROOT / "paper" / "figures"}')


if __name__ == '__main__':
    main()
