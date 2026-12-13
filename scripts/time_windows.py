"""
How long pick windows take to compute, per apple (for the paper's discussion).

    uv run python scripts/time_windows.py

Computes the windows of a 1 m row (seed 100, 30 apples, three arms, every mode, with and
without the branches) on one core and prints the time per apple. A real robot would compute
them as apples come into view: at 3 cm/s and 30 apples per meter, about one per 1.1 s.
"""

import os
import time

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(name, '1')  # one core, as one worker of the sweep

from harvest.experiments import Job  # noqa: E402
from harvest.windows import compute_windows  # noqa: E402


def main():
    """
    Compute the pick windows of a 1 m row on one core and print the time per apple.
    """
    job = Job(method='joint schedule', row_seed=100, speed=0.015, row_length=1.0)
    scene = job.scene()
    n = len(scene.row.apples)
    clock = time.perf_counter()
    compute_windows(scene)
    seconds = time.perf_counter() - clock
    print(f'{n} apples, {len(scene.arms)} arms: {seconds:.1f} s, {seconds / n:.2f} s per apple')


if __name__ == '__main__':
    main()
