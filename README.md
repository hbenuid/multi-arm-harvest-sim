# Obstacle-aware pick windows for multi-arm harvesting on a moving vehicle

A simulation study. Three robot arms on a moving vehicle pick apples from a fruit wall. Their
reaches overlap and they share one bin. The planner decides which arm picks which apple, and
when, without the arms hitting each other or the branches.

Built in MuJoCo with three UR5e arms. Not tested on real hardware.

**[Read the paper (PDF, 8 pages)](paper/paper.pdf)** · Benjamin Hsu · ME570 Robot Motion
Planning, Boston University, fall 2026

<p align="center">
  <img src="docs/media/joint-schedule.gif" width="640"
       alt="Three UR5e arms on a vehicle driving along a trellised apple wall pick red apples with suction cups and drop them into one shared bin">
  <br>
  <em>The joint schedule at work, sped up.</em>
</p>

## Results

From 95 seeded runs on five test rows, with the vehicle at 1.5 and 3 cm/s.

### Ignoring branches doesn't pay

A planner that ignores the branches picks only 53–62% of the apples it goes for. Touching a
branch ends the pick.

<p align="center">
  <img src="docs/media/obstacle-blind.gif" width="480"
       alt="The front arm reaches for an apple, touches a branch, stops and backs out without the apple">
  <br>
  <em>The front arm touches a branch, stops and loses the apple. 1.5x speed.</em>
</p>

### Choosing trips together picks the most

The joint schedule picks 21.9–22.8 apples per minute: 1.7–3.0 more than taking turns and
5.8–6.8 more than waiting outside a shared zone, on every row.

<p align="center">
  <img src="docs/media/joint-vs-wait-outside.gif" width="480"
       alt="Two runs on the same row: above, the joint schedule keeps all three arms busy; below, wait outside leaves arms idle outside the shared zone">
  <br>
  <em>Same row, same 90 seconds. 9x speed.</em>
</p>

### Pick windows halve planning time

Taking turns with pick windows picks about as many apples as checking every trip for
collisions, with about half the planning time per decision.

### The arms never collide

In all 95 runs, no two arms came within 2 cm of each other, and no method that knows the
branches touched one.

### Overlapping arms make a shorter machine

Arms 2 m apart never meet and pick a little more (23.8 against 21.9 apples per minute), but
the machine is 5.0 m long instead of 2.6 m.

<p align="center">
  <img src="docs/media/overlap-vs-apart.gif" width="480"
       alt="Two machines seen from the road: above, three overlapping arms on a 2.6 m machine; below, three arms 2 m apart on a 5.0 m machine">
  <br>
  <em>Same row, same minute, seen from the same distance. 6x speed.</em>
</p>

### Picking while moving beats stopping

At about the same average speed, the joint schedule picks 21.9 apples per minute while moving
and 14.7 when it stops to pick.

<p align="center">
  <img src="docs/media/moving-vs-stop-and-go.gif" width="480"
       alt="Two runs side by side in time: above, the vehicle drives on while the arms pick; below, it parks, the arms pick everything in reach, and it drives to the next stop">
  <br>
  <em>One full stop-and-go cycle, about 5 minutes. 24x speed.</em>
</p>

### All methods

<p align="center">
  <img src="docs/media/results.png" width="560"
       alt="Apples picked per minute for each method at 1.5 and 3 cm/s; the joint schedule is highest among overlapping arms, obstacle blind lowest">
  <br>
  <em>Apples picked per minute, mean and 95% interval over five rows. Hollow markers: the
  picks obstacle blind planned.</em>
</p>

<details>
<summary>Every method at both speeds (Table 1 of the paper)</summary>

Apples picked per minute (mean ± 95% interval over five rows), the share of reachable
apples picked, and the share of arm time spent waiting for other arms.

| Method | 1.5 cm/s: apples/min | picked | waiting | 3 cm/s: apples/min | picked | waiting |
|---|---|---|---|---|---|---|
| Joint schedule (ours) | 21.9 ± 1.4 | 88% | 3.6% | 22.8 ± 1.5 | 46% | 0.8% |
| Take turns (ours) | 18.9 ± 2.2 | 76% | 3.6% | 21.1 ± 1.8 | 42% | 1.3% |
| Fixed zones | 19.0 ± 2.6 | 76% | 2.6% | 20.7 ± 0.5 | 42% | 0.9% |
| Wait outside | 16.1 ± 0.4 | 65% | 10.5% | 16.0 ± 1.2 | 32% | 2.0% |
| Check each trip | 20.6 ± 1.0 | 83% | 5.0% | 20.6 ± 4.3 | 42% | 0.8% |
| Obstacle blind | 12.4 ± 0.5 | 50% | 0.6% | 13.0 ± 1.8 | 26% | 0.1% |
| Separated arms (2 m apart) | 23.8 ± 1.8 | 95% | 0.0% | 23.7 ± 2.0 | 48% | 0.0% |

Stopping to pick every 2.99 m, with the average speed in brackets. While stopped, the joint
schedule makes the same decisions as taking turns.

| Method | apples/min | picked | waiting |
|---|---|---|---|
| Joint schedule (ours) / take turns (1.36 cm/s) | 14.7 ± 2.2 | 73% | 11.6% |
| Fixed zones (1.14 cm/s) | 13.6 ± 1.8 | 80% | 7.6% |
| Wait outside (1.12 cm/s) | 11.3 ± 2.8 | 68% | 26.6% |
| Obstacle blind (1.46 cm/s) | 9.0 ± 2.5 | 41% | 17.4% |

</details>

## How it works

![Three UR5e arms 0.8 m apart on a vehicle beside a trellised apple wall, seen along the row and from above](paper/figures/scene.png)

### Pick windows

For each apple, the planner works out when the arm can pick it without coming within 2 cm of
a branch, a wire or the vehicle, for each approach direction and arm posture. Branches block
some apples outright and cut or split the windows of others.

<p align="center">
  <img src="docs/media/windows.gif" width="480"
       alt="Pick windows of ten apples for one arm: a line for the vehicle sweeps across, windows turn solid while open, and dots mark picks">
  <br>
  <em>One arm, ten apples. A window is solid while it is open.</em>
</p>

<details>
<summary>Windows by approach direction and posture (paper figure)</summary>

<p align="center">
  <img src="docs/media/windows.png" width="480"
       alt="Pick windows of 18 apples with and without branches, and the windows of one apple broken down by approach direction and arm posture">
  <br>
  <em>(a) The front arm along a stretch of one row: gray without branches, blue with them. (b) One apple, mode by mode. Branches close 8 of its 38 modes, but its overall window barely changes.</em>
</p>

</details>

### Deadlines

Each arm picks the apple whose last chance comes soonest.

### Trips

RRT-Connect plans the path, TOPP-RA times it within the UR5e's joint limits, and the suction
cup follows the moving apple during the pull.

<p align="center">
  <img src="docs/media/pick.gif" width="480"
       alt="Close-up of the front arm: it reaches an apple, pulls it off while the vehicle moves, and carries it to the bin">
  <br>
  <em>One trip of the front arm, real time.</em>
</p>

### Keeping the arms apart

A plan is kept only if a timed check, using MuJoCo's exact distances, shows it stays 2 cm from
every other arm.

<p align="center">
  <img src="docs/media/arms-close.gif" width="480"
       alt="Three arms working side by side over the shared bin, with a live readout of the smallest gap between them">
  <br>
  <em>The closest the arms came in one test run. Real time.</em>
</p>

### Joint schedule

When an arm comes free, the next trips of every arm that hasn't set off are chosen together:
first as many busy arms as possible, then the trips that land soonest.

## Run it

You only need [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/hbenuid/multi-arm-harvest-sim.git
cd multi-arm-harvest-sim
uv sync                  # Python 3.12 and every dependency
export MUJOCO_GL=egl     # render without a display

# Three arms harvest 2 m of row, about 7 minutes -> results/harvest_3arms.mp4
uv run python scripts/run_harvest.py --arms 3 --method "joint schedule"
```

<details>
<summary>More to try</summary>

```bash
uv run python scripts/render_scene.py --arms 3   # the scene -> results/scene.png
uv run python scripts/plot_windows.py            # pick windows of one row -> results/windows.png
uv run python scripts/watch_run.py               # replay a harvest in MuJoCo's viewer (needs a display)
```

</details>

<details>
<summary>Reproduce the paper</summary>

`main_results.py` makes every figure, table and number in the paper from the records of its
95 runs, which are in the
[`v1.0` release](https://github.com/hbenuid/multi-arm-harvest-sim/releases/tag/v1.0):

```bash
curl -LO https://github.com/hbenuid/multi-arm-harvest-sim/releases/download/v1.0/run-records.zip
unzip run-records.zip                         # -> results/experiments/
uv run python main_results.py --no-render     # every table, number and plot, in seconds
uv run python main_results.py                 # also the two MuJoCo pictures, about 45 minutes
```

Output goes to `paper/figures/`. The full run also reruns one test run and checks that it
picks exactly as its record.

**Rerunning the experiments.** Every run is seeded, so a rerun gives the same picks, by the
same arms, at the same times. Without the records, `main_results.py` runs the experiments
first: about 13 hours on a 24-thread desktop. By hand:

```bash
uv run python scripts/run_experiment.py main --dry-run   # the jobs and a rough cost
uv run python scripts/run_experiment.py main             # 60 runs
uv run python scripts/run_experiment.py stop-and-go      # 25 runs
uv run python scripts/run_experiment.py separated        # 10 runs
uv run python scripts/sweep_report.py                    # the results tables
```

The records say which code made them: obstacle blind from commit `84278d1`, the rest from
`bb1233e`. These differ only in the obstacle-blind method, and later commits don't change
what the code computes. The runner treats records from other code as stale, so rerunning
over them needs `--rerun-stale`.

Other numbers in the paper come from `scripts/time_windows.py` (time to compute pick
windows) and `scripts/count_arm_checks.py` (arm-to-arm checks per motion).

**The README's GIFs** come from the same test runs, rerun and checked against their records:

```bash
uv run python scripts/make_readme_gifs.py --runs-only   # about 1 hour
uv run python scripts/make_readme_gifs.py               # -> docs/media/
```

</details>

<details>
<summary>Tests, checks and building the paper</summary>

```bash
uv run pytest                 # 431 tests, about 40 minutes
uv run ruff format --check .
uv run ruff check .
uv run ty check
cd paper && latexmk && cp build/main.pdf paper.pdf
```

</details>

## Layout

| Path | Contents |
|---|---|
| `src/harvest/` | the Python package: row, scene, kinematics, collision checks, pick windows, trips, the planners and the simulation |
| `src/harvest/planners/` | take turns, the joint schedule and the baselines |
| `main_results.py` | makes every figure of the paper |
| `scripts/` | experiments, figures, pictures and clips |
| `tests/` | tests |
| `assets/` | UR5e model from MuJoCo Menagerie (BSD-3-Clause) |
| `paper/` | the paper (`paper.pdf`) and its LaTeX source (CVPR template) |

## How it was built

The project ran as a series of milestone pull requests, each with a plain-words
walkthrough of what it does and how to check it, reviewed before it was merged.

## License

The code is under the MIT license ([`LICENSE`](LICENSE)). Third-party files keep their own
licenses. The UR5e model in `assets/universal_robots_ur5e/` comes from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (BSD-3-Clause), and
`paper/cvpr.sty` and `paper/ieeenat_fullname.bst` come from the
[CVPR author kit](https://github.com/cvpr-org/author-kit).
