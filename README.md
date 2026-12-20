# Obstacle-aware pick windows for multi-arm harvesting on a moving vehicle

A simulation study: three robot arms on a vehicle pick apples from a fruit wall as the
vehicle drives past. Each arm can reach each apple only during a pick window, and branches
and trellis wires shorten or split those windows. The arms' reaches overlap and they share
one bin. The planner uses the windows to decide which arm picks which apple, and when,
without the arms hitting each other or the branches. Everything runs in MuJoCo with three
UR5e arms; none of it has been run on real hardware.

**[Read the paper (PDF, 8 pages)](paper/paper.pdf)**. Benjamin Hsu, final project for ME570
Robot Motion Planning at Boston University, fall 2026.

<p align="center">
  <img src="docs/media/joint-schedule.gif" width="640"
       alt="Three UR5e arms on a vehicle driving along a trellised apple wall pick red apples with suction cups and drop them into one shared bin">
  <br>
  <em>The joint schedule at work, seen from behind the vehicle, sped up.</em>
</p>

## Results

Over 95 seeded runs on five test rows, with the vehicle at 1.5 and 3 cm/s:

- **A planner that ignores the branches promises more than it delivers.** It picks only
  53–62% of the apples it sets out for, since every branch it touches ends a pick.
- **Pick windows save planning time.** Taking turns with pick windows picks as many apples
  as checking every trip for collisions, within the row-to-row noise, at about half the
  planning time per decision.
- **Choosing the arms' next trips together picks the most.** The joint schedule picks 21.9
  and 22.8 apples per minute. That is 1.7–3.0 more than taking turns and 5.8–6.8 more than
  waiting outside a shared zone, on every row. It picks more than fixed zones in 9 of 10 runs.
- **The arms never collide.** In all 95 runs no two arms came closer than the 2 cm
  clearance, and no method that knows the branches touched one.
- **Overlapping arms make a shorter machine.** Arms spaced 2 m apart, so they never meet,
  pick slightly more (23.8 against 21.9 apples per minute at 1.5 cm/s), but the machine is
  5.0 m long instead of 2.6 m.
- **Picking while moving beats stopping to pick.** At about the same average speed, the joint
  schedule picks 21.9 apples per minute while moving and 14.7 when it stops to pick.

<p align="center">
  <img src="docs/media/results.png" width="560"
       alt="Apples picked per minute for each method at 1.5 and 3 cm/s; the joint schedule is highest among overlapping arms, obstacle blind lowest">
  <br>
  <em>Apples picked per minute over the middle of the row, mean and 95% interval over five
  rows. (a) How the arms share the wall. (b) What each method knows about the branches.
  The hollow markers are the picks obstacle blind planned.</em>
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

- **Pick windows per mode.** For each apple, arm and *mode* (one of five approach
  directions and one of the UR5e's eight inverse-kinematics branches), the planner computes
  the stretch of vehicle travel during which the arm can pick the apple without coming
  within 2 cm of a branch, a wire or the vehicle. Branches block some apples outright,
  shorten or split the windows of others, and close 14% of all modes.
- **Deadlines.** Each arm picks first the apple whose last chance to be picked comes soonest
  (earliest deadline first).
- **Trips.** RRT-Connect with shortcutting plans the travel to and from the apple, our own
  implementation of TOPP-RA (checked against the toppra library) times it within the UR5e's
  joint limits, and the pull follows the moving apple with analytic inverse kinematics.
- **Keeping the arms apart.** Each arm's committed motion is a timeline. A new plan is
  committed only if a timed check shows it stays 2 cm from every other arm. The check
  steps through time by conservative advancement with MuJoCo's exact distances, and the
  paper proves how far the gap can shrink between steps.
- **Joint schedule.** When an arm comes free, the planner chooses the next trips of every
  arm that has not set off in one decision. It gives a trip to as many arms as possible, and
  then picks the trips that land soonest.

<p align="center">
  <img src="docs/media/windows.png" width="480"
       alt="Pick windows of 18 apples with and without branches, and the windows of one apple broken down by approach direction and arm posture">
  <br>
  <em>(a) Pick windows of the front arm along a stretch of one row, gray without branches
  and blue with them. (b) One apple, mode by mode. Branches close 8 of its 38 modes, but its
  overall window barely changes.</em>
</p>

## Run it

Only [uv](https://docs.astral.sh/uv/) has to be installed by hand. `uv sync` installs
Python 3.12 and the packages pinned in `uv.lock`: MuJoCo, NumPy, SciPy, Matplotlib, imageio
with ffmpeg, TOPP-RA and ur-analytic-ik, plus pytest, Hypothesis, ruff and ty for
development. The UR5e model is in `assets/`.

```bash
git clone https://github.com/hbenuid/multi-arm-harvest-sim.git
cd multi-arm-harvest-sim
uv sync                       # install Python 3.12 and every dependency
export MUJOCO_GL=egl          # render without a display
```

### Try it

```bash
uv run python scripts/render_scene.py --arms 3   # the scene -> results/scene.png
uv run python scripts/plot_windows.py            # pick windows of one row -> results/windows.png
uv run python scripts/watch_run.py               # run and replay a harvest in MuJoCo's viewer (needs a display)

# Three arms harvest 2 m of row with the joint schedule, about 7 minutes -> results/harvest_3arms.mp4
uv run python scripts/run_harvest.py --arms 3 --method "joint schedule"
```

### Make the paper's figures

`main_results.py` makes every figure, table and quoted number of the paper from the run
records of its 95 runs. The records are in the
[`v1.0` release](https://github.com/hbenuid/multi-arm-harvest-sim/releases/tag/v1.0):

```bash
curl -LO https://github.com/hbenuid/multi-arm-harvest-sim/releases/download/v1.0/run-records.zip
unzip run-records.zip                         # -> results/experiments/
uv run python main_results.py --no-render     # every table, number and plot, in seconds
uv run python main_results.py                 # also the two MuJoCo pictures, about 45 minutes
```

The figures, tables and `numbers.tex` (every number the text quotes) go to
`paper/figures/`. The full run also renders the scene and reruns one test run for the
frames strip, and checks that the rerun picks exactly as its record.

### Where the numbers come from

Every run is seeded, so a rerun gives the same picks, by the same arms, at the same times.
The paper's results are 95 runs in three experiments. If their records are missing,
`main_results.py` runs the experiments first, which takes about 13 hours on a 24-thread
desktop. To run them by hand:

```bash
uv run python scripts/run_experiment.py main --dry-run   # the jobs and a rough cost
uv run python scripts/run_experiment.py main             # 60 runs
uv run python scripts/run_experiment.py stop-and-go      # 25 runs
uv run python scripts/run_experiment.py separated        # 10 runs
uv run python scripts/sweep_report.py                    # the results tables from the records
```

The records say which code made them. The obstacle-blind runs come from commit `84278d1`
and the others from `bb1233e`, which differ only in the obstacle-blind method. Later
commits restyle the code without changing what it computes. Rerunning one job per method
with today's code gives the same picks as the records. The runner treats a record from
other code as stale, so rerunning over the old records needs `--rerun-stale`.

Other numbers in the paper come from `scripts/time_windows.py` (time to compute pick
windows) and `scripts/count_arm_checks.py` (arm-to-arm checks per motion).

### Checks

```bash
uv run pytest                 # 431 tests, about 40 minutes
uv run ruff format --check .
uv run ruff check .
uv run ty check
```

The code is formatted and linted with ruff, in the style of the ME570 homework, and
type-checked with ty.

### Build the paper

```bash
cd paper && latexmk && cp build/main.pdf paper.pdf
```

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
| `docs/plan.md` | project plan and every decision, with what was tried and dropped |

## How it was built

The project ran as a series of milestone pull requests, each with a plain-words
walkthrough of what it does and how to check it. [`docs/plan.md`](docs/plan.md) records the
scope and every design decision as it was made. The code was written with an AI coding
agent working to the rules in [`AGENTS.md`](AGENTS.md), with each pull request reviewed
before it was merged.

## License

The code is under the MIT license ([`LICENSE`](LICENSE)). Third-party files keep their own
licenses. The UR5e model in `assets/universal_robots_ur5e/` comes from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (BSD-3-Clause), and
`paper/cvpr.sty` and `paper/ieeenat_fullname.bst` come from the
[CVPR author kit](https://github.com/cvpr-org/author-kit).
