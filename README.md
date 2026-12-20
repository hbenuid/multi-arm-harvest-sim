# Obstacle-aware pick windows for multi-arm harvesting on a moving vehicle

<p align="center">
  <img src="docs/media/joint-schedule.gif" width="640"
       alt="Three UR5e arms on a vehicle driving along a trellised apple wall pick red apples with suction cups and drop them into one shared bin">
  <br>
  <sub>Three arms pick apples as the vehicle drives along the row, sped up. Their reaches overlap, and they all drop into one bin.</sub>
</p>

A harvester that keeps driving gives each arm only a short time to reach each apple, and
branches make that time shorter still. We plan for three UR5e arms whose reaches overlap:
the planner works out when each arm can reach each apple without touching a branch (its
**pick windows**), then decides which arm picks which apple, and when, without the arms
hitting each other. Choosing the arms' next trips together, it picks **21.9 apples per
minute**, against **16.1** when arms wait outside a shared zone and **12.4** for a
planner that ignores the branches.

This is a simulation study, in MuJoCo. Nothing here has run on a real robot.

**[Paper (PDF)](paper/paper.pdf)** · [Run records (v1.0 release)](https://github.com/hbenuid/multi-arm-harvest-sim/releases/tag/v1.0)

<sub>BU ME570 Robot Motion Planning final project, Fall 2026. Benjamin Hsu.</sub>

## How it works

**1. Find the pick windows.** As the vehicle drives past an apple, each arm can reach it
only for a stretch of travel: its pick window. We compute the windows for every approach
direction and arm posture (five directions, eight inverse-kinematics solutions), and keep
only the parts where the arm stays 2 cm from branches, wires and the vehicle. Branches
close 14% of these: some apples are blocked outright, and others get shorter or split
windows.

<p align="center">
  <img src="docs/media/windows.gif" width="480"
       alt="Pick windows of ten apples for one arm: a line for the vehicle sweeps across, windows turn solid while open, and dots mark picks">
  <br>
  <sub>The front arm's windows for ten apples as the vehicle drives on. A window turns solid while it is open, and a dot marks each apple this arm picked.</sub>
</p>

<details>
<summary><b>Windows by approach direction and posture</b></summary>

<p align="center">
  <img src="docs/media/windows.png" width="480"
       alt="Pick windows of 18 apples with and without branches, and the windows of one apple broken down by approach direction and arm posture">
  <br>
  <sub>(a) The front arm along a stretch of one row: gray without branches, blue with them. (b) One apple, mode by mode. Branches close 8 of its 38 modes, but its overall window barely changes.</sub>
</p>

</details>

**2. Go for the most urgent apple.** Each arm ranks the apples by deadline: the one whose
last chance closes soonest goes first, counting the arms behind it that could still pick
it. So the front arm takes the apples the others can't reach in time, and leaves the rest
for them.

**3. Plan the whole trip.** RRT-Connect plans the path out and back, and TOPP-RA times it
within the UR5e's joint limits. During the pull, the suction cup follows the moving apple
with analytic inverse kinematics. Every plan is charged 0.3 s of simulated time, so the
vehicle keeps moving while the arms think.

<p align="center">
  <img src="docs/media/pick.gif" width="480"
       alt="Close-up of the front arm: it reaches an apple, pulls it off while the vehicle moves, and carries it to the bin">
  <br>
  <sub>One trip of the front arm, in real time: reach the apple, pull it off while the vehicle moves, carry it to the bin.</sub>
</p>

**4. Keep the arms apart.** Each arm's planned motion is a timeline. A new trip is kept only
if a timed check shows it stays 2 cm from every other arm's timeline, with MuJoCo's exact
distances. The paper bounds how much the gap can shrink between the check's time steps, so
nothing slips through between them.

<p align="center">
  <img src="docs/media/arms-close.gif" width="480"
       alt="Three arms working side by side over the shared bin, with a live readout of the smallest gap between them">
  <br>
  <sub>The closest two arms came in this test run: 2.4 cm. Real time.</sub>
</p>

**5. Choose trips together.** When an arm comes free, the joint schedule plans options for
every arm that hasn't set off yet and picks one for each at once: first as many busy arms
as possible, then the trips that land soonest. The simpler version, taking turns, lets
each arm choose on its own.

## Results

We ran 95 seeded runs on five test rows that the planner was never tuned on, with the
vehicle at 1.5 and 3 cm/s. Rates count the middle 8 m of each 10 m row.

**Ignoring the branches doesn't pay.** A planner that treats the branches as if they
weren't there plans plenty of picks, but every touch of a branch ends one. At 1.5 cm/s it
sets out for 19.8 apples per minute and picks 12.4, which is 62% of its plan (53% at
3 cm/s).

<p align="center">
  <img src="docs/media/obstacle-blind.gif" width="480"
       alt="The front arm reaches for an apple, touches a branch, stops and backs out without the apple">
  <br>
  <sub>The planner that ignores branches: the front arm touches one, stops and loses the apple. 1.5x speed.</sub>
</p>

**Choosing trips together picks the most.** The joint schedule picks 21.9 and 22.8 apples
per minute at the two speeds. That is 1.7–3.0 more than taking turns and 5.8–6.8 more
than waiting outside a shared zone, on every row, and more than fixed zones in 9 of 10
runs.

<p align="center">
  <img src="docs/media/joint-vs-wait-outside.gif" width="480"
       alt="Two runs on the same row: above, the joint schedule; below, wait outside, each with a running count of apples picked">
  <br>
  <sub>The same row and the same 90 seconds: the joint schedule above, waiting outside a shared zone below. The counters show the apples each has picked. 9x speed.</sub>
</p>

**Pick windows halve the planning time.** Taking turns with pick windows picks about as
many apples as checking every trip for collisions, within the noise between rows, with
about half the planning time per decision.

**The arms never collide.** In all 95 runs no two arms came within 2 cm of each other, and
no method that knows the branches touched one.

**Overlapping arms make a shorter machine.** Spread 2 m apart, the same three arms never
meet and pick a little more: 23.8 against 21.9 apples per minute at 1.5 cm/s. But the
machine is 5.0 m long instead of 2.6 m.

<p align="center">
  <img src="docs/media/overlap-vs-apart.gif" width="480"
       alt="Two machines seen from the road: above, three overlapping arms on a 2.6 m machine; below, three arms 2 m apart on a 5.0 m machine">
  <br>
  <sub>The same row and the same minute, seen from the same distance: overlapping arms above, arms 2 m apart below. 6x speed.</sub>
</p>

**Picking while moving beats stopping to pick.** Stopping every 3 m to pick, the vehicle
averages about the same speed, 1.36 cm/s, but the joint schedule picks only 14.7 apples
per minute, against 21.9 while moving. A parked arm can use only the windows open at that
stop, while a moving arm sees each window pass in full.

<p align="center">
  <img src="docs/media/moving-vs-stop-and-go.gif" width="480"
       alt="Two runs over the same time: above, the vehicle drives on while the arms pick; below, it parks, the arms pick everything in reach, and it drives to the next stop">
  <br>
  <sub>One full stop-and-go cycle, about 5 minutes: moving above, stop-and-go below. 24x speed.</sub>
</p>

<p align="center">
  <img src="docs/media/results.png" width="560"
       alt="Apples picked per minute for each method at 1.5 and 3 cm/s; the joint schedule is highest among overlapping arms, obstacle blind lowest">
  <br>
  <sub>Apples picked per minute, mean and 95% interval over five rows. (a) How the arms share the wall. (b) What each method knows about the branches. Hollow markers: the picks obstacle blind planned.</sub>
</p>

<details>
<summary><b>Every method at both speeds (Table 1 of the paper)</b></summary>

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

## The simulation

![Three UR5e arms 0.8 m apart on a vehicle beside a trellised apple wall, seen along the row and from above](paper/figures/scene.png)

Three UR5e arms with suction cups ride 0.8 m apart on a vehicle, next to a flat fruit wall
of trellis wires, trunks and branches with about 30 apples per meter. Every row is drawn
from a seed, as is every run. We kept the choices a real robot would need: the UR5e's real
joint limits, the cup tracking the apple during the pull, and planning time counted on the
clock. The simulation is kinematic, though: the arms follow their plans exactly, and an
apple stays on the cup once it comes off.

## Run it

```bash
git clone https://github.com/hbenuid/multi-arm-harvest-sim.git
cd multi-arm-harvest-sim
uv sync                  # Python 3.12 and every dependency; uv is all you need
export MUJOCO_GL=egl     # render without a display

# Three arms harvest 2 m of row, about 7 minutes -> results/harvest_3arms.mp4
uv run python scripts/run_harvest.py --arms 3 --method "joint schedule"
```

<details>
<summary><b>More to try</b></summary>

```bash
uv run python scripts/render_scene.py --arms 3   # the scene -> results/scene.png
uv run python scripts/plot_windows.py            # pick windows of one row -> results/windows.png
uv run python scripts/watch_run.py               # replay a harvest in MuJoCo's viewer (needs a display)
```
</details>

<details>
<summary><b>Reproduce the paper</b></summary>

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
<summary><b>Repository layout and checks</b></summary>

```
src/harvest/
  orchard.py      random rows: wall, wires, branches, apple clusters
  scene.py        the MuJoCo model: row, vehicle, arms, bin
  kinematics.py   UR5e inverse kinematics, suction-cup pick poses
  windows.py      pick windows
  rrt.py, topp.py, trips.py      paths, their timing, and whole trips
  collision.py, coordination.py  collision checks, arm-to-arm checks, commitments
  planners/       taking turns, the joint schedule and the baselines
  sim.py          the harvest loop; experiments.py, metrics.py: runs and their numbers
scripts/          experiments, figures, clips and the README's GIFs
main_results.py   every figure, table and number in the paper
paper/            the paper (paper.pdf) and its LaTeX source
tests/            pytest
assets/           the UR5e model from MuJoCo Menagerie
```

```bash
uv run pytest                 # 431 tests, about 40 minutes
uv run ruff format --check . && uv run ruff check . && uv run ty check
cd paper && latexmk && cp build/main.pdf paper.pdf   # build the paper
```

The project ran as a series of milestone pull requests, each with a plain-words
walkthrough of what it does and how to check it, reviewed before it was merged.
</details>

## License

The code is under the MIT license ([`LICENSE`](LICENSE)). Third-party files keep their own
licenses. The UR5e model in `assets/universal_robots_ur5e/` comes from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (BSD-3-Clause), and
`paper/cvpr.sty` and `paper/ieeenat_fullname.bst` come from the
[CVPR author kit](https://github.com/cvpr-org/author-kit).
