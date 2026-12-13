# Obstacle-aware pick windows for multi-arm harvesting on a moving vehicle

ME570 final project. Three UR5e arms on a vehicle pick apples from a trellised fruit wall
as the vehicle drives past. Each arm can reach each apple only during a pick window, and
branches and trellis wires shorten or split those windows. The arms' reaches overlap and
they share one bin. The planner uses the windows to decide which arm picks which apple,
and when, without the arms hitting each other or the branches. Simulated in MuJoCo.

`main_results.py` makes every figure of the paper. The paper is `paper/main.tex`; the scope,
decisions and milestones are in [`docs/plan.md`](docs/plan.md).

## Make the figures

```bash
uv sync                                      # install Python 3.12 and every dependency
export MUJOCO_GL=egl                         # render without a display
uv run python main_results.py                # every figure, table and quoted number
uv run python main_results.py --no-render    # the same without the two MuJoCo pictures
```

The figures, tables and `numbers.tex` (every number the text quotes) go to
`paper/figures/`. With the run records in the ZIP, `--no-render` takes a few minutes.
The full run also renders the scene and reruns one test run for the frames strip,
about 45 minutes, and checks that the rerun picks exactly as its record.

**Dependencies.** Only [uv](https://docs.astral.sh/uv/) has to be installed by hand.
`uv sync` installs Python 3.12 and the packages pinned in `uv.lock`: MuJoCo, NumPy,
SciPy, Matplotlib, imageio with ffmpeg, TOPP-RA and ur-analytic-ik, plus pytest, ruff and
ty for development. The UR5e model is in `assets/`. Building the paper needs LaTeX, but
making the figures does not.

## Where the numbers come from

Every run is seeded, so a rerun gives the same picks, by the same arms, at the same
times. The paper's results are 95 runs in three experiments, whose records are in
`results/experiments/<name>/runs/` (in the ZIP; `results/` is not in git). If they are
missing, `main_results.py` runs the experiments first, which takes about 13 hours on a
24-thread desktop. To run them by hand:

```bash
uv run python scripts/run_experiment.py main --dry-run   # the jobs and a rough cost
uv run python scripts/run_experiment.py main             # 60 runs
uv run python scripts/run_experiment.py stop-and-go      # 25 runs
uv run python scripts/run_experiment.py separated        # 10 runs
```

The records say which code made them. The obstacle-blind runs come from commit `84278d1`
and the others from `bb1233e`, which differ only in the obstacle-blind method. Later
commits restyle the code without changing what it computes: rerunning one job per method
with today's code gives the same picks as the records. The runner treats a record from
other code as stale, so rerunning over the old records needs `--rerun-stale`.

Other numbers in the paper come from `scripts/time_windows.py` (time to compute pick
windows) and `scripts/count_arm_checks.py` (arm-to-arm checks per motion).

## Checks

```bash
uv run pytest                 # every test, about half an hour
uv run ruff format --check .
uv run ruff check .
uv run ty check
```

The code is formatted and linted with ruff, in the style of the ME570 homework, and
type-checked with ty.

## Paper

```bash
cd paper && latexmk   # -> paper/build/main.pdf
```

## Try it

```bash
uv run python scripts/render_scene.py --arms 3   # the scene -> results/scene.png
uv run python scripts/plot_windows.py            # pick windows of one row -> results/windows.png
uv run python scripts/run_harvest.py             # arms harvest a row -> results/harvest_2arms.mp4
uv run python scripts/watch_run.py               # replay a run in MuJoCo's viewer (needs a display)
uv run python scripts/sweep_report.py            # the results tables from the records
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
| `paper/` | LaTeX source of the paper (CVPR template) |
| `docs/plan.md` | project plan and every decision |
