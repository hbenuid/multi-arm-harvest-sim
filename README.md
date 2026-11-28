# Obstacle-aware pick windows for multi-arm harvesting on a moving vehicle

ME570 final project. Two (or three) UR5e arms on a vehicle pick apples from a
flat orchard fruit wall as the vehicle drives past. Each arm can reach each
apple only during a pick window, which branches and trellis wires shrink or
split. The arms' reach overlaps and they share one bin, so a planner uses the
windows to decide which arm picks which apple, and when, without the arms
colliding with each other or with obstacles. Simulated in MuJoCo.

The scope, decisions and milestones are in [`docs/plan.md`](docs/plan.md).

## Setup

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12 and every
dependency:

```bash
uv sync
uv run pytest        # checks that every library works on this machine
```

Video rendering runs without a display through EGL: `export MUJOCO_GL=egl`.

## Try it

```bash
uv run python scripts/render_scene.py     # a picture of the scene -> results/scene.png
uv run python scripts/plot_windows.py     # pick windows of one row -> results/windows.png
uv run python scripts/run_single_arm.py   # one arm harvests a row -> results/single_arm.mp4
```

## Paper

```bash
cd paper && latexmk  # -> paper/build/main.pdf
```

`paper/main.tex` starts in review mode (anonymous, line numbers). Set
`\reviewfalse` for the final version.

## Layout

| Path | Contents |
|---|---|
| `src/harvest/` | the Python package |
| `scripts/` | scripts that render pictures and clips and run experiments |
| `tests/` | tests |
| `assets/` | UR5e model from MuJoCo Menagerie (BSD-3-Clause) |
| `paper/` | LaTeX source of the paper |
| `docs/plan.md` | project plan |
