# Project plan: overlapping robot arms on a moving apple harvester

_Written 2026-11-26. Update this file when a decision changes._

## In one paragraph

A harvester drives along an orchard row beside a flat apple "fruit wall". Two
UR5e arms on the vehicle (three as a bonus) pick apples with suction cups and
drop them into one shared bin. Their reach overlaps, so they have to
coordinate so that they never collide with each other or with branches. The
paper shows that (1) branch-aware pick windows matter: planners that ignore
branches overestimate how fast the machine can drive, and (2) overlapping arms
coordinated by timing harvest faster than arms kept in fixed zones or behind an
interlock, including against the stop-and-go driving that current jointed-arm
harvesters use.

## Contributions (what the paper claims as new)

1. **Branch-aware pick windows for jointed arms on a moving vehicle.** For
   every apple and every arm, compute when the apple can be reached without
   hitting a branch as the vehicle drives past. Branches can split one window
   into two. Report how often that happens, and how much a branch-blind planner
   overestimates the safe speed.
2. **Timing coordination of overlapping jointed arms on a moving vehicle**, with
   the shared bin scheduled as a resource. Compare it with fixed zones, an
   interlock zone, and stop-and-go driving, and show when overlap pays off (for
   example, with uneven fruit).

**Not new; cite instead of claiming:**
- the speed metric (fastest speed with ≥95% picked): Pueyo Svoboda 2024, Zhu &
  Vougioukas 2026;
- fruit time windows from vehicle motion: Zion 2014, Mann 2016;
- adapting speed to the fruit seen ahead: Edan 1993, Fei & Vougioukas 2024
  (dropped from scope);
- wait-based conflict handling between two arms that stop to pick: Lammers
  2024, Yan & Li 2025;
- branch-aware planning for a single arm: Bac 2016.

**Open risk:** Lu et al. 2026 (Biosystems Eng. 272:104590, dual-arm tomato
harvesting in shared workspaces) hasn't been read. Get the PDF through the BU
library and check it before writing the related-work section.

## The setup

| Item | Decision |
|---|---|
| Crop | Apples on a flat, trellised fruit wall |
| Arms | 2 UR5e side by side along the row, overlapping reach (3 as a bonus) |
| Drop-off | One shared bin on the vehicle, centered behind the arms; the arm releases above it |
| Gripper | Suction, picking the apple straight on |
| Branches | Simple random branches (capsules along trellis wires plus side shoots). Obstacles. |
| Neighboring apples | Not obstacles (nudging is tolerated in real orchards) |
| Pull time | Random, 0.5–2 s, unknown until it ends. When a pull runs long, the planner replans. |
| Vehicle | Constant speed per run. Continuous driving and stop-and-go are compared. |
| Sensing | Exact apple positions, seen by a front camera before the apples reach the arms |
| Simulation | Kinematic MuJoCo: joints follow plans exactly; the vehicle pose is set directly |
| Coordination ladder | Take turns (core), then path choices (stretch), then full rerouting (stretch) |

## Methods compared

| Method | What it does |
|---|---|
| Fixed zones | Each arm picks only in its own stretch of wall; arms never meet |
| Interlock zone | Arms may enter the shared stretch, but only one at a time |
| Branch-blind | Our planner, but it plans as if there were no branches. Execution still checks collisions, so blocked picks fail. |
| Stop-and-go | The vehicle stops, the arms pick everything in reach, then it moves on |
| **Take turns (ours)** | Branch-aware windows plus timing coordination of overlapping arms and the shared bin |
| Path choices (stretch) | Take turns, plus 2–3 alternative paths per apple |
| Full rerouting (stretch) | Arms weave around each other |

## Metrics

- **Headline:** the fastest vehicle speed at which ≥95% of *reachable* apples
  are picked. Found by bisection on speed for each row; the median over rows is
  reported. "Reachable" means at least one arm can pick the apple without
  collision at some vehicle position.
- Apples picked per minute at fixed speeds.
- Arm idle time, planning time per decision, and the closest arm-to-arm
  distance (a safety check).
- Fraction of pick windows split by branches, and how far branch-blind planning
  overestimates the safe speed.

## Experiment sweep

Methods × fruit density and clustering × arm spacing (how much the arms
overlap) × continuous/stop-and-go, with 2 arms; 3 arms as a bonus. Rows are
random and seeded, about 50 per setting (fewer if time runs short), run in
parallel on 24 cores.

## Sim-only simplifications (state them in the paper)

Kinematic arms; instant suction contact; exact apple positions (no leaves
hiding apples); rigid branches; pull time drawn at random instead of
simulated. None of these is a shortcut that would stop the planner from running
on a real robot.

## Milestones

One pull request per milestone. Each PR description explains in plain words
what it does, how to run it and what to look at.

The intro/method and draft dates are guesses (the course dates aren't known).

| # | Target | Milestone | Done when |
|---|---|---|---|
| M0 | Nov 27 | **Setup**: environment, library checks, paper skeleton, this plan | Tests pass, paper builds |
| M1 | Nov 30 | **One arm harvests a moving wall**: row generator, vehicle + arm scene, IK checked against MuJoCo, collision checks, pick windows, trip planning (OMPL RRT-Connect + TOPP-RA), playback with suction and random pulls, a simple single-arm scheduler | A clip of one arm picking apples from a moving wall; pick windows plotted for one row |
| M2 | Dec 3 | **Two arms take turns**: arm-to-arm conflict check on timed trips, bin time slots, safe waiting poses, the take-turns planner with replanning, the baselines (fixed zones, interlock, branch-blind, stop-and-go). Intro + method section due (guess). | A clip of two arms sharing the overlap without contact; all baselines run |
| M3 | Dec 7 | **Experiments v1**: parallel runner, metrics, the speed bisection, first plots | Plots from a small sweep |
| M4 | Dec 10 | **Draft for peer review**: full sweep v1, results figures, a clip per method | The draft has real results |
| M5 | Dec 14 | **Stretch**: 3 arms, then path choices, then full rerouting if there's time | Whatever is done is in the results |
| M6 | Dec 17 | **Final**: reviewer fixes, final sweep, one command regenerates every figure, README | Final paper and code submitted |

**If behind, cut in this order:** full rerouting → path choices → 3 arms → the
arm-spacing sweep → fewer rows per setting.

## Code layout (planned)

```
src/harvest/
  paths.py          file locations
  orchard.py        random rows: wall, trellis wires, branches, apple clusters
  scene.py          builds the MuJoCo model: row, vehicle, arms, bin
  kinematics.py     analytic IK (ur-analytic-ik) matched to the MuJoCo model's frames
  collision.py      collision queries through MuJoCo
  windows.py        branch-aware pick windows
  trips.py          bin -> apple -> bin motions: OMPL RRT-Connect + TOPP-RA
  coordination.py   arm-to-arm conflict checks on timed trips, bin time slots
  planners/         take_turns, fixed_zones, interlock, branch_blind, stop_and_go
  sim.py            kinematic playback, suction, random pull times
  metrics.py        metrics and the speed bisection
  render.py         video clips (headless, EGL)
scripts/            run experiments, make figures, render clips
tests/              tests for every module
paper/              LaTeX (IEEE conference format)
```

## Libraries

All of these are checked by `tests/test_environment.py`.

| Need | Library |
|---|---|
| Simulation, collision checks, rendering | MuJoCo 4.0 (headless rendering via `MUJOCO_GL=egl`) |
| UR5e model | MuJoCo Menagerie, copied into `assets/` |
| Inverse kinematics | `ur-analytic-ik` (closed form, all 8 solutions) |
| Path planning | OMPL 2.0 (RRT-Connect) |
| Motion timing | TOPP-RA |
| Video | imageio + ffmpeg |
| Tests | pytest, Hypothesis |
