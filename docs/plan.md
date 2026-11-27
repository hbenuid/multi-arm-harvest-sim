# Project plan: obstacle-aware pick windows for multi-arm harvesting on a moving vehicle

_Written 2026-11-26; reframed the same day after reading Lu 2026, Liu 2026 and
Zhang 2025. Update this file when a decision changes._

## In one paragraph

A harvester drives along an orchard row beside a flat apple "fruit wall". Two
UR5e arms on the vehicle (three as a bonus) pick apples with suction cups and
drop them into one shared bin. As the vehicle drives past an apple, each arm can
reach it only for a stretch of time: its **pick window**. Obstacles such as
branches and trellis wires shrink these windows or split them in two, and each
arm's windows differ. The paper shows that (1) planning with obstacle-aware
pick windows matters, because a planner that ignores obstacles promises a speed
it can't deliver, and (2) on a moving vehicle, overlapping arms have to
coordinate in a setting where waiting costs fruit, not just time.

## Contributions (what the paper claims as new)

1. **Obstacle-aware pick windows on a moving harvester (headline).** For every
   apple and every arm, compute the time intervals during which the moving
   vehicle puts the apple within reach without hitting an obstacle. Report how
   often obstacles shrink or split windows in realistic rows. Show how far an
   obstacle-blind planner overestimates the safe speed, and how much the
   obstacle-aware planner wins back, by using the second part of a split window
   or by handing the apple to the other arm.
2. **Coordinating overlapping jointed arms when waiting costs fruit.** On a
   parked robot an arm that waits loses seconds; on a moving vehicle its window
   can close. Coordinate the arms and the shared bin by timing, compare with
   the strategies of prior work (below), and test whether the coordination rules
   Lu 2026 found for a parked robot still hold on a moving one.

**Positioning (the related-work closing line):** harvesters that pick while
moving keep their arms apart (Zhu & Vougioukas 2026; Zhang 2025), harvesters
whose arms overlap stop to pick (Lu 2026; Liu 2026; Lammers 2024; Yan & Li
2025), and none plans around branches. This project is the case where all three
meet.

**Not new; cite instead of claiming:**
- the speed metric (fastest speed with ≥95% picked): Pueyo Svoboda 2024, Zhu &
  Vougioukas 2026;
- fruit time windows from vehicle motion, without obstacles: Zion 2014, Mann
  2016; implicitly Zhang 2025;
- several arms picking while the vehicle keeps moving, with the arms apart: Zhu
  & Vougioukas 2026, Zhang 2025;
- timing coordination of overlapping jointed arms on a parked or stop-and-go
  robot, including waiting outside the shared zone and repair during execution:
  Lu 2026, Liu 2026; wait-based handling also in Lammers 2024 and Yan & Li 2025;
- adapting speed to the fruit seen ahead: Edan 1993, Fei & Vougioukas 2024
  (dropped from scope);
- obstacle-aware planning for a single arm: Bac 2016.

**Numbers to compare against:** coordinating overlapping arms on a parked robot
saves 18–35% of harvest time over fixed zones (Liu 2026); a second arm cuts
harvest time by 45% on a moving asparagus harvester (Zhang 2025).

## The setup

| Item | Decision |
|---|---|
| Crop | Apples on a flat, trellised fruit wall |
| Arms | 2 UR5e side by side along the row, overlapping reach (3 as a bonus) |
| Drop-off | One shared bin on the vehicle, centered behind the arms; the arm releases above it |
| Gripper | Suction, picking the apple straight on |
| Obstacles | Simple random branches (capsules along trellis wires plus side shoots) and the trellis wires themselves |
| Neighboring apples | Not obstacles (nudging is tolerated in real orchards) |
| Pull time | Random, 0.5–2 s, unknown until it ends. When a pull runs long, the planner replans. |
| Vehicle | Constant speed per run. Continuous driving and stop-and-go are compared. |
| Sensing | Exact apple positions, seen by a front camera before the apples reach the arms |
| Simulation | Kinematic MuJoCo: joints follow plans exactly; the vehicle pose is set directly |
| Coordination ladder | Take turns (core), then path choices (stretch), then full rerouting (stretch) |

## Methods compared

Each baseline follows a published approach, so the comparison is against
competing methods, not straw men.

| Method | What it does | Follows |
|---|---|---|
| Fixed zones | Each arm picks only in its own stretch of wall; apples the front arm misses are left for the rear arm | Zhang 2025; Zhu & Vougioukas 2026 |
| Interlock zone | Arms may enter the shared stretch, but only one at a time | Industry practice |
| Wait outside the shared zone | Arms share the overlap; an arm waits outside it until the other leaves | Lu 2026's rules; Liu 2026 |
| Obstacle-blind | Our planner, but it plans as if there were no obstacles. Execution still checks collisions, so blocked picks fail. | The no-branch assumption of Zhu & Vougioukas 2026 |
| Stop-and-go | The vehicle stops, the arms pick everything in reach, then it moves on | Liu 2026 (0.8 m steps); "move-stop-harvest" noted in Zhang 2025 |
| **Ours (take turns)** | Obstacle-aware windows plus timing coordination of the arms and the shared bin; arms may hand apples to each other | — |
| Path choices (stretch) | Ours, plus 2–3 alternative paths per apple | — |
| Full rerouting (stretch) | Arms weave around each other | — |

## Metrics

- **Headline:** the fastest vehicle speed at which ≥95% of *reachable* apples
  are picked. Found by bisection on speed for each row; the median over rows is
  reported. "Reachable" means at least one arm can pick the apple without
  collision at some vehicle position.
- Apples picked per minute at fixed speeds.
- Arm idle time, planning time per decision, and the closest arm-to-arm
  distance (a safety check).
- How often obstacles shrink or split pick windows, and how often an apple is
  reachable by only one of the arms.
- How far obstacle-blind planning overestimates the safe speed, and how many of
  its planned picks fail.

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
| M2 | Dec 3 | **Two arms take turns**: arm-to-arm conflict check on timed trips, bin time slots, safe waiting poses, the take-turns planner with replanning, the baselines (fixed zones, interlock, wait outside the shared zone, obstacle-blind, stop-and-go). Intro + method section due (guess). | A clip of two arms sharing the overlap without contact; all baselines run |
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
  windows.py        obstacle-aware pick windows
  trips.py          bin -> apple -> bin motions: OMPL RRT-Connect + TOPP-RA
  coordination.py   arm-to-arm conflict checks on timed trips, bin time slots
  planners/         take_turns, fixed_zones, interlock, wait_outside, obstacle_blind, stop_and_go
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
