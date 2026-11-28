# Project plan: obstacle-aware pick windows for multi-arm harvesting on a moving vehicle

_Written 2026-11-26; reframed the same day after reading Lu 2026, Liu 2026 and
Zhang 2025. M1 design decisions added 2026-11-27. Update this file when a decision
changes._

## In one paragraph

A harvester drives along an orchard row beside a flat apple "fruit wall". Two
UR5e arms on the vehicle (three as a bonus) pick apples with suction cups and
drop them into one shared bin. As the vehicle drives past an apple, each arm can
reach it only for a stretch of time: its **pick window**. Obstacles such as
branches and trellis wires shrink these windows or split them in two. The arms
are identical and side by side, so the rear arm sees the same windows as the
front arm, one arm spacing of travel later: which arm picks an apple is a
question of timing. The paper shows that (1) planning with obstacle-aware
pick windows matters, because a planner that ignores obstacles promises a speed
it can't deliver, and (2) on a moving vehicle, overlapping arms have to
coordinate in a setting where waiting costs fruit, not just time.

## Contributions (what the paper claims as new)

1. **Obstacle-aware pick windows on a moving harvester (headline).** For every
   apple and every arm, compute the time intervals during which the moving
   vehicle puts the apple within reach without hitting an obstacle. Report how
   often obstacles block apples or shrink or split their windows in realistic
   rows, both overall and per mode (one approach direction and arm posture,
   which is what a pull must fit in): obstacles often close most of an apple's
   modes while its overall window barely changes. Show how far an
   obstacle-blind planner overestimates the safe speed, and how much the
   obstacle-aware planner wins back, by choosing a mode that is really open, by
   using the second part of a split window, or by leaving the apple to the rear
   arm, which reaches it later.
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
| Arms | 2 UR5e side by side along the row, 0.8 m apart, overlapping reach (3 as a bonus). Upright on 0.4 m pedestals on the deck: bases 1.35 m above the ground and 0.55 m from the wall plane. M1 uses the front arm alone, where it sits in the two-arm layout. The arms are identical and mounted alike, so the rear arm's windows are the front arm's shifted by the arm spacing (up to small differences from the deck and bin); decided 2026-11-27 to keep this layout. Mounting the arms at two heights is the fallback if the paper needs arms whose windows really differ. |
| Fruit band | Apples only in the 0.9–2.1 m band the arms reach (the rest of the tree is another level's job). Without obstacles, every height in the band gives a pick window 1.15–1.85 m long along the row. |
| Drop-off | One shared bin on the deck, centered behind the arms; the arm releases 15 cm above the rim, cup pointing down |
| Pick windows | Measured in vehicle position along the row (not time), so they are computed once per row and reused at every speed. Kept per *mode*: an approach direction plus an IK posture (one of the UR5e's 8 solution branches), because a pull follows the apple and cannot switch posture or direction. A mode counts at a position when the cup can touch the apple and also sit 10 cm back on the same line (where the straight approach starts), both within joint ranges, away from singularities and collision-free. Sampled every 1 cm of travel, edges refined to 1 mm. Each arm's windows ignore the other arm (avoiding it is the coordinator's job). |
| Singularities | Arms stay away from the UR5e's three singularities (wrist and elbow angles with \|sin\| ≥ 0.1; wrist centre ≥ 5 cm outside the shoulder's offset cylinder), since following a moving apple through one needs joint speeds a real arm cannot reach |
| Gripper | Suction cup on a 15 cm tube. Five approach directions: straight at the wall, and tilted 25° up, down, forward and back. The cup's roll only turns the last joint, so it never affects reach or collisions. |
| Obstacles | Capsules: trellis wires every 0.5 m, a trunk every 0.9 m, limbs trained along the wires, and short side shoots growing toward the aisle. Sizes are typical values chosen by eye, not measured. |
| Branch density | An experiment setting: sparse, typical, dense (limb probability and shoots per metre) |
| Neighboring apples | Not obstacles (nudging is tolerated in real orchards) |
| Clearance | The arm and tool keep 2 cm from obstacles, the ground and the vehicle (the margin for sensing and timing error on a real robot). Choosing what to try (windows, travel to an apple) keeps 3 mm more, so a motion planned right at the limit is never refused on the way back for a hair's breadth; the way back and safety replays check the true 2 cm. Arm parts (the arm's own) only count when they touch, as in MoveIt. A carried apple is checked at its true size with no clearance: it may brush past a branch, as it does when pulled out of a real tree (decided 2026-11-27). Against arm parts that check is lenient by up to 2 cm, so M2's arm-to-arm check must cover another arm's carried apple. |
| Arm speed | Rated UR5e joint speeds (180°/s) and 6 rad/s² (about 3–5 m/s² at the cup, so a held apple stays on); one setting scales both down. TOPP-RA times paths against 92% of the acceleration limit because it enforces limits only at its grid points; tests check the result stays within 100%. |
| Pull time | Random, uniform 0.5–2 s, unknown until it ends. The planner assumes 1.25 s when deciding whether a pull fits in a window. The arm must be able to back off before the window closes, even at its slowest retreat (plus 2 cm), so a pull still going at that point makes it let go: the apple is missed (or left for the other arm). In M1 the next trip is planned once the pull ends, during the return, so a long pull never invalidates a plan. During the pull the cup holds still on the apple. |
| Trips past moving branches | The arm travels through the open aisle, planned in the vehicle's frame (vehicle, bin and arms only) with RRT-Connect and timed with TOPP-RA. It enters the canopy only along the straight approach line: at the standoff point (10 cm out) the cup eases from the vehicle's speed to a stop in the world (0.3 s), moves straight onto the apple (0.6 s), holds during the pull, moves straight back out 25 cm with the apple (0.8 s; 18 or 10 cm if the arm cannot reach that far), and eases back up to the vehicle's speed. So the retreat retraces poses the approach already checked. A final check replays every timed motion against the moving row (every 0.01 rad of joint motion and 2 mm of travel). If the replays keep failing, the fallback plans around a snapshot of the row where it will be (added 2026-11-27); a straight move too fast for the joints is retried 1.5× or 2× slower. |
| Path planner | Our own RRT-Connect with shortcutting (decided 2026-11-27): OMPL's random seed can only be set once per process, so a single plan could not be repeated on its own. Each plan takes its own seeded generator and an iteration budget (3000; 30000 as a last resort on the way back), so the same seed always gives the same path on any computer. |
| Release | The arm releases in the same posture (IK branch) it picked in when that posture can reach the bin, so it does not flip its elbow on the way back. The release takes 0.2 s; the apple is then placed in the bin. |
| Single-arm scheduler (M1) | Earliest deadline first among apples the arm can start on within 1 s; apples that would need a wait come after, soonest first, so the arm never idles while another apple is ready. For each apple, modes are tried from the soonest landing; a posture the arm cannot release in counts as 2 s later. At most 3 apples are tried per decision. |
| Vehicle | Constant speed per run. Continuous driving and stop-and-go are compared. |
| Sensing | Exact apple positions, seen by a front camera about 1.5 m before they come within reach; the planner replans as new apples appear |
| Planning time | The arm plans its next trip while doing the current one. Each plan gets a fixed budget of 0.3 s of sim time and a fixed number of tries, so runs repeat exactly. Real planning time is recorded, and runs that go over budget are flagged. In M1 about 10% of plans take longer than 0.3 s in Python (worst about 7 s, when fallbacks run); a real system would need a faster planner. |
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
| **Ours (take turns)** | Obstacle-aware windows plus timing coordination of the arms and the shared bin; either arm may take any apple | — |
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
- How often obstacles block apples or shrink or split their pick windows,
  overall and per mode.
- How far obstacle-blind planning overestimates the safe speed, and how many of
  its planned picks fail.

## Experiment sweep

Methods × fruit density and clustering × branch density (sparse / typical /
dense) × arm spacing (how much the arms overlap) × continuous/stop-and-go, with 2
arms; 3 arms as a bonus. Pick windows depend on the row and the vehicle position,
not on the speed, so they are computed once per row and reused at every speed. Rows are
random and seeded, about 50 per setting (fewer if time runs short), run in
parallel on 24 cores.

## Sim-only simplifications (state them in the paper)

Kinematic arms; instant suction contact; exact apple positions (no leaves
hiding apples); rigid branches; pull time drawn at random instead of
simulated; the cup holds still on the apple during the pull (no stem
stretch); a released apple is placed straight in the bin; the vehicle body is
not checked against the row (the deck stays farther from the wall than any
branch reaches, which a test checks). None of these is a shortcut that would
stop the planner from running on a real robot.

## Milestones

One pull request per milestone, or a few for a big one: M1 is split into three
(M1a world, kinematics and collision checks; M1b pick windows; M1c trips,
playback, the scheduler and the clip). Each PR description explains in plain
words what it does, how to run it and what to look at.

The intro/method and draft dates are guesses (the course dates aren't known).

| # | Target | Milestone | Done when |
|---|---|---|---|
| M0 | Nov 27 | **Setup**: environment, library checks, paper skeleton, this plan | Tests pass, paper builds |
| M1 | Nov 30 | **One arm harvests a moving wall**: row generator, vehicle + arm scene, IK checked against MuJoCo, collision checks (M1a); pick windows (M1b); trip planning (RRT-Connect + TOPP-RA), playback with suction and random pulls, a single-arm scheduler that picks the apple whose window closes soonest (M1c) | A clip of one arm picking apples from a moving wall; pick windows plotted for one row |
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
  rrt.py            RRT-Connect and shortcutting (own implementation, seeded per plan)
  trips.py          bin -> apple -> bin motions: RRT-Connect + TOPP-RA, timed replays
  coordination.py   arm-to-arm conflict checks on timed trips, bin time slots
  planners/         soonest_closing (M1); take_turns, fixed_zones, interlock, wait_outside,
                    obstacle_blind, stop_and_go
  sim.py            kinematic playback, suction, random pull times
  metrics.py        metrics and the speed bisection
  render.py         video clips (headless, EGL)
scripts/            run experiments, make figures, render clips (render_scene.py: a picture of
                    the scene; plot_windows.py: the pick windows of one row;
                    run_single_arm.py: one arm harvests a row, with a clip)
tests/              tests for every module
paper/              LaTeX (IEEE conference format)
```

## Libraries

All of these (except our own planner) are checked by `tests/test_environment.py`.

| Need | Library |
|---|---|
| Simulation, collision checks, rendering | MuJoCo 4.0 (headless rendering via `MUJOCO_GL=egl`) |
| UR5e model | MuJoCo Menagerie, copied into `assets/` |
| Inverse kinematics | `ur-analytic-ik` (closed form, all 8 solutions) |
| Path planning | Our own RRT-Connect (`rrt.py`); OMPL was dropped, see "Path planner" above |
| Motion timing | TOPP-RA |
| Video | imageio + ffmpeg |
| Tests | pytest, Hypothesis |
