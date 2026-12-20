# Project plan: obstacle-aware pick windows for multi-arm harvesting on a moving vehicle

_Written 2026-11-26; reframed the same day after reading Lu 2026, Liu 2026 and
Zhang 2025. M1 design decisions added 2026-11-27, M2 design decisions 2026-11-29,
fruit density, three arms and the headline metric 2026-11-30.
Update this file when a decision changes._

## In one paragraph

A harvester drives along an orchard row beside a flat apple "fruit wall". Two or
three UR5e arms on the vehicle pick apples with suction cups and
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

*Corrected 2026-12-02 after checking the papers:* Zhu & Vougioukas's moving harvester
(simulation only) splits the row into fixed frames and stacks Cartesian arms in each frame
that share it and yield to each other vertically (and assumes branches block no fruit), so
"keep their arms apart" is wrong for it. The positioning is now: harvesters designed to
pick while moving stack Cartesian arms or keep their arms apart; harvesters whose *jointed*
arms overlap stop to pick (Lu 2026, Liu 2026, Williams 2019: jointed arms that share
clusters and a platform that stops each 0.3 m; Lammers 2024); none plans around
branches. The gap is jointed arms with overlapping 3-D reaches on a moving carrier among
obstacles. Chen 2026 (dual-arm tomato) could not be found anywhere and is no longer cited.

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
| Arms | 2 or 3 UR5e side by side along the row, 0.8 m apart, overlapping reach (three arms built before M3 rather than as a stretch goal, decided 2026-11-30). Upright on 0.4 m pedestals on the deck: bases 1.35 m above the ground and 0.55 m from the wall plane. M1 uses the front arm alone, where it sits in the two-arm layout. The arms are identical and mounted alike, so the rear arm's windows are the front arm's shifted by the arm spacing (up to small differences from the deck and bin); decided 2026-11-27 to keep this layout. Mounting the arms at two heights is the fallback if the paper needs arms whose windows really differ. |
| Fruit band | Apples only in the 0.9–2.1 m band the arms reach (the rest of the tree is another level's job), 30 per metre of row: roughly what a commercial fruiting wall carries in this band, more than the arms can pick (decided 2026-11-30; was 12). Without obstacles, every height in the band gives a pick window 1.15–1.85 m long along the row. |
| Drop-off | One shared bin on the deck, centered behind the arms, 30 cm long per arm (0.6 m for two arms, 0.9 m for three; decided 2026-11-30). Each arm drops over its own share of the bin (with two arms, 15 cm either side of the centre; with three, 30 cm apart), 15 cm above the rim, cup pointing down. The arms still share the bin, and the arm-to-arm check covers the times they meet there: in their default postures both can release at once (9 cm apart), but in some postures a wrist reaches over the other arm's spot (decided 2026-11-29). |
| Pick windows | Measured in vehicle position along the row (not time), so they are computed once per row and reused at every speed. Kept per *mode*: an approach direction plus an IK posture (one of the UR5e's 8 solution branches), because a pull follows the apple and cannot switch posture or direction. A mode counts at a position when the cup can touch the apple and also sit 10 cm back on the same line (where the straight approach starts), both within joint ranges, away from singularities and collision-free. Sampled every 1 cm of travel, edges refined to 1 mm. Each arm's windows ignore the other arm (avoiding it is the coordinator's job). |
| Singularities | Arms stay away from the UR5e's three singularities (wrist and elbow angles with \|sin\| ≥ 0.1; wrist centre ≥ 5 cm outside the shoulder's offset cylinder), since following a moving apple through one needs joint speeds a real arm cannot reach |
| Gripper | Suction cup on a 15 cm tube. Five approach directions: straight at the wall, and tilted 25° up, down, forward and back. The cup's roll only turns the last joint, so it never affects reach or collisions. |
| Obstacles | Capsules: trellis wires every 0.5 m, a trunk every 0.9 m, limbs trained along the wires, and short side shoots growing toward the aisle. Sizes are typical values chosen by eye, not measured. |
| Branch density | An experiment setting: sparse, typical, dense (limb probability and shoots per metre) |
| Neighboring apples | Not obstacles (nudging is tolerated in real orchards) |
| Clearance | The arm and tool keep 2 cm from obstacles, the ground and the vehicle (the margin for sensing and timing error on a real robot). Choosing what to try (windows, travel to an apple) keeps 3 mm more, so a motion planned right at the limit is never refused on the way back for a hair's breadth; the way back and safety replays check the true 2 cm. Arm parts (the arm's own) only count when they touch, as in MoveIt. A carried apple is checked at its true size with no clearance: it may brush past a branch, as it does when pulled out of a real tree (decided 2026-11-27). Two different arms keep 2 cm from each other, and so does an apple one of them carries, at its true size (decided 2026-11-29); see "Arm-to-arm check". |
| Arm speed | Rated UR5e joint speeds (180°/s) and 6 rad/s² (about 3–5 m/s² at the cup, so a held apple stays on); one setting scales both down. TOPP-RA times paths against 92% of the acceleration limit because it enforces limits only at its grid points; tests check the result stays within 100%. |
| Pull time | Random, uniform 0.5–2 s, unknown until it ends. The planner assumes 1.25 s when deciding whether a pull fits in a window. The arm must be able to back off before the window closes, even at its slowest retreat (plus 2 cm), so a pull still going at that point makes it let go: the apple is missed (or left for the other arm). In M1 the next trip is planned once the pull ends, during the return, so a long pull never invalidates a plan. During the pull the cup holds still on the apple. With two arms (M2) a trip is committed whole, and it reserves the longest pull: 2 s, or until the arm must let go if that comes first. The other arm plans around that. If the pull ends early, the arm may leave early, but only if its new way out is clear of the other arm's commitments right then; otherwise it holds the apple until its reserved time (decided 2026-11-29). Planning that new way out is one more plan, so the arm holds the apple for that 0.3 s first. While the cup is on the apple (pulling or holding), the apple counts in the arm-to-arm check, so another arm can't knock it. |
| Trips past moving branches | The arm travels through the open aisle, planned in the vehicle's frame (vehicle, bin and arms only) with RRT-Connect and timed with TOPP-RA. It enters the canopy only along the straight approach line: at the standoff point (10 cm out) the cup eases from the vehicle's speed to a stop in the world (0.3 s), moves straight onto the apple (0.6 s), holds during the pull, moves straight back out 25 cm with the apple (0.8 s; 18 or 10 cm if the arm cannot reach that far), and eases back up to the vehicle's speed. So the retreat retraces poses the approach already checked. A final check replays every timed motion against the moving row (every 0.01 rad of joint motion and 2 mm of travel). If the replays keep failing, the fallback plans around a snapshot of the row where it will be (added 2026-11-27); a straight move too fast for the joints is retried 1.5× or 2× slower; a slowed approach lands later by as much, so it still starts inside the window (fixed in M2b: it used to start before the window opened, where its first pose could collide). When the way back is planned ahead (M2), the last-resort fallbacks (ten times the RRT budget, a smaller singularity margin) are skipped: failing then only means not taking that trip. |
| Path planner | Our own RRT-Connect with shortcutting (decided 2026-11-27): OMPL's random seed can only be set once per process, so a single plan could not be repeated on its own. Each plan takes its own seeded generator and an iteration budget (3000; 30000 as a last resort on the way back), so the same seed always gives the same path on any computer. |
| Release | The arm releases over its own drop spot in the same posture (IK branch) it picked in when that posture can reach the bin, so it does not flip its elbow on the way back. The way back aims at the copy of the release joint angles nearest the arm's posture (most UR5e joints turn ±360°, so one posture has two sets of angles; the far one can mean a full turn of the shoulder through the deck). The release takes 0.2 s; the apple is then placed in the bin. |
| Waiting poses | Every trip ends with a short move from over the bin to the arm's parking spot, unless the arm's next trip is ready in time, in which case it goes straight on (decided 2026-11-30: an arm left waiting over the bin blocked its neighbour's path to the wall, and the neighbour sat idle). The parking move keeps the whole arm out of the branches' reach, so it is safe without a replay. Before that change: an idle arm waited over its drop spot; if that was in the other arm's way, it first moved to a parking pose on its outer side: the cup over the deck, 40 cm outward, 35 cm back from the wall and 15 cm up from its base. A middle arm (three arms) has no outer side: it parks straight back and 60 cm up. Waiting has no deadline, so moving an idle arm does not break "first to plan keeps it". Every waiting pose keeps the whole arm out of the row's reach (the aisle reach plus the planning clearance), so the row can slide past an arm that holds still (decided 2026-11-29). |
| Scheduler (M1, used by every arm in M2) | Earliest deadline first among apples the arm can start on within 1 s; apples that would need a wait come after, soonest first, so the arm never idles while another apple is ready. For each apple, modes are tried from the soonest landing; a posture the arm cannot release in counts as 2 s later. At most 3 apples are tried per decision. |
| Arm-to-arm check | Every pair of parts on two different arms (links, tool, carried apple) is measured with MuJoCo's pairwise distance function, so nothing can be skipped by a broadphase and the gap is exact. Timed motions are checked by conservative advancement: from the exact gap and a bound on how fast any point of either arm can move for a given joint motion (from the arm's fixed link offsets), each check steps just as far as the arms could not have closed the spare gap. Between checks the gap can dip below the clearance by at most 2 mm, less than the 3 mm planning buffer, so a plan checked with the planning clearance keeps the true 2 cm all the way. A 4 s motion with both arms in the shared space takes 60–530 checks, 150 in the median (remeasured 2026-12-08 with `scripts/count_arm_checks.py`: 103 seeded random motion pairs that stay clear, about 5 ms per motion on a laptop; the first measurement, 25–330 checks, was from a few motions on 2026-11-29). |
| Shared strip | Where the two arms' reach overlaps: computed from pick windows on a branch-free test row (one apple per fruit height). For the default layout each arm reaches apples from 0.5 m behind to 1.3 m ahead of the vehicle's middle (mirrored for the rear arm), so the strip is 1.02 m wide, centred on the midpoint between the arms. With three arms there is a strip between each pair of neighbours, each a lock of its own; the middle arm shares both. The arm-to-arm check runs in every method, as a safety net for the baselines (decided 2026-11-29). |
| Two-arm coordination (M2) | **First to plan keeps it:** a trip is committed only if it stays clear of every other arm's commitments, and a commitment is never changed by another arm. An arm may change its own future (an early exit), again only if clear. **On a clash:** for each candidate apple, find the earliest start (in 0.1 s steps) that stays clear of the other arm, then choose by the M1 rule using that later landing time. **Which arm picks what:** the arm that is free next chooses from apples nobody has claimed; an apple's deadline is its last chance on *either* arm, so the front arm goes first for apples the rear arm can't reach. **Spread out** (decided 2026-11-30): an apple within 30 cm of another arm's current apple ranks as if its deadline came 5 s later, so the arms tend to work different stretches at once. An apple one arm let go stays open to the other. **Planning:** one planner, one plan at a time (one onboard computer); whoever asks first goes first, ties go to the front arm, and each plan keeps the 0.3 s budget (decided 2026-11-29). **How (M2b):** a trip is planned whole (out, approach, reserved pull, way back, release) and ends where the arm can wait. The wait is found by trying the same trip 1, 2, 4, ... delay steps later, then the steps in between, and the trip is planned again from there (at most 4 times). If only the way back clashes, the arm's default release posture is tried first: default postures never clash at the bin. A decision tries at most 3 apples and 10 trip plans; an apple needing no wait is taken at once. An arm whose trips all clash looks again after 2 s, when a new apple or window comes, or as soon as the other arm frees space (leaves early, lets go or parks). An arm whose waiting pose blocks every trip of the other parks, right away if idle, otherwise once its commitments end. One arm and two arms run through the same loop, so their results compare directly; M1's single-arm loop is gone. |
| Vehicle | Constant speed per run. Continuous driving and stop-and-go are compared. |
| Sensing | Exact apple positions, seen by a front camera about 1.5 m before the first arm can reach them; the planner replans as new apples appear |
| Planning time | The arm plans its next trip while doing the current one. Each plan gets a fixed budget of 0.3 s of sim time and a fixed number of tries, so runs repeat exactly. Real planning time is recorded, and runs that go over budget are flagged. In M1 about 10% of plans take longer than 0.3 s in Python (worst about 7 s, when fallbacks run); a real system would need a faster planner. Since M2 a decision plans whole trips (the way back too) and may plan them again after a wait, so overruns are more common: about half of all plans, for one arm or two, on a first sweep of 6 rows (M2b). |
| Simulation | Kinematic MuJoCo: joints follow plans exactly; the vehicle pose is set directly |
| Coordination ladder | Take turns (core), then path choices (stretch), then full rerouting (stretch) |

## Methods compared

Each baseline follows a published approach, so the comparison is against
competing methods, not straw men.

| Method | What it does | Follows |
|---|---|---|
| Fixed zones | The zones split at the midpoint between the arms, on the vehicle: the front arm picks only in front of it, the rear arm only behind it, so apples the front arm misses pass to the rear arm. Done by cutting each arm's pick windows where the apple crosses the midpoint (the pull and retreat must fit before it does). The arm-to-arm check still runs (both arms can work right at the midpoint), so the only difference from ours is that sharing is forbidden. | Zhang 2025; Zhu & Vougioukas 2026 |
| Separated arms | The same 3 arms 2.0 m apart instead of 0.8 m, so they cannot reach each other: one arm's cup reaches ±0.91 m along the row (measured from the layout, without branches), so 1.82 m would just touch; the rest is room for the cup, a carried apple and the 2 cm gap. Each arm drops into its own bin behind it, as a machine with separated arms would (the shared bin in the middle is out of the outer arms' reach). Planned with the joint schedule; with nothing shared, every method behaves the same. Continuous driving only. On a moving vehicle every apple still passes every arm, so spacing costs no reach, only machine length: 5.0 m instead of 2.6 m (outer bases plus 0.5 m of deck each end). Added 2026-12-01 evening (the user): the obvious question "why not space the arms apart?". 3 arms, like every other run (the user, for consistency); 2 separated arms at about the same machine length (3.0 m) and one arm alone were considered and not run. | The physical version of keeping arms apart: Zhang 2025; Zhu & Vougioukas 2026 |
| Interlock zone (**dropped from the sweep 2026-12-01 evening**, the user: no paper behind it, and it shares wait outside's lock, differing only in what a locked-out arm does; still in the code) | The shared strip (the stretch of wall both arms' cups can reach) is locked by whichever arm plans into it first; the other arm can't plan a trip into it until it is free, and picks something else. An arm holds the lock while its cup is in the strip, plus 0.5 s before and after (decided 2026-11-29). The cup counts as in the strip when it is within the strip along the row and closer to the wall than an idle arm may come, so the bin is never part of it. | Industry practice |
| Wait outside the shared zone | Arms share the strip; an arm sets off anyway and waits at the strip's edge until the other leaves. On a moving vehicle the branches slide past an arm that holds still, so it waits at a fixed pose per arm just outside the strip and back from the wall (cup 5 cm past the strip's edge, 42 cm from the wall plane, whole arm out of the branches' reach), then goes in (decided 2026-11-29). The lock is the same as for interlock. | Lu 2026's rules; Liu 2026 |
| Obstacle-blind | Our planner, but it plans as if there were no obstacles. When a trip would touch an obstacle, the arm stops at the moment of contact (like a real arm's protective stop), backs out the way it came and goes home; the pick fails, and the hit and the lost time are recorded. Backing out retraces the path in reverse, at the same pace, to where the trip started; an apple it held is lost, and touches while retracing are not counted again (decided 2026-11-29). How (M2c-2): its plans (windows, transits, way back) ignore the row; each committed motion is replayed against the real row, and the first *touch* of the arm or tool (no clearance) is when it stops. A carried apple brushing a branch is not a touch, as for our planner. Nobody knows about a hit before it happens, so the other arm has planned around where this one was going to be: if its motion would now come too close to the stopped arm, it stops too, just before, and backs out the same way (its pick fails as well), as a cell's safety system would. An idle arm in the way parks. A trip already committed to follow (planned during the way back) is called off, and its apple is open again. Parking moves are checked against the real row in every method: they are rare, both their ends are out of the branches' reach, and a blind park has no pick to fail. | The no-branch assumption of Zhu & Vougioukas 2026 |
| Check each trip | Our planner (take turns, like obstacle blind) and every motion checked against the branches, as any real planner does, but the apples are chosen by the windows that ignore the branches: it does not know when branches close or split an apple's window, and finds out only when a planned trip fails its check; it then tries another apple, and the failed tries cost planning time. It never touches a branch. How (built 2026-12-01): `RunSettings.method = "check each trip"`; the scheduler gets the windows without branches (as obstacle blind), planning and every replay see the branches (as take turns), and the pull is replayed against the row too (`ArmKit.check_pull`; pick windows vouch for the pull in every other method). A mode whose trip failed with no other arm in the way is not tried again until the vehicle has moved `retry_distance` = 5 cm: measured on 10 rows, a mode's open stretches between branches are longer than 6 cm in 90% of cases and its blocked stretches have a median of 26 cm, so 5 cm misses few openings at the cost of some retries on long blockages. Added 2026-12-01 evening (the user, on the agent's recommendation): obstacle blind alone shows only that checking for collisions helps, which nobody doubts; this tests whether the pick windows help beyond checking each trip, which is contribution 1's claim. With obstacle blind, it is compared with take turns (the same coordination), so only the windows differ. | Obstacle-aware planning for one arm (Bac 2016); collision-checked planners such as MoveIt |
| Stop-and-go | The vehicle stops, the arms pick everything in reach, then it moves on. Each step is sized so the stops together cover the wall the arms can reach, with no gaps: the shortest stretch both arms cover together at any fruit height, 2.19 m for the default layout (computed from the layout, without branches); it drives 0.3 m/s between stops, easing in and out at 0.3 m/s² (decided 2026-11-29). The arms wait over the bin while it drives. How (M2c-2): the first stop puts the first apple at the front edge of the covered stretch; at each stop the arms plan as usual with the vehicle parked (windows open at the stop never close), and the vehicle drives on once both arms are done and back over the bin. Its speed is the distance from the first to the last stop over the whole time. It is a vehicle mode that works with any coordination method; the main comparison uses ours. | Liu 2026 (0.8 m steps); "move-stop-harvest" noted in Zhang 2025 |
| **Ours (take turns)** | Obstacle-aware windows plus timing coordination of the arms and the shared bin; either arm may take any apple | — |
| **Ours (joint schedule)** | Take turns, but the next trips of all arms that have not set off are chosen together, so that they work apart (see below) | Lu 2026, Liu 2026, Zhu & Vougioukas 2026 (assigning fruit to all arms together) |
| Path choices (stretch) | Ours, plus 2–3 alternative paths per apple | — |
| Full rerouting (stretch) | Arms weave around each other | — |

## Keeping every arm busy: what was tried (2026-11-30)

The user saw the middle and rear arms of three sit still while the front arm did most of
the work. Measured on 3 rows of 2.5 m with 3 arms at 0.02 m/s (209 reachable apples):

| Variant | Picked | Apples/min | Front / middle / rear | Kept? |
|---|---|---|---|---|
| Before | 163 | 10.8 | 63 / 47 / 53 | |
| Park after trips + spread out | **172** | **11.3** | 54 / 57 / 61 | yes |
| + paths go around parked arms | 164 | 10.9 | 48 / 51 / 65 | no (2.5x slower) |
| + a planner per arm (parallel) | 149 | 9.9 | 44 / 47 / 58 | no |
| + each apple to the arm that can start it soonest | 161 | 10.6 | 48 / 46 / 67 | no |

The single planner is not a bottleneck (busy about a quarter of the time; arms wait under
a second in total for their turn). Most idle time is the row's two ends (the rear arm waits
about 96 s for the first apples), so experiments must measure long rows or the middle of
the run. Between its first and last apple the middle arm, which shares space with both
neighbours, is still idle about a quarter of the time. Options from the literature not yet
tried: conflict-based search ("try both arms first"), dynamic priority, and arms at two
heights (Zhu & Vougioukas stack arms vertically).

### Planning the arms together (2026-11-30, second round)

The user asked to try planning all arms together. Planning in the arms' joint space (18
joints) does not fit: the arms set off at different times and the pulls end at random, so a
joint plan would be stale at every pull's end. What was tried is the form multi-robot
planners use in practice, a search over who goes first (priority-based / conflict-based
search, limited to the next trip): when an arm's trips meet a neighbour's trip that has
not set off yet, both are planned again with this arm first, and the order with more trips,
then the earlier landings, is kept (`RunSettings.plan_together`, off by default). Motion
under way never changes, and the planner is charged one plan's budget per arm it plans.

Same 3 rows, each run with two random draws (pull times, planner randomness), 418 reachable:

| Variant | Picked | Apples/min | Arm idle |
|---|---|---|---|
| Ceiling: arms pass through each other (one draw, 209 reachable) | 202 / 209 (97%) | 13.6 | |
| Park + spread (as before) | 337 | 11.1 | 0.51 |
| + every posture can park (bug fix) | 328 | 10.9 | 0.48 |
| + planning together | 340 | 11.2 | 0.48 |

- Arms getting in each other's way cost about 15% of the harvest (the ceiling). A fifth
  to a third of the clashes are with a trip not yet started (what planning together can
  change); about half are with a neighbour's motion already under way, which no planner
  order changes, only where the arms are and which apples they take; the rest are with a
  neighbour waiting still.
- Planning together beat the same run without it in 5 of 6 pairs (+2 apples per row on
  average, spread 2.4): promising but not proven on 6 runs. It changed the order in about a
  fifth of the times it looked (58 of 274).
- The parking fix: outer arms that picked in some postures could not reach their parking
  pose without stretching towards the row, so they waited over the bin. Each arm now parks
  in its own posture when the preferred one is out of reach (a test checks every posture).
  No measurable effect on the harvest (−1.5 apples per row, spread 3.8).
- Noise: the same method on the same row with another random draw differs by up to 5
  apples, so M3 needs many rows per setting.
- The parking poses themselves are close to the best available: scored against
  neighbours' motion from runs on other rows, the outer arms' poses block 2% of the
  middle arm's motion (no pose does better: what remains is the base and shoulder), the
  middle arm's 18% of its neighbours' (best found 15%).

### Going around instead of waiting (2026-11-30, third round)

The user wants arms to pass around each other rather than wait. Until now a trip's path
ignored the other arms and only its timing avoided them (a wait). Measured on 4 rows, 75%
of the clashes happen while the arm travels to or from an apple (where a path can bend);
5% at the apple. After a look at the literature (prioritized planning in configuration-time
space, van den Berg & Overmars 2005; SI-RRT, Kerimov et al. ICAPS 2025; coupled planners
such as dRRT* / Fast-dRRT*), the user chose detours around the neighbours' committed motion,
keeping "first to plan keeps it" and the 0.3 s plan budget (decided 2026-11-30).

How it works (`RunSettings.detour_tries`, `take_turns.Detours`): when a trip meets another
arm while travelling, its travel is planned again (RRT-Connect, the same timing) keeping a
margin clear of where that arm is from 0.5 s before to 0.5 s after the meeting; up to 2
tries, each adding the next meeting. If no detour clears it, the trip waits as before. The
timed arm-to-arm check of the finished plan is unchanged and still decides safety.

Same 3 rows and two random draws as above (418 reachable):

| Variant | Picked | Apples/min | Arm idle | Plan time p90 (real) |
|---|---|---|---|---|
| Park + spread + parking fix | 328 | 10.9 | 0.48 | 5-8 s |
| + detours | 329 | 10.9 | 0.46 | 8-13 s (worst 258 s) |

- 14 to 22 trips per row went around a neighbour, and the arms were idle a little less,
  but no more apples were picked (paired differences 0, -9, 6, 0, 0, 4).
- A detour makes the travel longer, so the arm is busy instead of idle for about the same
  time; and the clashes that cost the most are with a neighbour at or near the same apple
  stretch, or at the bin, where no path goes around.
- Planning is slower (keeping clear is checked at every point of the search). The check is
  vectorised (`ArmGapChecker.clear_of`, 8x faster than asking pair by pair).
- Off by default (no gain, more planning). What is left of the gap to the ceiling is mostly
  about where the arms are and which apples they take at once: arm spacing and heights (in
  the M3 sweep) or assigning apples so neighbours work apart.

### Choosing apples so neighbours work apart (2026-11-30, fourth round)

Instead of resolving clashes, avoid them: rules for which apple an arm takes next, given
the apples its neighbours are on (`RunSettings.spread_rule`, `spread_radius`,
`spread_penalty`, `spread_height`). The hard rules let an apple through when its last chance
is under 10 s away, so no apple is lost to the rule itself. Same 3 rows x 2 draws:

| Rule | Picked (of 418) | Apples/min | Paired vs today (per row) |
|---|---|---|---|
| Today: nudge (within 30 cm: 5 s later) | 328 | 10.9 | |
| No spreading at all | 331 | 10.9 | +0.5 (spread 1.5) |
| Bigger nudge (45 cm, 15 s) | 344 | 11.4 | +2.7 (spread 4.4) |
| Keep out (never within 40 cm) | 289 | 9.7 | -6.5 (spread 7.4) |
| No crossing (never reach across a neighbour's reach) | 322 | 10.6 | -1.0 (spread 3.7) |
| Height split (bigger nudge, only within 30 cm in height) | 350 | 11.6 | +3.7 (spread 1.2; 6 of 6) |

The height split was chosen as the best of five on these rows, so it was checked on three
fresh rows (seeds 4-6, two draws each, 422 reachable): 312 against 307 for today's rule
(+0.8 per row, spread 2.9; better in 3, worse in 2). Most of its first lead was luck of the
rows; a small gain may be real.

- Today's nudge does nothing measurable by itself (the earlier gain was parking).
- Hard rules lose: an arm that may not take the apples near its neighbour mostly sits idle.
- Soft rules that look at height as well as distance along the row do best; the arms can
  share a stretch of wall if one works high and the other low.
- Defaults were unchanged at the time; the height split became the default for every
  method on 2026-12-01 (see "Tuned settings for every method").

### Joint schedule: choosing every free arm's next trip together (2026-11-30, fifth round)

The user saw the arms mostly taking turns ("might as well use one arm"). Measured on a 2.5 m
row: while all three arms have apples, all three work only about a quarter of the time,
and three arms pick 10.9 apples/min against 6.4 for one arm alone (1.7x, not 3x). The
literature's answer for overlapping workspaces is to assign fruit to all arms together so
that they work apart (Lu 2026, Liu 2026, Zhu & Vougioukas). Decided with the user:

| Choice | Decision |
|---|---|
| Method | A new method, **joint schedule**, beside take turns (both ours) |
| Horizon | The next trip of every arm that has not set off: free arms, and arms whose next trip is planned but not started (those may be planned again; motion under way never changes) |
| Goal | Most picks: the most arms with a trip, then the earliest landings in sum |
| Planner time | 0.3 s per arm planned |
| Joint motion (option 3) | Afterwards, a combined RRT over two arms' joints for clashes the schedule cannot avoid |

How (`planners/joint.py`, `_Harvest._joint_decision`): when an arm comes free, each joining
arm's options are planned on its own around the arms under way: a trip to each of its best
apples, the trip it has, or nothing new (only if standing where its trip was cut off is
clear). One option per arm is chosen; pairs are checked with the timed arm-to-arm check,
except pairs of commitments that stay as they were (already checked when made; an early
way back is only checked against the true clearance). An arm left without a trip then
decides alone around everything committed, as in take turns.

Six rows (three of them never used for tuning) x two draws, 840 reachable:

| Method | Picked | Apples/min | Two or more arms working | All three working |
|---|---|---|---|---|
| Take turns | 635 | 10.7 | 43% of the run | 10% |
| Joint schedule | **677** | **11.4** | 47% | 13% |

+3.5 apples per row (spread 2.5), better in 10 of 12 runs (the two others -1 each), and the
same on the fresh rows (+3.8). The first coordination change this session to help clearly.

Planning together also got a safety fix: an arm whose trip was taken back must get a new
one, since standing where its trip was cut off had not been checked against the others.

### Joint schedule, iterating (2026-11-30, sixth round; finished 2026-12-01)

Paired against the joint schedule (JS) on rows 1-6 x two draws (results/together/js_variants.*):

| Variant | Runs | Per row vs JS | Per row vs take turns |
|---|---|---|---|
| JS + height split (45 cm, 15 s, within 30 cm height) | 12 | +1.3 | +4.8 |
| JS + 5 apples per arm (max_apples 5, max_trip_plans 15) | 12 | +2.7 | +6.2 |
| JS without the spread nudge | 12 | -0.4 | +3.1 |
| **JS + height split + 5 apples** | 11 of 12 | **+4.2 (all 11 better)** | **+7.7** |

- Fairness check (results/together/turns_tuned.*): take turns with the same height split and
  5 apples gains +2.7 per row; JS + height split + 5 apples still beats it by +4.9 per row
  (11 of 11 better). The gain is the joint schedule's, not only the extra options.
- Fresh rows 7-9 (never used for tuning; results/together/fresh_confirm.* and
  turns_tuned.*), two draws each, 422 reachable:

  | Variant | Picked | Apples/min | Per row vs take turns |
  |---|---|---|---|
  | Take turns | 337 | 11.9 | |
  | Take turns + height split + 5 apples | 345 | 12.1 | +1.3 (spread 2.3) |
  | JS | 351 | 12.3 | +2.3 (spread 2.1) |
  | JS + 5 apples | 368 | 12.9 | +5.2 (spread 4.2) |
  | **JS + height split + 5 apples** | **377** | **13.3** | **+6.7 (spread 2.9; 6 of 6 better)** |

  Against take turns with the same tuning: +5.3 per row (spread 3.1), better in 6 of 6 (on
  rows 1-6: +4.9). The gain holds on rows it was not tuned on.
- Clash cost counter (`trips lost to clashes in joint decisions`): in about half the joint
  decisions a clash between two arms' new trips costs a trip.

### Joint motion (option 3) tried and dropped (2026-11-30)

A combined RRT over two arms' 12 joints for the pairs whose new trips meet, timed together.
It never produced a usable pair: in 10 of 14 attempts the two apples were within 10 cm of
each other along the row, and in half the attempts that reached the search, the two arms
could not even both stand at their apples at once. The clashes the joint schedule meets are
at the apples, where one arm has to come later; that is a timing question the schedule
already handles. The code was removed (the finding stays here); the clash counter stays.

### Tuned settings for every method (decided 2026-12-01)

The height split and the bigger search are now `RunSettings`' defaults, the same for every
method (ours and the baselines), so no method is compared with weaker settings than
another: `spread_radius` 0.45 m, `spread_penalty` 15 s, `spread_height` 0.3 m, `max_apples`
5, `max_trip_plans` 15 (were 0.3 m, 5 s, any height, 3 and 10). Runs made before this date
(results/together/*) used the old defaults; their scripts pass the variants on top of
whatever the defaults are, so rerunning them today gives the tuned numbers.
`scripts/watch_run.py --variant "before tuning"` shows the old settings.

The baselines (fixed zones, interlock, wait outside, obstacle blind) share this trip choice
and have not been run with the tuned settings yet; M3 is their first run with them.

Obstacle-blind records now say why an arm stopped (`PickRecord.stop_cause`: "touch", or
"other arm" when it stopped for the other arm after that arm's touch). A "dropped" apple can
be either; the test that checked every drop for a touch of its own was wrong, and the tuned
settings produced the first drop caused by the other arm.

### Open questions

- Obstacle blind, a planned trip set off after the other arm's touch: fixed 2026-12-01
  (other arms' unstarted trips are called off and planned again).
- Next: M3 (question round on the compute budget first). Arm spacing / heights stay in the
  M3 sweep.

## Metrics

- **Headline:** apples picked per minute at each of the two speeds (1.5 and 3 cm/s), for
  every method;
  stop-and-go, whose speed is not a setting, is one point per row (decided
  2026-11-30: with 30 apples per metre the arms cannot pick everything, so the
  rate is the clearest comparison).
- **Picked share** of reachable apples at each speed. *The 95% speed was dropped
  2026-12-01 evening (the user, with the cut to two speeds: a speed curve needs more
  speeds); cited in related work only.* Was: the fastest vehicle speed at which ≥95% of
  *reachable* apples are picked (as in Pueyo Svoboda 2024 and Zhu & Vougioukas 2026). Read off each row's speed
  curve: every row already runs at several speeds for the headline, the grid includes one
  slow speed, and the speed where the picked share crosses 95% is interpolated (between
  the two speeds either side of it); if even the slowest speed falls short, it is reported
  as "below" that speed. The median over rows is reported (decided 2026-12-01; was a
  bisection per row, which would have cost more than the rest of the sweep at 30 apples
  per metre). "Reachable" means at least one arm can pick the apple without collision at
  some vehicle position.
- Both are measured over the **middle of the row** only, the same way for every method
  (decided 2026-12-01; was the run's whole time): only apples in a middle stretch where
  every arm is working count, over the time the vehicle takes to pass that stretch. At a
  constant speed that is the stretch's length over the speed; for stop-and-go the stretch
  is a whole number of stops, and the time includes the stops. *Apples per minute* is
  apples from the stretch in the bin over that time; *picked share* is those apples over
  the stretch's reachable ones. A real row is ~100 m long, so its two ends (arms waiting
  for the first apples, the last apples picked by fewer arms) hardly matter; on a
  simulated 4 m row they would dominate. The stretch and the row length are chosen in M3
  from a few long rows: where the picked share along the row is flat.
- Arm idle time, planning time per decision, and the closest arm-to-arm
  distance (a safety check).
- **Waiting for other arms** (added 2026-12-01, as Lu 2026 and Liu 2026 report it): each
  trip's record keeps how long it waited for other arms (its landing put off, plus time
  held at the strip's edge).
- **The mode of every pick** (added 2026-12-01): approach direction and IK posture, so the
  paper can show how the pick windows win apples back (an open mode, the later part of a
  split window, or the apple left to the rear arm).
- How often obstacles block apples or shrink or split their pick windows,
  overall and per mode.
- What obstacle-blind planning promises against what it delivers, at each speed: the
  apples it set off for (as if every trip had worked) against those it picked, and how
  many of its planned picks fail (was: how far it overestimates the safe speed, which
  needed the 95% speed).

## Experiment sweep

Decided 2026-12-01 (question round on the compute budget):

| Choice | Decision |
|---|---|
| Machine | The user's 24-core computer, day and night, about 22 runs at once. One set of runs takes 1-2 days; two sets: v1 for the draft (Dec 10), final (Dec 16). |
| Row ends | Measure the middle of the row only (see Metrics). After the pilot (2026-12-01): **5 rows of 10 m** (seeds 100-104; was 10 rows, cut 2026-12-01 evening by the user), measured from 1 m to 9 m. |
| 95% speed | **Dropped 2026-12-01 evening** with the cut to two speeds (was: read off each row's speed curve). |
| Shape | **Main** comparison plus **side sweeps** that change one thing at a time. |
| Main | 5 methods (take turns, joint schedule, fixed zones, wait outside, obstacle blind; interlock dropped 2026-12-01 evening); 3 arms, typical branches, 0.8 m spacing; speeds **1.5 and 3 cm/s** (decided 2026-12-01 evening, the user: two speeds are enough; at 1.5 cm/s the arms nearly keep up, about stop-and-go's average pace, so stopping and moving compare at a matching speed; at 3 cm/s they cannot, where coordination and pick windows matter most; the pilot: joint schedule and fixed zones equal at 1 cm/s, +7.5% at 3 cm/s. Was 1.25, 1.5, 2 and 3; 5 cm/s cut earlier the same evening); **5 rows** of 10 m, seeds 100-104, the first five fresh seeds, fixed before any result (50 runs; was 20 rows, then 10 after the pilot; cut to 5 on 2026-12-01 evening by the user. What it costs, from the pilot's 4 rows at 3 cm/s: joint schedule vs fixed zones +7.5% per row, spread 4.8%, so ±5.9% with 5 rows against ±3.4% with 10; gaps under about 6% may come out too close to call). |
| Stop-and-go | Every method, on the main setting's 5 rows, with stops tiling the reach (2.99 m for 3 arms, as decided 2026-11-29): 25 runs. A half-step variant (each apple seen from two stops) was added after the pilot and cut again 2026-12-01 evening. Tests contribution 2 directly: do rules found on parked robots (wait outside, Lu 2026; fixed zones) rank the same when the vehicle keeps moving? |
| Separated arms | **Added 2026-12-01 evening (the user):** the joint schedule with the 3 arms 2.0 m apart and a bin per arm (see "Methods compared"), on the main rows and speeds: 10 runs (`experiments.separated()`; `HarvesterLayout.bin_per_arm`). |
| Check each trip | **Added 2026-12-01 evening (the user):** the main rows and speeds, 3 arms at 0.8 m: 10 runs, part of `main` (not in stop-and-go). All sets together (main, stop-and-go and these two; 95 runs): about 3 h on the runner's estimate, which ran high (one finished run took 60 min against 1.9 h estimated). |
| Side sweeps | **Cut 2026-12-01 evening** (8 pages leave no room; `experiments.side()` stays, unrun). Were: one change at a time: 2 arms; sparse and dense branches; arm spacing 0.6 m and 1.0 m. Methods by role: joint schedule and take turns (ours), fixed zones (contribution 2: how moving harvesters keep arms apart), obstacle blind (contribution 1: its overestimate should grow with branch density). 2 speeds, 5 rows of 10 m (about 200 runs). If the arms cannot park clear of each other at 0.6 m, the user is told first. |
| Planner speed | **Sped up first** (decided after the pilot, 2026-12-01: the pilot showed runs in the middle of a long row are 2-3x slower than the short-row batches the first estimate came from, so one set is about 2 days of the machine, not 1). Easy wins only, aiming at ~1.3x; the tests and a paired check that results hold come before the sweep. (The first answer, from the wrong estimate, was no speed-up.) A profile of one run spreads the time over collision checks (~1/3), shortening paths, following the apple with IK, timing with TOPP-RA and arm-to-arm checks, so no single fix gains much. The i7-13700K's 24 threads (8 fast cores with two threads each, 8 slower cores) give about 15 cores' worth with 22 runs at once. |
| PRs | M3a: the obstacle-blind fix, metrics over the middle, the parallel runner (seeded, resumable, each row's pick windows cached), a pilot on long rows choosing the stretch, row length and 5 speeds (shown to the user before the sweep). M3b: the main sweep and stop-and-go, first plots in paper/figures/. Side sweeps in M4. |
| Obstacle-blind fix | Before the sweep: when an arm touches a branch, every other arm's trip that is planned but not started is called off and planned again (its apple is open again), as a real cell would. |

Fruit density is fixed at 30 apples per metre (decided 2026-11-30). Pick windows depend on
the row and the vehicle position, not on the speed, so they are computed once per row and
reused at every speed and method. Rows are random and seeded; all methods run on the same
rows and draws, so they are compared pair by pair (the same row varies by up to 5 apples
between draws, more between rows).

### Pilot (2026-12-01)

4 fresh rows (seeds 200-203) of 10 m, 3 arms, typical branches; joint schedule and fixed
zones at 1 and 3 cm/s, and the joint schedule stopping and going
(results/experiments/pilot/, `scripts/pilot_report.py`).

- **Row ends:** at 3 cm/s only the first 0.5 m of the row is inflated (77-98% picked
  against about 45% after it; the arms are idle when the first apples come); nothing shows
  at the end. A 1 m margin each end is enough (the guess of ~3.4 m, the arms' joint reach,
  was wrong). Stop-and-go is measured over its whole stops inside the same stretch.
- **Speed curve:** both methods pick ~100% at 1 cm/s and about half at 3 cm/s; in the
  middle of the row they reach about 22 apples/min, so the 95% speed is near 1.3-1.5 cm/s.
- **Joint schedule vs fixed zones:** +6% apples/min at 3 cm/s (+1% to +11% per row), the
  same at 1 cm/s. Keeping the arms apart is a strong baseline.
- **Stop-and-go** (stops every 2.99 m) picks 84% of reachable apples in the middle (68-100%
  per row) at 1.3 cm/s on average: apples that branches leave open only between two stops
  are missed. Hence the half-step variant.
- **Cost:** in the middle of a long row every arm plans all the time: runs take 19x real
  time for the joint schedule and 9.5x for fixed zones (with 20 runs at once), 2-3x the
  short-row batches. The closest arm-to-arm gap was 2.0-2.2 cm in every run.

### Planner speed-up (2026-12-01)

Two changes that leave every result exactly as it was (tests compare the answers, and
fixed runs give identical records before and after):

- **Checks that never look at the row use a scene without it** (`Scene.without_row`): travel
  in the aisle (about 85% of all collision checks) and the arm-to-arm check. MuJoCo
  recomputes every body at every check, and each branch is a body: a check took 5.4 us
  without a row, 7.8 us on a 1.5 m row and 14.3 us on a 10 m row. This is why long rows
  ran 2-3x slower per simulated second than the short-row batches.
- **Edges are checked end first, then by halving** (`rrt.check_order`) instead of walking
  from one end: a blocked edge is found after a few checks; a clear one checks the same
  points, so the answer never changes.

Five fixed runs (joint schedule, fixed zones, obstacle blind, stop-and-go; rows of 0.6-3 m)
gave identical records before and after, 1.4-1.6x faster (obstacle blind on 0.6 m: 1.05x);
on the 10 m rows of the sweep the gain should be larger (2.6x per row-free check there).
The IK along the apple's path and TOPP-RA were left alone: faster versions would change
results slightly, and the gain already beats the 1.3x aimed for.

**Second round (2026-12-01)**, after a profile of four methods on a 10 m row with every arm
busy (by a second session): timing with TOPP-RA ~25% of the time, following the apple with
IK ~20%, collision checks 18-31%, arm to arm 7-18%. The user asked for more speed and said
results need not stay identical, only the planning must be right:

- **TOPP-RA specialized to box limits** (`topp.py`): toppra solves a small linear program at
  every grid point through a general interface; with only joint velocity and acceleration
  limits each has a closed form. The same grid and the same discretization (limits at both
  ends of each interval), so the same timings: 3.0 ms per path against 10.4 ms on 600 paths
  recorded from a run, durations equal to four decimals, within the limits. A compiled
  version (numba) would reach 1.3 ms but needs a new dependency; not worth it. Using fewer
  grid points with toppra instead was tried and rejected: up to 16-57% over the
  acceleration limit between grid points.
- **One-branch IK** for following the apple (`ArmKinematics.ik_branch`, plain floats):
  exactly `ik`'s answer (tested on 48,000 cases), about 2.5x faster.
- **The replay against the row** computes every sample at once, and hot checks skip the
  general bookkeeping (`CollisionChecker.arm_in_collision`).
- **Arm-to-arm pairs cached**; scalars clipped without numpy.
- **The apples are left out of the collision model** (display only, but 300 bodies
  recomputed at every check on a 10 m row); they are added last, so every other index stays.

Measured: on a 10 m row (main row 100, 5 cm/s) this round alone made runs 1.87x faster
(fixed zones, 810 to 433 s) and 1.89x (joint schedule, 1251 to 661 s), picking the same
apples; five short fixed runs gave the same apples picked and the same finishing times as
the original code, 2.0-2.8x faster with both rounds.

**Workers single-threaded (2026-12-01):** with 22 runs at once each worker had 47 threads
(numpy's and scipy's OpenBLAS each start a pool of 23) and the load average reached 91 on 24
hardware threads; the helpers spun and took about a third of each worker's CPU (found by the
second session 30 min into the sweep). OPENBLAS/OMP/MKL_NUM_THREADS=1 for the workers: one
thread each at ~99% CPU, load 22.

Long experiments run from a frozen copy of the last commit (`run_experiment.py
--snapshot`, a git worktree in .cache/sweeps/), and every run checks that the code it
loaded is the code the experiment started with, so editing during a sweep cannot mix
versions.

### Final sweep (2026-12-01 evening to 2026-12-02)

95 runs from commit bb1233e (main 60, stop-and-go 25, separated 10), about 3.2 h on the
machine (the runner's estimates ran about twice too high). Records: results/experiments/
{main,stop-and-go,separated}/runs/; the report: `scripts/sweep_report.py`; backup:
~/ME570-backups/sweep-final-84278d1-2026-12-02.tar.gz.

- **Three obstacle-blind runs stopped with errors**, two bugs in what it does after a
  touch, older than the sweep: (1) a departure 0.78 us after the arm was ready left a gap
  no timeline accepts (`plan_outbound` held only for gaps over 1e-6 s, timelines accept
  1e-9 s); (2) retracing a trip after a touch stayed blocked by an arm parked, or stopped
  after its own touch, where the trip passed. Fixed in 303f4b0 and 84278d1: the threshold
  is 1e-9 s, and a blocked arm plans a new way to a parking pose (`_recover`). Both act
  only where runs used to stop. **All 15 obstacle-blind runs were rerun** from 84278d1
  (`run_experiment.py --method "obstacle blind" --rerun-stale`): the 12 that had finished
  came out identical, and so did two stop-and-go runs of other methods (joint schedule,
  take turns, row 102). The report accepts obstacle blind's records from the fixed code
  (`RERUN_METHODS`); every other method's come from bb1233e.
- **Obstacle blind picks a few apples no careful arm reaches** (1-3 per run): it stops only
  at a touch, so it can pass closer than 2 cm. They count as picked; the denominator stays
  the row's reachable apples, the same for every method (`metrics._counts`).
- **Separated arms** never came closer than 17.8 cm and never waited for each other.
- **In stop-and-go the joint schedule is take turns**: joint decisions run only while the
  vehicle moves (`next_trip`), so the two give identical records there.
- Every method kept the arms 2 cm apart (to the 2 mm the check allows) and, except obstacle
  blind, never touched a branch.

**How the paper argues claim 1 (decided 2026-12-02, the user, on the agent's
recommendation):** both halves, stated as the data show them. (1) Ignoring branches
promises picks the arms cannot deliver: obstacle blind delivers about 60% of the apples it
sets off for. (2) Pick windows get as many apples as checking every trip, with about half
the planning effort (median real planning time per decision 1.35 s for take turns
against 2.6 s for check each trip; apples per minute within the noise). The simulation
charges a fixed 0.3 s per decision, so planning effort shows in real planning time, not
in apples per minute; the paper says so.

### Figures and tables (M4, 2026-12-02)

`scripts/make_figures.py` makes all of them from the records into paper/figures/:
results.pdf (apples per minute by method at both speeds, (a) sharing the wall, (b)
knowing the branches), planning.pdf (real planning time per decision), windows.pdf (pick
windows of a stretch of row 100 and one apple mode by mode; that apple is chosen as the one
in the stretch whose window loses under 2% with the most modes closed, which the caption
must say), scene.png (3 arms), table_results.tex (full width: `table*`),
table_windows.tex, and numbers.tex (151 macros for every number the text quotes; `\input`
it in the preamble). What the windows and the modes show, over the 5 sweep rows (1500
apples): branches block 7% of apples for every arm, shorten 16% and split 3%; they close
14% of modes; for apples still reachable with some mode closed, the median window loses 0%
of its length while 14% of its modes close. 5% of the picks of take turns and the joint
schedule land while the straight-on approach is closed there, 1.5% in the later part of a
window branches split; an apple left to an arm behind because branches block the one in
front is rare (0.1%). Checked: all 3653 of their picks land inside a pick window of their
own mode.

### The paper's rough draft (decided 2026-12-02, the user)

The agent writes a full rough draft in paper/main.tex (branch paper/draft), with TODO notes
where a claim or number needs the user's check; the user then rewrites it. Decisions:
title "Obstacle-Aware Pick Windows for Multi-Arm Picking from Moving Targets: An
Apple-Harvesting Study"; the method stated for any targets that move past the arms
(harvesters, conveyors), harvesting as the test; pick windows lead (claim 1), coordination
second; separated arms as a trade-off in the results; formal pieces: a problem statement
with sets, pseudocode for the joint schedule and for pick windows (the windows one goes
first if over 8 pages), and a proposition that the timed arm-to-arm check keeps the
clearance; author block left as a placeholder; written in "we".

Introduction order (decided 2026-12-08, the user): broad first, narrowing one step per
paragraph: targets that move past arms in general (conveyors, harvesters), what makes it hard
(overlapping arms, obstacles), what earlier work leaves open, our method in general terms, and
only then apple harvesting as the test case. Apples are an example scenario; the method is
claimed for any targets and obstacles that move together past the arms along a straight line at
a known speed, each seen before it comes into reach. The agent drafted it for the user to
rewrite. For the intermediate submission (Introduction and Methods only, due 2026-12-08),
`paper/intro_methods.tex` builds that part of `main.tex`. Author block filled in the same day.
After comparing it with the course's example papers (same day, the user), the intermediate
version also prints the related work (every example has it inside or right after its
introduction), and puts "to be written" in place of the abstract, which quotes results.
Experiments, results, discussion and conclusion stay out. Later that night the user asked for
the submission to match the length of the examples' introduction and methods (about 3 pages in
the three closest, reports 12, 15 and 27), so `main.tex` was trimmed for both versions. The
related work went to two paragraphs and 20 references (from 41), Fig. 1 to one column, and the
introduction, problem and method were tightened. The experimental setup was left out of the
intermediate version, and the planning-time paragraph moved from the method to the
experiments. The intermediate PDF is 4 pages with references and the full paper went from 9 to
7 pages. Colons and semicolons are used only where needed (the user, same night).

### The final paper (decided 2026-12-12, the user)

The full report is due 2026-12-13 (the course moved the date past Dec 10; the user, 2026-12-12),
same rules: CVPR camera-ready, at most 8 pages including references. The user asked the
agent to finish `main.tex` (branch paper/full-draft): the introduction, related work,
problem and method stay as revised on Dec 8, and the agent redrafts the abstract,
experiments, results, discussion and conclusion to submit as is (no TODO notes left), with
small fixes in the earlier sections only where they must agree with the results, each
listed in the PR. Decisions:

- **Weak claims softened and reported as they are.** Check each trip against take turns is
  within the row-to-row noise (check each trip ahead on 4 of 5 rows at 1.5 cm/s, 2 of 5 at
  3 cm/s), so pick windows "come within the noise" of checking every trip (was "reach the
  throughput"), and their gain is planning time. The joint schedule against fixed zones is
  ahead in 9 of 10 paired runs, and the text says how sure that is: the interval reaches
  zero at 1.5 cm/s and only just clears it at 3 cm/s (2.07 ± 1.98; the Dec 12 draft wrongly
  said both reach zero, fixed 2026-12-13).
- **Wording in the style of the user's ME570 homework** (2026-12-13, the user): short
  declarative sentences, everyday words, no asides in parentheses, "so" rather than
  "therefore" or "thus". All numbers and claims unchanged. The sim-only simplifications
  the paper had left out (cup holds still during the pull, apple put straight in the bin,
  vehicle body not checked against the row) were added to Discussion, Simulation.
- **Against the course's grading criteria** (2026-12-13, the user asked for all four
  fixes): related work in three headed paragraphs (multi-arm harvesters; obstacles and
  approach directions; moving targets and multi-arm planning) with 14 more sources from
  the literature review, each claim limited to what docs/related-work-sources.md records
  (the stop/move classes are credited to Zhu and Vougioukas); the abstract cut to about
  180 words; a reproducibility sentence in Experiments (code, run records and the figure
  script are submitted with the paper); the README rewritten for the code submission.
  Still 8 pages.
- **Code style of the ME570 homework, checked with uv, ruff and ty** (2026-12-13, the
  user): docstrings on every public module, class and function with the quotes on their
  own lines, single quotes, optional arguments keyword-only, pylint naming; ty added and
  passing. Pylint's size limits (5 arguments, 50 statements, 12 branches) stay off: the
  simulator functions that made the results exceed them, and splitting them now would
  mean submitting code other than the code that made the results. The restyle does not
  change what the code computes: syntax trees are identical apart from docstrings for the
  layout pass, and reruns of one job per method match their records.
- **The spare page** goes to a strip of frames from a test run of the joint schedule
  (`scripts/render_frames.py`: reruns test row 100 at 1.5 cm/s, checks the rerun picks
  exactly as the sweep's record, caches it in results/frames/) and a fuller discussion:
  real planning time against the 0.3 s charged (and that charging it would cost the joint
  schedule more than fixed zones), the time to compute pick windows online (0.84 s per apple
  on one core, `scripts/time_windows.py`, against one apple per 1.1 s at 3 cm/s),
  perception, the five rows. Not added: apples per minute per meter of machine, the
  saturation at 3 cm/s.
- **No links** to code or video in the paper (the repo is private).

## Sim-only simplifications (state them in the paper)

Kinematic arms; instant suction contact; exact apple positions (no leaves
hiding apples); rigid branches; an obstacle-blind arm stops instantly at a touch (a real
protective stop takes a fraction of a second to brake); pull time drawn at random instead of
simulated; the cup holds still on the apple during the pull (no stem
stretch); a released apple is placed straight in the bin; the vehicle body is
not checked against the row (the deck stays farther from the wall than any
branch reaches, which a test checks); pick windows are computed for the whole row
before the run and their computing time is not charged to the clock (the scheduler
only uses an apple's windows once the camera has seen it; a real robot would compute
them as apples come into view). None of these is a shortcut that would
stop the planner from running on a real robot.

## Milestones

One pull request per milestone, or a few for a big one: M1 is split into three
(M1a world, kinematics and collision checks; M1b pick windows; M1c trips,
playback, the scheduler and the clip), and so is M2 (M2a safety layer; M2b the
take-turns planner and two-arm run; M2c the baselines). Each PR description explains in plain
words what it does, how to run it and what to look at.

**Deadline: the final paper was due Dec 10** (confirmed by the user 2026-12-01; there is no
draft or peer-review step; moved to Dec 13, see "The final paper"). **Format** (decided 2026-12-01): the CVPR template, final
version (author block, no line numbers), as the course's example papers use, in Times as the
template sets it (under XeTeX/Tectonic `main.tex` loads the TeX Gyre clones, since the
template's `times` package falls back to Latin Modern there; fixed 2026-12-08); **at most 8
pages including references**, so about 7 pages for text, figures and tables
(docs/example-papers.md). The schedule from M3 on was compressed the same day: the
sweep running now is the results set, the stretch work and a second sweep are cut, and a
rerun happens only for a bug, starting by Dec 6 at the latest (it takes ~13 h).

| # | Target | Milestone | Done when |
|---|---|---|---|
| M0 | Nov 27 | **Setup**: environment, library checks, paper skeleton, this plan | Tests pass, paper builds (done) |
| M1 | Nov 30 | **One arm harvests a moving wall**: row generator, vehicle + arm scene, IK checked against MuJoCo, collision checks (M1a); pick windows (M1b); trip planning (RRT-Connect + TOPP-RA), playback with suction and random pulls, a single-arm scheduler that picks the apple whose window closes soonest (M1c) | A clip of one arm picking apples from a moving wall; pick windows plotted for one row (done) |
| M2 | Dec 1 | **Arms coordinate**: arm-to-arm check, take turns, the baselines, three arms, the joint schedule and its tuning (PRs #10-#16) | All methods run safely (done) |
| M3a | Dec 1 | **Experiment machinery**: middle-of-row metrics, the pilot, the runner, two planner speed-ups (PR #17) | The sweep runs (done; sweep started Dec 1 evening, ~13 h) |
| M3b | Dec 2 | **Results**: check every record as the sweep lands (the first within 1-2 h, since a rerun costs ~13 h), first plots and tables | Every method's apples/min against speed, the 95% speeds, stop-and-go, side sweeps |
| M4 | Dec 3 | **Final figures** and a clip of the joint schedule | Figures in paper/figures/, one script makes them all (`scripts/make_figures.py`, done Dec 2) |
| M5 | Dec 3-8 | **Writing** (the user); the agent makes figures and tables, checks the method section against the code, gives reviewer-style feedback | A complete paper |
| M6 | Dec 9 | **Buffer**: final read, README, one command regenerates every figure | Ready to submit |
| -- | Dec 10 | **Submit** | |

**Shorter sweep (2026-12-01 evening, the user, after seeing the course's example papers,
which show a handful of cases):** the side sweeps, 5 cm/s and the half-step stop-and-go
are cut; main (6 methods x 4 speeds x 10 rows) and full-step stop-and-go remain, about
10 h. **Figures (from the same decision, via the second session):** the main figure shows
4 methods, the joint schedule (ours), fixed zones (the strongest baseline), wait outside
(Lu 2026's rule, which contribution 2 tests) and obstacle blind (contribution 1); take turns
goes in the results table or gets a sentence (interlock was dropped from the sweep the same evening); one clip of the joint
schedule instead of one per method.

Cut (2026-12-01): path choices and full rerouting (the old stretch milestone) and the second
sweep. **If time runs short, cut in this order:** fewer speeds in the figures → the
stop-and-go comparison (a sentence instead of a figure).

**After the course (decided 2026-12-19, the user):** the repo is prepared to be shown as a
public portfolio, on its own branch and pull request; making it public is a separate step,
left to the user. The code is under the MIT license. The built paper is committed as
`paper/paper.pdf` (the same text as the submitted PDF). The run records the submitted ZIP
held (the 95 runs and the five test rows' pick-window caches) go in `run-records.zip` of a
GitHub release, tag `v1.0`, instead of a ZIP. The README leads with a clip of the joint
schedule, the results and how it works. AGENTS.md, this plan and the reading notes stay.
On 2026-12-20 the user renamed the repo from `multi-arm-harvest-planner` to
`multi-arm-harvest-sim`, so the name says it is a simulation study and not a planner tested
on a real machine. The README's first sentence says the same.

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
  coordination.py   arm-to-arm checks on timed motions, commitments (first to plan keeps it)
  planners/         soonest_closing (M1); take_turns (ours); zones (the shared strip, fixed
                    zones, interlock, wait outside); obstacle_blind, stop_and_go
  vehicle.py        how the vehicle moves: constant speed, or stop-and-go
  sim.py            kinematic playback, suction, random pull times
  metrics.py        metrics over the middle of the row, the 95% speed from the speed curve
  experiments.py    jobs (one run each), run records, the pick-window cache, the parallel
                    runner, and the named experiments (pilot; main, stop-and-go and side
                    sweeps once the pilot has set rows and speeds)
  render.py         video clips (headless, EGL)
scripts/            run experiments, make figures, render clips (render_scene.py: a picture of
                    the scene; plot_windows.py: the pick windows of one row;
                    run_harvest.py: one, two or three arms harvest a row, with a clip;
                    watch_run.py: the same, replayed in MuJoCo's interactive viewer;
                    run_experiment.py: a named experiment in parallel, resumable;
                    pilot_report.py: what the pilot says about rows, stretch and speeds)
tests/              tests for every module
paper/              LaTeX (CVPR template, camera-ready; at most 8 pages with references)
```

## Libraries

All of these (except our own planner) are checked by `tests/test_environment.py`.

| Need | Library |
|---|---|
| Simulation, collision checks, rendering | MuJoCo 4.0 (headless rendering via `MUJOCO_GL=egl`) |
| UR5e model | MuJoCo Menagerie, copied into `assets/` |
| Inverse kinematics | `ur-analytic-ik` (closed form, all 8 solutions) |
| Path planning | Our own RRT-Connect (`rrt.py`); OMPL was dropped, see "Path planner" above |
| Motion timing | The TOPP-RA algorithm in our own form for box limits (`topp.py`, 2026-12-01: ~3x faster, the same timings); the toppra library is the reference its tests compare against |
| Video | imageio + ffmpeg |
| Tests | pytest, Hypothesis |
