# What the example papers show

_Written 2026-12-01 from six example final papers the user shared (past ME570 projects or
similar course papers). The PDFs are not in the repo; papers are named by title only._

## The six papers

| Paper | Planning tool | What it compares | How results are shown |
|---|---|---|---|
| "Where's Waldo" search with integral images and A* | A* over image windows | 3 versions of its own window search, against a slow exhaustive search | One table (time and accuracy), pictures |
| Expanding path geometries for seam carving | A* instead of dynamic programming | New method against the standard one | Before/after pictures, a runtime analysis |
| Bearing-rigid formation control with limited field of view | A* for each agent | Nothing; it only demonstrates the method | Definitions, lemmas with proofs, pseudocode, a sequence of figures |
| Pursuit-evasion with a sound-direction heuristic | BFS, then a DFS with a heuristic | Its search against plain BFS | Path length on a few example runs |
| Slope heuristic and vertex jumps for A* | A* variants | Its variants against standard A* | One table per environment: time, path cost, nodes expanded |
| D* Lite with unknown moving obstacles | D* Lite | Its version against standard D* Lite | 3 example runs as pictures, then 900 seeded trials in one table: collisions, nodes expanded, runtime, failures |

## What they have in common

- **Format.** Five of the six use the CVPR template. One file is named
  `egpaper_for_review`, the example file of the CVPR template kit, so the course likely hands
  that template out. Length: 5-8 pages plus references.
- **Structure.** Introduction with related work and contributions; a formal problem
  statement with notation; the method with a pseudocode box; results; limitations and
  future work.
- **Comparison.** Always "our method against the standard one" on identical test cases. The
  planner is fixed by the course topic (A*, D* Lite, BFS); the contribution is a change to it
  or a new use of it. None compares unrelated planners.
- **Honest trade-offs.** For example "ours avoids 90% of collisions but runs 5.5x slower", or
  "paths 5% longer, found in 10% of the time". Failure cases are shown and explained.
- **Formal content.** Two papers define their obstacles or constraints as sets, one proves
  small lemmas, one discusses running-time complexity.

## What to borrow for this paper

1. **Results layout of the D* Lite paper.** First one or two example runs shown as pictures
   (here: one row, a timeline of which arm picks what, joint schedule against fixed zones).
   Then the whole seeded batch in one table: one row per method with apples per minute,
   share picked, the 95% speed, failed picks, closest arm gap and planning time. Our design
   (same rows and seeds for every method, compared pair by pair) is the same idea at a
   larger scale.
2. **State the trade-off.** The joint schedule picks more apples, but its planning costs
   about twice as much as fixed zones (pilot: 19x against 9.5x slower than real time).
3. **A formal problem statement.** Pick windows defined as sets of vehicle positions, as the
   formation-control paper defines its field-of-view obstacles, then used in the method.
4. **One pseudocode box,** probably for the joint schedule or for planning one trip.
5. **One small formal result.** Candidate: the arm-to-arm check guarantees the arms never
   come closer than the clearance minus 2 mm, provable from how its conservative advancement
   steps through time.
6. **Future work** follows from the cut stretch items: path choices and full rerouting.

## Open points

- **Template and page limit.** The paper is set up in IEEEtran (`paper/main.tex`); the
  examples point to CVPR. To be checked with the course before writing.
- **Which claim leads.** The plan calls obstacle-aware pick windows the headline, but most
  runs compare coordination methods, and the pilot showed only +6% for the joint schedule
  over fixed zones at 3 cm/s (equal at 1 cm/s). Decide once the sweep results are in; the
  obstacle-blind comparison may be the stronger result.
- **Length.** We have more material than any example, so the risk is too much for the page
  limit, not too little.
