# Related-work sources: links and how each was checked

_Written 2026-12-02 while checking the draft's related work against the papers (PR #22).
"Full" = read in full; "abstract" = checked against the abstract or publisher record only;
"free" = the full text is open access._

## Read in full
PDFs are in `literature/` (git-ignored), named by bib key, e.g. `literature/zhu2026fast.pdf`.
The last six were read on 2026-12-02; what each one settles for the draft is noted.

- Lu 2026 (`lu2026closed`): https://doi.org/10.1016/j.biosystemseng.2026.104590
- Liu 2026 (`liu2026conflict`): https://doi.org/10.1016/j.compag.2025.111067
- Zhang 2025 (`zhang2025parallel`): https://doi.org/10.1016/j.compag.2025.110046
- Zhu & Vougioukas 2026 (`zhu2026fast`): https://doi.org/10.1109/LRA.2025.3643283 (RA-L 11(2):1562-1569;
  the bib entry's title, volume and pages match). Simulation only; a prototype is "under development".
  C frames along the row, each with R Cartesian arms that share the frame's x-z workspace and yield
  vertically (they cannot cross); the frames themselves are fixed slices. Assumes every fruit can be
  picked without touching branches. Binary search for the fastest feasible vehicle speed; best speeds
  0.2-10.4 cm/s. It classes Li 2023 (MARL), Guo 2025, Barnett 2020 and Li 2024 as stop-and-go
  ("step") harvesting, Zion 2014, Mann 2016 and Arikapudi 2023 as continuous at constant speed, and
  Pueyo Svoboda 2024 as non-overlapping rows of arms.
- Tika 2020 (`tika2020optimal`): https://doi.org/10.1016/j.ifacol.2020.12.2136 (free:
  https://ifatwww.et.uni-magdeburg.de/ifac2020/media/pdfs/3032.pdf). Two UR5 arms, fruit packing from
  a conveyor into moving trays, partially overlapping workspaces, simulation only. **The paper's TODO:**
  no obstacles besides a minimum height above the belt; arm-to-arm avoidance only between the two end
  effectors, plus 0.25 m between objects picked at the same time. The scheduler minimizes distance and
  ignores when objects leave reach; a margin forces a pick before an object escapes.
- Arikapudi 2021 (`arikapudi2021robotic`): https://doi.org/10.1109/ACCESS.2021.3053490 (free; the PDF is
  the accepted manuscript). Rigid branches are modelled explicitly (digitized pear and peach trees;
  thin flexible branches left out). Static reachability by ray casting along an approach direction; no
  motion, timing or moving platform. Pears: 81.8% reachable from the best single direction, 85.5% after
  three directions.
- Lammers 2024 (`lammers2024development`): https://doi.org/10.1016/j.compag.2024.109586. Two 4-DoF arms
  (pan, tilt, tube roll and a prismatic joint) 7 mm apart "to ensure a maximum workspace overlap"; one
  centralized vacuum shared by both arms (stated in the abstract and Sec. 2.4, not inferred), so only
  one arm detaches at a time (temporal-logic coordination). The trailer is parked at each tree and
  moved by the operator. No branch avoidance: branches and leaves caused over half of the failed picks,
  and branch handling "could reduce or eliminate up to 49.5%" of them. 59.9% of apples picked.
- Bac 2016 (`bac2016analysis`): https://doi.org/10.1016/j.biosystemseng.2015.07.004. One 9-DoF arm,
  simulation from measured greenhouse stems, wires and fruit. Chooses the end-effector's approach angle
  among collision-free grasp poses, then bi-RRT (RRT-Connect) and smoothing. 63% motion-planning
  success, limited by finding a collision-free grasp pose (path planning succeeds 98-100%); mean
  planning time 59 s. Its reference list gives van Henten 2003's authors (see below).
- Williams 2019 (`williams2019robotic`): https://doi.org/10.1016/j.biosystemseng.2019.03.007 (free copy:
  https://researchcommons.waikato.ac.nz/handle/10289/13355). Four 3-DoF
  revolute arms 600 mm apart under a kiwifruit pergola. **Stop-and-go:** the platform advances 300 mm
  after the arms clear what they can reach. A ready arm takes the closest "safe" fruit (no other arm
  within, or moving to within, 150 mm); an arm sometimes waits for a neighbour to pick the first fruit
  of a shared cluster; a watchdog stops all arms if two end effectors come within 150 mm. Branches,
  canes and wires are not planned around: a torque limit aborts the move and the fruit is skipped.
  Time-optimal paths with TOPP. 51% of fruit picked, 5.5 s per fruit. It quotes Bac 2014's 33 s average
  cycle time. (Zhu 2026 describes it as non-overlapping sub-workspaces; the text above says otherwise.)

## Worth reading in full (claims rest on more than the abstract)
- Pueyo Svoboda 2024 (`pueyo2024improving`): https://escholarship.org/uc/item/2sm6z5mq (password).

## Abstract only: harvesting
- Bac 2014 (`bac2014harvesting`): https://research.wur.nl/en/publications/harvesting-robots-for-high-value-crops-state-of-the-art-review-an (average cycle time 33 s over 50 robots)
- Van Henten 2003 (`vanhenten2003collision`): https://doi.org/10.1016/S1537-5110(03)00133-8. Authors, from
  Bac 2016's reference list: Van Henten, E. J., Hemming, J., Van Tuijl, B. A. J., Kornet, J. G.,
  Bontsema, J.; Biosystems Engineering 86(2):135-144.
- Arikapudi 2023 (`arikapudi2023robotic`): https://www.aminer.cn/pub/64b7bed23fda6d7f06163896/robotic-tree-fruit-harvesting-with-arrays-of-cartesian-arms-a-study-of
- Zion 2014 (`zion2014harvest`): https://cris.bgu.ac.il/en/publications/harvest-order-planning-for-a-multiarm-robotic-harvester-2/
- Mann 2016 (`mann2016combinatorial`): https://doi.org/10.1007/s10846-015-0211-5
- Barnett 2020 (`barnett2020work`): https://researchcommons.waikato.ac.nz/handle/10289/15708
- Kurtser 2020 (`kurtser2020planning`): https://doi.org/10.1016/j.robot.2020.103591
- Fei 2024 (`fei2024robotic`): https://www.aminer.org/pub/65e6d97413fb2c6cf63792d5/a-robotic-orchard-platform-increases-harvest-throughput-by-controlling-worker-vertical-positioning
- Yan 2025 (`yan2025task`): https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12430792/ (free) Full text checked 2026-12-08 (https://www.mdpi.com/2223-7747/14/17/2798): dynamic zones
  re-planned each cycle on the visible fruit; it does not say whether the tracked base moves
  while picking.
- Li 2023, MARL (`li2023multiarm`): https://arxiv.org/abs/2303.00460 (free)
- Li 2023, system (`li2023system`): https://doi.org/10.1016/j.compag.2023.107979 Full text not
  reachable 2026-12-08 (paywalled, no preprint found).
- Guo 2025 (`guo2025dynamic`): https://www.mdpi.com/2077-0472/15/6/588 (free)
- Xie 2025 (`xie2025dynamic`): https://www.mdpi.com/2311-7524/11/1/88 (free) Full text checked 2026-12-08: PPO
  learns which target and which arm next, on static simulated layouts; it does not say
  whether the wheeled platform moves while picking.
- Yoshida 2022 (`yoshida2022automated`): https://doi.org/10.1186/s40648-022-00233-9 (free) Full text not reachable
  2026-12-08 (Springer asks for a login).
- Li 2024 (`li2024intermittent`): https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10886618/ (free)
- Huang 2024 (`huang2024design`): https://www.mdpi.com/2311-7524/10/12/1268 (free) Full text checked 2026-12-08:
  the platform stops at each tree to pick (Sec. 2.1.1, 2.1.3); a genetic algorithm orders
  each arm's picks (Sec. 2.3).

## Abstract only: multi-robot planners
- dRRT* (`shome2020drrt`): https://arxiv.org/abs/1903.00994 (free)
- RoboBallet (`lai2025roboballet`): https://arxiv.org/abs/2509.05397 (free)

## Not found (no longer cited)
- Chen 2026 (`chen2026dual`), "Dual-Arm Coordination of a Tomato Harvesting Robot with Subtask
  Decoupling and Synthesizing", Agriculture: not found anywhere.
- Edan 1993 (`edan1993intelligent`) was dropped for relevance, not because it was missing.

## From the author's conveyor proposal (summaries trusted from it; links found)
- Menon 2014 (`menon2014motion`): https://doi.org/10.1109/ICRA.2014.6906895
- Cowley 2013 (`cowley2013perception`): https://www.cis.upenn.edu/~cjtaylor/PUBLICATIONS/pdfs/CowleyIROS13.pdf (free)
- Islam 2021 (`islam2021provably`): https://arxiv.org/abs/2101.07148 (free)
- Akinola 2021 (`akinola2021dynamic`): https://arxiv.org/abs/2103.10562 (free)
- Han 2020 (`han2020toward`): https://arxiv.org/abs/1912.08009 (free)
- Huang 2015 (`huang2015robust`): https://doi.org/10.1016/j.robot.2014.10.018
- SIPP, Phillips 2011 (`phillips2011sipp`): https://www.ri.cmu.edu/publications/sipp-safe-interval-path-planning-for-dynamic-environments
- Hsu 2002 (`hsu2002randomized`): https://www.deepdyve.com/lp/sage/randomized-kinodynamic-motion-planning-with-moving-obstacles-NJekMaOImn

## Methods and tools
- RRT-Connect (`kuffner2000rrt`): https://doi.org/10.1109/ROBOT.2000.844730
- TOPP-RA (`pham2018new`): https://arxiv.org/abs/1707.07239 (free)
- MuJoCo (`todorov2012mujoco`): https://doi.org/10.1109/IROS.2012.6386109
- MuJoCo Menagerie (`menagerie2022`): https://github.com/google-deepmind/mujoco_menagerie
- ur-analytic-ik (`uranalyticik`): https://github.com/Victorlouisdg/ur-analytic-ik
