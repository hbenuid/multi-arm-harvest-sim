# Related-work sources: links and how each was checked

_Written 2026-12-02 while checking the draft's related work against the papers (PR #22).
"Full" = read in full; "abstract" = checked against the abstract or publisher record only;
"free" = the full text is open access._

## Read in full
- Lu 2026 (`lu2026closed`): https://doi.org/10.1016/j.biosystemseng.2026.104590 (PDF in the repo folder, git-ignored)
- Liu 2026 (`liu2026conflict`): https://doi.org/10.1016/j.compag.2025.111067 (PDF in the repo folder)
- Zhang 2025 (`zhang2025parallel`): https://doi.org/10.1016/j.compag.2025.110046 (PDF in the repo folder)
- Zhu & Vougioukas (`zhu2026fast`): https://arxiv.org/abs/2505.10028 (free). Only the arXiv version
  ("Fast Heuristic Scheduling...", 2025) was found; the bib entry says RA-L 2026 "Fast Scheduling..."
  -- **confirm the published version or cite arXiv.**

## Worth reading in full (claims rest on more than the abstract)
- Tika 2020 (`tika2020optimal`): https://ifatwww.et.uni-magdeburg.de/ifac2020/media/pdfs/3032.pdf (free).
  Open TODO in the paper: does it model obstacles other than the arms?
- Lammers 2024 (`lammers2024development`): https://doi.org/10.1016/j.compag.2024.109586.
  "Arms share one vacuum system" is inferred from its future-work note.
- Pueyo Svoboda 2024 (`pueyo2024improving`): https://escholarship.org/uc/item/2sm6z5mq (password).

## Abstract only: harvesting
- Bac 2014 (`bac2014harvesting`): https://research.wur.nl/en/publications/harvesting-robots-for-high-value-crops-state-of-the-art-review-an (average cycle time 33 s over 50 robots)
- Bac 2016 (`bac2016analysis`): https://cris.bgu.ac.il/en/publications/analysis-of-a-motion-planning-problem-for-sweet-pepper-harvesting-2/
- Van Henten 2003 (`vanhenten2003collision`): no reliable link found (Biosystems Engineering 86:135-144)
- Arikapudi 2021 (`arikapudi2021robotic`): https://doi.org/10.1109/ACCESS.2021.3053490 (free)
- Arikapudi 2023 (`arikapudi2023robotic`): https://www.aminer.cn/pub/64b7bed23fda6d7f06163896/robotic-tree-fruit-harvesting-with-arrays-of-cartesian-arms-a-study-of
- Zion 2014 (`zion2014harvest`): https://cris.bgu.ac.il/en/publications/harvest-order-planning-for-a-multiarm-robotic-harvester-2/
- Mann 2016 (`mann2016combinatorial`): https://doi.org/10.1007/s10846-015-0211-5
- Barnett 2020 (`barnett2020work`): https://researchcommons.waikato.ac.nz/handle/10289/15708
- Williams 2019 (`williams2019robotic`): https://doi.org/10.1016/j.biosystemseng.2019.03.007 (free copy: https://researchcommons.waikato.ac.nz/handle/10289/13355)
- Kurtser 2020 (`kurtser2020planning`): https://doi.org/10.1016/j.robot.2020.103591
- Fei 2024 (`fei2024robotic`): https://www.aminer.org/pub/65e6d97413fb2c6cf63792d5/a-robotic-orchard-platform-increases-harvest-throughput-by-controlling-worker-vertical-positioning
- Yan 2025 (`yan2025task`): https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12430792/ (free)
- Li 2023, MARL (`li2023multiarm`): https://arxiv.org/abs/2303.00460 (free)
- Li 2023, system (`li2023system`): https://doi.org/10.1016/j.compag.2023.107979
- Guo 2025 (`guo2025dynamic`): https://www.mdpi.com/2077-0472/15/6/588 (free)
- Xie 2025 (`xie2025dynamic`): https://www.mdpi.com/2311-7524/11/1/88 (free)
- Yoshida 2022 (`yoshida2022automated`): https://doi.org/10.1186/s40648-022-00233-9 (free)
- Li 2024 (`li2024intermittent`): https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10886618/ (free)
- Huang 2024 (`huang2024design`): https://www.mdpi.com/2311-7524/10/12/1268 (free)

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
