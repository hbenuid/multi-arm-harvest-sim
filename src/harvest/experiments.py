"""Experiments (docs/plan.md, "Experiment sweep"): a job is one run (a method on one row
at one speed), a record is what is kept of it, and an experiment is a named list of jobs.

- Every job is seeded (the row and the run's draws), so it gives the same record on any
  computer; planning time is charged on the simulation clock, so how busy the computer
  is does not change results, only how long they take.
- A record keeps every apple's position and fate, so metrics over the middle of the row
  (metrics.py) can be computed afterwards, for any stretch.
- Records carry a fingerprint of the source code. A run is skipped only if its record
  comes from the same code; records from other code are never mixed in silently.
- Pick windows depend on the row and the layout only, so they are computed once per row
  and cached (results/experiments/windows/), keyed by everything they depend on.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import time
import traceback
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from harvest.orchard import BRANCH_DENSITIES, RowConfig, generate_row
from harvest.paths import REPO_ROOT, RESULTS_DIR
from harvest.planners.zones import METHODS, reach
from harvest.scene import HarvesterLayout, build_scene
from harvest.sim import RunResult, RunSettings, run_harvest
from harvest.vehicle import ConstantSpeed, StopAndGo
from harvest.windows import RowWindows, WindowSettings, compute_windows

EXPERIMENTS_DIR = RESULTS_DIR / "experiments"
WINDOWS_DIR = EXPERIMENTS_DIR / "windows"
SOURCE_DIR = REPO_ROOT / "src" / "harvest"
# What pick windows depend on (a change to any of these makes cached windows stale).
WINDOW_SOURCES = ("orchard.py", "scene.py", "kinematics.py", "collision.py", "windows.py")
VEHICLE_MODES = ("continuous", "stop and go")


def code_fingerprint(files=None) -> str:
    """A short hash of the package's source files (all of them, or the ones named)."""
    paths = sorted(SOURCE_DIR.rglob("*.py")) if files is None else [SOURCE_DIR / f for f in files]
    digest = hashlib.sha1()
    for path in paths:
        digest.update(str(path.relative_to(SOURCE_DIR)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


@dataclass(frozen=True)
class Job:
    """One run: a method on one row, at one speed (or stopping and going)."""

    method: str
    row_seed: int
    speed: float | None = 0.02  # m/s; None when stopping and going
    vehicle: str = "continuous"
    n_arms: int = 3
    spacing: float = 0.8  # between neighbouring arm bases (m)
    branches: str = "typical"
    row_length: float = 6.0  # m of row with fruit
    run_seed: int | None = None  # the run's draws (pull times, planner); default row_seed

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"unknown method {self.method!r}")
        if self.vehicle not in VEHICLE_MODES:
            raise ValueError(f"unknown vehicle mode {self.vehicle!r}")
        if (self.speed is None) != (self.vehicle == "stop and go"):
            raise ValueError("a speed for continuous driving, none for stop-and-go")
        if self.branches not in BRANCH_DENSITIES:
            raise ValueError(f"unknown branch density {self.branches!r}")
        if self.run_seed is None:
            object.__setattr__(self, "run_seed", self.row_seed)

    @property
    def name(self) -> str:
        pace = "stops" if self.speed is None else f"{self.speed:g}mps"
        return (
            f"{self.method}_{pace}_{self.n_arms}arms_{self.spacing:g}m_{self.branches}"
            f"_{self.row_length:g}m_row{self.row_seed}_draw{self.run_seed}"
        ).replace(" ", "-")

    def row_config(self) -> RowConfig:
        return RowConfig(length=self.row_length, branches=BRANCH_DENSITIES[self.branches])

    def layout(self) -> HarvesterLayout:
        return HarvesterLayout(n_arms=self.n_arms, arm_spacing=self.spacing)

    def settings(self) -> RunSettings:
        speed = RunSettings.speed if self.speed is None else self.speed
        return RunSettings(
            speed=speed, seed=self.run_seed, method=self.method, vehicle=self.vehicle
        )

    def scene(self):
        row = generate_row(self.row_config(), seed=self.row_seed)
        return build_scene(row, self.layout(), arms=list(range(self.n_arms)))

    def travel(self) -> float:
        """Roughly how far the vehicle drives: the row plus the arms' joint reach (each
        arm reaches about 0.9 m either side of its base)."""
        return self.row_length + self.spacing * (self.n_arms - 1) + 1.8


# ------------------------------------------------------------------ pick windows


def windows_key(job: Job) -> str:
    parts = (
        repr(job.row_config()),
        job.row_seed,
        repr(job.layout()),
        repr(WindowSettings()),
        code_fingerprint(WINDOW_SOURCES),
    )
    return hashlib.sha1(repr(parts).encode()).hexdigest()[:16]


def windows_for(job: Job, scene=None, cache_dir: Path = WINDOWS_DIR) -> tuple[RowWindows, float]:
    """The job's pick windows (from the cache if there) and the seconds spent computing
    them (0 if cached)."""
    path = Path(cache_dir) / f"{windows_key(job)}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes()), 0.0
    clock = time.perf_counter()
    windows = compute_windows(job.scene() if scene is None else scene)
    seconds = time.perf_counter() - clock
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(pickle.dumps(windows))
    os.replace(tmp, path)  # whole files only, even with several workers on one row
    return windows, seconds


# ------------------------------------------------------------------ one run


def _plain(value):
    """JSON-safe numbers."""
    if isinstance(value, np.integer | np.bool_):
        return value.item()
    if isinstance(value, float | np.floating):
        value = float(value)
        return value if math.isfinite(value) else str(value)
    return value


def run_record(job: Job, result: RunResult, seconds: float, windows_seconds: float) -> dict:
    """What is kept of a run: every apple's position and fate, every trip, the vehicle's
    motion, the run's own summary (with the closest arm-to-arm gap) and its cost."""
    scene = result.scene
    n = scene.row.n_apples
    picked_by = [None] * n
    for p in result.picks:
        if p.outcome == "picked":
            if picked_by[p.apple] is not None:
                raise RuntimeError(f"apple {p.apple} picked twice")
            picked_by[p.apple] = p.arm
    vehicle = result.vehicle
    if isinstance(vehicle, ConstantSpeed):
        motion = {"mode": "continuous", "speed": vehicle.speed, "x0": vehicle.x0}
    elif isinstance(vehicle, StopAndGo):
        motion = {
            "mode": "stop and go",
            "stops": [list(s) for s in vehicle.stops],
            "covered": list(reach(scene.layout).covered_interval()),
        }
    else:
        raise TypeError(f"unknown vehicle {type(vehicle).__name__}")
    plan = np.asarray(result.plan_seconds) if result.plan_seconds else np.zeros(1)
    summary = {k: _plain(v) for k, v in result.summary(arm_gap=True).items()}
    return {
        "name": job.name,
        "job": asdict(job),
        "code": code_fingerprint(),
        "row_length": job.row_length,
        "apple_x": scene.row.apples[:, 0].tolist(),
        "reachable": [a in result.reachable for a in range(n)],
        "picked": [arm is not None for arm in picked_by],
        "picked_by": picked_by,
        "picks": [
            {
                "arm": p.arm,
                "apple": p.apple,
                "outcome": p.outcome,
                "t_depart": p.t_depart,
                "t_contact": p.t_contact,
                "t_detach": p.t_detach,
                "t_release": p.t_release,
            }
            for p in result.picks
        ],
        "vehicle": motion,
        "end_time": result.end_time,
        "summary": summary,
        "plan_seconds": {
            "median": float(np.median(plan)),
            "p90": float(np.percentile(plan, 90)),
            "max": float(plan.max()),
            "count": len(result.plan_seconds),
        },
        "wall_seconds": seconds,
        "windows_seconds": windows_seconds,
    }


def run_job(job: Job, cache_dir: Path = WINDOWS_DIR) -> dict:
    scene = job.scene()
    windows, windows_seconds = windows_for(job, scene, cache_dir)
    clock = time.perf_counter()
    result = run_harvest(scene, windows, job.settings())
    seconds = time.perf_counter() - clock
    return run_record(job, result, seconds, windows_seconds)


# ------------------------------------------------------------------ many runs


def record_path(out_dir: Path, job: Job) -> Path:
    return Path(out_dir) / "runs" / f"{job.name}.json"


def pending(jobs, out_dir: Path, rerun_stale: bool = False) -> list[Job]:
    """The jobs without a record from today's code. A record from other code is an error
    unless rerun_stale (then the job runs again and its record is replaced)."""
    names = [j.name for j in jobs]
    if len(set(names)) != len(names):
        raise ValueError("two jobs with the same name")
    code = code_fingerprint()
    todo = []
    for job in jobs:
        path = record_path(out_dir, job)
        if path.exists():
            if json.loads(path.read_text())["code"] == code:
                continue
            if not rerun_stale:
                raise RuntimeError(
                    f"{path} was made by other code; rerun with --rerun-stale, or move it"
                )
        todo.append(job)
    return todo


def estimated_cost(job: Job) -> float:
    """Rough core-seconds for a job, for ordering and the dry run: the simulated time
    times how much slower than real time a run goes with ~20 others (measured
    2026-11-30/12-01 on 3-arm rows: about 4 for take turns, 6 for the joint schedule)."""
    speed = 0.012 if job.speed is None else job.speed  # stop-and-go: about this, on average
    ratio = 6.0 if job.method == "joint schedule" else 4.0
    return ratio * job.travel() / speed * job.n_arms / 3


def _worker(args):
    job, out_dir, cache_dir = args
    try:
        record = run_job(job, cache_dir)
    except Exception:
        error = record_path(out_dir, job).with_suffix(".error.txt")
        error.parent.mkdir(parents=True, exist_ok=True)
        error.write_text(traceback.format_exc())
        return job.name, None
    path = record_path(out_dir, job)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record))
    os.replace(tmp, path)
    return job.name, record["wall_seconds"]


def _windows_worker(args):
    job, cache_dir = args
    try:
        windows_for(job, cache_dir=cache_dir)
    except Exception:
        pass  # each job on this row tries again and leaves its own traceback
    return job.row_seed


def run_jobs(
    jobs,
    out_dir: Path,
    workers: int = 22,
    rerun_stale: bool = False,
    cache_dir: Path = WINDOWS_DIR,
    log=print,
) -> list[str]:
    """Run the jobs that have no record yet, in parallel, slowest first. Pick windows are
    computed first, once per row. Returns the names of the jobs that failed (each leaves
    a .error.txt with its traceback next to where its record would be)."""
    todo = sorted(pending(jobs, out_dir, rerun_stale), key=estimated_cost, reverse=True)
    if not todo:
        log("nothing to run")
        return []
    rows = {windows_key(j): j for j in todo}
    # Fresh worker processes: forking a process that has threads (numpy's math library
    # starts some) can deadlock a child, which in a two-day sweep would stall silently.
    ctx = get_context("spawn")
    log(f"{len(todo)} runs on {len(rows)} rows, {workers} at once")
    with ctx.Pool(min(workers, len(rows))) as pool:
        for _ in pool.imap_unordered(_windows_worker, [(j, cache_dir) for j in rows.values()]):
            pass
    failed = []
    clock = time.perf_counter()
    with ctx.Pool(min(workers, len(todo)), maxtasksperchild=1) as pool:
        tasks = [(j, out_dir, cache_dir) for j in todo]
        for k, (name, seconds) in enumerate(pool.imap_unordered(_worker, tasks), 1):
            hours = (time.perf_counter() - clock) / 3600
            if seconds is None:
                failed.append(name)
                log(f"[{k}/{len(todo)}, {hours:.1f} h] FAILED {name}")
            else:
                log(f"[{k}/{len(todo)}, {hours:.1f} h] {name} ({seconds / 60:.0f} min)")
    return failed


def load_records(out_dir: Path) -> list[dict]:
    """Every record of an experiment; all must come from the same code."""
    records = [json.loads(p.read_text()) for p in sorted((Path(out_dir) / "runs").glob("*.json"))]
    codes = {r["code"] for r in records}
    if len(codes) > 1:
        raise RuntimeError(f"records from {len(codes)} versions of the code in {out_dir}")
    return records


# ------------------------------------------------------------------ named experiments


def pilot() -> list[Job]:
    """Long rows, to see where the picked share along the row is flat (the stretch to
    measure and how long rows must be) and roughly where the speed curve lies (the 5
    speeds). Fresh rows (seeds 200-203; tuning used 1-9)."""
    jobs = []
    for row in range(200, 204):
        for method in ("joint schedule", "fixed zones"):
            for speed in (0.01, 0.03):
                jobs.append(Job(method, row, speed, row_length=10.0))
        jobs.append(Job("joint schedule", row, None, "stop and go", row_length=10.0))
    return jobs


EXPERIMENTS = {"pilot": pilot}
