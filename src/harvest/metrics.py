"""
Metrics over the middle of the row, and the 95% speed read off a speed curve
(docs/plan.md, "Metrics", decided 2026-12-01).

A real row is about 100 m long, so its two ends hardly matter; a simulated row of a few
metres is mostly ends: at the start the arms wait for the first apples, and the first
apples meet less competition (the apples behind them, which would leave the arms' reach
sooner, are not there). So only apples in a middle stretch of the row count, over the time
the vehicle takes to pass that stretch:

- at a constant speed v, a stretch [a, b] of row takes (b - a) / v;
- stop-and-go passes it in whole stops. Each stop owns the stretch of wall it is the last
  stop to cover: one step long, at the rear of what it covers (the wall a parked vehicle
  covers for certain); with stops that tile the reach, all of it. The stops whose owned
  stretch lies inside [a, b] count, from arriving at the first of them to arriving at the
  stop after the last.

Every method is measured the same way. The functions here work on a run *record* (a
plain dict, see experiments.run_record), so the stretch can be chosen after the runs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Rates:
    """
    What happened to the apples of one stretch of row.
    """

    lo: float  # the stretch [lo, hi) along the row (m)
    hi: float
    reachable: int  # apples in it some arm can reach
    picked: int  # of those, in the bin
    seconds: float  # time the vehicle took to pass it

    @property
    def picked_share(self) -> float:
        """
        Picked apples over reachable apples.
        """
        return self.picked / self.reachable if self.reachable else math.nan

    @property
    def apples_per_minute(self) -> float:
        """
        Picked apples per minute of the stretch.
        """
        return 60.0 * self.picked / self.seconds if self.seconds > 0 else math.nan

    @property
    def metres_per_minute(self) -> float:
        """
        Metres of row covered per minute.
        """
        return 60.0 * (self.hi - self.lo) / self.seconds if self.seconds > 0 else math.nan


def _counts(record: dict, lo: float, hi: float) -> tuple[int, int]:
    x = np.asarray(record['apple_x'], dtype=float)
    reachable = np.asarray(record['reachable'], dtype=bool)
    picked = np.asarray(record['picked'], dtype=bool)
    inside = (x >= lo) & (x < hi)
    # "Reachable" keeps the 2 cm clearance from branches. Obstacle blind stops only at a
    # touch, so it can pick an apple no careful arm reaches by passing closer (1-3 per run
    # in the sweep, 2026-12-02): it counts as picked, and the denominator stays the same
    # for every method on the row. For any other method it would be a bug.
    method = record.get('job', {}).get('method')
    if method != 'obstacle blind' and np.any(picked & ~reachable):
        raise ValueError('an apple was picked that no arm could reach')
    return int(np.sum(inside & reachable)), int(np.sum(inside & picked))


def stretch(record: dict, start_margin: float, end_margin: float) -> tuple[float, float]:
    """
    The middle stretch of the record's row: this far from its start and its end.
    """
    lo, hi = start_margin, record['row_length'] - end_margin
    if hi <= lo:
        raise ValueError(
            f'a {record["row_length"]} m row has no middle with margins '
            f'{start_margin} and {end_margin} m'
        )
    return lo, hi


def middle_rates(record: dict, lo: float, hi: float) -> Rates | None:
    """
    Rates over the stretch [lo, hi) of the row; None if stop-and-go has no whole stop
    inside it.
    """
    vehicle = record['vehicle']
    if vehicle['mode'] == 'continuous':
        reachable, picked = _counts(record, lo, hi)
        return Rates(lo, hi, reachable, picked, (hi - lo) / vehicle['speed'])
    if vehicle['mode'] != 'stop and go':
        raise ValueError(f'unknown vehicle mode {vehicle["mode"]!r}')
    # Stops whose owned stretch [x + c_lo, x + c_lo + step) lies inside [lo, hi); each is
    # passed from its arrival to the arrival at the next stop. The run's last stop has no
    # next one (and the arms may be done before the vehicle even gets there), so it never
    # counts. Records made before half steps existed had full steps only.
    c_lo, c_hi = vehicle['covered']
    step = vehicle.get('step', c_hi - c_lo)
    stops = vehicle['stops']  # (arrival time, x)
    arrivals = [t for t, _ in stops]
    inside = [
        k
        for k, (_, x) in enumerate(stops[:-1])
        if x + c_lo >= lo - 1e-9 and x + c_lo + step <= hi + 1e-9
    ]
    if not inside:
        return None
    if inside != list(range(inside[0], inside[-1] + 1)):
        raise ValueError('stops are not in order along the row')
    first, last = inside[0], inside[-1]
    a, b = stops[first][1] + c_lo, stops[last][1] + c_lo + step
    reachable, picked = _counts(record, a, b)
    return Rates(a, b, reachable, picked, arrivals[last + 1] - arrivals[first])


def share_profile(record: dict, bin_width: float = 0.5) -> list[tuple[float, int, int]]:
    """
    (bin start, reachable, picked) along the whole row, for choosing the stretch.
    """
    edges = np.arange(0.0, record['row_length'] + bin_width - 1e-9, bin_width)
    return [(float(a), *_counts(record, a, b)) for a, b in zip(edges, edges[1:], strict=False)]


@dataclass(frozen=True)
class SpeedAtShare:
    """
    The fastest speed at which the picked share reaches a target, read off a curve.

    `speed` is interpolated between the two speeds either side of the first crossing (from
    slow to fast); `bound` says when the curve never crosses: "below" (even the slowest
    speed falls short: the speed is below `speed`, the slowest tried) or "above" (even the
    fastest reaches it: the speed is above `speed`, the fastest tried).
    """

    speed: float
    bound: str | None = None  # None, "below" or "above"


def speed_at_share(speeds, shares, target: float = 0.95) -> SpeedAtShare:
    """
    Where a speed curve (picked share at each speed) first drops below `target`, going
    from slow to fast, by linear interpolation between the two speeds around it.
    """
    if len(speeds) != len(shares) or not len(speeds):
        raise ValueError('one share per speed, at least one')
    order = np.argsort(speeds)
    v = np.asarray(speeds, dtype=float)[order]
    s = np.asarray(shares, dtype=float)[order]
    if len(set(v.tolist())) != len(v):
        raise ValueError('each speed once')
    if np.any(np.isnan(s)):
        raise ValueError('a share is missing')
    if s[0] < target:
        return SpeedAtShare(float(v[0]), 'below')
    for k in range(1, len(v)):
        if s[k] < target:
            f = (s[k - 1] - target) / (s[k - 1] - s[k])
            return SpeedAtShare(float(v[k - 1] + f * (v[k] - v[k - 1])))
    return SpeedAtShare(float(v[-1]), 'above')
