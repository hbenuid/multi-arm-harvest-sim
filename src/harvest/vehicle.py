"""
How the vehicle moves along the row: at a constant speed, or stop-and-go.

Both give the vehicle position at any time (x) and, for planning, the time at which the
vehicle reaches a position (t_at).

Stop-and-go (docs/plan.md, decided 2026-11-29): the vehicle parks while the arms pick
everything in reach, then drives to the next stop, easing in and out: constant
acceleration up to the drive speed, cruise, constant deceleration (a triangle when the
step is too short to reach the drive speed). While the arms plan, the vehicle stays at
the current stop: it only moves on once they are done, so a plan never sees it move.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field


@dataclass
class ConstantSpeed:
    """
    A vehicle that drives at one speed from x0.
    """

    x0: float  # position at t = 0
    speed: float

    def x(self, t: float) -> float:
        """
        Where the vehicle is at time t.
        """
        return self.x0 + self.speed * t

    def t_at(self, x: float) -> float:
        """
        When the vehicle reaches x.
        """
        return (x - self.x0) / self.speed

    def average_speed(self, t_end: float) -> float:
        """
        The average speed, which is the speed.
        """
        return self.speed


def drive_time(distance: float, speed: float, accel: float) -> float:
    """
    Time to drive `distance` from rest to rest (trapezoidal or triangular profile).
    """
    if distance <= 0:
        return 0.0
    if distance >= speed**2 / accel:  # reaches the drive speed
        return distance / speed + speed / accel
    return 2.0 * math.sqrt(distance / accel)


def drive_distance(tau: float, distance: float, speed: float, accel: float) -> float:
    """
    Distance covered tau seconds into such a drive.
    """
    total = drive_time(distance, speed, accel)
    tau = min(max(tau, 0.0), total)
    if distance >= speed**2 / accel:
        ramp = speed / accel
        if tau <= ramp:
            return 0.5 * accel * tau**2
        if tau <= total - ramp:
            return 0.5 * speed * ramp + speed * (tau - ramp)
        left = total - tau
        return distance - 0.5 * accel * left**2
    half = total / 2
    if tau <= half:
        return 0.5 * accel * tau**2
    return distance - 0.5 * accel * (total - tau) ** 2


@dataclass
class StopAndGo:
    """
    Parked at stops, driving between them.
    """

    x_first: float  # the first stop, from t = 0
    drive_speed: float = 0.3  # m/s
    accel: float = 0.3  # m/s^2
    stops: list[tuple[float, float]] = field(default_factory=list)  # (arrival time, x)
    drives: list[tuple[float, float, float, float]] = field(default_factory=list)

    def __post_init__(self):
        if not self.stops:
            self.stops.append((0.0, self.x_first))

    @property
    def speed(self) -> float:
        """
        Zero: whenever anything is planned, the vehicle is parked.
        """
        return 0.0  # whenever anything is planned, the vehicle is parked

    @property
    def x_now(self) -> float:
        """
        Where the vehicle is parked now.
        """
        return self.stops[-1][1]

    def drive_to(self, t_leave: float, x_next: float) -> float:
        """
        Drive from the current stop to x_next, setting off at t_leave; the arrival time.
        """
        t_arrive = t_leave + drive_time(x_next - self.x_now, self.drive_speed, self.accel)
        self.drives.append((t_leave, t_arrive, self.x_now, x_next))
        self.stops.append((t_arrive, x_next))
        return t_arrive

    def x(self, t: float) -> float:
        """
        Where the vehicle is at time t, parked or driving between stops.
        """
        k = bisect.bisect_right([d[0] for d in self.drives], t) - 1
        if k >= 0:
            t0, t1, xa, xb = self.drives[k]
            if t < t1:
                return xa + drive_distance(t - t0, xb - xa, self.drive_speed, self.accel)
        j = bisect.bisect_right([s[0] for s in self.stops], t) - 1
        return self.stops[max(j, 0)][1]

    def t_at(self, x: float) -> float:
        """
        For planning at the current stop: it is there from its arrival, and goes no
        farther while anything is planned.
        """
        t_arrive, x_stop = self.stops[-1]
        return t_arrive if x <= x_stop + 1e-9 else math.inf

    def average_speed(self, t_end: float) -> float:
        """
        The distance driven so far over t_end.
        """
        return (self.x_now - self.x_first) / t_end if t_end > 0 else 0.0
