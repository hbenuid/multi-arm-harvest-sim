"""
Time-optimal timing of a joint-space path under box limits on joint velocity and
acceleration: TOPP-RA (Pham & Pham, IEEE T-RO 2018), specialized to those two limits.

The toppra library solves a small linear program at every grid point through a general
interface; with only box limits each of those programs has a closed form, which makes the
same algorithm about 3x faster in plain Python (decided 2026-12-01; tests/test_topp.py
compares it with toppra, which stays the reference).

Along a path q(s), s in [0, 1], the state is x = sdot^2 at each grid point and the control
u = sddot is constant on each interval, so x[i+1] = x[i] + 2 d[i] u[i] with d[i] the
interval's length in s. Joint velocity is q'(s) sdot and acceleration q'(s) u + q''(s) x.
Stage i keeps the acceleration limit at both ends of its interval (toppra's default,
"interpolation"), which keeps the motion within the limit between grid points too:

    -A <= q'[i] u + q''[i] x <= A
    -A <= (q'[i+1] + 2 d q''[i+1]) u + q''[i+1] x <= A          (x[i+1] = x + 2 d u)

Each such row c u + e x in [-A, A] bounds u between two lines in x: u >= a_lower + b x and
u <= a_upper + b x, with b = -e/c, a_lower = -A/|c|, a_upper = A/|c| (if c = 0, it caps x instead).

1. Backward pass (controllable sets): the fastest x at each grid point from which the
   path can still be followed to rest at the end, braking as hard as allowed.
2. Forward pass: from rest, speed up as hard as allowed while staying below that.
"""

from __future__ import annotations

import numpy as np


def stage_rows(qd: np.ndarray, qdd: np.ndarray, d: np.ndarray, amax: np.ndarray):
    """
    For every stage, its rows as lines in x: (a_lower, a_upper, b) of shape (n-1, 12), and the
    cap on x from rows whose u coefficient is zero.
    """
    c = np.concatenate([qd[:-1], qd[1:] + 2.0 * d[:, None] * qdd[1:]], axis=1)
    e = np.concatenate([qdd[:-1], qdd[1:]], axis=1)
    a = np.concatenate([amax, amax])[None, :]
    flat = np.abs(c) < 1e-9
    c = np.where(flat, 1.0, c)
    b = np.where(flat, 0.0, -e / c)
    a_lower = np.where(flat, -1e300, -a / np.abs(c))
    a_upper = np.where(flat, 1e300, a / np.abs(c))
    with np.errstate(divide='ignore'):
        cap = np.where(flat, a / np.abs(e), np.inf).min(axis=1)
    return a_lower, a_upper, b, cap


def largest_x(a_lower, a_upper, b, cap, xv, *, d) -> np.ndarray:
    """
    The largest x at each stage that the velocity limit allows, with some u left
    (every lower line below every upper line) and x[i+1] = x + 2 d u >= 0 possible.
    """
    db = b[:, :, None] - b[:, None, :]  # b_j - b_k
    room = a_upper[:, None, :] - a_lower[:, :, None]  # a_upper_k - a_lower_j, always > 0
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        pairs = np.where(db > 0, room / db, np.inf).min(axis=(1, 2))
        k = 1.0 + 2.0 * d[:, None] * b
        floor = np.where(k < 0, -2.0 * d[:, None] * a_upper / k, np.inf).min(axis=1)
    return np.minimum.reduce([xv[:-1], pairs, floor, cap])


def passes(a_lower, a_upper, b, xmax, d) -> tuple[list[float], list[float]]:
    """
    The backward and forward passes (plain Python on lists: each step is a dozen
    float operations, so numpy would only add overhead). x at every grid point, u on
    every interval; at rest at both ends.
    """
    n = len(xmax)
    hi = [0.0] * n  # the end: at rest
    for i in range(n - 2, -1, -1):
        h, nxt, two_d = xmax[i], hi[i + 1], 2.0 * d[i]
        for low, slope in zip(a_lower[i], b[i], strict=True):
            # Braking as hard as allowed from x must not overshoot: x + 2d(a_lower + b x) <= nxt
            k = 1.0 + two_d * slope
            if k > 0.0:
                v = (nxt - two_d * low) / k
                h = min(h, v)
        hi[i] = h if h > 0.0 else 0.0
    x, u = [0.0] * n, [0.0] * (n - 1)  # the start: at rest
    for i in range(n - 1):
        xi = x[i] if x[i] < hi[i] else hi[i]
        x[i] = xi
        two_d = 2.0 * d[i]
        best = (hi[i + 1] - xi) / two_d
        for high, slope in zip(a_upper[i], b[i], strict=True):
            v = high + slope * xi
            best = min(best, v)
        u[i] = best
        nx = xi + two_d * best
        x[i + 1] = nx if nx > 0.0 else 0.0
    return x, u


def time_spline(spline, grid: np.ndarray, vmax: np.ndarray, amax: np.ndarray):
    """
    x = sdot^2 at the grid points and u on each interval, for a path given as a
    function of s in [0, 1] with derivatives (a scipy CubicSpline).
    """
    qd, qdd = spline(grid, 1), spline(grid, 2)
    d = np.diff(grid)
    with np.errstate(divide='ignore'):
        xv = np.min((vmax[None, :] / np.abs(qd)) ** 2, axis=1)
    a_lower, a_upper, b, cap = stage_rows(qd, qdd, d, amax)
    xmax = np.append(largest_x(a_lower, a_upper, b, cap, xv, d=d), 0.0)
    x, u = passes(a_lower.tolist(), a_upper.tolist(), b.tolist(), xmax.tolist(), d.tolist())
    return np.array(x), np.array(u)


def sample(spline, grid: np.ndarray, x: np.ndarray, u: np.ndarray, dt: float):
    """
    The timed path every dt (s keeps a constant acceleration u on each interval):
    (times from 0, joint positions).
    """
    sd = np.sqrt(np.maximum(x, 0.0))
    d = np.diff(grid)
    if np.any(sd[:-1] + sd[1:] <= 0.0):
        raise RuntimeError('no timing for the path (stuck at zero speed)')
    t_grid = np.concatenate([[0.0], np.cumsum(2.0 * d / (sd[:-1] + sd[1:]))])
    n = max(2, int(np.ceil(t_grid[-1] / dt)) + 1)
    ts = np.linspace(0.0, t_grid[-1], n)
    k = np.clip(np.searchsorted(t_grid, ts, side='right') - 1, 0, len(d) - 1)
    tau = ts - t_grid[k]
    s = np.clip(grid[k] + sd[k] * tau + 0.5 * u[k] * tau**2, 0.0, 1.0)
    return ts, spline(s)
