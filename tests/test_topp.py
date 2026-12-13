"""
Tests for our TOPP-RA specialized to box limits (topp.py), with the toppra library as
the reference: the same fastest timing, within the joint limits, from rest to rest.
"""

import numpy as np
import pytest
import toppra as ta
import toppra.algorithm as ta_algo
import toppra.constraint as ta_constraint
from scipy.interpolate import CubicSpline

from harvest import topp
from harvest.trips import ACCELERATION_SAFETY, MotionLimits, _densify, time_path

ta.setup_logging('WARNING')
LIMITS = MotionLimits()


def spline_and_grid(path):
    q = _densify([np.asarray(p, float) for p in path], 0.05)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    keep = np.concatenate([[True], np.diff(s) > 1e-12])
    q, s = q[keep], s[keep] / s[keep][-1]
    return q, s, np.linspace(0, 1, int(np.clip(12 * len(q), 1000, 5000)))


def toppra_duration(path, limits):
    q, s, grid = spline_and_grid(path)
    vmax, amax = limits.vmax, ACCELERATION_SAFETY * limits.amax
    instance = ta_algo.TOPPRA(
        [
            ta_constraint.JointVelocityConstraint(np.column_stack([-vmax, vmax])),
            ta_constraint.JointAccelerationConstraint(np.column_stack([-amax, amax])),
        ],
        ta.SplineInterpolator(s, q),
        parametrizer='ParametrizeConstAccel',
        gridpoints=grid,
    )
    return instance.compute_trajectory().duration


def random_paths(seed, n):
    rng = np.random.default_rng(seed)
    out = [[rng.uniform(-2, 2, 6) for _ in range(rng.integers(2, 7))] for _ in range(n)]
    # Some joints still, so some rows have no u term (only a cap on the speed).
    for path in out[: n // 3]:
        for q in path[1:]:
            q[[1, 3, 5]] = path[0][[1, 3, 5]]
    return out


def measured(traj):
    """
    Velocity and acceleration from the trajectory's own samples (every 4 ms, straight
    lines between them: measuring finer would see each corner as a spike).
    """
    dt = np.diff(traj.t)
    v = np.diff(traj.q, axis=0) / dt[:, None]
    return v, np.diff(v, axis=0) / (0.5 * (dt[1:] + dt[:-1]))[:, None]


@pytest.mark.parametrize('scale', [1.0, 0.5])
def test_the_timing_is_toppras(scale):
    limits = MotionLimits(scale=scale)
    for path in random_paths(1, 40):
        ours = time_path(path, limits).duration
        ref = toppra_duration(path, limits)
        assert ours == pytest.approx(ref, rel=2e-3, abs=0.005)  # within a 4 ms sample


@pytest.mark.parametrize('scale', [1.0, 0.5])
def test_timed_paths_keep_the_true_limits_from_rest_to_rest(scale):
    limits = MotionLimits(scale=scale)
    for path in random_paths(2, 40):
        traj = time_path(path, limits)
        v, a = measured(traj)
        assert np.abs(v).max() <= limits.vmax[0] * 1.001
        assert np.abs(a).max() <= limits.amax[0]  # ACCELERATION_SAFETY leaves the room
        np.testing.assert_array_equal(traj.q[0], path[0])
        np.testing.assert_array_equal(traj.q[-1], path[-1])
        assert np.abs(v[0]).max() < 0.05 and np.abs(v[-1]).max() < 0.05


def test_every_stage_keeps_some_acceleration_at_its_fastest_allowed_speed():
    for path in random_paths(3, 20):
        q, s, grid = spline_and_grid(path)
        spline = CubicSpline(s, q, bc_type='not-a-knot')
        qd, qdd = spline(grid, 1), spline(grid, 2)
        d = np.diff(grid)
        amax = ACCELERATION_SAFETY * LIMITS.amax
        a_lower, a_upper, b, cap = topp.stage_rows(qd, qdd, d, amax)
        with np.errstate(divide='ignore'):  # joints that do not move: no speed limit
            xv = np.min((LIMITS.vmax[None, :] / np.abs(qd)) ** 2, axis=1)
        xmax = topp.largest_x(a_lower, a_upper, b, cap, xv, d=d)
        lower = (a_lower + b * xmax[:, None]).max(axis=1)
        upper = (a_upper + b * xmax[:, None]).min(axis=1)
        assert np.all(lower <= upper + 1e-6 * np.maximum(1.0, np.abs(upper)))
        # and the joint accelerations that u allows there are within the limit
        x, u = topp.time_spline(spline, grid, LIMITS.vmax, amax)
        acc = qd[:-1] * u[:, None] + qdd[:-1] * x[:-1, None]
        assert np.abs(acc).max() <= amax[0] * (1 + 1e-6)
        speed = np.abs(qd) * np.sqrt(x)[:, None]
        assert speed.max() <= LIMITS.vmax[0] * (1 + 1e-6)
        assert x[0] == 0.0 and x[-1] == 0.0


def test_a_path_with_no_length_is_held_and_a_stuck_one_is_refused():
    q = np.zeros(6)
    traj = time_path([q, q], LIMITS)
    assert traj.duration > 0 and np.all(traj.q == 0)
    with pytest.raises(RuntimeError, match='no timing'):
        still = np.zeros(5)  # zero speed everywhere: never gets going
        flat = lambda s: np.zeros((np.size(s), 6))  # noqa: E731
        topp.sample(flat, np.linspace(0, 1, 5), still, still[1:], 0.004)
