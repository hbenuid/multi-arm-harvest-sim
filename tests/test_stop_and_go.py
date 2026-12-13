"""
Tests for the vehicle's motion (constant speed, stop-and-go) and an end-to-end
stop-and-go run: the arms only move while the vehicle is parked, the stops cover the wall
without gaps, and the run stays as safe as the others.
"""

import numpy as np
import pytest

from conftest import first_row_contact, joins_up, smallest_arm_gap
from harvest.collision import CollisionChecker, idle_limit_y, wall_side_extent
from harvest.coordination import MAX_DIP
from harvest.orchard import RowConfig, generate_row
from harvest.planners.zones import reach
from harvest.scene import HarvesterLayout, build_scene
from harvest.sim import RunSettings, run_harvest
from harvest.vehicle import ConstantSpeed, StopAndGo, drive_distance, drive_time
from harvest.windows import compute_windows, merge_intervals

LAYOUT = HarvesterLayout()
SETTINGS = RunSettings(seed=4, vehicle='stop and go')


@pytest.mark.parametrize('distance', [2.19, 0.1])  # reaches the drive speed, or not
def test_a_drive_eases_in_and_out_within_the_limits(distance):
    speed, accel = 0.3, 0.3
    total = drive_time(distance, speed, accel)
    ts = np.linspace(0, total, 4001)
    xs = np.array([drive_distance(t, distance, speed, accel) for t in ts])
    assert xs[0] == 0 and xs[-1] == pytest.approx(distance)
    v = np.diff(xs) / np.diff(ts)
    a = np.diff(v) / np.diff(ts)[1:]
    assert v.min() >= -1e-9 and v.max() <= speed + 1e-6
    assert np.abs(a).max() <= accel * 1.01
    assert v[0] < 0.01 and v[-1] < 0.01  # from rest, to rest


def test_stop_and_go_is_where_it_parked_or_driving_between():
    v = StopAndGo(1.0, 0.3, 0.3)
    assert v.x(0.0) == 1.0 and v.t_at(0.9) == 0.0 and v.t_at(1.1) == np.inf
    t_arrive = v.drive_to(10.0, 3.0)
    assert t_arrive == pytest.approx(10.0 + drive_time(2.0, 0.3, 0.3))
    assert v.x(5.0) == 1.0 and v.x(10.0) == 1.0
    assert 1.0 < v.x(12.0) < 3.0
    assert v.x(t_arrive) == pytest.approx(3.0) and v.x(t_arrive + 50) == 3.0
    assert v.t_at(2.5) == t_arrive  # planning at the new stop
    assert v.average_speed(t_arrive) == pytest.approx(2.0 / t_arrive)
    assert ConstantSpeed(0.5, 0.02).t_at(0.7) == pytest.approx(10.0)


def test_the_covered_stretch_is_reached_at_every_height():
    r = reach(LAYOUT)
    lo, hi = r.covered_interval()
    assert hi - lo == pytest.approx(r.covered(), abs=0.01)
    for k in range(len(r.heights)):
        union = merge_intervals(ranges[k] for ranges in r.ranges.values())
        assert any(a <= lo + 1e-9 and hi - 1e-9 <= b for a, b in union)


@pytest.fixture(scope='module')
def run():
    scene = build_scene(generate_row(RowConfig(length=0.6), seed=4))
    windows = compute_windows(scene)
    return run_harvest(scene, windows, SETTINGS), windows


def test_the_arms_only_move_while_the_vehicle_is_parked(run):
    result, _ = run
    drives = result.vehicle.drives
    assert drives, 'the short row still needs more than one stop'
    limit = idle_limit_y(result.scene)
    for t0, t1, _, _ in drives:
        for arm in result.arms:
            ts = np.linspace(t0, t1, 50)
            qs = np.array([result.arm_q(t, arm) for t in ts])
            np.testing.assert_allclose(qs, np.broadcast_to(qs[0], qs.shape), atol=1e-12)
            # Waiting out of the branches' reach while the row slides past.
            checker = CollisionChecker(result.scene, arms=[arm])
            assert wall_side_extent(checker, arm, qs[0]) <= limit


def test_the_stops_cover_every_reachable_apple_one_step_apart(run):
    result, _ = run
    lo, hi = reach(result.scene.layout).covered_interval()
    xs = [x for _, x in result.vehicle.stops]
    np.testing.assert_allclose(np.diff(xs), hi - lo)
    for apple in result.reachable:
        a = result.scene.row.apples[apple][0]
        assert any(x + lo - 1e-9 <= a <= x + hi + 1e-9 for x in xs)
    summary = result.summary(arm_gap=False)
    assert summary['vehicle average speed'] == pytest.approx((xs[-1] - xs[0]) / result.end_time)
    assert summary['row speed'] == pytest.approx(result.scene.row.config.length / result.end_time)


def test_every_pick_is_made_at_a_stop_inside_its_window(run):
    result, windows = run
    for p in result.picks:
        x = result.vehicle_x(p.t_contact)
        assert result.vehicle_x(p.t_leave) == x  # parked throughout
        mode = [
            w
            for w in windows.windows(p.apple, p.arm)
            if (w.direction, w.branch) == (p.direction, p.branch) and w.start <= x <= w.end
        ]
        assert mode, f'apple {p.apple} picked outside its windows'
    assert result.summary(arm_gap=False)['picked'] > 0


def test_stop_and_go_stays_safe(run):
    result, _ = run
    assert smallest_arm_gap(result) >= LAYOUT.clearance - MAX_DIP
    for arm in result.arms:
        assert joins_up(result, arm)
        assert first_row_contact(result, arm) is None


def test_half_steps_put_the_stops_half_a_covered_stretch_apart(run):
    result, windows = run
    half = run_harvest(
        result.scene, windows, RunSettings(seed=4, vehicle='stop and go', stop_step=0.5)
    )
    lo, hi = reach(result.scene.layout).covered_interval()
    assert isinstance(half.vehicle, StopAndGo)
    xs = [x for _, x in half.vehicle.stops]
    np.testing.assert_allclose(np.diff(xs), (hi - lo) / 2)
    assert xs[0] == pytest.approx(result.vehicle.stops[0][1])  # the same first stop
    assert len(xs) >= 2 * len(result.vehicle.stops) - 2
    assert smallest_arm_gap(half) >= LAYOUT.clearance - MAX_DIP
    for arm in half.arms:
        assert joins_up(half, arm) and first_row_contact(half, arm) is None
    for bad in (0.0, 1.5):
        with pytest.raises(ValueError, match='gap'):
            run_harvest(result.scene, windows, RunSettings(vehicle='stop and go', stop_step=bad))
