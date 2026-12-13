"""
Tests for the metrics over the middle of the row and the 95% speed, on hand-made run
records whose answers are known exactly.
"""

import math

import pytest

from harvest.metrics import (
    Rates,
    SpeedAtShare,
    middle_rates,
    share_profile,
    speed_at_share,
    stretch,
)


def record(xs, reachable, picked, vehicle, *, row_length=10.0, end_time=1000.0):
    return {
        'apple_x': list(xs),
        'reachable': list(reachable),
        'picked': list(picked),
        'vehicle': vehicle,
        'row_length': row_length,
        'end_time': end_time,
    }


CONTINUOUS = {'mode': 'continuous', 'speed': 0.02, 'x0': -2.0}


def test_only_reachable_apples_inside_the_stretch_count():
    xs = [0.5, 2.0, 2.5, 3.0, 5.99, 6.0, 9.0]
    reach = [True, True, False, True, True, True, True]
    pick = [True, True, False, False, True, True, True]
    r = middle_rates(record(xs, reach, pick, CONTINUOUS), 2.0, 6.0)
    assert r is not None
    # Inside [2, 6): 2.0, 2.5 (unreachable), 3.0, 5.99; the apple at 6.0 is outside.
    assert (r.reachable, r.picked) == (3, 2)
    assert r.seconds == pytest.approx(4.0 / 0.02)
    assert r.picked_share == pytest.approx(2 / 3)
    assert r.apples_per_minute == pytest.approx(60 * 2 / 200)
    assert r.metres_per_minute == pytest.approx(60 * 0.02)


def test_an_apple_picked_that_no_arm_could_reach_is_an_error():
    with pytest.raises(ValueError, match='no arm could reach'):
        middle_rates(record([3.0], [False], [True], CONTINUOUS), 2.0, 6.0)
    for method in ('take turns', 'check each trip', 'joint schedule'):
        with pytest.raises(ValueError, match='no arm could reach'):
            rec = record([3.0], [False], [True], CONTINUOUS) | {'job': {'method': method}}
            middle_rates(rec, 2.0, 6.0)


def test_obstacle_blind_may_pick_an_apple_only_by_cutting_the_clearance():
    # It stops only at a touch, so it can reach an apple no arm reaches 2 cm clear of the
    # branches: the apple counts as picked, the denominator stays the row's reachable ones.
    rec = record([3.0, 4.0], [False, True], [True, True], CONTINUOUS)
    r = middle_rates(rec | {'job': {'method': 'obstacle blind'}}, 2.0, 6.0)
    assert r is not None
    assert (r.reachable, r.picked) == (1, 2)


def test_a_stretch_with_no_apples_has_no_share():
    r = middle_rates(record([0.5], [True], [True], CONTINUOUS), 2.0, 6.0)
    assert r is not None
    assert r.reachable == 0 and math.isnan(r.picked_share) and r.apples_per_minute == 0


def test_the_middle_stretch_keeps_its_margins():
    rec = record([], [], [], CONTINUOUS, row_length=8.0)
    assert stretch(rec, 3.0, 2.0) == (3.0, 6.0)
    with pytest.raises(ValueError, match='no middle'):
        stretch(rec, 4.0, 4.0)


# Stops every 3 m, each covering 1.5 m either side; arriving at 0, 100, 250, 330 s.
STOPS = {
    'mode': 'stop and go',
    'stops': [[0.0, 1.5], [100.0, 4.5], [250.0, 7.5], [330.0, 10.5]],
    'covered': [-1.5, 1.5],
}


def test_stop_and_go_counts_whole_stops_from_arrival_to_the_next_arrival():
    xs = [0.5, 2.9, 3.0, 5.0, 6.5, 8.9, 9.5]
    rec = record(xs, [True] * 7, [True, False, True, True, False, True, True], STOPS)
    # [0, 9] holds stops 0-2 whole (covering 0-3, 3-6, 6-9), passed from arriving at
    # stop 0 (0 s) to arriving at stop 3 (330 s).
    r = middle_rates(rec, 0.0, 9.0)
    assert r is not None
    assert (r.lo, r.hi) == (0.0, 9.0)
    assert r.seconds == pytest.approx(330.0)
    assert (r.reachable, r.picked) == (6, 4)  # 9.5 is past the stops counted
    # [2, 9]: stop 0 sticks out at the start, so stops 1-2 only (3-9), 100 s to 330 s.
    r = middle_rates(rec, 2.0, 9.0)
    assert r is not None
    assert (r.lo, r.hi, r.seconds) == (3.0, 9.0, pytest.approx(230.0))
    assert (r.reachable, r.picked) == (4, 3)


def test_the_last_stop_never_counts_and_a_stretch_without_a_whole_stop_has_none():
    rec = record([10.0], [True], [True], STOPS, row_length=12.0)
    # Stop 3 (9-12) is inside [9, 12] but is the run's last: no time to pass it.
    assert middle_rates(rec, 9.0, 12.0) is None
    assert middle_rates(rec, 1.0, 5.0) is None  # no stop's 3 m fits in 4 m here


def test_with_half_steps_each_stop_owns_the_rear_step_of_what_it_covers():
    # Stops every 1.5 m, each covering 3 m: stop k is the last to cover [x - 1.5, x).
    half = dict(STOPS, step=1.5, stops=[[0.0, 1.5], [60.0, 3.0], [130.0, 4.5], [190.0, 6.0]])
    xs = [0.2, 1.4, 1.6, 2.9, 3.1, 4.4]
    rec = record(xs, [True] * 6, [True, True, False, True, True, False], half)
    r = middle_rates(rec, 0.0, 4.5)  # stops 0-2 own 0-1.5, 1.5-3, 3-4.5; stop 3 is last
    assert r is not None
    assert (r.lo, r.hi, r.seconds) == (0.0, 4.5, pytest.approx(190.0))
    assert (r.reachable, r.picked) == (6, 4)
    r = middle_rates(rec, 1.0, 4.5)  # stop 0's stretch starts before 1 m
    assert r is not None
    assert (r.lo, r.hi, r.seconds) == (1.5, 4.5, pytest.approx(130.0))
    assert (r.reachable, r.picked) == (4, 2)


def test_the_share_profile_bins_the_row():
    xs = [0.1, 0.4, 0.6, 1.2]
    rec = record(
        xs, [True, True, True, False], [True, False, True, False], CONTINUOUS, row_length=1.5
    )
    assert share_profile(rec, 0.5) == [(0.0, 2, 1), (0.5, 1, 1), (1.0, 0, 0)]


def test_the_95_speed_is_interpolated_at_the_first_crossing():
    got = speed_at_share([0.03, 0.01, 0.02], [0.5, 1.0, 0.9])  # any order
    # 0.01 -> 1.0, 0.02 -> 0.9: 0.95 is halfway.
    assert got.speed == pytest.approx(0.015) and got.bound is None
    # A curve that comes back above the target later still crosses at the first drop.
    got = speed_at_share([0.01, 0.02, 0.03, 0.04], [0.97, 0.93, 0.96, 0.5])
    assert got.speed == pytest.approx(0.01 + 0.01 * (0.02 / 0.04))


def test_a_curve_that_never_crosses_reports_a_bound():
    assert speed_at_share([0.01, 0.02], [0.9, 0.5]) == SpeedAtShare(0.01, 'below')
    got = speed_at_share([0.01, 0.02], [1.0, 0.96])
    assert (got.speed, got.bound) == (0.02, 'above')
    assert speed_at_share([0.01, 0.02], [1.0, 0.95]).bound == 'above'  # reaching counts


def test_a_bad_curve_is_refused():
    with pytest.raises(ValueError):
        speed_at_share([], [])
    with pytest.raises(ValueError):
        speed_at_share([0.01, 0.01], [1.0, 0.5])
    with pytest.raises(ValueError):
        speed_at_share([0.01, 0.02], [1.0, math.nan])


def test_rates_with_no_time_are_not_a_number():
    r = Rates(0.0, 1.0, 3, 2, 0.0)
    assert math.isnan(r.apples_per_minute) and math.isnan(r.metres_per_minute)
