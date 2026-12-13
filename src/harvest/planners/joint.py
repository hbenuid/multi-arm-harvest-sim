"""
Joint schedule: choose the next trip of every free arm at once (decided 2026-11-30).

Taking turns lets each arm, when it comes free, take the most urgent apple for itself and
only then look at whether that clashes with its neighbours; the arms end up waiting for
each other. Multi-arm harvesters with shared workspaces instead assign fruit to all arms
together, so that the arms work apart at the same time (Lu 2026, Liu 2026, Zhu &
Vougioukas 2025). Here, whenever an arm comes free, every arm that has not set off yet
(free ones, and ones whose next trip is planned but not started) gets its options planned
on its own: a trip to each of its best apples, keeping the trip it has (if any), or none.
This module picks one option per arm: different apples, every pair of arms clear of each
other, the most trips, then the earliest landings in sum (the user's choice: most picks).

Doing nothing new is always among the options and was clear before, so a choice always
exists. The caller plans each option against the arms that are under way, and checks
pairs with the timed arm-to-arm check; safety stays with those checks.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass

from harvest.coordination import Timeline


@dataclass(frozen=True)
class Option:
    """
    One thing an arm could do next: a new trip, the trip it has, or nothing new.
    """

    arm: int
    timeline: Timeline  # the arm's commitments with this option
    apple: int | None = None  # the apple of its trip (None: no trip)
    t_contact: float = 0.0  # when it lands on it
    plan: object | None = None  # take_turns.TripPlan for a new trip
    keep: bool = False  # the trip it already has

    @property
    def trip(self) -> bool:
        """
        Whether this option gives the arm a trip.
        """
        return self.apple is not None


def best_combination(
    options: dict[int, list[Option]], clear: Callable[[Option, Option], bool]
) -> dict[int, Option]:
    """
    One option per arm: no apple twice, every pair clear, the most trips, then the
    earliest landings in sum (ties: the first such combination in the order given).

    clear(a, b) says whether two arms' options stay clear of each other; it is asked at
    most once per pair of options.
    """
    arms = sorted(options)
    cache: dict[tuple[int, int], bool] = {}

    def pair_clear(x: Option, y: Option) -> bool:
        key = (id(x), id(y))
        if key not in cache:
            cache[key] = clear(x, y)
        return cache[key]

    best, best_score = None, None
    for combo in itertools.product(*(options[a] for a in arms)):
        apples = [o.apple for o in combo if o.trip]
        if len(apples) != len(set(apples)):
            continue
        score = (-len(apples), sum(o.t_contact for o in combo if o.trip))
        if best_score is not None and score >= best_score:
            continue  # cannot win: skip the checks
        if all(pair_clear(x, y) for x, y in itertools.combinations(combo, 2)):
            best, best_score = combo, score
    if best is None:
        raise ValueError('no combination of options is clear (doing nothing new should be)')
    return dict(zip(arms, best, strict=True))
