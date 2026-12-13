"""
Single-arm scheduler: pick the apple whose window closes soonest.

Among the apples the camera has seen and the arm has not dealt with, keep those that still
have a window long enough for a pull of the assumed length plus the retreat.

Apples the arm can start on now (without waiting more than a moment for a window to open)
come first, ranked by when their last usable window closes, soonest first: this is
earliest-deadline-first scheduling, a standard and easy-to-check reference. Apples that
would need a wait come after, the soonest to open first, so the arm never idles while
another apple is ready.

For each apple, its modes (approach direction and arm posture) are tried from the one the
cup can land in soonest. A posture the arm cannot also release in counts as a little later,
since the arm must reconfigure (for example flip its elbow) on the way back.

With several arms, an apple's deadline for the ranking is its last chance on any arm that
may still try it (`last_chance`): the front arm then goes first for apples the rear arm
cannot reach, and leaves the rest for later (docs/plan.md, decided 2026-11-29).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from harvest.windows import RowWindows, Window


@dataclass(frozen=True)
class Travel:
    """
    Vehicle travel (m) during parts of a trip, at the current speed.
    """

    reach: float  # from setting off to the cup landing on the apple, at the soonest
    approach: float  # the approach: the window must already be open when it starts
    hold: float  # the assumed pull plus the retreat
    slack: float  # waiting this little for a window to open still counts as "ready"
    reconfigure: float  # penalty for a posture the arm cannot release in


@dataclass(frozen=True)
class Candidate:
    """
    An apple an arm could pick next, in one window, with its soonest landing and
    its deadline as vehicle positions.
    """

    apple: int
    window: Window
    earliest_contact_x: float  # vehicle position where the cup can land, at the soonest
    deadline_x: float  # the pull must start by here to fit (assumed pull + retreat)


def rank_candidates(
    windows: RowWindows,
    arm: int,
    done: set[int],
    x_now: float,
    travel: Travel,
    *,
    lookahead: float,
    max_apples: int = 3,
    preferred_branches: frozenset[int] = frozenset(),
    x_seen: float | None = None,
    last_chance: dict[int, float] | None = None,
    skip: Callable[[Window], bool] | None = None,
) -> list[Candidate]:
    """
    Candidates to try, best first.

    x_now      vehicle position when the arm is free to set off
    travel     vehicle travel during parts of a trip, at the current speed
    lookahead  the camera sees an apple this far before its first window opens
    preferred_branches
               arm postures the arm can also release in
    x_seen     vehicle position when the plan is made, for what the camera has seen
               (default x_now)
    last_chance
               the ranking deadline of each apple (vehicle position) if not this arm's own
    skip       windows (modes) not to try now (check each trip: modes that failed lately)
    """
    x_seen = x_now if x_seen is None else x_seen
    by_apple: dict[int, list[Candidate]] = {}
    for apple in range(windows.n_apples):
        if apple in done:
            continue
        ws = windows.windows(apple, arm)
        if not ws or x_seen < first_seen(windows, apple, lookahead):
            continue  # unreachable for this arm, or not seen yet
        for w in ws:
            if skip is not None and skip(w):
                continue
            earliest = max(w.start + travel.approach, x_now + travel.reach)
            deadline = w.end - travel.hold
            if earliest <= deadline:
                by_apple.setdefault(apple, []).append(Candidate(apple, w, earliest, deadline))

    def soonest(cands):
        return min(c.earliest_contact_x for c in cands)

    ready_by = x_now + travel.reach + travel.slack
    ready = [(a, c) for a, c in by_apple.items() if soonest(c) <= ready_by]
    later = [(a, c) for a, c in by_apple.items() if soonest(c) > ready_by]

    def deadline(apple, cands):
        if last_chance is not None and apple in last_chance:
            return last_chance[apple]
        return max(c.deadline_x for c in cands)

    ranked = sorted(ready, key=lambda ac: (deadline(*ac), ac[0]))
    ranked += sorted(later, key=lambda ac: (soonest(ac[1]), ac[0]))

    out = []
    for _, cands in ranked[:max_apples]:
        out += sorted(
            cands,
            key=lambda c: (
                c.earliest_contact_x
                + (0.0 if c.window.branch in preferred_branches else travel.reconfigure),
                -c.window.length,
            ),
        )
    return out


def first_seen(windows: RowWindows, apple: int, lookahead: float) -> float:
    """
    Vehicle position at which the front camera first sees the apple: `lookahead` before
    any arm's first window on it opens.
    """
    starts = [w.start for arm in windows.arms for w in windows.windows(apple, arm)]
    return min(starts) - lookahead if starts else float('inf')


def last_chances(windows: RowWindows, arms, hold: float) -> dict[int, float]:
    """
    For each apple, the last vehicle position at which a pull can start on any of
    `arms` and still fit (a window's end, minus `hold`); apples none of them can reach
    are left out.
    """
    out: dict[int, float] = {}
    for apple in range(windows.n_apples):
        ends = [w.end - hold for arm in arms for w in windows.windows(apple, arm)]
        if ends:
            out[apple] = max(ends)
    return out
