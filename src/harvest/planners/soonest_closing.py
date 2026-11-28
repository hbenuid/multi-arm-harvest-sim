"""Single-arm scheduler: pick the apple whose window closes soonest.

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
"""

from __future__ import annotations

from dataclasses import dataclass

from harvest.windows import RowWindows, Window


@dataclass(frozen=True)
class Travel:
    """Vehicle travel (m) during parts of a trip, at the current speed."""

    reach: float  # from setting off to the cup landing on the apple, at the soonest
    approach: float  # the approach: the window must already be open when it starts
    hold: float  # the assumed pull plus the retreat
    slack: float  # waiting this little for a window to open still counts as "ready"
    reconfigure: float  # penalty for a posture the arm cannot release in


@dataclass(frozen=True)
class Candidate:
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
    lookahead: float,
    max_apples: int = 3,
    preferred_branches: frozenset[int] = frozenset(),
) -> list[Candidate]:
    """Candidates to try, best first.

    x_now      vehicle position when the arm is free to set off
    travel     vehicle travel during parts of a trip, at the current speed
    lookahead  the camera sees an apple this far before its first window opens
    preferred_branches
               arm postures the arm can also release in
    """
    by_apple: dict[int, list[Candidate]] = {}
    for apple in range(windows.n_apples):
        if apple in done:
            continue
        ws = windows.windows(apple, arm)
        if not ws or x_now < min(w.start for w in ws) - lookahead:
            continue  # unreachable, or not seen yet
        for w in ws:
            earliest = max(w.start + travel.approach, x_now + travel.reach)
            deadline = w.end - travel.hold
            if earliest <= deadline:
                by_apple.setdefault(apple, []).append(Candidate(apple, w, earliest, deadline))

    def soonest(cands):
        return min(c.earliest_contact_x for c in cands)

    ready_by = x_now + travel.reach + travel.slack
    ready = [(a, c) for a, c in by_apple.items() if soonest(c) <= ready_by]
    later = [(a, c) for a, c in by_apple.items() if soonest(c) > ready_by]
    ranked = sorted(ready, key=lambda ac: (max(c.deadline_x for c in ac[1]), ac[0]))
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
