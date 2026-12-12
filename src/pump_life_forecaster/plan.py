"""Maintenance planner: spend a monthly overhaul budget on the pumps most likely to fail soon."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Landmarks

WINDOW_WEEKS = 8  # a failure within this many weeks of the landmark counts as caught
MONTH_WEEKS = 4


@dataclass(frozen=True)
class PlanResult:
    budget: int
    months: int
    overhauls: int
    caught: int  # overhauled pumps that the oracle says would have failed within the window
    total_failures: int  # all pumps with an oracle failure inside the window of some landmark

    @property
    def precision(self) -> float:
        return self.caught / self.overhauls if self.overhauls else 0.0


def _months(lm: Landmarks) -> list[np.ndarray]:
    """Row indices grouped by calendar month, in time order; rows are in landmark order."""
    month = lm.calendar_week // MONTH_WEEKS
    return [np.nonzero(month == m)[0] for m in np.unique(month)]


def _simulate(lm: Landmarks, score: np.ndarray, budget: int) -> PlanResult:
    """Each month book the ``budget`` highest-scoring pumps that are not in their rest period.

    A booked pump is overhauled and the crew will not book it again for ``WINDOW_WEEKS``. That rule
    uses only the calendar, never the outcome: a pump booked too early is not handed back or
    dropped on the strength of the oracle, so the policy cannot learn from the future. A booking
    is a hit when the oracle says the pump fails within the window; a pump counts as caught once.
    Ties are broken by pump id so the plan is reproducible.
    """
    soon = lm.true_rul <= WINDOW_WEEKS
    caught_pumps: set[int] = set()
    last_booked: dict[int, int] = {}
    overhauls = 0
    months = _months(lm)
    for rows in months:
        pool = [
            r
            for r in rows
            if int(lm.calendar_week[r]) - last_booked.get(int(lm.pump[r]), -WINDOW_WEEKS)
            >= WINDOW_WEEKS
        ]
        pool.sort(key=lambda r: (-score[r], int(lm.pump[r])))
        for r in pool[:budget]:
            overhauls += 1
            last_booked[int(lm.pump[r])] = int(lm.calendar_week[r])
            if soon[r]:
                caught_pumps.add(int(lm.pump[r]))
    failing_pumps = len({int(p) for p in lm.pump[soon]})
    return PlanResult(budget, len(months), overhauls, len(caught_pumps), failing_pumps)


def plan_by_risk(lm: Landmarks, p_fail: np.ndarray, budget: int) -> PlanResult:
    """Rank by predicted P(fail within 8 weeks)."""
    return _simulate(lm, np.asarray(p_fail, dtype=float), budget)


def plan_by_vibration(lm: Landmarks, budget: int) -> PlanResult:
    """Baseline rule: overhaul the pumps with the highest vibration RMS reading, worst first.

    This is a vibration alarm with the threshold lowered until the crew budget is used up, so both
    rules fill the same number of slots.
    """
    return _simulate(lm, lm.vibration, budget)
