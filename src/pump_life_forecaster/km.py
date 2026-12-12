"""Kaplan-Meier estimation with ties and right-censoring."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StepFunction:
    """A right-continuous survival step function: S(t) = value at the last jump <= t."""

    times: np.ndarray  # distinct event times, ascending
    survival: np.ndarray  # S just after each time in ``times``
    at_risk: np.ndarray
    events: np.ndarray

    def __call__(self, t):
        t = np.asarray(t, dtype=float)
        idx = np.searchsorted(self.times, t, side="right") - 1
        padded = np.concatenate([[1.0], self.survival])
        return padded[idx + 1]

    def median(self) -> float:
        """Smallest time with S(t) <= 0.5, or inf if the curve never gets that low."""
        below = np.nonzero(self.survival <= 0.5)[0]
        return float(self.times[below[0]]) if below.size else float("inf")


def kaplan_meier(times, events) -> StepFunction:
    """Product-limit estimator. A subject censored at t is still at risk for events at t."""
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=bool)
    if times.shape != events.shape or times.ndim != 1:
        raise ValueError("times and events must be 1-D arrays of the same length")
    event_times = np.unique(times[events])
    at_risk = np.array([(times >= t).sum() for t in event_times], dtype=float)
    deaths = np.array([((times == t) & events).sum() for t in event_times], dtype=float)
    survival = np.cumprod(1.0 - deaths / np.maximum(at_risk, 1.0))
    return StepFunction(event_times, survival, at_risk, deaths)


def censoring_distribution(times, events) -> StepFunction:
    """KM estimate of the censoring survival G(t) = P(C > t), used for IPCW weights.

    The roles are swapped: censorings are the "events" and failures are the censored
    observations, so a failure at t still counts as at risk for a censoring at t.
    """
    return kaplan_meier(times, ~np.asarray(events, dtype=bool))
