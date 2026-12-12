"""Censoring-aware evaluation: Antolini concordance, IPCW Brier score, oracle-based bias.

Every sequence is described by ``(interval, event)`` on the 26 x 2-week grid. For a failure,
``interval`` is the interval k in which it happened. For a censored pump it is the number of
intervals the pump is known to have survived. ``survival`` has shape ``(N, 26)`` and holds S
at the end of each interval.
"""

from __future__ import annotations

import numpy as np

from .km import StepFunction, kaplan_meier


def interval_censoring_distribution(interval, event) -> StepFunction:
    """KM estimate of G(t) = P(C > t) on the interval grid.

    A failure in interval k was uncensored up to the end of that interval, so it is a censored
    observation of C at time k. A pump censored after surviving k intervals is observed to be
    censored at k + 0.5, which keeps it at risk for failures in intervals <= k only.
    """
    interval = np.asarray(interval, dtype=float)
    event = np.asarray(event, dtype=bool)
    censor_time = np.where(event, interval, interval + 0.5)
    return kaplan_meier(censor_time, ~event)


def concordance_td(survival, interval, event) -> float:
    """Antolini time-dependent concordance.

    A pair (i, j) is comparable when i failed in interval k_i and j is known to outlive it
    (j failed later, or was censored after surviving at least k_i intervals). It is concordant
    when S_i(k_i) < S_j(k_i); a tie counts one half.
    """
    s = np.asarray(survival, dtype=float)
    k = np.asarray(interval, dtype=int)
    ev = np.asarray(event, dtype=bool)
    idx = np.nonzero(ev)[0]
    num = 0.0
    den = 0.0
    for i in idx:
        ki = k[i]
        later = np.where(ev, k > ki, k >= ki)
        later[i] = False
        if not later.any():
            continue
        si = s[i, ki - 1]
        sj = s[later, ki - 1]
        num += float((sj > si).sum()) + 0.5 * float((sj == si).sum())
        den += float(later.sum())
    if den == 0:
        raise ValueError("no comparable pairs")
    return num / den


def ipcw_brier(survival, interval, event, horizon: int, g) -> float:
    """IPCW Brier score at ``horizon`` intervals; ``g`` maps an interval time to P(C > t)."""
    s = np.asarray(survival, dtype=float)[:, horizon - 1]
    k = np.asarray(interval, dtype=int)
    ev = np.asarray(event, dtype=bool)
    failed_by = ev & (k <= horizon)
    alive_at = np.where(ev, k > horizon, k >= horizon)
    terms = np.zeros(len(k))
    if failed_by.any():
        terms[failed_by] = s[failed_by] ** 2 / g(k[failed_by].astype(float))
    if alive_at.any():
        terms[alive_at] = (1.0 - s[alive_at]) ** 2 / g(float(horizon))
    return float(terms.sum() / len(k))


def brier_curve(survival, interval, event, horizons, g) -> np.ndarray:
    return np.array([ipcw_brier(survival, interval, event, int(h), g) for h in horizons])


def integrated_brier(survival, interval, event, g=None, min_g: float = 0.1) -> float:
    """Mean IPCW Brier score over horizons 1..K (trapezoid rule on the interval grid).

    Horizons where the censoring survival G has fallen below ``min_g`` are dropped because their
    weights are too noisy to be meaningful.
    """
    if g is None:
        g = interval_censoring_distribution(interval, event)
    n_intervals = np.asarray(survival).shape[1]
    horizons = np.array([h for h in range(1, n_intervals + 1) if float(g(float(h))) >= min_g])
    if horizons.size < 2:
        raise ValueError("fewer than two usable horizons")
    curve = brier_curve(survival, interval, event, horizons, g)
    return float(np.trapezoid(curve, horizons) / (horizons[-1] - horizons[0]))


def inside_horizon(pred_weeks, horizon_weeks: float = 52.0) -> np.ndarray:
    """Mask of predictions whose median RUL lies inside the horizon (and so can be scored)."""
    return np.asarray(pred_weeks, dtype=float) < horizon_weeks - 1e-9


def median_rul_bias(
    pred_weeks, true_weeks, horizon_weeks: float = 52.0, subset=None
) -> tuple[float, int]:
    """Median relative error of median-RUL predictions against the oracle's true RUL.

    Only pumps whose predicted median lies inside the horizon are scored (a prediction of
    "more than 52 weeks" has no number to compare). The selection uses the prediction, not the
    outcome, so a calibrated model has median error 0: for each pump the oracle's RUL falls
    below the predicted median half of the time. ``subset`` is an optional boolean mask that
    restricts scoring further (used to compare models on the same pumps). Returns (bias, number
    of pumps scored).
    """
    pred = np.asarray(pred_weeks, dtype=float)
    true = np.asarray(true_weeks, dtype=float)
    inside = inside_horizon(pred, horizon_weeks)
    if subset is not None:
        inside = inside & np.asarray(subset, dtype=bool)
    if not inside.any():
        raise ValueError("no prediction falls inside the horizon")
    rel = (pred[inside] - true[inside]) / true[inside]
    return float(np.median(rel)), int(inside.sum())


def calibration_deciles(p_pred, failed_within, n_bins: int = 10) -> list[dict]:
    """Mean predicted risk vs observed failure rate in ranked bins of equal size.

    ``failed_within`` is the oracle truth (the pump really failed inside the window), known even
    for pumps censored at the cut-off. Ties in the risk are broken by position so the bins are
    reproducible.
    """
    p = np.asarray(p_pred, dtype=float)
    y = np.asarray(failed_within, dtype=float)
    order = np.argsort(p, kind="stable")
    rows = []
    for b, chunk in enumerate(np.array_split(order, n_bins)):
        rows.append(
            {
                "decile": b + 1,
                "n": int(chunk.size),
                "predicted": float(p[chunk].mean()),
                "observed": float(y[chunk].mean()),
            }
        )
    return rows
