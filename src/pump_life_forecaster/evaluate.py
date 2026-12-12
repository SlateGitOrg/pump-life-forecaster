"""Scores the three models and the population KM curve on test pumps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Landmarks, build_landmarks, split_pumps
from .km import kaplan_meier
from .metrics import (
    calibration_deciles,
    concordance_td,
    inside_horizon,
    integrated_brier,
    interval_censoring_distribution,
    median_rul_bias,
)
from .model import INTERVAL_WEEKS, N_INTERVALS, median_rul, prob_fail_within
from .sim import Fleet
from .train import TrainedModel

RISK_WEEKS = 8


@dataclass(frozen=True)
class Score:
    name: str
    bias: float  # median relative error of the median RUL against the oracle
    n_scored: int
    concordance: float
    ibs: float
    bias_common: float  # the same bias on the pumps every model scores (nan when there are none)
    n_common: int


def held_out_landmarks(model: TrainedModel, fleet: Fleet) -> Landmarks:
    splits = split_pumps(fleet.n_pumps, fleet.config.seed)
    return build_landmarks(fleet, splits["test"], model.standardizer)


def km_survival(fleet: Fleet, lm: Landmarks) -> np.ndarray:
    """Population curve conditioned on being alive at each landmark: S(a + t) / S(a)."""
    train = split_pumps(fleet.n_pumps, fleet.config.seed)["train"]
    km = kaplan_meier(fleet.duration[train], fleet.event[train])
    base = km(lm.age.astype(float))
    ends = lm.age[:, None] + INTERVAL_WEEKS * np.arange(1, N_INTERVALS + 1)[None, :]
    ratio = km(ends.astype(float)) / np.maximum(base[:, None], 1e-12)
    return np.clip(np.where(base[:, None] > 0, ratio, 0.0), 0.0, 1.0)


def score_survival(
    name: str, survival: np.ndarray, lm: Landmarks, common: np.ndarray | None = None
) -> Score:
    g = interval_censoring_distribution(lm.interval, lm.event)
    pred = median_rul(survival)
    bias, n = median_rul_bias(pred, lm.true_rul)
    n_common = len(lm) if common is None else int(common.sum())
    bias_common = float("nan")
    if n_common > 0:
        bias_common, _ = median_rul_bias(pred, lm.true_rul, subset=common)
    return Score(
        name,
        bias,
        n,
        concordance_td(survival, lm.interval, lm.event),
        integrated_brier(survival, lm.interval, lm.event, g),
        bias_common,
        n_common,
    )


def evaluate_models(models: dict[str, TrainedModel], fleet: Fleet) -> list[Score]:
    """One Score per trained model plus the population KM curve, all on the same test landmarks.

    ``bias`` scores each model on the pumps whose own median lies inside the horizon, so the
    pump count differs by model; ``bias_common`` repeats it on the pumps where every model's
    median lies inside the horizon.
    """
    first = next(iter(models.values()))
    lm = held_out_landmarks(first, fleet)
    survivals = {name: m.survival(lm) for name, m in models.items()}
    survivals["km"] = km_survival(fleet, lm)
    common = np.ones(len(lm), dtype=bool)
    for s in survivals.values():
        common &= inside_horizon(median_rul(s))
    return [score_survival(name, s, lm, common) for name, s in survivals.items()]


def planning_inputs(model: TrainedModel, fleet: Fleet) -> tuple[Landmarks, np.ndarray]:
    """Test-pump landmarks and the model's P(fail <= 8 weeks) for each, as the planner consumes."""
    lm = held_out_landmarks(model, fleet)
    return lm, prob_fail_within(model.survival(lm), RISK_WEEKS)


def risk_table(model: TrainedModel, fleet: Fleet) -> list[dict]:
    """Calibration of P(fail <= 8 weeks) by decile against the oracle's true failure times."""
    lm = held_out_landmarks(model, fleet)
    p = prob_fail_within(model.survival(lm), RISK_WEEKS)
    return calibration_deciles(p, lm.true_rul <= RISK_WEEKS)
