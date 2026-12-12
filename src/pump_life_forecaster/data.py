"""Landmark sequences, pump-level splits and feature standardisation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .model import HISTORY_WEEKS, INTERVAL_WEEKS, N_INTERVALS
from .sim import Fleet

LANDMARK_EVERY = 4  # weeks between prediction points of one pump
N_STATIC = 4  # duty one-hot (3) + age / 200


MIN_PUMPS = 60


def default_split_sizes(n_pumps: int) -> tuple[int, int, int]:
    """Two thirds train, one sixth validation, the rest test: 160 / 40 / 40 for 240 pumps."""
    train = round(n_pumps * 2 / 3)
    val = round(n_pumps / 6)
    return train, val, n_pumps - train - val


def split_pumps(n_pumps: int, seed: int = 0, sizes=None) -> dict[str, np.ndarray]:
    """Split pump ids (not rows) into train / validation / test."""
    sizes = default_split_sizes(n_pumps) if sizes is None else sizes
    if sum(sizes) != n_pumps:
        raise ValueError(f"split sizes {sizes} do not add up to {n_pumps} pumps")
    order = np.random.default_rng(seed + 1000).permutation(n_pumps)
    a, b, _ = sizes
    return {
        "train": np.sort(order[:a]),
        "val": np.sort(order[a : a + b]),
        "test": np.sort(order[a + b :]),
    }


@dataclass(frozen=True)
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, fleet: Fleet, pumps: np.ndarray) -> Standardizer:
        values = fleet.sensors[pumps].reshape(-1, fleet.sensors.shape[-1])
        values = values[~np.isnan(values).any(axis=1)]
        return cls(values.mean(axis=0), np.maximum(values.std(axis=0), 1e-6))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std


@dataclass(frozen=True)
class Landmarks:
    """One row per (pump, landmark age): the history up to the landmark and what happened next."""

    pump: np.ndarray
    age: np.ndarray  # weeks in service at the landmark
    calendar_week: np.ndarray
    seq: np.ndarray  # (N, 52, n_features) standardised, right-padded with zeros
    length: np.ndarray
    static: np.ndarray
    duration: np.ndarray  # weeks from the landmark to the failure or to the cut-off
    observed_event: np.ndarray  # failure seen before the cut-off
    interval: np.ndarray  # failure interval (1-based) or number of intervals survived
    event: np.ndarray  # failure inside the 52-week horizon
    true_rul: np.ndarray  # oracle weeks to failure, known even for pumps censored at the cut-off
    pump_censored: np.ndarray  # the pump was still running at the cut-off
    vibration: np.ndarray  # raw vibration RMS at the landmark week

    def __len__(self) -> int:
        return int(self.pump.shape[0])

    def subset(self, mask: np.ndarray) -> Landmarks:
        return Landmarks(**{name: getattr(self, name)[mask] for name in self.__dataclass_fields__})

    def tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.seq),
            torch.from_numpy(self.length.astype(np.int64)),
            torch.from_numpy(self.static),
        )


def encode_interval(duration: np.ndarray, observed_event: np.ndarray):
    """Map durations to (interval, event) on the 26 x 2-week grid.

    A failure ``d`` weeks after the landmark falls in interval ceil(d / 2); a pump censored after
    ``d`` weeks has survived floor(d / 2) whole intervals. Anything past the 52-week horizon is
    treated as surviving every interval.
    """
    d = np.asarray(duration)
    failure_interval = np.maximum(np.ceil(d / INTERVAL_WEEKS).astype(int), 1)
    survived = np.floor(d / INTERVAL_WEEKS).astype(int)
    is_event = observed_event & (failure_interval <= N_INTERVALS)
    interval = np.where(observed_event, np.minimum(failure_interval, N_INTERVALS), survived)
    return np.minimum(interval, N_INTERVALS).astype(int), is_event


def build_landmarks(fleet: Fleet, pumps: np.ndarray, standardizer: Standardizer) -> Landmarks:
    """Landmarks every 4 weeks of age at which the pump is running and still observed."""
    rows: dict[str, list] = {k: [] for k in ("pump", "age", "seq", "length", "static")}
    n_features = fleet.sensors.shape[-1]
    for p in pumps:
        p = int(p)
        last = int(fleet.duration[p]) - 1  # the pump must still be running and observed
        for age in range(LANDMARK_EVERY, last + 1, LANDMARK_EVERY):
            start = max(0, age - HISTORY_WEEKS)
            window = standardizer(fleet.sensors[p, start:age])
            seq = np.zeros((HISTORY_WEEKS, n_features), dtype=np.float32)
            seq[: window.shape[0]] = window
            static = np.zeros(N_STATIC, dtype=np.float32)
            static[int(fleet.duty[p])] = 1.0
            static[3] = age / 200.0
            rows["pump"].append(p)
            rows["age"].append(age)
            rows["seq"].append(seq)
            rows["length"].append(window.shape[0])
            rows["static"].append(static)
    pump = np.asarray(rows["pump"], dtype=int)
    age = np.asarray(rows["age"], dtype=int)
    if pump.size == 0:
        raise ValueError("no landmarks for the given pumps")
    duration = fleet.duration[pump] - age
    observed_event = fleet.event[pump]
    interval, event = encode_interval(duration, observed_event)
    vib = np.array([fleet.sensors[p, a - 1, 0] for p, a in zip(pump, age, strict=True)])
    return Landmarks(
        pump=pump,
        age=age,
        calendar_week=fleet.install_week[pump] + age,
        seq=np.stack(rows["seq"]),
        length=np.asarray(rows["length"], dtype=int),
        static=np.stack(rows["static"]),
        duration=duration,
        observed_event=observed_event,
        interval=interval,
        event=event,
        true_rul=fleet.true_fail_age[pump] - age,
        pump_censored=~observed_event,
        vibration=vib,
    )


def censor_as_event(lm: Landmarks) -> tuple[np.ndarray, np.ndarray]:
    """Baseline targets that count "still running at the cut-off" as a failure.

    A pump censored ``d < 52`` weeks after the landmark is relabelled as failing in interval
    ceil(d / 2) instead of being treated as a survivor.
    """
    failing = np.ones(len(lm), dtype=bool)
    interval, event = encode_interval(lm.duration, failing)
    return interval, event
