"""HazardNet: a GRU history encoder with a discrete-hazard head, and a point-RUL regressor."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

N_INTERVALS = 26
INTERVAL_WEEKS = 2
HORIZON_WEEKS = N_INTERVALS * INTERVAL_WEEKS  # 52
HISTORY_WEEKS = 52


class _Encoder(nn.Module):
    def __init__(self, n_features: int, n_static: int, hidden: int):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, batch_first=True)
        self.hidden = hidden
        self.n_static = n_static

    def forward(self, seq: torch.Tensor, length: torch.Tensor, static: torch.Tensor):
        packed = pack_padded_sequence(seq, length.cpu(), batch_first=True, enforce_sorted=False)
        _, last = self.gru(packed)  # padding is masked out by packing
        return torch.cat([last[-1], static], dim=1)


class HazardNet(nn.Module):
    """History (<= 52 weeks, padded) + static features -> 26 two-week discrete hazards."""

    def __init__(
        self,
        n_features: int = 5,
        n_static: int = 4,
        hidden: int = 32,
        n_intervals: int = N_INTERVALS,
    ):
        super().__init__()
        self.encoder = _Encoder(n_features, n_static, hidden)
        self.head = nn.Sequential(
            nn.Linear(hidden + n_static, 64), nn.ReLU(), nn.Linear(64, n_intervals)
        )
        with torch.no_grad():
            self.head[-1].bias.fill_(-4.0)  # start from a small constant hazard

    def forward(self, seq, length, static) -> torch.Tensor:
        return torch.sigmoid(self.head(self.encoder(seq, length, static)))

    def survival(self, seq, length, static) -> torch.Tensor:
        return survival_from_hazards(self.forward(seq, length, static))


class RulRegressor(nn.Module):
    """GRU regressor of remaining useful life, in units of the 52-week horizon."""

    def __init__(self, n_features: int = 5, n_static: int = 4, hidden: int = 32):
        super().__init__()
        self.encoder = _Encoder(n_features, n_static, hidden)
        self.head = nn.Sequential(nn.Linear(hidden + n_static, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, seq, length, static) -> torch.Tensor:
        return self.head(self.encoder(seq, length, static))[:, 0]


def survival_from_hazards(hazards: torch.Tensor) -> torch.Tensor:
    """S_k = prod_{j<=k} (1 - h_j): non-increasing and inside [0, 1] by construction."""
    return torch.cumprod(1.0 - hazards, dim=-1)


def median_rul(survival, interval_weeks: float = INTERVAL_WEEKS) -> np.ndarray:
    """Median remaining life in weeks from survival at the interval ends, S_1..S_K.

    Linear interpolation inside the interval where S crosses 0.5. Pumps whose survival is still
    above 0.5 at the horizon are capped at the horizon (K * interval_weeks).
    """
    s = np.asarray(survival, dtype=float)
    n, k = s.shape
    full = np.concatenate([np.ones((n, 1)), s], axis=1)
    below = full <= 0.5
    reached = below.any(axis=1)
    hi = np.where(reached, below.argmax(axis=1), k)
    lo = np.maximum(hi - 1, 0)
    s_lo = full[np.arange(n), lo]
    s_hi = full[np.arange(n), np.minimum(hi, k)]
    frac = np.where(s_lo > s_hi, (s_lo - 0.5) / np.maximum(s_lo - s_hi, 1e-12), 0.0)
    weeks = (lo + frac) * interval_weeks
    return np.where(reached, weeks, k * interval_weeks)


def prob_fail_within(survival, weeks: float, interval_weeks: float = INTERVAL_WEEKS) -> np.ndarray:
    """P(failure within ``weeks``) = 1 - S(weeks), interpolating linearly between interval ends."""
    s = np.asarray(survival, dtype=float)
    n, k = s.shape
    full = np.concatenate([np.ones((n, 1)), s], axis=1)
    pos = min(max(weeks / interval_weeks, 0.0), float(k))
    lo = int(np.floor(pos))
    hi = min(lo + 1, k)
    frac = pos - lo
    return 1.0 - ((1.0 - frac) * full[:, lo] + frac * full[:, hi])


def step_survival(rul_weeks, n_intervals: int = N_INTERVALS, interval_weeks: float = 2.0):
    """Turn point RUL predictions into a degenerate survival curve (1 until the prediction)."""
    r = np.asarray(rul_weeks, dtype=float)[:, None]
    ends = interval_weeks * np.arange(1, n_intervals + 1)[None, :]
    return (ends < r).astype(float)
