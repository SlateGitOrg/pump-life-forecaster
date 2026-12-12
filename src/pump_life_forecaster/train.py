"""Training loops for HazardNet, the censor-as-event baseline and the failed-only regressor."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch

from .data import Landmarks, Standardizer, build_landmarks, censor_as_event, split_pumps
from .loss import censored_nll
from .model import HORIZON_WEEKS, HazardNet, RulRegressor, median_rul, step_survival
from .sim import Fleet

MODEL_KINDS = ("hazard", "failed-only", "censor-as-event")


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 14
    batch_size: int = 128
    lr: float = 4e-3
    weight_decay: float = 1e-5
    hidden: int = 32
    seed: int = 0


@dataclass
class TrainedModel:
    kind: str
    net: torch.nn.Module
    standardizer: Standardizer
    history: list[float] = field(default_factory=list)  # validation loss per epoch

    def survival(self, lm: Landmarks) -> np.ndarray:
        """Survival at the 26 interval ends, shape (N, 26)."""
        self.net.eval()
        with torch.no_grad():
            seq, length, static = lm.tensors()
            if self.kind == "failed-only":
                rul = self.predict_rul(lm)
                return step_survival(rul)
            return self.net.survival(seq, length, static).numpy().astype(float)

    def predict_rul(self, lm: Landmarks) -> np.ndarray:
        """Median remaining life in weeks, capped at the 52-week horizon."""
        self.net.eval()
        with torch.no_grad():
            seq, length, static = lm.tensors()
            if self.kind == "failed-only":
                out = self.net(seq, length, static).numpy().astype(float) * HORIZON_WEEKS
                return np.clip(out, 0.0, HORIZON_WEEKS)
        return median_rul(self.survival(lm))


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def _batches(n: int, batch_size: int, generator: torch.Generator | None):
    order = torch.randperm(n, generator=generator) if generator is not None else torch.arange(n)
    for start in range(0, n, batch_size):
        yield order[start : start + batch_size]


def _hazard_targets(lm: Landmarks, kind: str) -> tuple[torch.Tensor, torch.Tensor]:
    if kind == "censor-as-event":
        interval, event = censor_as_event(lm)
    else:
        interval, event = lm.interval, lm.event
    return torch.from_numpy(interval.astype(np.int64)), torch.from_numpy(event)


def _regression_data(lm: Landmarks) -> tuple[Landmarks, torch.Tensor]:
    """Failed pumps only; the target is the RUL capped at the horizon, in horizon units."""
    failed = lm.observed_event
    sub = lm.subset(failed)
    target = np.minimum(sub.duration, HORIZON_WEEKS) / HORIZON_WEEKS
    return sub, torch.from_numpy(target.astype(np.float32))


def train_model(
    kind: str, fleet: Fleet, config: TrainConfig | None = None, pumps=None
) -> TrainedModel:
    """Train one of the three models on the train split and keep the best validation epoch."""
    if kind not in MODEL_KINDS:
        raise ValueError(f"unknown model kind {kind!r}; choose from {MODEL_KINDS}")
    cfg = config or TrainConfig()
    seed_everything(cfg.seed)
    splits = pumps or split_pumps(fleet.n_pumps, fleet.config.seed)
    std = Standardizer.fit(fleet, splits["train"])
    train = build_landmarks(fleet, splits["train"], std)
    val = build_landmarks(fleet, splits["val"], std)

    if kind == "failed-only":
        net: torch.nn.Module = RulRegressor(hidden=cfg.hidden)
        train, y_train = _regression_data(train)
        val, y_val = _regression_data(val)
    else:
        net = HazardNet(hidden=cfg.hidden)
        k_train, e_train = _hazard_targets(train, kind)
        k_val, e_val = _hazard_targets(val, kind)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    gen = torch.Generator().manual_seed(cfg.seed)
    seq, length, static = train.tensors()
    vseq, vlength, vstatic = val.tensors()

    def loss_fn(out, idx, split):
        if kind == "failed-only":
            y = y_train if split == "train" else y_val
            return torch.nn.functional.mse_loss(out, y[idx])
        k, e = (k_train, e_train) if split == "train" else (k_val, e_val)
        return censored_nll(out, k[idx], e[idx])

    best, best_state, history = float("inf"), copy.deepcopy(net.state_dict()), []
    for _ in range(cfg.epochs):
        net.train()
        for idx in _batches(len(train), cfg.batch_size, gen):
            opt.zero_grad()
            loss = loss_fn(net(seq[idx], length[idx], static[idx]), idx, "train")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            all_idx = torch.arange(len(val))
            val_loss = float(loss_fn(net(vseq, vlength, vstatic), all_idx, "val"))
        history.append(val_loss)
        if val_loss < best:
            best, best_state = val_loss, copy.deepcopy(net.state_dict())
    net.load_state_dict(best_state)
    return TrainedModel(kind, net, std, history)


def save_model(model: TrainedModel, path) -> None:
    """Write weights and the standardiser; no pickled code, only tensors and lists."""
    hidden = model.net.encoder.hidden
    torch.save(
        {
            "kind": model.kind,
            "hidden": hidden,
            "state": model.net.state_dict(),
            "mean": model.standardizer.mean.tolist(),
            "std": model.standardizer.std.tolist(),
            "history": model.history,
        },
        path,
    )


def load_model(path) -> TrainedModel:
    blob = torch.load(path, weights_only=True)
    cls = RulRegressor if blob["kind"] == "failed-only" else HazardNet
    net = cls(hidden=blob["hidden"])
    net.load_state_dict(blob["state"])
    std = Standardizer(np.asarray(blob["mean"]), np.asarray(blob["std"]))
    return TrainedModel(blob["kind"], net, std, list(blob["history"]))
