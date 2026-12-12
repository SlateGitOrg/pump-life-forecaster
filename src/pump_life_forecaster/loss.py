"""Censored discrete-time negative log-likelihood."""

from __future__ import annotations

import torch

EPS = 1e-7


def censored_nll(
    hazards: torch.Tensor,
    interval: torch.Tensor,
    event: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    """Negative log-likelihood of discrete hazards h_1..h_K (shape ``(B, K)``).

    ``interval`` is 1-based. For an event in interval k the log-likelihood is
    ``sum_{j<k} log(1 - h_j) + log h_k``. For a pump censored after surviving k intervals it is
    ``sum_{j<=k} log(1 - h_j)``; k = 0 contributes nothing.
    """
    h = hazards.clamp(EPS, 1.0 - EPS)
    log_surv = torch.log1p(-h)
    cum = torch.cat([torch.zeros_like(log_surv[:, :1]), torch.cumsum(log_surv, dim=1)], dim=1)
    interval = interval.long()
    is_event = event.bool()
    k_idx = (interval - 1).clamp(min=0)
    ll_event = cum.gather(1, k_idx[:, None])[:, 0] + torch.log(h.gather(1, k_idx[:, None])[:, 0])
    ll_censored = cum.gather(1, interval[:, None])[:, 0]
    nll = -torch.where(is_event, ll_event, ll_censored)
    if reduction == "none":
        return nll
    if reduction == "sum":
        return nll.sum()
    return nll.mean()
