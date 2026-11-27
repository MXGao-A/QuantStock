"""Losses and cross-sectional metrics. All take ``[days, stocks]`` tensors and an optional bool mask
of the same shape marking the entries that exist (index member, valid features, known label)."""
from __future__ import annotations

from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


def _ones_like_mask(x: Tensor, mask: Tensor | None) -> Tensor:
    return torch.ones_like(x, dtype=torch.bool) if mask is None else mask.bool()


def masked_mse(pred: Tensor, gt: Tensor, mask: Tensor | None = None) -> Tensor:
    m = _ones_like_mask(pred, mask).float()
    return ((pred - gt) ** 2 * m).sum() / m.sum().clamp(min=1.0)


def cs_zscore(y: Tensor, mask: Tensor | None = None) -> Tensor:
    """Standardise each day's cross-section of labels over the valid entries (0 elsewhere)."""
    m = _ones_like_mask(y, mask).float()
    n = m.sum(dim=1, keepdim=True).clamp(min=1.0)
    mu = (y * m).sum(dim=1, keepdim=True) / n
    sd = (((y - mu) ** 2 * m).sum(dim=1, keepdim=True) / n).sqrt()
    return (y - mu) / (sd + 1e-8) * m


def ranking_loss_matrix(pred: Tensor, gt: Tensor) -> Tensor:
    """(pred_i - pred_j) * (gt_i - gt_j) for every pair within a day; shape [days, N, N].

    The second pred term is detached, as in the original StockFormer/FinTSB implementation."""
    p = pred.unsqueeze(-1)
    g = gt.unsqueeze(-1)
    pred_diff = p - p.transpose(1, 2).detach()
    gt_diff = g - g.transpose(1, 2)
    return pred_diff * gt_diff


def ranking_loss(pred: Tensor, gt: Tensor, mask: Tensor | None = None, reduction: str = "mean") -> Tensor:
    """Pairwise hinge ranking loss mean_{i,j} relu(-(p_i - p_j)(y_i - y_j)) over valid pairs."""
    m = _ones_like_mask(pred, mask).float()
    pair = m.unsqueeze(-1) * m.unsqueeze(-2)
    loss = F.relu(-ranking_loss_matrix(pred, gt)) * pair
    if reduction == "none":
        return loss.sum(dim=(1, 2)) / pair.sum(dim=(1, 2)).clamp(min=1.0)
    if reduction == "sum":
        return loss.sum()
    return loss.sum() / pair.sum().clamp(min=1.0)


def _ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank), 0-based."""
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), dtype=np.float64)
    r[order] = np.arange(len(x))
    # average ties
    vals, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    if len(vals) < len(x):
        sums = np.zeros(len(vals))
        np.add.at(sums, inv, r)
        r = (sums / counts)[inv]
    return r


def rank_ic(prediction: Tensor, gt: Tensor, mask: Tensor | None = None) -> List[float]:
    """Spearman rank correlation between prediction and realised return, one value per day."""
    p = prediction.detach().cpu().numpy()
    g = gt.detach().cpu().numpy()
    m = np.ones_like(p, bool) if mask is None else mask.detach().cpu().numpy().astype(bool)
    out = []
    for i in range(p.shape[0]):
        if m[i].sum() < 3:
            continue
        rp, rg = _ranks(p[i][m[i]]), _ranks(g[i][m[i]])
        if rp.std() == 0 or rg.std() == 0:
            out.append(0.0)
            continue
        out.append(float(np.corrcoef(rp, rg)[0, 1]))
    return out


def mirr_top_k(prediction: Tensor, gt: Tensor, k: int, mask: Tensor | None = None) -> float:
    """Mean realised return of the k highest-scored valid stocks per day, averaged over days."""
    m = _ones_like_mask(prediction, mask)
    p = prediction.masked_fill(~m, -float("inf"))
    vals = []
    for i in range(p.shape[0]):
        n = int(m[i].sum())
        if n == 0:
            continue
        idx = torch.topk(p[i], min(k, n)).indices
        vals.append(gt[i, idx].mean().item())
    return float(np.mean(vals)) if vals else float("nan")


def mirr_top1(prediction: Tensor, gt: Tensor, mask: Tensor | None = None) -> float:
    return mirr_top_k(prediction, gt, 1, mask)


def mae(pred, true, mask=None):
    m = _ones_like_mask(pred, mask)
    return torch.mean(torch.abs(pred - true)[m]).item()


def mse(pred, true, mask=None):
    return masked_mse(pred, true, mask).item()
