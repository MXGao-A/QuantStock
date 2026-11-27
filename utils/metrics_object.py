"""Running metric accumulators used during training/validation."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from utils.metrics import mae, mirr_top1, mirr_top_k, mse, rank_ic


class MetricMeter:
    def __init__(self, name: str, func=None):
        self.name = name
        self.data = []
        self.func = func if func is not None else (lambda x: x)

    @property
    def value(self):
        return self.mean()

    def latest(self):
        return self.data[-1] if self.data else None

    def reset(self):
        self.data = []

    def update(self, *args, **kwargs):
        self.data.append(self.func(*args, **kwargs))

    def mean(self):
        return float(np.nanmean(self.data)) if self.data else float("nan")

    def std(self):
        return float(np.nanstd(self.data)) if self.data else float("nan")

    def __str__(self):
        return f"{self.mean():.6f}"


def _name(base, postfix):
    return f"{base}/{postfix}" if postfix else base


class MIRRTop1(MetricMeter):
    def __init__(self, postfix=""):
        super().__init__(_name("mirr_top1", postfix), mirr_top1)


class MIRRTopK(MetricMeter):
    def __init__(self, k: int, postfix=""):
        super().__init__(_name(f"mirr_top{k}", postfix), mirr_top_k)
        self.k = k

    def update(self, *args, **kwargs):
        kwargs["k"] = self.k
        super().update(*args, **kwargs)


class MAE(MetricMeter):
    def __init__(self, postfix=""):
        super().__init__(_name("mae", postfix), mae)


class MSE(MetricMeter):
    def __init__(self, postfix=""):
        super().__init__(_name("mse", postfix), mse)


class RankIC(MetricMeter):
    """Collects one Spearman IC per day."""

    def __init__(self, postfix=""):
        super().__init__(_name("rank_ic", postfix), rank_ic)

    def update(self, *args, **kwargs):
        self.data.extend(self.func(*args, **kwargs))

    def icir(self):
        return self.mean() / (self.std() + 1e-12)

    def __str__(self):
        return f"{self.mean():.4f} +/- {self.std():.4f}"


class NeuralSortLoss(torch.nn.Module):
    def __init__(self, tau=1.0, hard=False):
        super(NeuralSortLoss, self).__init__()
        self.hard = hard
        self.tau = tau

    def forward(self, pred: torch.Tensor, gt: torch.Tensor, reduction='mean'):
        """
        scores: elements to be sorted. Typical shape: batch_size x n x 1
        """
        pred = pred.unsqueeze(-1)
        bsize = pred.size()[0]
        dim = pred.size()[1]
        one = torch.ones(dim, 1, device=pred.device)

        A_scores = torch.abs(pred - pred.permute(0, 2, 1))
        B = torch.matmul(A_scores, torch.matmul(
            one, torch.transpose(one, 0, 1)))
        scaling = (dim + 1 - 2 * (torch.arange(dim, device=pred.device) + 1)).float()

        C = torch.matmul(pred, scaling.unsqueeze(0))

        P_max = (C - B).permute(0, 2, 1)
        sm = torch.nn.Softmax(-1)
        P_hat = sm(P_max / self.tau)

        if self.hard:
            P = torch.zeros_like(P_hat, device=pred.device)
            b_idx = torch.arange(bsize, device=P.device).repeat([1, dim]).view(dim, bsize).transpose(dim0=1,
                                                                                                     dim1=0).flatten()
            r_idx = torch.arange(dim, device=P.device).repeat([bsize, 1]).flatten()
            c_idx = torch.argmax(P_hat, dim=-1).flatten()
            brc_idx = torch.stack((b_idx, r_idx, c_idx))

            P[brc_idx[0], brc_idx[1], brc_idx[2]] = 1
            P_hat = (P - P_hat).detach() + P_hat

        P_true = torch.argsort(gt, dim=1, descending=True)
        batch_size, num_stocks = gt.shape
        input = P_hat.reshape(batch_size * num_stocks, num_stocks)
        target = P_true.reshape(batch_size * num_stocks)
        return F.nll_loss(input, target, reduction=reduction)
