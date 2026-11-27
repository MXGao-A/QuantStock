"""Base class for the prediction models ("PM"): data loading, masked loss, training loop,
cross-sectional scoring and the top-k back-test. Subclasses provide ``_build_model`` and ``_predict``.
"""
from __future__ import annotations

import logging
import os
import time
from abc import ABC, abstractmethod

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

import config
import utils.metrics_object as metrics_object
from stock_data_handle import DatasetStock_PRED, Stock_Data
from utils.backtest import summary_table, topk_backtest
from utils.metrics import cs_zscore, masked_mse, ranking_loss


class PM(ABC):
    def __init__(self, args, data_all: Stock_Data):
        self.args = args
        self.data_all = data_all
        self.out_dir = getattr(args, "out_dir", "log")
        self.log_dir = os.path.join(self.out_dir, f"pred_{args.project_name}_{args.model}")
        os.makedirs(self.log_dir, exist_ok=True)
        self.logger = self._make_logger()
        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)
        self.logger.info(f"Initialised {args.model}; logs in {self.log_dir}")

    # ------------------------------------------------------------------ to implement
    @abstractmethod
    def _build_model(self):
        ...

    @abstractmethod
    def _predict(self, x: torch.Tensor, x_dec: torch.Tensor) -> torch.Tensor:
        """Scores for a flat batch of stock windows: x [M, L, F], x_dec [M, 1, F] -> [M]."""

    # ------------------------------------------------------------------ helpers
    def _make_logger(self):
        logger = logging.getLogger(f"PM_{self.args.model}")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        logger.propagate = False
        fmt = logging.Formatter("%(asctime)s - %(name)s - %(message)s")
        for h in (logging.FileHandler(os.path.join(self.log_dir, f"PM_{self.args.model}.log"), mode="w"),
                  logging.StreamHandler()):
            h.setFormatter(fmt)
            logger.addHandler(h)
        return logger

    def _acquire_device(self):
        if getattr(self.args, "use_gpu", False) and torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    def _get_data(self, flag):
        stride = getattr(self.args, "train_stride", 1) if flag == "train" else 1
        dataset = DatasetStock_PRED(self.data_all, flag=flag, stride=stride)
        # drop_last=False everywhere: the original dropped the last partial batch of the test set
        loader = DataLoader(dataset, batch_size=self.args.batch_size, shuffle=(flag == "train"),
                            num_workers=getattr(self.args, "num_workers", 0), drop_last=False)
        return dataset, loader

    def _select_optimizer(self):
        return optim.Adam(self.model.parameters(), lr=self.args.learning_rate)

    def _select_criterion(self):
        return nn.MSELoss()

    def _loss(self, pred, y, mask):
        """MSE + rank_alpha * pairwise ranking loss, over valid (masked) entries only.

        With ``label_norm == "cszscore"`` (the default) the target is each day's cross-sectionally
        standardised return, so the MSE term is not dominated by the market's daily move, which is
        irrelevant for choosing the top-k stocks. Metrics are always computed on raw returns."""
        if getattr(self.args, "label_norm", "cszscore") == "cszscore":
            y = cs_zscore(y, mask)
        return masked_mse(pred, y, mask) + self.args.rank_alpha * ranking_loss(pred, y, mask)

    def _forward_days(self, bx, bdec, mask):
        """Run the model on the valid stocks of a batch of days; returns scores [bs, N] (0 elsewhere)."""
        bs, n = mask.shape
        m = mask.reshape(-1)
        x = bx.reshape(bs * n, *bx.shape[2:])[m].float().to(self.device)
        xd = bdec.reshape(bs * n, *bdec.shape[2:])[m].float().to(self.device)
        out = torch.zeros(bs * n, device=self.device)
        if m.any():
            out = out.index_put((m.nonzero().squeeze(-1).to(self.device),), self._predict(x, xd).reshape(-1))
        return out.view(bs, n)

    # ------------------------------------------------------------------ evaluation
    def vali(self, vali_data, vali_loader, criterion=None, metric_builders=None, stage="test"):
        metric_builders = metric_builders or [metrics_object.MIRRTop1, metrics_object.RankIC]
        self.model.eval()
        losses, metrics = [], [b(stage) for b in metric_builders]
        with torch.no_grad():
            for bx, bdec, by, bm in vali_loader:
                pred = self._forward_days(bx, bdec, bm)
                y, m = by.float().to(self.device), bm.to(self.device)
                losses.append(self._loss(pred, y, m).item())
                for mt in metrics:
                    mt.update(pred, y, m)
        self.model.train()
        return float(np.mean(losses)) if losses else float("nan"), metrics

    # ------------------------------------------------------------------ training (neural models)
    def train(self):
        args = self.args
        _, train_loader = self._get_data("train")
        _, vali_loader = self._get_data("valid")
        builders = [metrics_object.MIRRTop1, metrics_object.RankIC]
        ckpt_dir = os.path.join(getattr(args, "checkpoint_dir", "checkpoints"), f"{args.project_name}_{args.model}")
        os.makedirs(ckpt_dir, exist_ok=True)
        opt = self._select_optimizer()
        best_val, best_epoch = np.inf, 0
        self.history = []
        patience = getattr(args, "early_stopping", None)
        self.logger.info(f"training {args.model}: {args.train_epochs} epochs, {len(train_loader)} steps/epoch")
        self.model.train()
        for epoch in range(1, args.train_epochs + 1):
            t0 = time.time()
            train_metrics = [b("train") for b in builders]   # fresh each epoch (was accumulated before)
            losses = []
            for bx, bdec, by, bm in train_loader:
                pred = self._forward_days(bx, bdec, bm)
                y, m = by.float().to(self.device), bm.to(self.device)
                loss = self._loss(pred, y, m)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
                with torch.no_grad():
                    for mt in train_metrics:
                        mt.update(pred.detach(), y, m)
            val_loss, val_metrics = self.vali(None, vali_loader, stage="valid")
            rec = {"epoch": epoch, "train_loss": float(np.mean(losses)), "valid_loss": val_loss,
                   **{mt.name: mt.mean() for mt in train_metrics + val_metrics}}
            self.history.append(rec)
            self.logger.info(" | ".join(f"{k} {v:.5f}" if isinstance(v, float) else f"{k} {v}"
                                        for k, v in rec.items()) + f" | {time.time() - t0:.0f}s")
            torch.save(self.model.state_dict(), os.path.join(ckpt_dir, f"checkpoint_{epoch}.pth"))
            if val_loss < best_val:
                best_val, best_epoch = val_loss, epoch
            elif patience and epoch - best_epoch >= patience:
                self.logger.info(f"early stopping after epoch {epoch}")
                break
        self._plot_history()
        self.model.load_state_dict(torch.load(os.path.join(ckpt_dir, f"checkpoint_{best_epoch}.pth")))
        self.logger.info(f"best epoch by validation loss: {best_epoch} ({best_val:.6f}); weights restored")
        return self.model

    def _plot_history(self):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            return
        if not getattr(self, "history", None):
            return
        ep = [h["epoch"] for h in self.history]
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
        for stage in ("train", "valid"):
            ax[0].plot(ep, [h.get(f"rank_ic/{stage}") for h in self.history], marker="o", label=stage)
            ax[1].plot(ep, [h.get(f"mirr_top1/{stage}") for h in self.history], marker="o", label=stage)
        ax[0].set_title("Rank IC")
        ax[1].set_title("MIRR top-1")
        for a in ax:
            a.set_xlabel("epoch")
            a.legend()
            a.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(self.log_dir, "training_metrics.png"), dpi=100)
        plt.close(fig)

    # ------------------------------------------------------------------ scoring + back-test
    def predict_scores(self, flag="test"):
        """Scores [days, N] for a split; NaN where the stock is not eligible on that day.

        Eligibility uses decision-time information only (index membership, valid features), never
        whether the label is known."""
        s = self.data_all
        days = s.boarder[flag]
        scores = np.full((len(days), len(s.codes)), np.nan, dtype=np.float32)
        self.model.eval()
        L = s.seq_len
        with torch.no_grad():
            for i, t in enumerate(days):
                m = s.eligible[t]
                if not m.any():
                    continue
                x = torch.from_numpy(np.ascontiguousarray(s.data_all[t - L + 1: t + 1].transpose(1, 0, 2)[m]))
                scores[i, m] = self._predict(x.float().to(self.device), x[:, -1:, :].float().to(self.device)
                                             ).reshape(-1).cpu().numpy()
        return days, scores

    def evaluate(self, flag="test"):
        """Rank IC / ICIR on a split, using the same masks as training."""
        days, scores = self.predict_scores(flag)
        s = self.data_all
        y = s.label_all[0, days]
        m = s.train_mask[days] & np.isfinite(scores)
        ic = metrics_object.RankIC(flag)
        ic.update(torch.from_numpy(np.nan_to_num(scores)), torch.from_numpy(np.nan_to_num(y)), torch.from_numpy(m))
        return {"rank_ic": ic.mean(), "rank_icir": ic.icir(), "days": len(ic.data)}

    def backtest(self, topk: int = 30, holding_period: int = 5, open_cost: float = config.OPEN_COST,
                 close_cost: float = config.CLOSE_COST, flag: str = "test"):
        days, scores = self.predict_scores(flag)
        s = self.data_all
        bt = topk_backtest(scores, s.next_ret[days], s.tradable[days], topk=topk, holding_period=holding_period,
                           open_cost=open_cost, close_cost=close_cost, bench_ret=s.bench_next_ret[days],
                           dates=s.dates[days], members=s.member[days])
        tab = summary_table(bt)
        self.logger.info(f"back-test {flag}: top-{topk}, rebalance every {holding_period} days, "
                         f"costs {open_cost:.4f}/{close_cost:.4f}\n{tab.round(4).to_string()}\n"
                         f"avg turnover per rebalance {tab.attrs['avg_turnover_per_rebalance']:.3f}, "
                         f"total cost {tab.attrs['total_cost']:.4f}")
        outdir = os.path.join(self.out_dir, "backtest_results", f"{self.args.project_name}_{self.args.model}")
        os.makedirs(outdir, exist_ok=True)
        bt.to_csv(os.path.join(outdir, f"daily_top{topk}_hold{holding_period}.csv"))
        tab.to_csv(os.path.join(outdir, f"perf_top{topk}_hold{holding_period}.csv"))
        return bt, tab
