"""Shared trainer for the tree models: one fit on the flattened feature windows of all valid
(stock, day) rows of the training split, early-stopped on the validation split."""
from __future__ import annotations

import os
import time

import numpy as np

from .PM import PM


class PM_GBDT(PM):
    model_cls = None

    def _acquire_device(self):
        import torch
        return torch.device("cpu")

    def _build_model(self):
        return self.model_cls(self.args.model_config)

    def _predict(self, x, x_dec):
        return self.model(x)

    def _rows(self, flag):
        """Flattened windows [rows, L*F] and labels for the masked (valid) entries of a split."""
        s = self.data_all
        L = s.seq_len
        days = s.boarder[flag][:: (getattr(self.args, "train_stride", 1) if flag == "train" else 1)]
        xs, ys = [], []
        for t in days:
            m = s.train_mask[t]
            if m.any():
                xs.append(s.data_all[t - L + 1: t + 1].transpose(1, 0, 2)[m].reshape(int(m.sum()), -1))
                y = s.label_all[0, t, m]
                if getattr(self.args, "label_norm", "cszscore") == "cszscore":
                    y = (y - y.mean()) / (y.std() + 1e-8)       # same target as the neural models
                ys.append(y)
        return np.vstack(xs), np.concatenate(ys)

    def train(self):
        t0 = time.time()
        x, y = self._rows("train")
        xv, yv = self._rows("valid")
        self.logger.info(f"fitting {self.args.model} on {x.shape[0]} rows x {x.shape[1]} features "
                         f"(valid {xv.shape[0]} rows)")
        best = self.model.fit(x, y, xv, yv)
        del x, y
        _, loader = self._get_data("valid")
        val_loss, val_metrics = self.vali(None, loader, stage="valid")
        self.history = [{"epoch": 1, "valid_loss": val_loss, **{m.name: m.mean() for m in val_metrics}}]
        self.logger.info(f"best iteration {best}; valid loss {val_loss:.6f}; "
                         + ", ".join(f"{m.name} {m.mean():.4f}" for m in val_metrics)
                         + f"; {time.time() - t0:.0f}s")
        ckpt_dir = os.path.join(getattr(self.args, "checkpoint_dir", "checkpoints"),
                                f"{self.args.project_name}_{self.args.model}")
        os.makedirs(ckpt_dir, exist_ok=True)
        if hasattr(self.model.model, "booster_"):          # LightGBM
            self.model.model.booster_.save_model(os.path.join(ckpt_dir, "model.txt"))
        else:                                              # XGBoost
            self.model.model.save_model(os.path.join(ckpt_dir, "model.json"))
        return self.model
