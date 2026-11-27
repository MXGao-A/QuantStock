"""Gradient-boosted tree regressors wrapped behind the same ``forward`` interface as the nets.

Fixes relative to the original: the XGBoost wrapper called ``config.get`` on a SimpleNamespace
(AttributeError), the LightGBM wrapper ignored the JSON keys it was given (subsample,
colsample_bytree, reg_alpha, reg_lambda, min_child_samples), and both trainers used ``fit`` keyword
arguments that xgboost>=2 / lightgbm>=4 removed. Early stopping now goes through the current APIs.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def _cfg(config) -> dict:
    return dict(config) if isinstance(config, dict) else dict(vars(config))


class _GBDT(nn.Module):
    def forward(self, x):
        x_np = x.reshape(x.shape[0], -1).detach().cpu().numpy()
        return torch.tensor(self.model.predict(x_np), device=x.device, dtype=torch.float32)


class LightGBM(_GBDT):
    def __init__(self, config):
        super().__init__()
        import lightgbm as lgb
        c = _cfg(config)
        self.early_stopping_rounds = c.get("early_stopping_rounds", 20)
        self.model = lgb.LGBMRegressor(
            boosting_type=c.get("boosting_type", "gbdt"),
            num_leaves=c.get("num_leaves", 31),
            max_depth=c.get("max_depth", -1),
            learning_rate=c.get("learning_rate", 0.05),
            n_estimators=c.get("n_estimators", 300),
            subsample=c.get("subsample", 0.8),
            subsample_freq=c.get("subsample_freq", 1),
            colsample_bytree=c.get("colsample_bytree", 0.8),
            reg_alpha=c.get("reg_alpha", 0.0),
            reg_lambda=c.get("reg_lambda", 1.0),
            min_child_samples=c.get("min_child_samples", 20),
            n_jobs=c.get("n_jobs", 1),
            random_state=c.get("random_state", 42),
            verbose=-1,
        )

    def fit(self, x, y, x_val, y_val):
        import lightgbm as lgb
        self.model.fit(x, y, eval_set=[(x_val, y_val)], eval_metric="l2",
                       callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)])
        return self.model.best_iteration_


class XGBoost(_GBDT):
    def __init__(self, config):
        super().__init__()
        import xgboost as xgb
        c = _cfg(config)
        self.model = xgb.XGBRegressor(
            n_estimators=c.get("n_estimators", 300),
            max_depth=c.get("max_depth", 6),
            learning_rate=c.get("learning_rate", 0.05),
            min_child_weight=c.get("min_child_weight", 1),
            subsample=c.get("subsample", 0.8),
            colsample_bytree=c.get("colsample_bytree", 0.8),
            gamma=c.get("gamma", 0),
            reg_alpha=c.get("reg_alpha", 0),
            reg_lambda=c.get("reg_lambda", 1),
            objective="reg:squarederror",
            eval_metric="rmse",
            early_stopping_rounds=c.get("early_stopping_rounds", 20),
            tree_method=c.get("tree_method", "hist"),
            n_jobs=c.get("n_jobs", 1),
            random_state=c.get("random_state", 42),
            verbosity=0,
        )

    def fit(self, x, y, x_val, y_val):
        self.model.fit(x, y, eval_set=[(x_val, y_val)], verbose=False)
        return int(self.model.best_iteration)
