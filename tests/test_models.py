"""End-to-end smoke tests: each model trains for one epoch on a tiny synthetic market."""
from __future__ import annotations

import numpy as np
import pytest

import train


@pytest.mark.parametrize("cfg", ["lstm", "alstm", "gru", "transformer", "lgbm", "xgboost"])
def test_train_and_backtest_on_synthetic(cfg, tmp_path):
    rep = train.main(["--config", f"model_config/{cfg}_config.json", "--data", "synthetic", "--epochs", "1",
                      "--topk", "5", "--hold", "5", "--out", str(tmp_path),
                      "--synthetic-size", "320", "15"])
    assert np.isfinite(rep["test"]["rank_ic"])
    tab = rep["backtests"][0]["table"]
    assert np.isfinite(tab["strategy (net of costs)"]["ann_return"])
    assert tab["strategy (net of costs)"]["total_return"] <= tab["strategy (gross)"]["total_return"]
    assert rep["backtests"][0]["total_cost"] > 0


def test_test_loader_keeps_every_day(tmp_path):
    """regression: drop_last=True silently dropped the last partial batch of the test set."""
    from stock_data_handle import Stock_Data
    args = train.load_args("model_config/lstm_config.json")
    args.out_dir = str(tmp_path)
    data = Stock_Data.from_synthetic(args.seq_len, args.prediction_len, n_days=300, n_stocks=10)
    pm = train.build_model(args, data)
    ds, loader = pm._get_data("test")
    assert sum(b[0].shape[0] for b in loader) == len(ds) == len(data.boarder["test"])
