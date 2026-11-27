"""Fast tests of the data handling, metrics and back-test. Bugs fixed in this version have a
regression test each (marked "regression")."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

import config
import qlib_data
from stock_data_handle import DatasetStock_PRED, Stock_Data, compute_features, split_by_fraction
from utils.backtest import performance, topk_backtest
from utils.metrics import cs_zscore, mirr_top_k, rank_ic, ranking_loss


@pytest.fixture(scope="module")
def panel():
    return qlib_data.synthetic_panel(n_days=320, n_stocks=12, seed=1)


@pytest.fixture(scope="module")
def stock(panel):
    return Stock_Data(panel, window_size=10, prediction_len=3, splits=split_by_fraction(panel.dates))


# ----------------------------------------------------------------------------- reader
def test_read_bin_places_values_at_start_index(tmp_path):
    p = tmp_path / "close.day.bin"
    np.array([3, 1.0, 2.0, 4.0], dtype="<f4").tofile(p)
    out = qlib_data.read_bin(p, 8)
    assert np.isnan(out[:3]).all()
    assert out[3:6].tolist() == [1.0, 2.0, 4.0]
    assert np.isnan(out[6:]).all()
    assert np.isnan(qlib_data.read_bin(tmp_path / "missing.bin", 4)).all()


def test_load_panel_point_in_time_universe(tmp_path):
    root = tmp_path
    (root / "calendars").mkdir()
    (root / "instruments").mkdir()
    dates = pd.bdate_range("2015-01-01", periods=6)
    (root / "calendars" / "day.txt").write_text("\n".join(d.strftime("%Y-%m-%d") for d in dates))
    (root / "instruments" / "csi300.txt").write_text(
        f"SH600000\t{dates[0].date()}\t{dates[2].date()}\nSZ000001\t{dates[3].date()}\t{dates[5].date()}\n")
    for code in ("sh600000", "sz000001", "sh000300"):
        d = root / "features" / code
        d.mkdir(parents=True)
        for f in qlib_data.PRICE_FIELDS:
            np.r_[0, np.arange(1, 7)].astype("<f4").tofile(d / f"{f}.day.bin")
    p = qlib_data.load_panel(root, start=str(dates[0].date()))
    assert p.codes == ["SH600000", "SZ000001"]
    assert p.universe["SH600000"].tolist() == [True, True, True, False, False, False]
    assert p.universe["SZ000001"].tolist() == [False, False, False, True, True, True]
    assert p.benchmark["close"].iloc[-1] == 6


# ----------------------------------------------------------------------------- features / labels
def test_features_use_no_future_data(panel):
    """Changing prices after day t must not change any feature on day t."""
    t = 200
    base = compute_features(panel)
    shocked = qlib_data.Panel({k: v.copy() for k, v in panel.fields.items()}, panel.universe, panel.benchmark)
    for k in shocked.fields:
        shocked.fields[k].iloc[t + 1:] *= 3.0
    after = compute_features(shocked)
    for name in base:
        np.testing.assert_allclose(base[name].iloc[: t + 1].to_numpy(), after[name].iloc[: t + 1].to_numpy(),
                                   rtol=1e-6, atol=1e-9, equal_nan=True, err_msg=name)


def test_label_is_next_open_to_open(panel, stock):
    """regression: the label used to start at the same close the features ended on."""
    o = panel.fields["open"].to_numpy(np.float64)
    t, h = 150, stock.prediction_len
    np.testing.assert_allclose(stock.label_all[0, t], o[t + 1 + h] / o[t + 1] - 1, rtol=1e-5)
    np.testing.assert_allclose(stock.next_ret[t], o[t + 2] / o[t + 1] - 1, rtol=1e-5)


def test_scaler_fitted_on_training_period_only(panel):
    """regression: the StandardScaler used to be fitted on train+valid+test together."""
    s1 = Stock_Data(panel, 10, 3, splits=split_by_fraction(panel.dates))
    shocked = qlib_data.Panel({k: v.copy() for k, v in panel.fields.items()}, panel.universe, panel.benchmark)
    test_start = s1.boarder["valid"][0]
    shocked.fields["volume"].iloc[test_start:] *= 50.0       # change only post-training data
    s2 = Stock_Data(shocked, 10, 3, splits=split_by_fraction(panel.dates))
    np.testing.assert_allclose(s1.feature_mean, s2.feature_mean, rtol=1e-6)
    np.testing.assert_allclose(s1.feature_std, s2.feature_std, rtol=1e-6)


def test_split_is_chronological_and_purged(stock):
    """regression: training labels used to run into the validation period."""
    tr, va, te = (stock.boarder[k] for k in ("train", "valid", "test"))
    assert tr.max() < va.min() and va.max() < te.min()
    h = stock.prediction_len
    # the label window of every training day ends on or before the last day of the training range
    last_train_day = np.where(stock.dates <= np.datetime64(pd.Timestamp(stock.splits["train"][1])))[0].max()
    assert (tr + h + 1 <= last_train_day).all()


def test_universe_mask_is_point_in_time(panel, stock):
    late = panel.universe.columns[0]                 # joins the index after the first third
    j = stock.codes.index(late)
    first_in = int(np.argmax(panel.universe[late].to_numpy()))
    assert not stock.eligible[:first_in, j].any()
    assert stock.eligible[first_in + 70:, j].any()


def test_dataset_item_shapes_and_mask(stock):
    ds = DatasetStock_PRED(stock, "train")
    x, xd, y, m = ds[0]
    n = len(stock.codes)
    assert x.shape == (n, stock.seq_len, stock.n_features) and xd.shape == (n, 1, stock.n_features)
    assert y.shape == (n,) and m.dtype == bool
    assert np.all(y[~m] == 0)
    np.testing.assert_array_equal(x[:, -1], stock.data_all[ds.days[0]])


# ----------------------------------------------------------------------------- metrics
def test_rank_ic_is_spearman():
    """regression: rank_ic correlated argsort indices instead of ranks."""
    p = torch.tensor([[0.3, 0.1, 0.2, 0.4, 0.0]])
    g = torch.tensor([[1.0, 3.0, 2.0, 5.0, 4.0]])
    rp = np.array([3, 1, 2, 4, 0], float)
    rg = np.array([0, 2, 1, 4, 3], float)
    expected = np.corrcoef(rp, rg)[0, 1]
    assert rank_ic(p, g)[0] == pytest.approx(expected)
    assert rank_ic(g, g)[0] == pytest.approx(1.0)


def test_masked_losses_ignore_invalid_entries():
    p = torch.tensor([[0.1, 0.2, 0.3, 9.0]])
    g = torch.tensor([[0.1, 0.2, 0.3, -9.0]])
    m = torch.tensor([[True, True, True, False]])
    assert ranking_loss(p, g, m).item() == pytest.approx(0.0)
    assert ranking_loss(p, g).item() > 0
    assert mirr_top_k(p, g, 1, m) == pytest.approx(0.3)
    z = cs_zscore(g, m)
    assert z[0, 3] == 0 and z[0, :3].mean().item() == pytest.approx(0.0, abs=1e-6)


# ----------------------------------------------------------------------------- back-test
def test_backtest_compounds_one_day_returns_and_charges_costs():
    """regression: the back-test compounded the h-day forward label every day."""
    D, N = 6, 3
    scores = np.tile([3.0, 2.0, 1.0], (D, 1))
    r = np.full((D, N), 0.01)
    r[:, 0] = 0.02
    bt = topk_backtest(scores, r, np.ones((D, N), bool), topk=1, holding_period=3, open_cost=0.001,
                       close_cost=0.002, bench_ret=np.zeros(D))
    assert bt["gross"].tolist() == pytest.approx([0.02] * D)
    assert bt["cost"].iloc[0] == pytest.approx(0.001)       # initial buy only; same stock kept after
    assert bt["cost"].iloc[1:].sum() == pytest.approx(0.0)
    assert bt["equal_weight"].iloc[0] == pytest.approx((0.02 + 0.01 + 0.01) / 3)


def test_backtest_rebalance_turnover_and_untradable_holdings():
    D, N = 4, 3
    scores = np.array([[3, 2, 1], [3, 2, 1], [1, 2, 3], [1, 2, 3]], float)
    r = np.zeros((D, N))
    tradable = np.ones((D, N), bool)
    bt = topk_backtest(scores, r, tradable, topk=1, holding_period=2, open_cost=0.0, close_cost=0.0)
    assert bt["turnover"].tolist() == pytest.approx([1.0, 0.0, 2.0, 0.0])
    tradable[2, 0] = False                                   # held stock cannot be sold on day 2
    bt = topk_backtest(scores, r, tradable, topk=1, holding_period=2, open_cost=0.0, close_cost=0.0)
    assert bt["turnover"].iloc[2] == pytest.approx(0.0)
    # ineligible stocks (NaN score) are never bought
    s = scores.copy()
    s[:, 0] = np.nan
    bt = topk_backtest(s, np.tile([1.0, 0.0, 0.0], (D, 1)), np.ones((D, N), bool), topk=1, holding_period=1)
    assert bt["gross"].abs().max() == 0


def test_equal_weight_reference_keeps_returns_across_data_gaps():
    """regression: the equal-weight reference averaged only stocks with a score, so on days with no
    stock data (2019-04-29/30 in the Qlib copy) it dropped the return booked across the gap."""
    D, N = 3, 2
    scores = np.ones((D, N))
    scores[1] = np.nan                                       # nobody has features on day 1
    r = np.zeros((D, N))
    r[1] = -0.05                                             # but the gap return lands on day 1
    members = np.ones((D, N), bool)
    bt = topk_backtest(scores, r, np.ones((D, N), bool), topk=2, holding_period=1, members=members)
    assert bt["equal_weight"].iloc[1] == pytest.approx(-0.05)
    assert bt["gross"].iloc[1] == pytest.approx(-0.05)       # the strategy holds through the gap


def test_performance_definitions():
    """regression: Sortino used the std of negative returns instead of downside deviation."""
    r = np.array([0.01, -0.02, 0.03, -0.01, 0.0])
    st = performance(r, bench=np.zeros_like(r))
    dd = np.sqrt(np.mean(np.minimum(r, 0) ** 2)) * np.sqrt(252)
    assert st["sortino"] == pytest.approx(r.mean() * 252 / dd)
    assert st["ann_return"] == pytest.approx(np.prod(1 + r) ** (252 / 5) - 1)
    nav = np.cumprod(1 + r)
    assert st["max_drawdown"] == pytest.approx((nav / np.maximum.accumulate(nav) - 1).min())


def test_config_split_dates_are_ordered():
    s = [pd.Timestamp(x) for k in ("train", "valid", "test") for x in config.SPLITS[k]]
    assert s == sorted(s)


def test_reversal_baseline_uses_past_prices_only():
    from baselines import reversal_scores
    close = np.array([[10.0], [11.0], [12.0], [13.0], [14.0], [15.0], [99.0]])
    s = reversal_scores(close, np.array([5]), lookback=5)
    assert s[0, 0] == pytest.approx(-(15.0 / 10.0 - 1))      # day 6 (99) is not used
