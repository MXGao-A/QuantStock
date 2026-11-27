"""Panel construction: features, labels, point-in-time masks and the chronological split.

Timing convention (one row per trading day t):

* features on day t use prices up to the close of day t;
* the model's score for day t is traded at the **open of day t+1**;
* the training label is the open-to-open return over the holding horizon,
  ``label_t = open_{t+1+h} / open_{t+1} - 1`` with ``h = prediction_len``;
* the back-test earns ``next_ret_t = open_{t+2} / open_{t+1} - 1`` on the day after the decision.

The original version of this file computed the label from the same close the features ended on,
fitted the StandardScaler on train+valid+test together and required a fixed, survivorship-biased
ticker list; see the "Bugs fixed" section of the README.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from torch.utils.data import Dataset

import config
from qlib_data import Panel


# ----------------------------------------------------------------------------- features
def _rolling_mad(x: pd.DataFrame, window: int) -> pd.DataFrame:
    """Rolling mean absolute deviation around the window mean (as in the CCI definition)."""
    a = x.to_numpy(dtype=np.float64)
    out = np.full_like(a, np.nan)
    if len(a) >= window:
        for j in range(0, a.shape[1], 64):                    # column chunks keep memory small
            w = sliding_window_view(a[:, j:j + 64], window, axis=0)   # [T-window+1, n, window]
            m = w.mean(axis=-1, keepdims=True)
            out[window - 1:, j:j + 64] = np.abs(w - m).mean(axis=-1)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def compute_features(panel: Panel) -> dict:
    """Scale-free daily features (dict name -> DataFrame [dates x stocks]); only past data is used."""
    f = panel.fields
    o, h, l, c, v = (f[k].astype(np.float64) for k in ("open", "high", "low", "close", "volume"))
    # forward-fill through short suspensions so that rolling windows stay defined
    cf, hf, lf = (x.ffill(limit=20) for x in (c, h, l))
    feats = {
        "ret_1d": cf / cf.shift(1) - 1,
        "open_close": o / c - 1,
        "high_close": h / c - 1,
        "low_close": l / c - 1,
        "log_vol_ratio": np.log(v / v.rolling(20, min_periods=10).mean()),
    }
    ema12 = cf.ewm(span=12, adjust=False).mean()
    ema26 = cf.ewm(span=26, adjust=False).mean()
    feats["macd"] = (ema12 - ema26) / cf
    sma20, sd20 = cf.rolling(20).mean(), cf.rolling(20).std()
    feats["boll_ub"] = (sma20 + 2 * sd20) / cf - 1
    feats["boll_lb"] = (sma20 - 2 * sd20) / cf - 1
    d = cf.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 30, adjust=False).mean()
    dn = (-d).clip(lower=0).ewm(alpha=1 / 30, adjust=False).mean()
    feats["rsi_30"] = up / (up + dn) - 0.5
    tp = (hf + lf + cf) / 3
    feats["cci_30"] = (tp - tp.rolling(30).mean()) / (0.015 * _rolling_mad(tp, 30)) / 100
    up_move, dn_move = hf.diff(), -lf.diff()
    pdm = up_move.where((up_move > dn_move) & (up_move > 0), 0.0)
    ndm = dn_move.where((dn_move > up_move) & (dn_move > 0), 0.0)
    prev_c = cf.shift(1)
    tr = np.fmax(np.fmax(hf - lf, (hf - prev_c).abs()), (lf - prev_c).abs())
    atr = tr.ewm(alpha=1 / 30, adjust=False).mean()
    pdi = pdm.ewm(alpha=1 / 30, adjust=False).mean() / atr
    ndi = ndm.ewm(alpha=1 / 30, adjust=False).mean() / atr
    feats["dx_30"] = (pdi - ndi).abs() / (pdi + ndi)
    feats["close_30_sma"] = cf.rolling(30).mean() / cf - 1
    feats["close_60_sma"] = cf.rolling(60).mean() / cf - 1
    return {k: x.replace([np.inf, -np.inf], np.nan) for k, x in feats.items()}


def split_by_fraction(dates: pd.DatetimeIndex, fractions=(0.6, 0.2, 0.2), skip: int = 60) -> dict:
    """Chronological train/valid/test date ranges for a panel without fixed calendar dates."""
    d = dates[skip:]
    n = len(d)
    a, b = int(n * fractions[0]), int(n * (fractions[0] + fractions[1]))
    return {"train": (d[0], d[a - 1]), "valid": (d[a], d[b - 1]), "test": (d[b], d[-1])}


# ----------------------------------------------------------------------------- panel container
class Stock_Data:
    """All arrays the models need, aligned on (day, stock).

    Attributes
    ----------
    data_all   float32 [T, N, F]  standardised features (NaN filled with 0 = training mean)
    label_all  float32 [1, T, N]  forward open-to-open return over `prediction_len` days (NaN if unknown)
    member     bool    [T, N]     index member on day t (point in time)
    eligible   bool    [T, N]     index member on day t with valid features (decision-time info only)
    tradable   bool    [T, N]     can be traded at the open of t+1 (not suspended, not limit up/down)
    next_ret   float32 [T, N]     open_{t+2}/open_{t+1}-1, the return earned by holdings chosen on day t
    bench_next_ret     [T]        same for the benchmark index
    """

    type_map = {"train": 0, "valid": 1, "test": 2}

    def __init__(self, panel: Panel, window_size: int, prediction_len: int = 1, splits: dict | None = None,
                 scale: bool = True, attr=None, temporal_feature=None):
        self.seq_len = int(window_size)
        self.prediction_len = int(prediction_len)
        self.attr = list(attr or config.TECHNICAL_INDICATORS)
        self.temporal_feature = list(temporal_feature or config.TEMPORAL_FEATURE)
        self.feature_names = self.temporal_feature + self.attr
        self.splits = splits or config.SPLITS
        self.scale = scale
        self._build(panel)

    # -- construction ---------------------------------------------------------------------
    def _build(self, panel: Panel) -> None:
        dates = panel.dates
        T = len(dates)
        f = panel.fields
        feats = compute_features(panel)
        X = np.stack([feats[k].to_numpy(np.float32) for k in self.feature_names], axis=-1)   # [T,N,F]
        o = f["open"].to_numpy(np.float64)
        c = f["close"].to_numpy(np.float64)
        v = f["volume"].to_numpy(np.float64)
        traded = np.isfinite(c) & np.isfinite(o) & (v > 0)
        feature_ok = np.isfinite(X).all(axis=-1) & traded
        universe = panel.universe.to_numpy(bool)

        h = self.prediction_len
        label = np.full(o.shape, np.nan)
        if T > h + 1:
            label[: T - h - 1] = o[h + 1:] / o[1: T - h] - 1          # open_{t+1+h} / open_{t+1} - 1
        o_ff = pd.DataFrame(o).ffill().to_numpy()
        c_ff = pd.DataFrame(c).ffill().to_numpy()
        next_ret = np.full(o.shape, np.nan)
        next_ret[: T - 2] = o_ff[2:] / o_ff[1:-1] - 1                    # open_{t+2} / open_{t+1} - 1
        next_ret = np.where(np.isfinite(next_ret), next_ret, 0.0)       # suspended / not yet listed: flat
        tradable = np.zeros(o.shape, bool)
        gap = o[1:] / c_ff[:-1] - 1
        with np.errstate(invalid="ignore"):
            tradable[:-1] = traded[1:] & (np.abs(gap) < config.LIMIT_MOVE)
        bo = panel.benchmark["open"].ffill().to_numpy(np.float64)
        bench = np.full(T, np.nan)
        bench[: T - 2] = bo[2:] / bo[1:-1] - 1

        # chronological split -> lists of day indices
        self.boarder = {}
        for flag in ("train", "valid", "test"):
            s, e = (pd.Timestamp(x) for x in self.splits[flag])
            idx = np.where((dates >= s) & (dates <= e))[0]
            idx = idx[idx >= self.seq_len - 1]
            if flag in ("train", "valid") and len(idx):
                last = idx.max()
                idx = idx[idx + h + 1 <= last]        # purge: label must end inside the period
            else:
                idx = idx[idx <= T - 3]               # need open_{t+2} for the back-test
            self.boarder[flag] = idx
        train_rows = np.zeros(T, bool)
        train_rows[self.boarder["train"]] = True

        # standardise with training-period statistics only
        if self.scale:
            fit = (universe & feature_ok) & train_rows[:, None]
            Xt = X[fit]
            self.feature_mean = np.nanmean(Xt, axis=0)
            self.feature_std = np.nanstd(Xt, axis=0) + 1e-8
            X = (X - self.feature_mean) / self.feature_std
            X = np.clip(X, -config.FEATURE_CLIP, config.FEATURE_CLIP)
        X = np.where(np.isfinite(X), X, 0.0).astype(np.float32)

        self.data_all = X
        self.label_all = label.astype(np.float32)[None]
        self.member = universe
        self.eligible = universe & feature_ok
        self.train_mask = self.eligible & np.isfinite(label)
        self.tradable = tradable
        self.next_ret = next_ret.astype(np.float32)
        self.bench_next_ret = bench.astype(np.float32)
        self.dates = np.array(dates)
        self.codes = list(panel.codes)
        self.n_features = X.shape[-1]
        print(f"panel: {T} days x {len(self.codes)} stocks x {self.n_features} features; "
              f"split days train/valid/test = {[len(self.boarder[k]) for k in ('train', 'valid', 'test')]}")

    @classmethod
    def from_qlib(cls, window_size: int, prediction_len: int = 1, root=None, market=None, benchmark=None,
                  splits=None, max_stocks=None, **kw) -> "Stock_Data":
        import qlib_data
        splits = splits or config.SPLITS
        panel = qlib_data.load_panel(root or qlib_data.DEFAULT_DIR, market=market or config.MARKET,
                                     benchmark=benchmark or config.BENCHMARK, start=config.LOAD_START,
                                     end=splits["test"][1], members_from=splits["train"][0],
                                     max_stocks=max_stocks)
        return cls(panel, window_size, prediction_len, splits=splits, **kw)

    @classmethod
    def from_synthetic(cls, window_size: int, prediction_len: int = 1, n_days=700, n_stocks=40, seed=0, **kw):
        import qlib_data
        panel = qlib_data.synthetic_panel(n_days=n_days, n_stocks=n_stocks, seed=seed)
        return cls(panel, window_size, prediction_len, splits=split_by_fraction(panel.dates), **kw)


# ----------------------------------------------------------------------------- torch dataset
class DatasetStock_PRED(Dataset):
    """One item = one trading day: all stocks' feature windows ending that day.

    Returns ``(seq_x [N, L, F], seq_x_dec [N, 1, F], label [N], mask [N])``. ``mask`` marks the stocks
    that are index members with valid features and a known label on that day; losses and metrics
    must only use those entries.
    """

    def __init__(self, stock: Stock_Data, flag: str = "train", stride: int = 1):
        super().__init__()
        assert flag in ("train", "valid", "test")
        self.stock = stock
        self.days = stock.boarder[flag][::stride]
        self.L = stock.seq_len
        self.dates = stock.dates[self.days]

    def __len__(self):
        return len(self.days)

    def __getitem__(self, index):
        t = int(self.days[index])
        s = self.stock
        seq_x = np.ascontiguousarray(s.data_all[t - self.L + 1: t + 1].transpose(1, 0, 2))
        seq_x_dec = np.ascontiguousarray(seq_x[:, -1:, :])
        y = s.label_all[0, t]
        mask = s.train_mask[t]
        y = np.where(mask, y, 0.0).astype(np.float32)
        return seq_x, seq_x_dec, y, mask.copy()
