"""Non-learned reference strategies run through exactly the same data, masks and back-test as the models.

* ``random``   : random scores (mean over 5 seeds) -> what stock picking without skill earns after costs
* ``reversal`` : minus the past 5-day close-to-close return (short-term reversal), a classic A-share effect

    python baselines.py                    # Qlib CSI 300 data, top-30, rebalance every 5 days
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import config
from stock_data_handle import Stock_Data
from utils.backtest import summary_table, topk_backtest


def reversal_scores(panel_close: np.ndarray, days: np.ndarray, lookback: int = 5) -> np.ndarray:
    """-(close_t / close_{t-lookback} - 1) for each decision day t (uses data up to close t only)."""
    c = pd.DataFrame(panel_close).ffill(limit=20).to_numpy(np.float64)
    out = np.full((len(days), c.shape[1]), np.nan)
    ok = days >= lookback
    out[ok] = -(c[days[ok]] / c[days[ok] - lookback] - 1)
    return out


def run(data: Stock_Data, close: np.ndarray, topk: int, hold: int, flag: str = "test") -> pd.DataFrame:
    days = data.boarder[flag]
    elig = data.eligible[days]
    args = dict(next_ret=data.next_ret[days], tradable=data.tradable[days], topk=topk, holding_period=hold,
                open_cost=config.OPEN_COST, close_cost=config.CLOSE_COST, bench_ret=data.bench_next_ret[days],
                dates=data.dates[days], members=data.member[days])
    rows = {}
    rng = np.random.default_rng(0)
    rand = []
    for _ in range(5):
        s = np.where(elig, rng.normal(size=elig.shape), np.nan)
        rand.append(summary_table(topk_backtest(s, **args)))
    rows["random (mean of 5 seeds), net"] = pd.concat([t.loc[["strategy (net of costs)"]] for t in rand]).mean()
    rows["random (mean of 5 seeds), gross"] = pd.concat([t.loc[["strategy (gross)"]] for t in rand]).mean()
    rev = reversal_scores(close, days)
    t = summary_table(topk_backtest(np.where(elig, rev, np.nan), **args))
    rows["5-day reversal, net"] = t.loc["strategy (net of costs)"]
    rows["5-day reversal, gross"] = t.loc["strategy (gross)"]
    rows["benchmark index"] = t.loc["benchmark index"]
    rows["equal-weight universe"] = t.loc["equal-weight universe"]
    return pd.DataFrame(rows).T


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topk", type=int, default=30)
    ap.add_argument("--hold", type=int, default=5)
    a = ap.parse_args()
    import qlib_data
    panel = qlib_data.load_panel(market=config.MARKET, benchmark=config.BENCHMARK, start=config.LOAD_START,
                                 end=config.SPLITS["test"][1], members_from=config.SPLITS["train"][0])
    data = Stock_Data(panel, window_size=5, prediction_len=5)
    tab = run(data, panel.fields["close"].to_numpy(np.float64), a.topk, a.hold)
    cols = ["ann_return", "ann_vol", "sharpe", "max_drawdown", "excess_ann", "info_ratio"]
    print(tab[cols].round(4).to_string())
