"""Top-k / fixed-holding-period back-test with costs, shared by all prediction models.

Every ``holding_period`` days the book is rebalanced to equal weights in the ``topk`` highest-scored
stocks that are index members that day. Orders are filled at the next open. Stocks that are
suspended or at the daily limit at that open cannot be bought or sold (a held one stays in the book).
Between rebalances the weights drift with prices. Costs are charged on traded value:
``open_cost`` on buys and ``close_cost`` on sells.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def topk_backtest(scores: np.ndarray, next_ret: np.ndarray, tradable: np.ndarray, topk: int = 30,
                  holding_period: int = 5, open_cost: float = 0.0005, close_cost: float = 0.0015,
                  bench_ret: np.ndarray | None = None, dates=None,
                  members: np.ndarray | None = None) -> pd.DataFrame:
    """Simulate the strategy.

    scores    [D, N]  model score for day d, NaN for stocks that are not eligible on day d
    next_ret  [D, N]  return earned by a position chosen on day d (open d+1 -> open d+2)
    tradable  [D, N]  whether the stock can be traded at the open of d+1
    bench_ret [D]     benchmark return over the same interval
    members   [D, N]  index membership on day d, for the equal-weight reference column (defaults to
                      the stocks with a finite score). Membership rather than "has a score" matters on
                      days where the data has no stock prices (2019-04-29/30 in the Qlib copy): the
                      return across such a gap is booked on that day and must not be dropped.
    """
    D, N = scores.shape
    w = np.zeros(N)
    rows = []
    for d in range(D):
        cost = turnover = 0.0
        if d % holding_period == 0:
            ok = np.isfinite(scores[d])
            locked = (w > 0) & ~tradable[d]                  # cannot sell these at the next open
            cand = ok & tradable[d] & ~locked
            n_new = max(topk - int(locked.sum()), 0)
            if cand.any() and n_new > 0:
                s = np.where(cand, scores[d], -np.inf)
                pick = np.argsort(-s, kind="mergesort")[: min(n_new, int(cand.sum()))]
                target = np.where(locked, w, 0.0)
                target[pick] = (1.0 - target.sum()) / len(pick)
                delta = target - w
                buys, sells = delta[delta > 0].sum(), -delta[delta < 0].sum()
                cost = buys * open_cost + sells * close_cost
                turnover = buys + sells
                w = target
        r = np.nan_to_num(next_ret[d])
        gross = float(w @ r)
        rows.append((gross, gross - cost, cost, turnover, int((w > 0).sum())))
        w = w * (1 + r) / (1 + gross) if (1 + gross) > 0 else w
    out = pd.DataFrame(rows, columns=["gross", "net", "cost", "turnover", "n_held"],
                       index=pd.Index(dates if dates is not None else np.arange(D), name="date"))
    if bench_ret is not None:
        out["benchmark"] = np.nan_to_num(bench_ret)
    elig = np.isfinite(scores) if members is None else np.asarray(members, bool)
    out["equal_weight"] = np.where(elig, np.nan_to_num(next_ret), 0).sum(1) / np.maximum(elig.sum(1), 1)
    return out


def performance(r: np.ndarray, bench: np.ndarray | None = None) -> dict:
    """Annualised statistics of a daily simple-return series (risk-free rate taken as 0)."""
    r = np.asarray(r, dtype=float)
    n = len(r)
    nav = np.cumprod(1 + r)
    ann_ret = nav[-1] ** (TRADING_DAYS / n) - 1
    vol = r.std(ddof=1) * np.sqrt(TRADING_DAYS)
    downside = np.sqrt(np.mean(np.minimum(r, 0.0) ** 2)) * np.sqrt(TRADING_DAYS)
    peak = np.maximum.accumulate(nav)
    stats = {
        "total_return": nav[-1] - 1,
        "ann_return": ann_ret,
        "ann_vol": vol,
        "sharpe": r.mean() * TRADING_DAYS / vol if vol > 0 else np.nan,
        "sortino": r.mean() * TRADING_DAYS / downside if downside > 0 else np.nan,
        "max_drawdown": float(np.min(nav / peak - 1)),
    }
    if bench is not None:
        ex = r - np.asarray(bench, dtype=float)
        te = ex.std(ddof=1) * np.sqrt(TRADING_DAYS)
        stats["excess_ann"] = ex.mean() * TRADING_DAYS
        stats["tracking_error"] = te
        stats["info_ratio"] = ex.mean() * TRADING_DAYS / te if te > 0 else np.nan
    return stats


def summary_table(bt: pd.DataFrame) -> pd.DataFrame:
    """One row per return series (net/gross strategy, CSI 300, equal-weight universe)."""
    bench = bt["benchmark"].to_numpy() if "benchmark" in bt else None
    rows = {}
    for col, label in (("net", "strategy (net of costs)"), ("gross", "strategy (gross)"),
                       ("benchmark", "benchmark index"), ("equal_weight", "equal-weight universe")):
        if col in bt:
            rows[label] = performance(bt[col].to_numpy(), bench if col in ("net", "gross") else None)
    tab = pd.DataFrame(rows).T
    tab.attrs["avg_turnover_per_rebalance"] = float(bt.loc[bt["turnover"] > 0, "turnover"].mean())
    tab.attrs["total_cost"] = float(bt["cost"].sum())
    return tab
