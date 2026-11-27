"""Collect the ``report.json`` files written by ``train.py`` into one markdown table.

    python summarize_results.py results            # reads results/*/report.json
    python summarize_results.py reports            # the copies committed to this repo
    python summarize_results.py results --figure figures/test_nav.png   # also draw the test-period NAVs
"""
from __future__ import annotations

import glob
import json
import os


def load(root: str) -> list:
    paths = sorted(glob.glob(os.path.join(root, "*", "report.json")) + glob.glob(os.path.join(root, "*.json")))
    return [json.load(open(p)) for p in paths]


def table(reports: list) -> str:
    head = ("| model | valid rank IC | test rank IC (ICIR) | top-k / hold | ann. return net (gross) "
            "| Sharpe net | max DD net | excess vs index, net | turnover / rebalance |")
    lines = [head, "|---" * (head.count("|") - 1) + "|"]
    bench = None
    for r in reports:
        for b in r["backtests"]:
            t = b["table"]
            net, gross = t["strategy (net of costs)"], t["strategy (gross)"]
            bench = (t["benchmark index"], t["equal-weight universe"], b["start"], b["end"])
            lines.append(
                f"| {r['model']} | {r['valid']['rank_ic']:.4f} | {r['test']['rank_ic']:.4f} "
                f"({r['test']['rank_icir']:.2f}) | {b['topk']} / {b['hold']} d | "
                f"{net['ann_return']:.1%} ({gross['ann_return']:.1%}) | {net['sharpe']:.2f} | "
                f"{net['max_drawdown']:.1%} | {net['excess_ann']:+.1%} | {b['avg_turnover_per_rebalance']:.2f} |")
    if bench:
        idx, ew, s, e = bench
        lines.append(f"\nTest period {s} to {e}. CSI 300 index: {idx['ann_return']:.1%} a year, Sharpe "
                     f"{idx['sharpe']:.2f}, max DD {idx['max_drawdown']:.1%}. Equal-weight CSI 300 members: "
                     f"{ew['ann_return']:.1%} a year, Sharpe {ew['sharpe']:.2f}, max DD {ew['max_drawdown']:.1%}.")
    return "\n".join(lines)


# fixed categorical order (validated with the dataviz palette checker); references are neutral grey
COLORS = {"LightGBM": "#257de0", "XGBoost": "#f47230", "LSTM": "#00b894", "ALSTM": "#f2a600",
          "GRU": "#ee7fac", "Transformer": "#008a17"}


def figure(root: str, path: str, topk: int = 30, hold: int = 5) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import matplotlib.dates as mdates
    files = glob.glob(os.path.join(root, "*", "backtest_results", "*", f"daily_top{topk}_hold{hold}.csv"))
    order = list(COLORS)
    rank = lambda f: order.index(m) if (m := os.path.basename(os.path.dirname(f)).split("_", 1)[1]) in order else 99
    files = sorted(files, key=rank)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ref = None
    ends = []
    for f in files:
        model = os.path.basename(os.path.dirname(f)).split("_", 1)[1]
        bt = pd.read_csv(f, index_col=0, parse_dates=True)
        nav = (1 + bt["net"]).cumprod()
        ax.plot(nav.index, nav, lw=2, color=COLORS.get(model, "#666666"), label=f"{model} (net)")
        ends.append((nav.iloc[-1], model, COLORS.get(model, "#666666")))
        ref = bt
    if ref is not None:
        for col, label, ls in (("benchmark", "CSI 300 index (price)", "-"),
                               ("equal_weight", "equal-weight CSI 300 members", "--")):
            nav = (1 + ref[col]).cumprod()
            ax.plot(nav.index, nav, lw=2, color="#191919" if col == "benchmark" else "#8a8a8a", ls=ls, label=label)
            ends.append((nav.iloc[-1], label.split(" (")[0].replace("equal-weight CSI 300 members", "equal weight"),
                         "#191919" if col == "benchmark" else "#8a8a8a"))
        # direct labels at the right edge, nudged apart so they do not collide
        ends.sort()
        y_prev = -1e9
        x_end = ref.index[-1]
        for y, name, _ in ends:
            y = max(y, y_prev + 0.045)
            ax.annotate(name, (x_end, y), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=8, color="#191919")
            y_prev = y
    ax.axhline(1, color="#cccccc", lw=0.8, zorder=0)
    ax.set_ylabel("growth of 1")
    ax.set_title(f"Test period, top-{topk} CSI 300 stocks, rebalanced every {hold} days, net of costs",
                 fontsize=10, loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper left")
    ax.margins(x=0)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.tight_layout(rect=(0, 0, 0.93, 1))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="results")
    ap.add_argument("--figure", default=None)
    a = ap.parse_args()
    print(table(load(a.root)))
    if a.figure:
        figure(a.root, a.figure)
