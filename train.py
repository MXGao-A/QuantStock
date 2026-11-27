"""Train one model, score the test period and run the top-k back-test.

Examples
--------
    # offline smoke run on a small synthetic market (no data download needed)
    python train.py --config model_config/lstm_config.json --data synthetic --epochs 1

    # real run on the Qlib CSI 300 data (download it first: python qlib_data.py --download)
    python train.py --config model_config/lgbm_config.json --data qlib --topk 30 --hold 5
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from types import SimpleNamespace

import numpy as np
import torch

from stock_data_handle import Stock_Data

PM_CLASSES = {
    "Transformer": ("pm.PM_transformer", "PM_Transformer"),
    "LSTM": ("pm.PM_lstm", "PM_LSTM"),
    "ALSTM": ("pm.PM_lstm", "PM_LSTM"),
    "GRU": ("pm.PM_gru", "PM_GRU"),
    "LightGBM": ("pm.PM_lightgbm", "PM_LightGBM"),
    "XGBoost": ("pm.PM_xgboost", "PM_XGBoost"),
}


def load_args(path: str, **overrides) -> SimpleNamespace:
    with open(path) as f:
        cfg = json.load(f)
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return SimpleNamespace(**cfg)


def build_model(args, data):
    import importlib
    mod, cls = PM_CLASSES[args.model]
    return getattr(importlib.import_module(mod), cls)(args, data)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def plot_nav(bt, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for col, label in (("net", "strategy, net of costs"), ("gross", "strategy, gross"),
                       ("benchmark", "CSI 300 index"), ("equal_weight", "equal-weight CSI 300 members")):
        if col in bt:
            ax.plot(bt.index, np.cumprod(1 + bt[col].to_numpy()), label=label,
                    lw=1.6 if col == "net" else 1.0, ls="--" if col == "gross" else "-")
    ax.set_title(title, fontsize=10)
    ax.set_ylabel("growth of 1")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", choices=["qlib", "synthetic"], default="qlib")
    ap.add_argument("--qlib-root", default=None, help="default ~/.qlib/qlib_data/cn_data")
    ap.add_argument("--synthetic-size", type=int, nargs=2, default=[700, 40], metavar=("DAYS", "STOCKS"))
    ap.add_argument("--max-stocks", type=int, default=None, help="random subset of codes (memory/speed)")
    ap.add_argument("--epochs", type=int, default=None, help="override train_epochs")
    ap.add_argument("--topk", type=int, nargs="+", default=[30])
    ap.add_argument("--hold", type=int, nargs="+", default=[5])
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1, help="torch CPU threads")
    a = ap.parse_args(argv)

    torch.set_num_threads(a.threads)
    set_seed(a.seed)
    args = load_args(a.config, train_epochs=a.epochs)
    if a.data == "synthetic":
        args.project_name = "SYNTH"
        data = Stock_Data.from_synthetic(args.seq_len, args.prediction_len, n_days=a.synthetic_size[0],
                                         n_stocks=a.synthetic_size[1])
    else:
        data = Stock_Data.from_qlib(args.seq_len, args.prediction_len, root=a.qlib_root, max_stocks=a.max_stocks)
    run_dir = os.path.join(a.out, f"{args.project_name}_{args.model}")
    os.makedirs(run_dir, exist_ok=True)
    args.out_dir = run_dir
    args.checkpoint_dir = os.path.join(run_dir, "checkpoints")

    t0 = time.time()
    pm = build_model(args, data)
    pm.train()
    report = {"model": args.model, "data": a.data, "config": vars(args) | {"out_dir": None},
              "n_stocks_loaded": len(data.codes), "splits": {k: [str(x) for x in v] for k, v in data.splits.items()},
              "valid": pm.evaluate("valid"), "test": pm.evaluate("test"), "backtests": []}
    print(f"\nvalid rank IC {report['valid']['rank_ic']:.4f} (ICIR {report['valid']['rank_icir']:.3f}); "
          f"test rank IC {report['test']['rank_ic']:.4f} (ICIR {report['test']['rank_icir']:.3f})")
    for k in a.topk:
        for h in a.hold:
            bt, tab = pm.backtest(topk=k, holding_period=h)
            report["backtests"].append({"topk": k, "hold": h, "table": tab.round(6).to_dict(orient="index"),
                                        "avg_turnover_per_rebalance": tab.attrs["avg_turnover_per_rebalance"],
                                        "total_cost": tab.attrs["total_cost"],
                                        "start": str(bt.index[0])[:10], "end": str(bt.index[-1])[:10]})
            plot_nav(bt, os.path.join(run_dir, f"nav_top{k}_hold{h}.png"),
                     f"{args.model}, top-{k}, rebalance every {h} days, test {str(bt.index[0])[:10]}"
                     f" to {str(bt.index[-1])[:10]}")
            print(f"\ntop-{k} / hold {h}:\n{tab[['ann_return', 'ann_vol', 'sharpe', 'max_drawdown']].round(4)}")
    report["runtime_sec"] = round(time.time() - t0, 1)
    try:
        import resource
        report["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    except ImportError:  # not available on Windows
        pass
    with open(os.path.join(run_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2, default=float)
    print(f"\nwrote {run_dir}/report.json ({report['runtime_sec']}s)")
    return report


if __name__ == "__main__":
    main()
