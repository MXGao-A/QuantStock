<div align="center">

# QuantStock

**Cross-sectional stock selection on point-in-time CSI 300 data: LightGBM, XGBoost, LSTM, ALSTM, GRU and a Transformer, scored by rank IC and a costed top-k back-test**

[![tests](https://github.com/MXGao-A/QuantStock/actions/workflows/tests.yml/badge.svg)](https://github.com/MXGao-A/QuantStock/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![stack](https://img.shields.io/badge/stack-PyTorch%20%C2%B7%20LightGBM%20%C2%B7%20XGBoost%20%C2%B7%20pandas-4B8BBE)
![data](https://img.shields.io/badge/data-Qlib%20cn__data%20(daily)-8a8a8a)
[![license](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)

<img src="figures/test_nav.png" alt="Test-period growth of 1 for the six models (net of costs), the CSI 300 index and an equal-weight portfolio of CSI 300 members" width="100%">

</div>

Each trading day, every model scores the stocks that are in the CSI 300 on that day, using only
information available at that day's close. The highest-scored `k` stocks are bought at the next open,
held for `h` days, and the portfolio is compared with the CSI 300 index after commissions and stamp duty.
The models are trained on 2012–2016, early-stopped on 2017, and evaluated once on 2018-01 to 2020-09.

> [!NOTE]
> **History.** The first version (April 2025) was written under my older GitHub account
> [`trader-jackson`](https://github.com/trader-jackson); the model architectures in `models/`, the
> pairwise ranking loss and the top-k / holding-period back-test idea draw on
> [FinTSB](https://github.com/ZhangXFeng/FinTSB) and [StockFormer](https://github.com/gyCSR/StockFormer).
> The November 2026 revision replaced the data pipeline with a direct reader of the public Qlib China A-share
> dataset, fixed the correctness bugs listed under [Bugs fixed](#bugs-fixed), added a cost-aware back-test,
> baselines, tests and CI, and produced every result below.

## At a glance

RESULTS_AT_A_GLANCE

## Contents

- [Quick start](#quick-start)
- [Data and timing](#data-and-timing)
- [Results](#results)
- [What was changed](#what-was-changed)
- [Bugs fixed](#bugs-fixed)
- [Repository layout](#repository-layout)
- [Status and limitations](#status-and-limitations)
- [Credits and licence](#credits-and-licence)

## Quick start

```bash
git clone https://github.com/MXGao-A/QuantStock.git && cd QuantStock
pip install -r requirements.txt          # CPU torch is enough

python -m pytest -q                      # 23 tests, about 1 minute, no data needed
python train.py --config model_config/lstm_config.json --data synthetic --epochs 1   # offline smoke run
```

The synthetic market (`qlib_data.synthetic_panel`) only exercises the pipeline end to end; numbers
produced on it say nothing about real markets.

For real results, download the Qlib dataset (about 200 MB, unpacked to `~/.qlib/qlib_data/cn_data`) and run:

```bash
python qlib_data.py --download           # or point --qlib-root at an existing copy
python train.py --config model_config/lgbm_config.json --data qlib --topk 30 --hold 5   # ~30 s
./run_all.sh                             # all six models + baselines + table + figure, ~15-20 min on 2 cores
```

Each run writes `results/<project>_<model>/report.json` (config, split dates, rank IC, back-test tables),
daily back-test CSVs, a NAV plot and the training log. Every run in this README peaked below 0.9 GB of RAM.

## Data and timing

**Dataset.** The public Qlib China A-share daily dataset (the copy Microsoft Qlib / RD-Agent use; mirror
`https://github.com/SunsetWolf/qlib_dataset/releases/download/v0/qlib_data_cn_1d_latest.zip`), 1999-11 to
2020-09-25, about 3,875 stocks, split/dividend-adjusted OHLCV. `qlib_data.py` reads the `.day.bin` files
directly with NumPy (about 40 lines); the `qlib` package is not needed. The dataset is not committed.

**Universe.** `instruments/csi300.txt` lists every membership spell with entry and exit dates. All 597
stocks that were CSI 300 members at any time between 2012 and 2020 are loaded, and on each day only the
stocks that were members *on that day* can be scored, bought, or count in the equal-weight reference, so
there is no survivorship bias from using today's constituents.

**Split** (chronological, `config.SPLITS`): train 2012-01-04 to 2016-12-22, validation 2017-01-03 to
2017-12-21, test 2018-01-02 to 2020-09-23. The last `h + 1` days of train and validation are purged so that
no label reaches into the next period. Feature standardisation uses training-period statistics only.

**Timing.**

| | |
|---|---|
| Features for day t | 13 scale-free features from prices up to the close of day t (1-day return, open/high/low relative to close, volume relative to its 20-day mean, MACD, Bollinger bands, RSI-30, CCI-30, DX-30, 30/60-day SMA relative to close); window of `seq_len` days |
| Decision | after the close of day t |
| Execution | open of day t+1; a stock that is suspended or opens ±9.5% from the previous close (limit move) cannot be traded that day, and a held one stays in the book |
| Label | `open[t+1+h] / open[t+1] − 1`, h = 5, cross-sectionally z-scored for training |
| Back-test | equal weight in the top `k`, rebalanced every `h` days, weights drift in between; daily returns open-to-open |
| Costs | 0.05% of value bought, 0.15% of value sold (commission plus 0.1% stamp duty) |
| Benchmark | CSI 300 index `SH000300` (open-to-open), plus an equal-weight portfolio of the day's CSI 300 members |

## Results

RESULTS_SECTION

## What was changed

- **Data**: the bundled DOW30 / NASDAQ100 / SSE50 CSVs (about 530k lines, pre-split, fixed ticker
  lists) and the yfinance downloader were removed and replaced with `qlib_data.py`, a direct reader of the
  Qlib dataset with point-in-time index membership, plus a synthetic market for tests.
- **Features**: the original inputs were raw price and volume levels and raw indicator levels, standardised
  across all stocks together, so a ¥100 stock and a ¥5 stock looked different for no economic reason.
  They are now ratios and returns (same indicators, made relative to the close).
- **Pipeline**: one base class (`pm/PM.py`) with a masked loss, training loop, best-epoch restore, scoring
  and the back-test; the five per-model copies of the training and back-test loops were removed. The
  GRU draft was ported (`pm/PM_gru.py`). `train.py` runs any model from its JSON config; `baselines.py`
  and `summarize_results.py` produce the comparison table and figure.
- **Back-test** (`utils/backtest.py`): next-open execution, untradable days, weight drift, turnover,
  costs, the index benchmark and an equal-weight reference.
- **Housekeeping**: removed tracked `__pycache__` files, ten 17 MB checkpoints, logs and the notebook;
  added `requirements.txt`, `.gitignore`, tests and a GitHub Actions workflow (replacing the unused
  PyPI-publishing template workflow; the project has no package metadata).

## Bugs fixed

Bugs in the April 2025 version, each with a regression test in `tests/` where practical:

1. **Same-bar look-ahead.** The label was `close[t+h] / close[t] − 1` with features that include
   `close[t]`, and the back-test earned that return as if bought at the same close the signal was computed
   from. Now: decide after the close, trade at the next open, open-to-open label (`test_label_is_next_open_to_open`).
2. **Labels leaked across the split.** Labels were computed on train+valid+test concatenated, so the last
   `h` training labels used validation-period prices. Now purged (`test_split_is_chronological_and_purged`).
3. **Scaler fitted on the full sample.** `StandardScaler.fit_transform` ran on train, validation and test
   together. Now fitted on the training period only (`test_scaler_fitted_on_training_period_only`).
4. **Back-test compounded the h-day forward return every day.** With `prediction_len = 5` each day's
   "daily" return was a 5-day return, overlapping with the next four days, which inflates returns roughly
   five-fold. Now one-day returns are compounded (`test_backtest_compounds_one_day_returns_and_charges_costs`).
5. **The "market" benchmark was not a market.** It was the mean of the same 5-day labels over the fixed
   ticker list. Now the CSI 300 index plus an equal-weight member portfolio, both one-day open-to-open.
6. **No transaction costs and no turnover accounting.** Added.
7. **Survivorship bias.** A fixed list of current index constituents was used for the whole history, and
   the code reshaped the long table into `[days, stocks]` assuming every stock traded every day. Now
   point-in-time membership with explicit masks (`test_universe_mask_is_point_in_time`).
8. **Rank IC was not a rank correlation.** It correlated `argsort` outputs (positions of the sorted
   elements), not ranks. Now Spearman (`test_rank_ic_is_spearman`).
9. **Sortino ratio** used the standard deviation of the negative returns instead of the downside
   deviation (`test_performance_definitions`).
10. **The test DataLoader used `drop_last=True`**, silently dropping the last days of the test set
    (`test_test_loader_keeps_every_day`).
11. **Training metrics accumulated across epochs** (the meters were created once before the loop), and
    test-set metrics were computed every epoch during training. Now fresh meters per epoch, and the test
    set is touched once, after model selection on the validation set.
12. **Crashes**: the LSTM configs set `input_size = 5` while the data had 13 features; the XGBoost wrapper
    called `.get` on a `SimpleNamespace`; both tree wrappers passed `fit` arguments removed in
    xgboost ≥ 2 / lightgbm ≥ 4, and the LightGBM wrapper ignored most of its config; `utils/tools.py`
    imported `shortuuid` (not a dependency) at module level; `np.Inf` no longer exists in NumPy 2;
    the GRU / GCN / diffusion modules imported `from PM import PM`, which fails.

Found while reviewing the interrupted rewrite (November 2026):

13. **Equal-weight reference dropped returns across data gaps.** The Qlib copy has no stock prices on
    2019-04-29 and 2019-04-30. Returns across the gap are booked on that day, but the equal-weight
    reference averaged only stocks with a score that day (none), so it silently skipped the move. It
    now averages over index members (`test_equal_weight_reference_keeps_returns_across_data_gaps`).
    Found because random stock picks lagged the equal-weight reference by about 3% a year, far more
    than chance; after the fix the gap is within noise (+1.0 ± 0.6% at daily rebalancing, −0.8 ± 0.5%
    at 5-day rebalancing, 40 seeds each).

## Repository layout

```
├── qlib_data.py            direct reader for the Qlib bin format, downloader, synthetic market
├── config.py               universe, benchmark, split dates, feature names, costs
├── stock_data_handle.py    features, labels, masks, chronological split, torch Dataset
├── train.py                train one model, evaluate rank IC, back-test, write report.json + plots
├── baselines.py            random and 5-day-reversal portfolios through the same back-test
├── summarize_results.py    table and figure from report.json files
├── run_all.sh              reproduces every number in this README
├── pm/                     prediction models: PM.py base class; LSTM/ALSTM, GRU, Transformer, LightGBM, XGBoost
├── models/                 architectures; GAT, GCN, TCN, Mamba, diffusion are not wired in
├── model_config/           one JSON config per model
├── utils/                  losses and metrics, back-test, misc
├── experimental/           GCN and diffusion drafts, not ported (see its README)
├── reports/                report.json of each run below, baselines.txt
├── figures/                test_nav.png
└── tests/                  pytest suite (synthetic data only)
```

## Status and limitations

STATUS_SECTION

## Credits and licence

- Architectures and the ranking loss build on [FinTSB](https://github.com/ZhangXFeng/FinTSB) and
  [StockFormer](https://github.com/gyCSR/StockFormer); the ALSTM attention follows
  [Adv-ALSTM](https://github.com/fulifeng/Adv-ALSTM).
- Data: the Qlib China A-share daily dataset from [Microsoft Qlib](https://github.com/microsoft/qlib),
  via the [SunsetWolf/qlib_dataset](https://github.com/SunsetWolf/qlib_dataset) mirror. Not redistributed here.
- Licence: [MIT](LICENSE), © Mingxian Gao.
