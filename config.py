"""Project-wide settings: data window, chronological split, feature names and trading costs."""
from __future__ import annotations

# ---------------------------------------------------------------- data (Qlib cn_data, see qlib_data.py)
MARKET = "csi300"          # point-in-time universe file under instruments/
BENCHMARK = "SH000300"     # CSI 300 index, used as the benchmark in the back-test
LOAD_START = "2011-01-01"  # first date loaded: one warm-up year for the rolling indicators

# Chronological split (inclusive). The last `prediction_len + 1` days of train and valid are
# purged so that no training label looks into the next period.
SPLITS = {
    "train": ("2012-01-01", "2016-12-31"),
    "valid": ("2017-01-01", "2017-12-31"),
    "test": ("2018-01-01", "2020-09-25"),
}

# ---------------------------------------------------------------- features
# All features on day t use data up to and including the close of day t only, and are scale-free
# so that they are comparable across stocks. They are standardised with mean/std estimated on the
# training period only.
TEMPORAL_FEATURE = [
    "ret_1d",          # close_t / close_{t-1} - 1
    "open_close",      # open_t / close_t - 1
    "high_close",      # high_t / close_t - 1
    "low_close",       # low_t / close_t - 1
    "log_vol_ratio",   # log(volume_t / mean(volume_{t-19..t}))
]
# The technical indicators of the original project (stockstats names), made relative to the close.
TECHNICAL_INDICATORS = [
    "macd",
    "boll_ub",
    "boll_lb",
    "rsi_30",
    "cci_30",
    "dx_30",
    "close_30_sma",
    "close_60_sma",
]
TECHICAL_INDICATORS = TECHNICAL_INDICATORS  # original (misspelt) name, kept for compatibility
FEATURE_CLIP = 5.0         # standardised features are clipped to +/- this many training std devs

# ---------------------------------------------------------------- trading
# Signals are formed after the close of day t and traded at the open of day t+1.
LIMIT_MOVE = 0.095         # |open_{t+1} / close_t - 1| >= this: treated as limit up/down, not tradable
OPEN_COST = 0.0005         # cost per unit of value bought (commission)
CLOSE_COST = 0.0015        # cost per unit of value sold (commission + 0.1% stamp duty)
