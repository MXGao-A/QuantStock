"""Direct reader for the public Qlib China A-share daily dataset (no ``qlib`` package needed).

The dataset is the archive Microsoft Qlib / RD-Agent download with
``python -m qlib.run.get_data qlib_data --region cn`` (mirror: ``DATA_URL`` below). Layout:

    calendars/day.txt                   one trading date per line
    instruments/csi300.txt              CODE <tab> first_date <tab> last_date (one row per membership spell)
    features/<code>/<field>.day.bin     little-endian float32; element 0 is the calendar index of the
                                        first value, the rest are daily values from that date on

Prices and volume are split/dividend adjusted (``factor`` = adjusted / raw price). Coverage of the
copy used here: 1999-11 to 2020-09-25.

Usage:
    python qlib_data.py --download            # fetch and unpack (~200 MB) to ~/.qlib/qlib_data/cn_data
    python qlib_data.py --info                # print what is on disk
"""
from __future__ import annotations

import argparse
import io
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA_URL = "https://github.com/SunsetWolf/qlib_dataset/releases/download/v0/qlib_data_cn_1d_latest.zip"
DEFAULT_DIR = Path("~/.qlib/qlib_data/cn_data").expanduser()
PRICE_FIELDS = ("open", "high", "low", "close", "volume")


@dataclass
class Panel:
    """Wide daily data: every DataFrame is indexed by date with one column per stock."""

    fields: dict            # name -> DataFrame (open, high, low, close, volume)
    universe: pd.DataFrame  # bool, True while the stock is an index member (point in time)
    benchmark: pd.DataFrame  # benchmark index, columns open/close

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.fields["close"].index

    @property
    def codes(self) -> list:
        return list(self.fields["close"].columns)


def download(target: Path = DEFAULT_DIR, url: str = DATA_URL) -> Path:
    """Download and unpack the dataset if ``target`` does not already hold it."""
    target = Path(target).expanduser()
    if (target / "calendars" / "day.txt").exists():
        print(f"dataset already present at {target}")
        return target
    target.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url} (about 200 MB) ...")
    with urllib.request.urlopen(url) as r:
        blob = r.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        z.extractall(target)
    # some copies of the archive wrap everything in one extra folder
    if not (target / "calendars").exists():
        inner = [p for p in target.iterdir() if (p / "calendars").exists()]
        if inner:
            for p in inner[0].iterdir():
                p.rename(target / p.name)
    return target


def read_bin(path: Path, n_days: int) -> np.ndarray:
    """Read one ``<field>.day.bin`` file onto the full calendar (NaN where there is no value)."""
    out = np.full(n_days, np.nan, dtype=np.float32)
    path = Path(path)
    if path.exists():
        raw = np.fromfile(path, dtype="<f4")
        if len(raw) > 1:
            start = int(raw[0])
            vals = raw[1:1 + max(n_days - start, 0)]
            out[start:start + len(vals)] = vals
    return out


def read_calendar(root: Path) -> pd.DatetimeIndex:
    days = pd.read_csv(Path(root) / "calendars" / "day.txt", header=None)[0]
    return pd.DatetimeIndex(pd.to_datetime(days), name="date")


def read_instruments(root: Path, market: str) -> pd.DataFrame:
    return pd.read_csv(Path(root) / "instruments" / f"{market}.txt", sep="\t", header=None,
                       names=["code", "start", "end"], parse_dates=["start", "end"])


def load_panel(root: Path = DEFAULT_DIR, market: str = "csi300", benchmark: str = "SH000300",
               start: str = "2011-01-01", end: str | None = None, members_from: str | None = None,
               max_stocks: int | None = None) -> Panel:
    """Load every stock that was a member of ``market`` at some point in [members_from, end].

    ``start`` is the first date loaded (include a warm-up year before the training period so that
    rolling indicators are defined). ``universe`` marks the days on which each stock was actually in
    the index, so selecting from it is free of survivorship bias. ``max_stocks`` keeps a random
    (seeded) subset of codes to bound memory for smoke tests; leave it None for real runs.
    """
    root = Path(root).expanduser()
    if not (root / "calendars" / "day.txt").exists():
        raise FileNotFoundError(f"Qlib data not found at {root}; run `python qlib_data.py --download`")
    cal = read_calendar(root)
    keep = (cal >= pd.Timestamp(start)) & ((cal <= pd.Timestamp(end)) if end else np.ones(len(cal), bool))
    keep = np.asarray(keep)
    dates = cal[keep]
    inst = read_instruments(root, market)
    lo = pd.Timestamp(members_from or start)
    hi = dates[-1]
    inst = inst[(inst["end"] >= lo) & (inst["start"] <= hi)]
    codes = sorted(inst["code"].unique())
    if max_stocks is not None and len(codes) > max_stocks:
        rng = np.random.default_rng(0)
        codes = sorted(rng.choice(codes, size=max_stocks, replace=False).tolist())
        inst = inst[inst["code"].isin(codes)]

    fields = {}
    for f in PRICE_FIELDS:
        cols = [read_bin(root / "features" / c.lower() / f"{f}.day.bin", len(cal))[keep] for c in codes]
        fields[f] = pd.DataFrame(np.column_stack(cols), index=dates, columns=codes)

    universe = pd.DataFrame(False, index=dates, columns=codes)
    for code, s, e in inst.itertuples(index=False):
        universe.loc[s:e, code] = True

    bdir = root / "features" / benchmark.lower()
    bench = pd.DataFrame({f: read_bin(bdir / f"{f}.day.bin", len(cal))[keep] for f in ("open", "close")},
                         index=dates).astype(float)
    return Panel(fields, universe, bench)


def synthetic_panel(n_days: int = 700, n_stocks: int = 40, seed: int = 0, signal: float = 0.3) -> Panel:
    """Small random market for tests and the offline demo.

    Next-day returns load weakly on a hidden persistent stock characteristic that is also visible in
    past returns, so a model has something learnable. Numbers produced on it say nothing about
    real markets.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2012-01-02", periods=n_days)
    codes = [f"SZ{i:06d}" for i in range(n_stocks)]
    alpha = rng.normal(0, 1, n_stocks) * 0.001 * signal
    vol = rng.uniform(0.012, 0.03, n_stocks)
    mkt = rng.normal(0.0003, 0.01, n_days)
    ret = mkt[:, None] + alpha[None, :] + rng.normal(0, 1, (n_days, n_stocks)) * vol
    close = 10 * np.exp(np.cumsum(ret, axis=0)) * rng.uniform(0.5, 2.0, n_stocks)
    open_ = np.vstack([close[:1], close[:-1]]) * np.exp(rng.normal(0, 0.003, close.shape))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.005, close.shape)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.005, close.shape)))
    volume = np.exp(rng.normal(14, 0.4, close.shape))
    mk = lambda a: pd.DataFrame(a.astype(np.float32), index=dates, columns=codes)
    fields = {"open": mk(open_), "high": mk(high), "low": mk(low), "close": mk(close), "volume": mk(volume)}
    universe = pd.DataFrame(True, index=dates, columns=codes)
    universe.iloc[: n_days // 3, : max(n_stocks // 10, 1)] = False   # a few stocks join the index later
    idx = 1000 * np.exp(np.cumsum(ret.mean(axis=1)))
    bench = pd.DataFrame({"open": np.r_[idx[0], idx[:-1]], "close": idx}, index=dates)
    return Panel(fields, universe, bench)


def _info(root: Path) -> None:
    cal = read_calendar(root)
    print(f"root: {root}\ncalendar: {cal[0].date()} .. {cal[-1].date()} ({len(cal)} days)")
    for m in ("csi100", "csi300", "csi500", "all"):
        p = root / "instruments" / f"{m}.txt"
        if p.exists():
            print(f"{m}: {read_instruments(root, m)['code'].nunique()} codes")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--info", action="store_true")
    ap.add_argument("--root", default=str(DEFAULT_DIR))
    a = ap.parse_args()
    if a.download:
        download(Path(a.root))
    if a.info or not a.download:
        _info(Path(a.root).expanduser())
