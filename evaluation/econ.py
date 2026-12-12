"""Stationary economic and financial series: FRED-MD/QD, M4 Finance and Macro, FRED daily markets.

    python -m evaluation.econ   # downloads ~150 MB into evaluation/data/econ, writes evaluation/econ_train.pkl

Every series is made stationary the way economists do before modelling it:
  - FRED-MD / FRED-QD: each column's official transform code (McCracken & Ng 2016, 2020);
  - M4 (Finance, Macro; monthly, quarterly, weekly, daily): log-differences (differences if
    a series has non-positive values); yearly is skipped (as few as 13 points);
  - FRED daily markets: log returns of prices, indices and exchange rates; differences of
    interest rates and spreads, which can be zero or negative.

Sources are weighted equally, then tasks within a source, then series within a task, so
M4's size does not swamp the macro panels or the markets.
"""

import collections
import io
import pickle
import subprocess
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
DATA = HERE / "data" / "econ"
FRED_MD = "https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md/{}/current.csv"
M4 = "https://huggingface.co/datasets/autogluon/chronos_datasets/resolve/main/m4_{0}/train-00000-of-00001.parquet"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
MAX_LEN = 1024     # the longest window kept: the lengths the generators are mostly used for
MIN_LEN = 64       # shorter series can't show a yearly cycle of monthly data more than a few times
MAX_SERIES = 60    # per task; tasks are weighted equally, so more series only add cost
MAX_WINDOWS = 4    # non-overlapping windows from one long daily series (decades of data)

# FRED daily markets: id -> "return" (log return) or "diff" (rates and spreads).
FRED_DAILY = {
    **{i: "return" for i in ["SP500", "NASDAQCOM", "DJIA", "VIXCLS", "DCOILWTICO", "DCOILBRENTEU", "DHHNGSP",
                             "DEXUSEU", "DEXJPUS", "DEXUSUK", "DEXCAUS", "DEXCHUS", "DEXSZUS", "DEXKOUS",
                             "DEXMXUS", "DEXBZUS", "DEXINUS", "DEXUSAL", "DEXSDUS", "DEXNOUS", "DTWEXBGS"]},
    **{i: "diff" for i in ["DGS3MO", "DGS1", "DGS2", "DGS5", "DGS10", "DGS30", "DFF", "T10Y2Y", "T10Y3M",
                           "DAAA", "DBAA", "BAMLH0A0HYM2", "BAMLC0A0CM", "T5YIE", "T10YIE"]},
}


def fetch(url, name) -> Path:
    path = DATA / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-sfL", "-o", str(path), url], check=True)
    return path


def tcode(x: pd.Series, code: int) -> pd.Series:
    """McCracken & Ng's transforms: 1 level, 2 diff, 3 diff^2, 4 log, 5 diff log, 6 diff^2 log, 7 diff of growth."""
    log = np.log(x.where(x > 0))
    return {1: x, 2: x.diff(), 3: x.diff().diff(), 4: log, 5: log.diff(), 6: log.diff().diff(),
            7: (x / x.shift() - 1).diff()}[code]


def clean(y) -> np.ndarray | None:
    """Drop leading/trailing gaps, fill short inner ones, keep the last MAX_LEN points."""
    y = pd.Series(np.asarray(y, float)).replace([np.inf, -np.inf], np.nan)
    y = y.loc[y.first_valid_index(): y.last_valid_index()] if y.notna().any() else y.iloc[:0]
    if len(y) < MIN_LEN or y.isna().mean() > 0.1:
        return None
    y = y.interpolate().to_numpy()[-MAX_LEN:]
    return y if y.std() > 0 else None


def log_diff(y) -> np.ndarray:
    y = np.asarray(y, float)
    return np.diff(np.log(y)) if np.all(y[np.isfinite(y)] > 0) else np.diff(y)


def fred_panels():
    for freq in ("monthly", "quarterly"):
        df = pd.read_csv(fetch(FRED_MD.format(freq), f"fred_{freq}.csv"))
        codes = df.iloc[df.index[df.iloc[:, 0].astype(str).str.lower().str.startswith("transform")][0]]
        body = df[~df.iloc[:, 0].astype(str).str.contains("transform|factors", case=False)]
        for col in body.columns[1:]:
            y = clean(tcode(pd.to_numeric(body[col], errors="coerce").reset_index(drop=True), int(codes[col])))
            if y is not None:
                yield "fred_panels", f"fred_{freq}", y


def m4(rng):
    for freq in ("monthly", "quarterly", "weekly", "daily"):
        df = pd.read_parquet(fetch(M4.format(freq), f"m4_{freq}.parquet"))
        for cat in ("Finance", "Macro"):
            rows = df[df["category"] == cat]
            kept = 0
            for i in rng.permutation(len(rows)):
                y = clean(log_diff(rows.iloc[i]["target"]))
                if y is not None:
                    yield "m4", f"m4_{freq}_{cat.lower()}", y
                    kept += 1
                if kept == MAX_SERIES:
                    break


def fred_daily():
    for sid, kind in FRED_DAILY.items():
        df = pd.read_csv(fetch(FRED.format(sid), f"fred_daily/{sid}.csv"), na_values=".")
        x = pd.to_numeric(df.iloc[:, 1], errors="coerce").dropna().to_numpy()
        y = log_diff(x) if kind == "return" else np.diff(x)
        for w in range(MAX_WINDOWS):  # newest window first
            window = clean(y[max(0, len(y) - (w + 1) * MAX_LEN): len(y) - w * MAX_LEN])
            if window is not None and len(window) >= MIN_LEN:
                yield "fred_daily", f"fred_daily_{kind}", window


def load():
    """(series dicts with "source", "task", "y"; per-series weights: sources equal, tasks equal within a source)."""
    data = pickle.load(open(HERE / "econ_train.pkl", "rb"))
    tasks = collections.Counter(d["task"] for d in data)
    per_source = collections.Counter(d["source"] for d in {(d["source"], d["task"]): d for d in data}.values())
    n_sources = len(per_source)
    return data, np.array([1 / (n_sources * per_source[d["source"]] * tasks[d["task"]]) for d in data])


if __name__ == "__main__":
    rng, out = np.random.default_rng(0), []
    for gen in (fred_panels(), m4(rng), fred_daily()):
        for source, task, y in gen:
            out.append(dict(source=source, task=task, y=y))
    pickle.dump(out, open(HERE / "econ_train.pkl", "wb"))
    for task, n in sorted(collections.Counter(d["task"] for d in out).items()):
        print(f"{task:28s} {n:4d} series, median length {int(np.median([len(d['y']) for d in out if d['task'] == task]))}")
    print(len(out), "series")
