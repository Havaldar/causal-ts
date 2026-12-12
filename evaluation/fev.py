"""Training-split windows from every fev_bench task.

    python -m evaluation.fev   # downloads ~650 MB into evaluation/data, writes evaluation/fev_train.pkl

The training split is everything before a task's first evaluation window. ``load`` reads
the extracted windows back, optionally only the tasks a stationary GP can model.
"""

import collections
import json
import pickle
import subprocess
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).parent
DATA = HERE / "data"
HF = "https://huggingface.co/datasets/autogluon/fev_datasets/resolve/main/"
TASKS = "https://raw.githubusercontent.com/autogluon/fev/main/benchmarks/fev_bench/tasks.yaml"
MAX_SERIES = 40  # per task: tasks are weighted equally later, so more series only add cost
MAX_LEN = 1024   # last 1024 training points: the window lengths the generator is mostly used for
MIN_LEN = 64     # shorter series can't show a weekly cycle (7) several times, so features are noise
MAX_NAN = 0.1    # interpolate small gaps; a series missing more than 10% is dropped


def parquet_files(cfg, files):
    for rel in (cfg, cfg[::-1].replace("_", "/", 1)[::-1]):  # "m5_1D" lives in m5/1D/
        hits = [f for f in files if f.startswith(rel + "/")]
        if hits:
            return hits
    raise KeyError(cfg)


def download(rel):
    path = DATA / rel
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-sfL", "-o", str(path), HF + rel], check=True)
    return path


def training_windows(task, df, rng):
    targets = task.get("target", "target")
    targets = targets if isinstance(targets, list) else [targets]
    h, w = task["horizon"], task.get("num_windows", 1)
    cutoff = task.get("initial_cutoff", -h - (w - 1) * task.get("window_step_size", h))
    for _, row in df.iloc[rng.permutation(len(df))].iterrows():
        if isinstance(cutoff, int):
            end = len(row["timestamp"]) + cutoff if cutoff < 0 else cutoff
        else:
            end = int(np.searchsorted(pd.to_datetime(row["timestamp"]), pd.Timestamp(cutoff), side="right"))
        for col in targets:
            y = np.asarray(row[col], dtype=float)[:end][-MAX_LEN:]
            if len(y) < MIN_LEN or np.isnan(y).mean() > MAX_NAN:
                continue
            y = pd.Series(y).interpolate(limit_direction="both").to_numpy()
            if y.std() > 0:
                yield col, y


def load(modelable_only: bool = True):
    """(series dicts with "task", "season", "y"; per-series weights giving every task equal weight)."""
    from .screen import modelable

    data = pickle.load(open(HERE / "fev_train.pkl", "rb"))
    if modelable_only:
        keep, _ = modelable(data)
        data = [d for d in data if d["task"].split(":")[0] in keep]
    count = collections.Counter(d["task"].split(":")[0] for d in data)
    return data, np.array([1 / count[d["task"].split(":")[0]] for d in data])


if __name__ == "__main__":
    tasks = yaml.safe_load(urllib.request.urlopen(TASKS))["tasks"]
    tree = json.load(urllib.request.urlopen("https://huggingface.co/api/datasets/autogluon/fev_datasets/tree/main?recursive=1"))
    files = [x["path"] for x in tree if x["path"].endswith(".parquet")]
    rng, out = np.random.default_rng(0), []
    for task in tasks:
        cfg = task["dataset_config"]
        df = pd.concat(pd.read_parquet(download(f)) for f in parquet_files(cfg, files))
        windows = training_windows(task, df, rng)
        for _, (col, y) in zip(range(MAX_SERIES), windows):
            name = cfg if isinstance(task.get("target", "target"), str) else f"{cfg}:{col}"
            out.append(dict(task=name, season=task.get("seasonality", 1), y=y))
        print(f"{cfg:32s} {sum(d['task'].split(':')[0] == cfg for d in out):4d} series")
    pickle.dump(out, open(HERE / "fev_train.pkl", "wb"))
    print(len(out), "series total")
