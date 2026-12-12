"""Which fev tasks a stationary Gaussian process (KernelSynth) can plausibly model.

A task is kept when its median series is
  - not zero-inflated / intermittent: < 10% of points sit at the minimum,
  - not spiky: excess kurtosis < 3,
  - not a near-deterministic trend or cumulative count: |corr(y, t)| < 0.6.

The limits are set against what KernelSynth itself produces (2000 draws, lengths
128-1024): its 99th percentiles are 0.01 at the minimum and kurtosis 0.83, so a task
past either limit is outside what a Gaussian process can make. |corr(y, t)| passes 0.6
in ~4% of single synthetic series by chance, so the test is on the task's *median*
series, where passing it means a systematic trend rather than an unlucky draw.
"""

import collections

import numpy as np
from scipy.stats import kurtosis

LIMITS = {"at_min": 0.10, "kurtosis": 3.0, "trend_corr": 0.6}


def screen(y):
    return {
        "at_min": np.mean(y <= y.min() + 1e-9 * (y.max() - y.min())),
        "kurtosis": kurtosis(y),
        "trend_corr": abs(np.corrcoef(np.arange(len(y)), y)[0, 1]),
    }


def modelable(data):
    """data: list of dicts with "task" and "y" -> (kept task names, per-task median stats)."""
    by = collections.defaultdict(list)
    for d in data:
        by[d["task"].split(":")[0]].append(screen(d["y"]))
    stats = {t: {k: float(np.median([s[k] for s in ss])) for k in LIMITS} for t, ss in by.items()}
    keep = {t for t, s in stats.items() if all(s[k] < LIMITS[k] for k in LIMITS)}
    return keep, stats


if __name__ == "__main__":
    from .fev import load

    keep, stats = modelable(load(modelable_only=False)[0])
    for t in sorted(stats):
        s = stats[t]
        why = [k for k in LIMITS if s[k] >= LIMITS[k]]
        print(f"{'keep' if t in keep else 'drop':4s} {t:26s} " + " ".join(f"{k}={s[k]:5.2f}" for k in LIMITS) + (f"  <- {', '.join(why)}" if why else ""))
    print(f"{len(keep)} of {len(stats)} tasks kept")
