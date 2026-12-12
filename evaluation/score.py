"""How closely a generator's series match real data in shape: one loss, used to fit and compare.

loss = mean |quantile gap| over the shape features (features.py)
     + 0.5 * L1 gap of the dominant-period histogram,
real vs synthetic, with every real task weighted equally.
"""

from __future__ import annotations

import numpy as np

from .features import features, stationary

QS = np.linspace(0.05, 0.95, 19)
KEYS = ["acf1", "diff_acf1", "low_power", "high_power", "season_acf", "spec_entropy"]
ATOMS = [4, 7, 12, 24, 48, 52, 96, 144, 168, 288]  # the calendar periods present in fev
ECON_KEYS = KEYS + ["vol_cluster", "log_kurtosis"]
ECON_ATOMS = [4, 5, 7, 12, 52]  # quarterly, business-daily, daily, monthly, weekly
SEASON_ACF = 0.3  # weaker ACF peaks are indistinguishable from noise at these lengths
PERIOD_WEIGHT = 0.5  # the histogram's L1 gap runs ~2-3x the quantile gaps; this roughly balances them


def wquant(x, w):
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w.sum()
    return x[o][np.minimum(np.searchsorted(c, QS), len(x) - 1)]


def period_hist(fs, w, atoms=ATOMS):
    """Share of series whose dominant season is each calendar period (+-5%), another period, or none."""
    h = np.zeros(len(atoms) + 2)
    for f, wi in zip(fs, w):
        if f["season_acf"] <= SEASON_ACF:
            h[-1] += wi
            continue
        near = [i for i, a in enumerate(atoms) if abs(f["period"] - a) <= max(1, 0.05 * a)]
        h[near[0] if near else -2] += wi
    return h / h.sum()


class Target:
    """Feature quantiles and period histogram of real series, and the loss of synthetic features against them."""

    def __init__(self, data, weights, keys=KEYS, atoms=ATOMS):
        self.data, self.w, self.keys, self.atoms = data, np.asarray(weights, float), keys, atoms
        self.real = [features(d["y"]) for d in data]
        self.q = {k: wquant(np.array([f[k] for f in self.real]), self.w) for k in keys}
        self.hist = period_hist(self.real, self.w, atoms)

    def lengths(self, n, seed):
        """``n`` series lengths drawn task-balanced from the real data."""
        idx = np.random.default_rng(seed).choice(len(self.data), n, p=self.w / self.w.sum())
        return [len(self.data[i]["y"]) for i in idx]

    def loss(self, fs):
        """(total loss, feature part) of a list of synthetic feature dicts."""
        one = np.ones(len(fs))
        feat = np.mean([np.abs(wquant(np.array([f[k] for f in fs]), one) - self.q[k]).mean() for k in self.keys])
        return feat + PERIOD_WEIGHT * np.abs(period_hist(fs, one, self.atoms) - self.hist).sum(), feat

    def score(self, generator, n=1500, seeds=(11, 12, 13)):
        """Held-out loss (mean, sd over seeds) and medians of the first seed's synthetic features."""
        lengths = self.lengths(n, seed=5)
        runs = []
        for s in seeds:
            fs = [features(stationary(generator.generate(m, (s, i)))) for i, m in enumerate(lengths)]
            runs.append((self.loss(fs)[0], {k: float(np.median([f[k] for f in fs])) for k in self.keys}))
        losses = [r[0] for r in runs]
        return float(np.mean(losses)), float(np.std(losses)), runs[0][1]
