"""Shape features shared by real and synthetic series, and a side-by-side report."""

import numpy as np


def acf(y, max_lag):
    y = y - y.mean()
    f = np.fft.rfft(y, 2 * len(y))
    r = np.fft.irfft(f * np.conj(f))[: max_lag + 1]
    return r / r[0]


def stationary(series):
    """A generated series in the form the real corpora are in: undo any integration its params
    record (MARModel.stationary), otherwise the values as they are."""
    undo = getattr(series.params, "stationary", None)
    return undo(series.values) if undo else series.values


def features(y):
    y = (y - y.mean()) / y.std()
    n = len(y)
    r = acf(y, n // 3)
    d = np.diff(y)
    p = np.abs(np.fft.rfft(y)) ** 2
    p = p[1:] / p[1:].sum()
    freq = np.arange(1, len(p) + 1) / n
    # Seasonality: highest local ACF maximum at lag >= 2 once the slow part is removed, so a
    # trend's slowly decaying ACF isn't read as a season. The 25-step moving average is a
    # compromise: it strips trends but also damps periods well above 25 (96, 168), so those
    # are undercounted, identically for real and synthetic series. Lags up to n/3 require
    # >= 3 cycles in the window before a period counts.
    detr = y - np.convolve(y, np.ones(25) / 25, mode="same") if n > 100 else y - y.mean()
    rs = acf(detr, n // 3)
    peaks = [k for k in range(2, len(rs) - 1) if rs[k] > rs[k - 1] and rs[k] >= rs[k + 1]]
    best = max(peaks, key=lambda k: rs[k]) if peaks else 0
    return dict(
        acf1=r[1],
        diff_acf1=acf(d, 1)[1],                          # -0.5 white noise .. +1 smooth
        low_power=p[freq < 4 / n].sum(),                  # trend/level: < 4 cycles per window
        high_power=p[freq > 0.25].sum(),                  # noise: periods < 4 steps
        season_acf=rs[best] if peaks else 0.0,
        period=best,
        spec_entropy=-(p * np.log(p + 1e-300)).sum() / np.log(len(p)),
        # Volatility clustering: mean ACF of the squared (standardised) series over lags 1-5;
        # ~0 for iid noise, 0.1-0.3 for financial returns. Five lags rather than one: steadier.
        vol_cluster=acf(y * y, 5)[1:].mean(),
        # Tail weight: log of the (non-excess) kurtosis; log 3 = 1.10 for a Gaussian. The log
        # keeps a single crash or COVID month from dominating the quantile gaps.
        log_kurtosis=np.log(np.mean(y**4)),
    )


def report(real, synth, real_weights=None):
    keys = [k for k in real[0] if k != "period"]
    w = np.ones(len(real)) if real_weights is None else np.asarray(real_weights)
    q = [0.1, 0.25, 0.5, 0.75, 0.9]

    def wq(x, w):
        o = np.argsort(x)
        c = np.cumsum(w[o]) / w.sum()
        return [x[o][np.searchsorted(c, qq)] for qq in q]

    print(f"{'feature':14s} {'':6s} " + " ".join(f"q{int(qq*100):<5d}" for qq in q))
    for k in keys:
        a = np.array([f[k] for f in real])
        b = np.array([f[k] for f in synth])
        print(f"{k:14s} real   " + " ".join(f"{v:6.2f}" for v in wq(a, w)))
        print(f"{'':14s} synth  " + " ".join(f"{v:6.2f}" for v in wq(b, np.ones(len(b)))))
