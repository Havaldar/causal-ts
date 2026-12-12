"""How the regime is chosen at each step.

  Independent  a fresh draw every step with the components' weights (Wong & Li 2000)
  Segments     the series is cut into contiguous segments, each with its own mixing weights
  Softmax      weights depend on the recent values: softmax(log w + V z), z the last q values
               standardised with the mixture's exact mean and sd, V fixed for the series
               (a logistic mixture AR, Wong & Li 2001), so regimes persist and can be inferred
               from the data

Segments are drawn one at a time from their own stream, so a longer series only adds
segments after the end of a shorter one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ar import variance_ratio


@dataclass(frozen=True)
class Independent:
    """A fresh regime draw at every step, with the components' weights."""

    def regimes(self, weights, coefs, u, rng):
        return np.searchsorted(np.cumsum(weights), u, side="right")


@dataclass(frozen=True)
class Segments:
    """Contiguous segments, lengths 1 + Geometric(1 / mean_length); each segment draws its own
    mixing weights from Dirichlet(concentration) (small: one regime dominates each segment).
    A segment whose mix is not second-order stationary falls back to its dominant component."""

    mean_length: float
    concentration: float

    def regimes(self, weights, coefs, u, rng):
        n, k, out, start = len(u), len(weights), np.empty(len(u), int), 0
        while start < n:
            length = int(rng.geometric(1 / self.mean_length))
            w = rng.dirichlet(np.full(k, self.concentration))
            if k > 1 and not np.isfinite(variance_ratio(w, coefs)):
                w = np.eye(k)[np.argmax(w)]
            end = min(n, start + length)
            out[start:end] = np.searchsorted(np.cumsum(w), u[start:end] * w.sum(), side="right")
            start = end
        return np.minimum(out, k - 1)


@dataclass(frozen=True)
class Softmax:
    """Regime probabilities softmax(log w_k + sum_j coefs[k][j] z_{t-1-j}), z standardised lags."""

    coefs: tuple[tuple[float, ...], ...]  # one row per component, one column per lag


TYPES = (Independent, Segments, Softmax)


def sample(rng, pr, k: int):
    from .volatility import pick

    kind = "independent" if k == 1 else pick(rng, pr["mixing"])
    if kind == "segments":
        return Segments(float(np.exp(rng.uniform(*np.log(pr["segment_length"])))),
                        float(np.exp(rng.uniform(*np.log(pr["segment_concentration"])))))
    if kind == "softmax":
        q = int(rng.integers(1, pr["softmax_lags"] + 1))
        scale = np.exp(rng.uniform(*np.log(pr["softmax_scale"])))
        return Softmax(tuple(tuple(float(v) for v in row) for row in rng.normal(0, scale, (k, q))))
    return Independent()
