"""The three parts of a TSI series, each a function of the step t = 0, 1, 2, ...

Everything is defined per step, never relative to the series' length, so a model means
the same thing at every length and a short series is exactly the start of a longer one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

from .. import shocks

@dataclass(frozen=True)
class Flat:
    """No trend."""

    def check(self):
        pass

    def __call__(self, t):
        return np.zeros_like(t)

    def max_slope(self):
        return 0.0


@dataclass(frozen=True)
class Spline:
    """Continuous piecewise-linear from 0 at t = 0, with a knot at 0 and at each of ``times``:
    slopes[0] until times[0], slopes[i] from times[i-1] to times[i], and the last slope from the
    last knot on. One slope and no times is a straight line."""

    times: tuple[float, ...]
    slopes: tuple[float, ...]

    def check(self):
        _check_knots(self)

    def __call__(self, t):
        out = self.slopes[0] * t
        for time, before, after in zip(self.times, self.slopes, self.slopes[1:]):
            out = out + (after - before) * np.maximum(t - time, 0)
        return out

    def max_slope(self):
        return max(abs(s) for s in self.slopes)


@dataclass(frozen=True)
class RBFSpline:
    """The same spline smoothed by a Gaussian (RBF) kernel of sd ``width``, minus its value at 0.

    The slope eases from one knot's slope to the next over about +-2 width around each knot,
    instead of jumping: slope(t) = sum_i slopes[i] (Phi((t - times[i-1]) / width) - Phi((t -
    times[i]) / width)), with the knot at 0 counted as always passed. The weights are positive and
    sum to 1, so the slope never exceeds the largest knot slope, and the integral has a closed form
    (width * (z Phi(z) + phi(z)) per knot), so it is exact at any t and can't underflow.
    """

    times: tuple[float, ...]
    slopes: tuple[float, ...]
    width: float

    def check(self):
        _check_knots(self)
        if not self.width > 0:
            raise ValueError(f"{self}: width must be positive")

    def __call__(self, t):
        out = self.slopes[0] * t
        for time, before, after in zip(self.times, self.slopes, self.slopes[1:]):
            out = out + (after - before) * (_smooth_relu(t - time, self.width) - _smooth_relu(-time, self.width))
        return out

    def max_slope(self):
        return max(abs(s) for s in self.slopes)


TRENDS = (Flat, Spline, RBFSpline)


def _check_knots(trend):
    times = np.asarray(trend.times, dtype=float)
    if len(trend.slopes) != len(times) + 1 or (times.size and (times[0] <= 0 or np.any(np.diff(times) <= 0))):
        raise ValueError(f"{trend}: need one more slope than times, and times positive and increasing")


def _smooth_relu(x, width):
    """max(x, 0) convolved with a Gaussian of sd width: width * (z Phi(z) + phi(z)), z = x / width."""
    z = np.asarray(x, dtype=float) / width
    return width * (z * ndtr(z) + np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi))


@dataclass(frozen=True)
class Fourier:
    """One periodic component: sum over k = 1..K of cos[k-1] cos(2 pi k t / period) + sin[k-1]
    sin(2 pi k t / period). Zero mean over a cycle, and any periodic shape with K harmonics."""

    period: float
    cos: tuple[float, ...]
    sin: tuple[float, ...]

    def check(self):
        if not (self.period > 0 and len(self.cos) == len(self.sin) >= 1):
            raise ValueError(f"{self}: need period > 0 and as many sine as cosine coefficients, at least one")

    def __call__(self, t):
        a = 2 * np.pi * np.asarray(t, dtype=float) / self.period
        out = np.zeros_like(a)
        for k, (c, s) in enumerate(zip(self.cos, self.sin), start=1):
            out += c * np.cos(k * a) + s * np.sin(k * a)
        return out

    @property
    def amplitude(self):
        """sqrt(2) * its sd over a cycle, i.e. the amplitude of a sine with the same spread."""
        return float(np.sqrt(np.sum(np.square(self.cos)) + np.sum(np.square(self.sin))))


@dataclass(frozen=True)
class Irregular:
    """sd * x_t with x a unit-variance AR(1) (coefficient ar) of the shocks e_t = s_t z_t."""

    sd: float
    innovation: str = "normal"  # normal, t or laplace, each with unit variance
    t_df: float = 0.0
    volatility: shocks.Constant | shocks.ARCH | shocks.GARCH | shocks.GJR | shocks.TGARCH | shocks.StochVol = shocks.Constant()
    ar: float = 0.0

    def check(self):
        shocks.check_innovation(self.innovation, self.t_df)
        self.volatility.check(shocks.abs_moment(self.innovation, self.t_df))
        if not (self.sd >= 0 and -1 < self.ar < 1):
            raise ValueError(f"{self}: need sd >= 0 and |ar| < 1")

    def __call__(self, n, rng):
        e = shocks.shocks(rng, self.innovation, self.t_df, self.volatility, n)
        if self.ar:
            e = shocks.unit_ar1(e, self.ar)
        return self.sd * e

