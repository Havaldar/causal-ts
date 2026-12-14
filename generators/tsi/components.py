"""The three parts of a TSI series, each a function of the step t = 0, 1, 2, ...

Everything is defined per step, never relative to the series' length, so a model means
the same thing at every length and a short series is exactly the start of a longer one.
"""

from __future__ import annotations

from dataclasses import dataclass

import math

import numpy as np
from numba import njit

from .. import rand, shocks

@dataclass(frozen=True)
class Flat:
    """No trend."""

    def check(self):
        pass

    def __call__(self, t):
        return np.zeros_like(t)

    def max_slope(self):
        return 0.0


# Knot slopes are N(0, slope_sd^2) cut at +-SLOPE_CLIP sd, so a trend's steepest slope is known.
SLOPE_CLIP = 4.0
# The RBF version only adds the smoothing of knots within this many widths of t (the rest is
# below 1e-9 of a knot's slope change times the width).
RBF_REACH = 6.0


@dataclass(frozen=True)
class Spline:
    """Continuous piecewise-linear from 0 at t = 0, with knots that keep coming for as long as the
    series runs: one at t = 0, then gaps of gap_mean * U(1 - gap_spread, 1 + gap_spread) steps.
    Each knot has an independent slope N(0, slope_sd^2) (cut at +-4 sd) that holds until the next.

    The knots are drawn in order from ``seed`` (gaps and slopes from two streams of it), so they
    are part of the model, not of the series' length: a short series is exactly the start of a
    longer one."""

    gap_mean: float
    slope_sd: float
    seed: int
    gap_spread: float = 0.5

    def check(self):
        _check_knots(self)

    def knots(self, t_max: float, margin: float = 0.0):
        """(times, slopes) of every knot up to past t_max + margin, times[0] = 0."""
        return _knots(self.gap_mean, self.gap_spread, self.seed, float(t_max) + margin, self.slope_sd)

    def __call__(self, t):
        t = np.asarray(t, dtype=float)
        if t.size == 0:
            return np.zeros_like(t)
        return _spline(t, *self.knots(t.max()))

    def max_slope(self):
        return SLOPE_CLIP * self.slope_sd


@dataclass(frozen=True)
class RBFSpline:
    """The same spline smoothed by a Gaussian (RBF) kernel of sd ``width``, minus its value at 0.

    The slope eases from one knot's slope to the next over about +-2 width around each knot,
    instead of jumping: it is a weighted mix of nearby knot slopes with positive weights that sum
    to 1, so it never exceeds the steepest. Each knot's smoothing has a closed form (width * (z
    Phi(z) + phi(z)) in place of max(t - knot, 0)), so it is exact at any t and can't underflow."""

    gap_mean: float
    slope_sd: float
    width: float
    seed: int
    gap_spread: float = 0.5

    def check(self):
        _check_knots(self)
        if not self.width > 0:
            raise ValueError(f"{self}: width must be positive")

    def knots(self, t_max: float, margin: float | None = None):
        reach = RBF_REACH * self.width
        return _knots(self.gap_mean, self.gap_spread, self.seed, float(t_max) + (reach if margin is None else margin),
                      self.slope_sd)

    def __call__(self, t):
        t = np.asarray(t, dtype=float)
        if t.size == 0:
            return np.zeros_like(t)
        order = np.argsort(t, kind="stable")
        out = np.empty_like(t)
        out[order] = _rbf(t[order], *self.knots(max(t.max(), 0.0)), self.width)
        return out

    def max_slope(self):
        return SLOPE_CLIP * self.slope_sd


TRENDS = (Flat, Spline, RBFSpline)


def _check_knots(trend):
    if not (trend.gap_mean > 0 and trend.slope_sd >= 0 and 0 <= trend.gap_spread < 1):
        raise ValueError(f"{trend}: need gap_mean > 0, slope_sd >= 0 and 0 <= gap_spread < 1")


def _knots(gap_mean, spread, seed, t_end, slope_sd):
    """Knot times from 0 until past t_end, and their slopes."""
    return _draw_knots(float(gap_mean), float(spread), np.uint64(seed), float(t_end), float(slope_sd))


@njit(cache=True)
def _draw_knots(gap_mean, spread, key, t_end, slope_sd):
    gaps, normals = rand.stream(key, 1), rand.stream(key, 2)
    times = np.zeros(int(t_end / (gap_mean * (1 - spread))) + 3)  # gaps are at least gap_mean (1 - spread)
    k = 1
    while times[k - 1] <= t_end:
        times[k] = times[k - 1] + gap_mean * (1 - spread + 2 * spread * rand.uniform(gaps))
        k += 1
    slopes = np.empty(k)
    for i in range(k):
        slopes[i] = slope_sd * min(max(rand.normal(normals), -SLOPE_CLIP), SLOPE_CLIP)
    return times[:k], slopes


@njit(cache=True)
def _spline(t, times, slopes):
    """The piecewise-linear function through 0 at t = 0 with slopes[i] from times[i] on."""
    values = np.zeros(times.size)
    for i in range(1, times.size):
        values[i] = values[i - 1] + slopes[i - 1] * (times[i] - times[i - 1])
    out = np.empty(t.size)
    for i in range(t.size):
        j = max(np.searchsorted(times, t[i], side="right") - 1, 0)
        out[i] = values[j] + slopes[j] * (t[i] - times[j])
    return out


@njit(cache=True)
def _smooth_relu(x, width):
    """max(x, 0) convolved with a Gaussian of sd width: width * (z Phi(z) + phi(z)), z = x / width."""
    z = x / width
    return width * (z * 0.5 * math.erfc(-z / math.sqrt(2.0)) + math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi))


@njit(cache=True)
def _rbf(t, times, slopes, width):
    """The spline with max(t - knot, 0) swapped for its smoothed version at every knot within
    RBF_REACH widths of t, minus the same at t = 0. ``t`` ascending; the loop goes knot by knot
    over the steps near it."""
    reach = RBF_REACH * width
    out = _spline(t, times, slopes)
    at_zero = 0.0
    for i in range(1, times.size):
        change = slopes[i] - slopes[i - 1]
        if times[i] <= reach:
            at_zero += change * _smooth_relu(-times[i], width)
        lo = np.searchsorted(t, times[i] - reach, side="left")
        hi = np.searchsorted(t, times[i] + reach, side="right")
        for n in range(lo, hi):
            x = t[n] - times[i]
            out[n] += change * (_smooth_relu(x, width) - max(x, 0.0))
    return out - at_zero


ANCHOR = 64  # _fourier works out cos and sin directly every this many steps


@njit(cache=True)
def _fourier(t, period, cos, sin):
    """sum_k cos[k-1] cos(k a) + sin[k-1] sin(k a), a = 2 pi t / period. cos(k a) and sin(k a)
    come from those of a by the angle-addition recurrence; for steps t = 0, 1, 2, ... (as the
    generators call it) a itself advances by a fixed rotation too, worked out afresh every ANCHOR
    steps so rounding never builds up. Either way each value depends only on t, not on t.size."""
    out = np.empty(t.size)
    step = 2 * math.pi / period
    dc, ds = math.cos(step), math.sin(step)
    c1, s1 = 1.0, 0.0
    for n in range(t.size):
        if n % ANCHOR == 0 or t[n] != t[n - 1] + 1:
            phase = t[n] / period
            a = 2 * math.pi * (phase - math.floor(phase))
            c1, s1 = math.cos(a), math.sin(a)
        else:
            c1, s1 = c1 * dc - s1 * ds, s1 * dc + c1 * ds
        ck, sk, total = c1, s1, 0.0
        for k in range(cos.size):
            total += cos[k] * ck + sin[k] * sk
            ck, sk = ck * c1 - sk * s1, sk * c1 + ck * s1
        out[n] = total
    return out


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
        t = np.asarray(t, dtype=float)
        return _fourier(t.ravel(), float(self.period), np.asarray(self.cos, float), np.asarray(self.sin, float)).reshape(t.shape)

    @property
    def amplitude(self):
        """sqrt(2) * its sd over a cycle, i.e. the amplitude of a sine with the same spread."""
        return float(np.sqrt(np.sum(np.square(self.cos)) + np.sum(np.square(self.sin))))


@dataclass(frozen=True)
class Irregular:
    """sd * (x_t + J_t): x a unit-variance AR(1) (coefficient ar) of the shocks e_t = s_t z_t,
    and J jumps (Poisson or Hawkes, in units of sd). The jumps are added after the AR(1), so
    each is a one-step outlier rather than a bump that dies away."""

    sd: float
    innovation: str = "normal"  # normal, t or laplace, each with unit variance
    t_df: float = 0.0
    volatility: shocks.Constant | shocks.ARCH | shocks.GARCH | shocks.GJR | shocks.TGARCH | shocks.StochVol = shocks.Constant()
    ar: float = 0.0
    jumps: shocks.NoJumps | shocks.PoissonJumps | shocks.HawkesJumps = shocks.NoJumps()

    def check(self):
        shocks.check_innovation(self.innovation, self.t_df)
        self.volatility.check(shocks.abs_moment(self.innovation, self.t_df))
        self.jumps.check()
        if not (self.sd >= 0 and -1 < self.ar < 1):
            raise ValueError(f"{self}: need sd >= 0 and |ar| < 1")

    def __call__(self, n, rng):
        e = shocks.shocks(rng, self.innovation, self.t_df, self.volatility, n)
        if self.ar:
            e = shocks.unit_ar1(e, self.ar)
        if not isinstance(self.jumps, shocks.NoJumps):
            e = e + self.jumps(n, rng.spawn(1)[0])  # a stream of its own, after the shocks' two
        return self.sd * e

