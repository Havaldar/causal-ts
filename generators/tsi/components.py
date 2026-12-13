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


# Knots are drawn in blocks of this many, so the knots up to any time are the same however
# far a series runs.
KNOT_BLOCK = 1024
# Knot slopes are N(0, slope_sd^2) cut at +-SLOPE_CLIP sd, so a trend's steepest slope is known.
SLOPE_CLIP = 4.0
# The RBF version only adds the smoothing of knots within this many widths of t (the rest is
# below 1e-15 of a knot's slope change times the width).
RBF_REACH = 8.0


@dataclass(frozen=True)
class Spline:
    """Continuous piecewise-linear from 0 at t = 0, with knots that keep coming for as long as the
    series runs: one at t = 0, then gaps of gap_mean * U(1 - gap_spread, 1 + gap_spread) steps.
    Each knot has an independent slope N(0, slope_sd^2) (cut at +-4 sd) that holds until the next.

    The knots are drawn from ``seed`` in fixed blocks, so they are part of the model, not of the
    series' length: a short series is exactly the start of a longer one."""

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
        times, slopes = self.knots(max(t.max(), 0.0))
        w, reach = self.width, RBF_REACH * self.width
        jumps = np.diff(slopes)  # jumps[i - 1]: the slope change at knot i >= 1
        out = _spline(t, times, slopes)
        # Swap max(t - knot, 0) for its smoothed version, for the knots near enough to matter.
        lo = np.searchsorted(times, t - reach, side="left")
        hi = np.searchsorted(times, t + reach, side="right")
        lo = np.maximum(lo, 1)
        for k in range(int((hi - lo).max(initial=0))):
            idx = lo + k
            ok = idx < hi
            i = np.where(ok, idx, 1)
            x = t - times[i]
            out = out + np.where(ok, jumps[i - 1] * (_smooth_relu(x, w) - np.maximum(x, 0)), 0.0)
        near = (times > 0) & (times <= reach)  # knots whose smoothing reaches back to t = 0
        return out - np.sum(jumps[near[1:]] * _smooth_relu(-times[near], w))

    def max_slope(self):
        return SLOPE_CLIP * self.slope_sd


TRENDS = (Flat, Spline, RBFSpline)


def _check_knots(trend):
    if not (trend.gap_mean > 0 and trend.slope_sd >= 0 and 0 <= trend.gap_spread < 1):
        raise ValueError(f"{trend}: need gap_mean > 0, slope_sd >= 0 and 0 <= gap_spread < 1")


def _knots(gap_mean, spread, seed, t_end, slope_sd):
    """Knot times from 0 until past t_end, and their slopes, drawn in blocks of KNOT_BLOCK."""
    gap_rng, slope_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    times, last = [np.zeros(1)], 0.0
    while last <= t_end:
        block = last + np.cumsum(gap_mean * gap_rng.uniform(1 - spread, 1 + spread, KNOT_BLOCK))
        times.append(block)
        last = float(block[-1])
    times = np.concatenate(times)
    z = np.concatenate([slope_rng.standard_normal(KNOT_BLOCK) for _ in range(len(times) // KNOT_BLOCK + 1)])
    return times, slope_sd * np.clip(z[:len(times)], -SLOPE_CLIP, SLOPE_CLIP)


def _spline(t, times, slopes):
    """The piecewise-linear function through 0 at t = 0 with slopes[i] from times[i] on."""
    values = np.concatenate([[0.0], np.cumsum(slopes[:-1] * np.diff(times))])
    j = np.clip(np.searchsorted(times, t, side="right") - 1, 0, None)
    return values[j] + slopes[j] * (t - times[j])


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

