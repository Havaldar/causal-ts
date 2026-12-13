"""The three parts of a TSI series, each a function of the step t = 0, 1, 2, ...

Everything is defined per step, never relative to the series' length, so a model means
the same thing at every length and a short series is exactly the start of a longer one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from .. import shocks

# The fastest exponential trend allowed, per step: exp(0.004 t) stays finite (< 1e308) for
# t up to ~177k steps.
EXP_RATE_MAX = 0.004


@dataclass(frozen=True)
class Flat:
    """No trend."""

    def __call__(self, t):
        return np.zeros_like(t)

    def max_slope(self):
        return 0.0


@dataclass(frozen=True)
class Linear:
    """slope * t."""

    slope: float

    def __call__(self, t):
        return self.slope * t

    def max_slope(self):
        return abs(self.slope)


@dataclass(frozen=True)
class Exponential:
    """amplitude * (exp(rate t) - 1): compounding growth (rate > 0) or decay towards -amplitude."""

    amplitude: float
    rate: float

    def __call__(self, t):
        return self.amplitude * np.expm1(self.rate * t)

    def max_slope(self):
        return np.inf if self.rate > 0 else abs(self.amplitude * self.rate)


@dataclass(frozen=True)
class Logistic:
    """height / (1 + exp(-(t - center) / width)) - its value at t = 0: one S-shaped shift."""

    height: float
    center: float
    width: float

    def __call__(self, t):
        return self.height * (_sigmoid((t - self.center) / self.width) - _sigmoid(-self.center / self.width))

    def max_slope(self):
        return abs(self.height) / (4 * self.width)


@dataclass(frozen=True)
class Piecewise:
    """Continuous piecewise-linear: slopes[0] until times[0], slopes[i] from times[i-1] to
    times[i], and the last slope from the last time on."""

    times: tuple[float, ...]
    slopes: tuple[float, ...]

    def __call__(self, t):
        out = self.slopes[0] * t
        for time, before, after in zip(self.times, self.slopes, self.slopes[1:]):
            out = out + (after - before) * np.maximum(t - time, 0)
        return out

    def max_slope(self):
        return max(abs(s) for s in self.slopes)


@dataclass(frozen=True)
class Damped:
    """height * (1 - exp(-t / tau)): moves towards a new level and settles there."""

    height: float
    tau: float

    def __call__(self, t):
        return -self.height * np.expm1(-t / self.tau)

    def max_slope(self):
        return abs(self.height) / self.tau


TRENDS = (Flat, Linear, Exponential, Logistic, Piecewise, Damped)


@dataclass(frozen=True)
class Harmonic:
    """amplitude * (sin(a) + 0.4 sin(2a) + 0.2 sin(3a) if overtones), a = 2 pi t / period + phase,
    times (1 + mod_depth sin(2 pi t / (mod_cycles period) + mod_phase)) when mod_depth > 0."""

    period: float
    amplitude: float
    phase: float
    overtones: bool = False
    mod_depth: float = 0.0   # 0: constant amplitude; < 1 keeps the envelope positive
    mod_cycles: float = 0.0  # the envelope's period, in cycles of the harmonic
    mod_phase: float = 0.0

    def __call__(self, t):
        a = 2 * np.pi * t / self.period + self.phase
        wave = np.sin(a) + (0.4 * np.sin(2 * a) + 0.2 * np.sin(3 * a) if self.overtones else 0)
        if self.mod_depth:
            wave = wave * (1 + self.mod_depth * np.sin(a / self.mod_cycles + self.mod_phase))
        return self.amplitude * wave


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


def _sigmoid(x):
    return 0.5 * (1 + np.tanh(x / 2))
