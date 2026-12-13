"""Trend + Seasonality + Irregular (TSI) series, after Nixtla SynForecast's TSIGenerator (itself
after Bahrpeyma et al. 2021).

    additive:        y_t = scale * (level + T(t) + S(t) + I_t)
    multiplicative:  y_t = scale * exp(log_amplitude * (T(t) + S(t) + I_t))

T is flat, a linear spline or its RBF-smoothed version, with knots at random gaps and an
independent random slope per knot; S is a sum of random Fourier shapes, each with its own
period; I is noise with optional volatility clustering, AR(1) memory and jumps (one-step
outliers from a Poisson or a self-exciting Hawkes process).
Multiplicative composition is additive in logs: the series stays positive and its
seasonal swing and noise grow with the level, without the trend having to stay positive
(which no length-free trend can promise).

Unlike Nixtla's, nothing depends on the series' length (theirs stretches each trend to move a
set amount over the whole series and sets the noise as a fraction of the realised signal's
spread): every part is a function of the step t, so a short series is exactly the start of a
longer one. Trend knots are drawn as gaps in steps from t = 0 (never scaled to a length) and
keep coming for as long as the series runs, so a short series just sees fewer of them.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .. import shocks
from ..base import Generator
from .components import TRENDS, Flat, Fourier, Irregular, RBFSpline, Spline

# The fastest a multiplicative series' log level may trend, per step: under 500 after 100k
# steps, so exp stays finite (it overflows at 709).
LOG_TREND_MAX = 0.005

PRIOR = {
    # All by hand (not yet fitted), following Nixtla's defaults where they don't depend on the
    # series' length.
    # Trend: 20% flat, 40% linear spline, 40% its RBF-smoothed version. Knots start at t = 0
    # and keep coming for as long as the series runs, at gaps of G * U(0.5, 1.5) steps with
    # G = 1024 / LogU(1, 1024) (1 to 1024 steps): a counting process with rate 1 / G, but
    # never bunched up as Poisson (Exponential) gaps would be. Each knot's slope is independent
    # N(0, (move / H)^2), move ~ LogU(1, 8) (in the units of the seasonal amplitudes) over a
    # time scale H ~ LogU(100, 2000) of its own, so short gaps make a trend wiggly, not steep.
    # The RBF version eases between slopes over a Gaussian of sd U(0.2, 0.6) G.
    "trends": {"flat": 0.2, "spline": 0.4, "rbf": 0.4},
    "gap_horizon": 1024.0, "gap_rate": (1.0, 1024.0), "gap_spread": 0.5,
    "movement": (1.0, 8.0), "slope_scale": (100.0, 2000.0), "rbf_width": (0.2, 0.6),
    # Seasonality: 0-3 random Fourier shapes. Each period is one of Nixtla's pool (calendar
    # periods and some that aren't whole numbers) or a US trading day's count of 1/5/10/30-min
    # and hourly bars (390 minutes: 390, 78, 39, 13, 6.5) as a centre, times a log-normal jitter of sd
    # 0.1 (about +-10%), so periods are near-calendar but never exact. Each has
    # K = min(10, floor(period / 2)) harmonics with coefficients N(0, k^-decay), decay ~ U(1, 3)
    # (smooth to spiky), rescaled to an amplitude LogU(0.2, 3): the same spread as a sine of
    # that amplitude.
    "seasonals": (0, 3),
    "periods": (5.5, 7.0, 11.3, 12.0, 19.7, 24.0, 29.53, 48.0, 96.0, 168.0, 336.0, 365.25,
                390.0, 78.0, 39.0, 13.0, 6.5),
    "period_jitter": 0.1,
    "max_harmonics": 10, "harmonic_decay": (1.0, 3.0), "amplitude": (0.2, 3.0),
    # Irregular: sd LogU(0.1, 3), from signal-dominated to noise-dominated; innovations normal,
    # t (df 3-12) or Laplace; 40% with clustered volatility (the shared shock models, usual
    # empirical ranges); 30% with AR(1) memory, coefficient U(0.3, 0.95).
    "noise_sd": (0.1, 3.0), "innovations": {"normal": 1, "t": 1, "laplace": 1}, "t_df": (3.0, 12.0),
    **shocks.DEFAULTS,
    "volatility": {"constant": 0.6, "arch": 0.08, "garch": 0.08, "gjr": 0.08, "tgarch": 0.08, "sv": 0.08},
    "ar_prob": 0.3, "ar": (0.3, 0.95),
    # Jumps: the shared defaults (shocks.DEFAULTS): 60% none, 20% Poisson, 20% Hawkes, sizes
    # 3-10 noise sds.
    # Composition: 30% multiplicative (Nixtla's share), with log amplitude LogU(0.01, 0.1) per
    # unit, shrunk if needed so the log level trends by at most LOG_TREND_MAX a step.
    # Level U(-10, 10) for additive series; overall scale LogU(0.1, 100).
    "multiplicative_prob": 0.3, "log_amplitude": (0.01, 0.1),
    "level": (-10.0, 10.0), "scale": (0.1, 100.0),
}


@dataclass(frozen=True)
class TSIModel:
    """One series' trend, seasonal shapes, noise and how they combine (see the module docstring)."""

    trend: Flat | Spline | RBFSpline = field(default_factory=Flat)
    seasonals: tuple[Fourier, ...] = ()
    irregular: Irregular = field(default_factory=lambda: Irregular(1.0))
    level: float = 0.0
    scale: float = 1.0
    log_amplitude: float = 0.0  # > 0: multiplicative, y = scale * exp(log_amplitude * (T + S + I))

    @property
    def multiplicative(self) -> bool:
        return self.log_amplitude > 0

    def check(self) -> None:
        """Raise ValueError unless the model is well defined and stays finite to 100k steps."""
        self.irregular.check()
        self.trend.check()
        for s in self.seasonals:
            s.check()
        if not (self.scale > 0 and self.log_amplitude >= 0):
            raise ValueError("need scale > 0 and log_amplitude >= 0")
        if self.multiplicative and self.log_amplitude * self.trend.max_slope() > LOG_TREND_MAX:
            raise ValueError(f"multiplicative: log_amplitude * the trend's steepest slope must be <= {LOG_TREND_MAX}")

    def __repr__(self):
        trend = {Flat: "flat", Spline: "spline", RBFSpline: "rbf"}[type(self.trend)]
        if not isinstance(self.trend, Flat):
            trend += f" gap {self.trend.gap_mean:.3g}"
        season = ", ".join(f"{s.period:.4g}" for s in self.seasonals) or "none"
        irr = self.irregular
        noise = irr.innovation + ("" if isinstance(irr.volatility, shocks.Constant) else f" {type(irr.volatility).__name__}")
        noise += f" AR{irr.ar:.2f}" if irr.ar else ""
        noise += "" if isinstance(irr.jumps, shocks.NoJumps) else f" {type(irr.jumps).__name__[:-5]} jumps"
        return f"TSI({trend}; season {season}; noise {irr.sd:.2f} {noise}{'; mult' if self.multiplicative else ''})"


class TSI(Generator):
    """A random trend + seasonality + irregular composition per series. Params are a ``TSIModel``."""

    name = "tsi"
    param_types = {c.__name__: c for c in (TSIModel, Fourier, Irregular, *TRENDS, *shocks.TYPES, *shocks.JUMP_TYPES)}

    def __init__(self, prior: dict | None = None):
        self.prior = {**PRIOR, **(prior or {})}

    def sample_params(self, rng: np.random.Generator) -> TSIModel:
        pr = self.prior
        trend = self._trend(rng)
        seasonals = tuple(self._seasonal(rng) for _ in range(int(rng.integers(pr["seasonals"][0], pr["seasonals"][1] + 1))))
        innovation = shocks.pick(rng, pr["innovations"])
        irregular = Irregular(
            _log_uniform(rng, pr["noise_sd"]), innovation, float(rng.uniform(*pr["t_df"])) if innovation == "t" else 0.0,
            shocks.sample(rng, pr), float(rng.uniform(*pr["ar"])) if rng.random() < pr["ar_prob"] else 0.0)
        level, scale = float(rng.uniform(*pr["level"])), _log_uniform(rng, pr["scale"])
        log_amplitude = 0.0
        if rng.random() < pr["multiplicative_prob"]:
            log_amplitude = min(_log_uniform(rng, pr["log_amplitude"]), 0.999 * LOG_TREND_MAX / max(trend.max_slope(), 1e-12))
            level = 0.0
        # Jumps are drawn last, so everything else is what it was before they existed.
        irregular = dataclasses.replace(irregular, jumps=shocks.sample_jumps(rng, pr))
        return TSIModel(trend, seasonals, irregular, level, scale, log_amplitude)

    def _trend(self, rng):
        pr = self.prior
        kind = shocks.pick(rng, pr["trends"])
        if kind == "flat":
            return Flat()
        gap_mean = pr["gap_horizon"] / _log_uniform(rng, pr["gap_rate"])  # mean steps between knots
        slope_sd = _log_uniform(rng, pr["movement"]) / _log_uniform(rng, pr["slope_scale"])
        seed = int(rng.integers(2**63))
        if kind == "rbf":
            return RBFSpline(gap_mean, slope_sd, float(rng.uniform(*pr["rbf_width"]) * gap_mean), seed, pr["gap_spread"])
        return Spline(gap_mean, slope_sd, seed, pr["gap_spread"])

    def _seasonal(self, rng):
        pr = self.prior
        centre = pr["periods"][int(rng.integers(len(pr["periods"])))]
        period = float(centre * np.exp(rng.normal(0.0, pr["period_jitter"])))
        k = np.arange(1, max(1, min(pr["max_harmonics"], int(period // 2))) + 1)
        sd = k ** -rng.uniform(*pr["harmonic_decay"])
        cos, sin = rng.normal(0.0, sd), rng.normal(0.0, sd)
        norm = _log_uniform(rng, pr["amplitude"]) / np.sqrt(np.sum(cos ** 2) + np.sum(sin ** 2))
        return Fourier(period, tuple(float(x) for x in cos * norm), tuple(float(x) for x in sin * norm))

    def reference(self, params: TSIModel, length: int):
        """Level: the trend (scale * (level + T(t)), or its exp when multiplicative). Scale: the
        sd of seasonality plus noise around it (jumps included), sd(S + I) = sqrt(sum amplitude^2 / 2
        + sd^2 (1 + jump variance)); when multiplicative, the log-normal sd of
        exp(log_amplitude (S + I)) times the trend's level."""
        trend = _trend_path(params.trend, length)
        irr = params.irregular
        sd = np.sqrt(sum(s.amplitude ** 2 / 2 for s in params.seasonals) + irr.sd ** 2 * (1 + irr.jumps.moments()[1]))
        if params.multiplicative:
            level = params.scale * np.exp(params.log_amplitude * trend)
            v = (params.log_amplitude * sd) ** 2
            return level, level * float(np.sqrt(np.expm1(v) * np.exp(v)))
        return params.scale * (params.level + trend), np.full(length, params.scale * sd)

    def simulate(self, params: TSIModel, length: int, rng: np.random.Generator) -> np.ndarray:
        params.check()
        t = np.arange(length, dtype=float)
        x = _trend_path(params.trend, length) + params.irregular(length, rng)
        for s in params.seasonals:
            x += s(t)
        if params.multiplicative:
            return params.scale * np.exp(params.log_amplitude * x)
        return params.scale * (params.level + x)


@lru_cache(maxsize=16)
def _trend_path(trend, length: int) -> np.ndarray:
    """T(0..length-1), cached (read-only): simulate and reference both need it, and a spline
    trend is a good share of a series' cost."""
    out = trend(np.arange(length, dtype=float))
    out.flags.writeable = False
    return out


def _log_uniform(rng, bounds) -> float:
    return float(np.exp(rng.uniform(*np.log(bounds))))
