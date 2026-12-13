"""Trend + Seasonality + Irregular (TSI) series, after Nixtla SynForecast's TSIGenerator (itself
after Bahrpeyma et al. 2021).

    additive:        y_t = scale * (level + T(t) + S(t) + I_t)
    multiplicative:  y_t = scale * exp(log_amplitude * (T(t) + S(t) + I_t))

S is a sum of harmonics, I is noise with optional volatility clustering and AR(1) memory.
Multiplicative composition is additive in logs: the series stays positive and its
seasonal swing and noise grow with the level, without the trend having to stay positive
(which no length-free trend can promise).

Unlike Nixtla's, nothing depends on the series' length (theirs stretches each trend to move a
set amount over the whole series and sets the noise as a fraction of the realised signal's
spread): every part is a function of the step t, so a short series is exactly the start of a
longer one. Trends are drawn on a time scale H (the window over which they make their
move), which plays the role Nixtla's length did.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import shocks
from ..base import Generator
from .components import EXP_RATE_MAX, TRENDS, Damped, Exponential, Flat, Harmonic, Irregular, Linear, Logistic, Piecewise

# The fastest a multiplicative series' log level may trend, per step: under 500 after 100k
# steps, so exp stays finite (it overflows at 709).
LOG_TREND_MAX = 0.005

PRIOR = {
    # All by hand (not yet fitted), following Nixtla's defaults where they don't depend on the
    # series' length.
    # Trend: each shape equally likely. It moves by U(-8, 8) (in the units of the harmonics'
    # amplitudes) over a time scale H ~ LogU(100, 2000) steps; logistic shifts have width
    # H / U(5, 15) (Nixtla's steepness 5-15 over the series) and are centred at U(0.25, 0.75) H; piecewise trends turn 1-3 times within H, at U(0.1, 0.9) H; damped
    # ones settle with tau ~ U(0.15, 0.5) H; exponential ones curve by U(1, 4) over H, capped
    # at EXP_RATE_MAX per step.
    "trends": {"flat": 1, "linear": 1, "exponential": 1, "logistic": 1, "piecewise": 1, "damped": 1},
    "movement": (-8.0, 8.0), "time_scale": (100.0, 2000.0), "exp_curvature": (1.0, 4.0),
    "breakpoints": (1, 3),
    # Seasonality: 0-3 harmonics, periods from Nixtla's pool (calendar periods and some that
    # aren't whole numbers, so several harmonics needn't share a cycle), amplitudes LogU(0.2,
    # 3). 40% get 2f/3f overtones (a non-sinusoidal shape), 40% a slow amplitude envelope of
    # depth U(0.3, 0.8) over 5-50 cycles.
    "harmonics": (0, 3),
    "periods": (5.5, 7.0, 11.3, 12.0, 19.7, 24.0, 29.53, 48.0, 96.0, 168.0, 336.0, 365.25),
    "amplitude": (0.2, 3.0), "overtones_prob": 0.4, "modulation_prob": 0.4,
    "mod_depth": (0.3, 0.8), "mod_cycles": (5.0, 50.0),
    # Irregular: sd LogU(0.1, 3), from signal-dominated to noise-dominated; innovations normal,
    # t (df 3-12) or Laplace; 40% with clustered volatility (the shared shock models, usual
    # empirical ranges); 30% with AR(1) memory, coefficient U(0.3, 0.95).
    "noise_sd": (0.1, 3.0), "innovations": {"normal": 1, "t": 1, "laplace": 1}, "t_df": (3.0, 12.0),
    **shocks.DEFAULTS,
    "volatility": {"constant": 0.6, "arch": 0.08, "garch": 0.08, "gjr": 0.08, "tgarch": 0.08, "sv": 0.08},
    "ar_prob": 0.3, "ar": (0.3, 0.95),
    # Composition: 30% multiplicative (Nixtla's share), with log amplitude LogU(0.01, 0.1) per
    # unit, shrunk if needed so the log level trends by at most LOG_TREND_MAX a step.
    # Level U(-10, 10) for additive series; overall scale LogU(0.1, 100).
    "multiplicative_prob": 0.3, "log_amplitude": (0.01, 0.1),
    "level": (-10.0, 10.0), "scale": (0.1, 100.0),
}


@dataclass(frozen=True)
class TSIModel:
    """One series' trend, harmonics, noise and how they combine (see the module docstring)."""

    trend: Flat | Linear | Exponential | Logistic | Piecewise | Damped = field(default_factory=Flat)
    harmonics: tuple[Harmonic, ...] = ()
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
        trend = self.trend
        if isinstance(trend, Exponential) and abs(trend.rate) > EXP_RATE_MAX:
            raise ValueError(f"{trend}: |rate| must be <= {EXP_RATE_MAX}")
        if isinstance(trend, Piecewise) and (len(trend.slopes) != len(trend.times) + 1 or list(trend.times) != sorted(trend.times)):
            raise ValueError(f"{trend}: need one more slope than times, and times in order")
        if isinstance(trend, (Logistic, Damped)) and not (getattr(trend, "width", 1) > 0 and getattr(trend, "tau", 1) > 0):
            raise ValueError(f"{trend}: width and tau must be positive")
        for h in self.harmonics:
            if not (h.period > 0 and h.amplitude >= 0 and 0 <= h.mod_depth < 1 and (h.mod_depth == 0 or h.mod_cycles > 0)):
                raise ValueError(f"{h}: need period > 0, amplitude >= 0, 0 <= mod_depth < 1, mod_cycles > 0")
        if not (self.scale > 0 and self.log_amplitude >= 0):
            raise ValueError("need scale > 0 and log_amplitude >= 0")
        if self.multiplicative and self.log_amplitude * trend.max_slope() > LOG_TREND_MAX:
            raise ValueError(f"multiplicative: log_amplitude * the trend's steepest slope must be <= {LOG_TREND_MAX}")

    def __repr__(self):
        trend = type(self.trend).__name__.lower()
        season = ", ".join(f"{h.period:g}" for h in self.harmonics) or "none"
        irr = self.irregular
        noise = irr.innovation + ("" if isinstance(irr.volatility, shocks.Constant) else f" {type(irr.volatility).__name__}")
        noise += f" AR{irr.ar:.2f}" if irr.ar else ""
        return f"TSI({trend}; season {season}; noise {irr.sd:.2f} {noise}{'; mult' if self.multiplicative else ''})"


class TSI(Generator):
    """A random trend + seasonality + irregular composition per series. Params are a ``TSIModel``."""

    name = "tsi"
    param_types = {c.__name__: c for c in (TSIModel, Harmonic, Irregular, *TRENDS, *shocks.TYPES)}

    def __init__(self, prior: dict | None = None):
        self.prior = {**PRIOR, **(prior or {})}

    def sample_params(self, rng: np.random.Generator) -> TSIModel:
        pr = self.prior
        trend = self._trend(rng)
        harmonics = tuple(self._harmonic(rng) for _ in range(int(rng.integers(pr["harmonics"][0], pr["harmonics"][1] + 1))))
        innovation = shocks.pick(rng, pr["innovations"])
        irregular = Irregular(
            _log_uniform(rng, pr["noise_sd"]), innovation, float(rng.uniform(*pr["t_df"])) if innovation == "t" else 0.0,
            shocks.sample(rng, pr), float(rng.uniform(*pr["ar"])) if rng.random() < pr["ar_prob"] else 0.0)
        level, scale = float(rng.uniform(*pr["level"])), _log_uniform(rng, pr["scale"])
        if rng.random() < pr["multiplicative_prob"] and not (isinstance(trend, Exponential) and trend.rate > 0):
            c = min(_log_uniform(rng, pr["log_amplitude"]), 0.999 * LOG_TREND_MAX / max(trend.max_slope(), 1e-12))
            return TSIModel(trend, harmonics, irregular, 0.0, scale, c)
        return TSIModel(trend, harmonics, irregular, level, scale)

    def _trend(self, rng):
        pr = self.prior
        kind = shocks.pick(rng, pr["trends"])
        move, h = float(rng.uniform(*pr["movement"])), _log_uniform(rng, pr["time_scale"])
        if kind == "linear":
            return Linear(move / h)
        if kind == "exponential":
            rate = float(np.clip(rng.uniform(*pr["exp_curvature"]) / h, 0, EXP_RATE_MAX)) * rng.choice([-1.0, 1.0])
            return Exponential(move / np.expm1(rate * h), rate)
        if kind == "logistic":
            return Logistic(move, float(rng.uniform(0.25, 0.75) * h), float(h / rng.uniform(5, 15)))
        if kind == "piecewise":
            n = int(rng.integers(pr["breakpoints"][0], pr["breakpoints"][1] + 1))
            knots = rng.uniform(-abs(move), abs(move), n + 2)  # the trend's value at 0, each turn and H
            times = np.r_[0.0, np.sort(rng.uniform(0.1, 0.9, n)) * h, h]
            slopes = np.diff(knots) / np.diff(times)
            return Piecewise(tuple(float(x) for x in times[1:-1]), tuple(float(s) for s in slopes))
        if kind == "damped":
            return Damped(move, float(rng.uniform(0.15, 0.5) * h))
        return Flat()

    def _harmonic(self, rng):
        pr = self.prior
        period = float(pr["periods"][int(rng.integers(len(pr["periods"])))])
        amp, phase = _log_uniform(rng, pr["amplitude"]), float(rng.uniform(0, 2 * np.pi))
        overtones = bool(rng.random() < pr["overtones_prob"])
        if rng.random() < pr["modulation_prob"]:
            return Harmonic(period, amp, phase, overtones, float(rng.uniform(*pr["mod_depth"])),
                            float(rng.uniform(*pr["mod_cycles"])), float(rng.uniform(0, 2 * np.pi)))
        return Harmonic(period, amp, phase, overtones)

    def simulate(self, params: TSIModel, length: int, rng: np.random.Generator) -> np.ndarray:
        params.check()
        t = np.arange(length, dtype=float)
        x = params.trend(t) + params.irregular(length, rng)
        for h in params.harmonics:
            x += h(t)
        if params.multiplicative:
            return params.scale * np.exp(params.log_amplitude * x)
        return params.scale * (params.level + x)


def _log_uniform(rng, bounds) -> float:
    return float(np.exp(rng.uniform(*np.log(bounds))))
