"""TSI models for many series at once (generators/table.py): params as padded arrays (up to M
seasonal shapes of up to H harmonics each; unused ones are 0), one compiled loop per batch.
``TSI.simulate`` runs a table of one row, so there is one implementation of the model. The trend
and seasonal shapes are the compiled functions of components.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from .. import shock_table as st
from ..table import ArrayTable, log_uniform, offsets, pick
from . import components as C

FLAT, SPLINE, RBF = 0, 1, 2


@dataclass(frozen=True)
class FourierTable(ArrayTable):
    """Up to M Fourier shapes (components.Fourier) per row, each with up to H harmonics."""

    count: np.ndarray      # (n,) int, how many of the M shapes are used
    period: np.ndarray     # (n, M)
    harmonics: np.ndarray  # (n, M) int
    cos: np.ndarray        # (n, M, H)
    sin: np.ndarray        # (n, M, H)

    def row(self, i: int) -> tuple:
        h = self.harmonics[i]
        return tuple(C.Fourier(float(self.period[i, m]), tuple(float(x) for x in self.cos[i, m, :h[m]]),
                               tuple(float(x) for x in self.sin[i, m, :h[m]])) for m in range(self.count[i]))

    @classmethod
    def from_rows(cls, rows) -> "FourierTable":
        n, M = len(rows), max([1] + [len(r) for r in rows])
        H = max([1] + [len(f.cos) for r in rows for f in r])
        t = cls(np.zeros(n, np.int64), np.zeros((n, M)), np.zeros((n, M), np.int64), np.zeros((n, M, H)), np.zeros((n, M, H)))
        for i, shapes in enumerate(rows):
            t.count[i] = len(shapes)
            for m, f in enumerate(shapes):
                t.period[i, m], t.harmonics[i, m] = f.period, len(f.cos)
                t.cos[i, m, :len(f.cos)], t.sin[i, m, :len(f.sin)] = f.cos, f.sin
        return t

    def arrays(self) -> tuple:
        return self.count, self.period, self.harmonics, self.cos, self.sin

    def amplitudes(self) -> np.ndarray:
        """(n, M): each shape's amplitude (components.Fourier.amplitude), 0 for unused ones."""
        return np.sqrt((self.cos**2 + self.sin**2).sum(axis=2))


def sample_shapes(rng: np.random.Generator, count: np.ndarray, centre: np.ndarray, amplitude: np.ndarray,
                  pr: dict) -> FourierTable:
    """Random shapes as TSI draws them: period centre * exp(N(0, jitter)), K = min(max_harmonics,
    floor(period / 2)) harmonics (at least 1) with coefficients N(0, k^-decay), rescaled to the
    amplitude. ``centre`` and ``amplitude`` are (n, M); shapes past count[i] are zero."""
    n, M = centre.shape
    H = pr["max_harmonics"]
    used = np.arange(M)[None, :] < count[:, None]
    period = centre * np.exp(rng.normal(0.0, pr["period_jitter"], (n, M)))
    harmonics = np.maximum(1, np.minimum(H, (period // 2).astype(np.int64)))
    k = np.arange(1, H + 1)
    sd = k ** -rng.uniform(*pr["harmonic_decay"], (n, M, 1)) * (k <= harmonics[..., None])
    cos, sin = rng.normal(0.0, 1.0, (n, M, H)) * sd, rng.normal(0.0, 1.0, (n, M, H)) * sd
    norm = amplitude * used / np.sqrt((cos**2).sum(axis=2) + (sin**2).sum(axis=2))
    return FourierTable(count, np.where(used, period, 0.0), np.where(used, harmonics, 0), cos * norm[..., None],
                        sin * norm[..., None])


@njit(cache=True)
def shape(t, i, m, shapes):
    """Shape m of row i at the steps t."""
    _, period, harmonics, cos, sin = shapes
    h = harmonics[i, m]
    return C._fourier(t, period[i, m], cos[i, m, :h], sin[i, m, :h])
TRENDS = ("flat", "spline", "rbf")


@dataclass(frozen=True)
class TrendTable(ArrayTable):
    """The trends of n series (components.Flat, Spline or RBFSpline): TSI's own, and Classical's
    moving target."""

    kind: np.ndarray        # (n,) int: FLAT, SPLINE or RBF
    gap_mean: np.ndarray
    slope_sd: np.ndarray
    width: np.ndarray       # the RBF's smoothing sd (0 for the others)
    gap_spread: np.ndarray
    seed: np.ndarray        # (n,) int, the knots' seed

    def row(self, i: int):
        if self.kind[i] == FLAT:
            return C.Flat()
        if self.kind[i] == SPLINE:
            return C.Spline(float(self.gap_mean[i]), float(self.slope_sd[i]), int(self.seed[i]), float(self.gap_spread[i]))
        return C.RBFSpline(float(self.gap_mean[i]), float(self.slope_sd[i]), float(self.width[i]), int(self.seed[i]),
                           float(self.gap_spread[i]))

    @classmethod
    def from_rows(cls, trends) -> "TrendTable":
        n = len(trends)
        t = cls(np.zeros(n, np.int64), *(np.zeros(n) for _ in range(4)), np.zeros(n, np.int64))
        for i, tr in enumerate(trends):
            t.kind[i] = [C.Flat, C.Spline, C.RBFSpline].index(type(tr))
            if not isinstance(tr, C.Flat):
                t.gap_mean[i], t.slope_sd[i], t.gap_spread[i], t.seed[i] = tr.gap_mean, tr.slope_sd, tr.gap_spread, tr.seed
                t.width[i] = getattr(tr, "width", 0.0)
        return t

    def arrays(self) -> tuple:
        """The tuple ``trend`` below reads."""
        return self.kind, self.gap_mean, self.slope_sd, self.width, self.gap_spread, self.seed.astype(np.uint64)


def sample_trends(n: int, rng: np.random.Generator, pr: dict) -> TrendTable:
    """n trends as TSI draws them (pr["trends"] picks flat, spline or rbf)."""
    kind = np.array([TRENDS.index(k) for k in pr["trends"]])[pick(rng, pr["trends"], n)]
    gap_mean = pr["gap_horizon"] / log_uniform(rng, pr["gap_rate"], n)
    slope_sd = log_uniform(rng, pr["movement"], n) / log_uniform(rng, pr["slope_scale"], n)
    width = rng.uniform(*pr["rbf_width"], n) * gap_mean
    seed = rng.integers(2**63, size=n)
    flat = kind == FLAT
    return TrendTable(kind, np.where(flat, 0.0, gap_mean), np.where(flat, 0.0, slope_sd), np.where(kind == RBF, width, 0.0),
                      np.where(flat, 0.0, pr["gap_spread"]), np.where(flat, 0, seed))


@dataclass(frozen=True)
class TSITable(ArrayTable):
    trend: np.ndarray        # (n,) int: FLAT, SPLINE or RBF
    gap_mean: np.ndarray
    slope_sd: np.ndarray
    width: np.ndarray        # the RBF's smoothing sd (0 for the others)
    gap_spread: np.ndarray
    trend_seed: np.ndarray   # (n,) int, the knots' seed
    seasonals: FourierTable  # the seasonal shapes
    sd: np.ndarray           # the irregular's
    ar: np.ndarray
    shocks: st.ShockTable
    level: np.ndarray
    scale: np.ndarray
    log_amplitude: np.ndarray

    def row(self, i: int):
        from .generator import TSIModel

        trend = {FLAT: lambda: C.Flat(),
                 SPLINE: lambda: C.Spline(float(self.gap_mean[i]), float(self.slope_sd[i]), int(self.trend_seed[i]),
                                          float(self.gap_spread[i])),
                 RBF: lambda: C.RBFSpline(float(self.gap_mean[i]), float(self.slope_sd[i]), float(self.width[i]),
                                          int(self.trend_seed[i]), float(self.gap_spread[i]))}[self.trend[i]]()
        seasonals = self.seasonals.row(i)
        innovation, t_df, volatility, jumps = self.shocks.row(i)
        irregular = C.Irregular(float(self.sd[i]), innovation, t_df, volatility, float(self.ar[i]), jumps)
        return TSIModel(trend, seasonals, irregular, float(self.level[i]), float(self.scale[i]), float(self.log_amplitude[i]))

    @classmethod
    def from_rows(cls, models) -> "TSITable":
        n = len(models)
        t = cls(np.zeros(n, np.int64), *(np.zeros(n) for _ in range(4)), np.zeros(n, np.int64),
                FourierTable.from_rows([m.seasonals for m in models]), np.zeros(n), np.zeros(n),
                st.ShockTable.from_rows([(m.irregular.innovation, m.irregular.t_df, m.irregular.volatility,
                                          m.irregular.jumps) for m in models]),
                np.zeros(n), np.zeros(n), np.zeros(n))
        for i, m in enumerate(models):
            tr = m.trend
            t.trend[i] = [C.Flat, C.Spline, C.RBFSpline].index(type(tr))
            if not isinstance(tr, C.Flat):
                t.gap_mean[i], t.slope_sd[i], t.gap_spread[i], t.trend_seed[i] = tr.gap_mean, tr.slope_sd, tr.gap_spread, tr.seed
                t.width[i] = getattr(tr, "width", 0.0)
            t.sd[i], t.ar[i] = m.irregular.sd, m.irregular.ar
            t.level[i], t.scale[i], t.log_amplitude[i] = m.level, m.scale, m.log_amplitude
        return t


def sample(n: int, rng: np.random.Generator, pr: dict, log_trend_max: float) -> TSITable:
    """n models from the prior, drawn as TSI.sample_params draws one."""
    tr = sample_trends(n, rng, pr)
    trend, gap_mean, slope_sd, width, spread, seed = tr.kind, tr.gap_mean, tr.slope_sd, tr.width, tr.gap_spread, tr.seed

    lo, M = pr["seasonals"]
    count = rng.integers(lo, M + 1, n)
    centres = np.asarray(pr["periods"], float)
    seasonals = sample_shapes(rng, count, centres[rng.integers(len(centres), size=(n, M))],
                              log_uniform(rng, pr["amplitude"], (n, M)), pr)

    innovation, t_df = st.innovations(n, rng, pr["innovations"], pr["t_df"])
    noise_sd = log_uniform(rng, pr["noise_sd"], n)
    ar = np.where(rng.random(n) < pr["ar_prob"], rng.uniform(*pr["ar"], n), 0.0)
    level, scale = rng.uniform(*pr["level"], n), log_uniform(rng, pr["scale"], n)
    mult = rng.random(n) < pr["multiplicative_prob"]
    max_slope = np.maximum(C.SLOPE_CLIP * slope_sd, 1e-12)
    log_amplitude = np.where(mult, np.minimum(log_uniform(rng, pr["log_amplitude"], n), 0.999 * log_trend_max / max_slope), 0.0)
    level = np.where(mult, 0.0, level)
    return TSITable(trend, gap_mean, slope_sd, width, spread, seed, seasonals, noise_sd, ar,
                    st.sample(n, rng, pr, innovation, t_df), level, scale, log_amplitude)


def _model(t: TSITable) -> tuple:
    return (t.trend, t.gap_mean, t.slope_sd, t.width, t.gap_spread, t.trend_seed.astype(np.uint64), t.sd, t.ar,
            t.level, t.scale, t.log_amplitude)


def simulate(table: TSITable, lengths, keys) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """(values, reference) of every row, end to end: the reference comes almost free, since the
    trend is most of its work."""
    n = int(np.sum(lengths))
    out, level, scale = np.empty(n), np.empty(n), np.empty(n)
    _simulate(out, level, scale, offsets(lengths), np.asarray(keys, np.uint64), _model(table),
              table.seasonals.arrays(), table.shocks.arrays(), _spread(table))
    return out, (level, scale)


def reference(table: TSITable, lengths) -> tuple[np.ndarray, np.ndarray]:
    """TSI.reference for every row, end to end."""
    n = int(np.sum(lengths))
    level, scale = np.empty(n), np.empty(n)
    _references(level, scale, offsets(lengths), _model(table), _spread(table))
    return level, scale


def _spread(t: TSITable) -> np.ndarray:
    """sd(S + I) per row: sqrt(sum amplitude^2 / 2 + sd^2 (1 + jump variance))."""
    return np.sqrt((t.seasonals.amplitudes()**2).sum(axis=1) / 2 + t.sd**2 * (1 + t.shocks.jump_moments()[1]))


@njit(cache=True)
def _reference(level, scale, trend, i, model, spread):
    """Level: scale * (level + T(t)), or scale * exp(log_amplitude T(t)) when multiplicative. Scale:
    scale * sd(S + I), or the log-normal sd of exp(log_amplitude (S + I)) times the level."""
    base, size, log_amplitude = model[8][i], model[9][i], model[10][i]
    if log_amplitude > 0:
        v = (log_amplitude * spread[i]) ** 2
        ratio = math.sqrt(math.expm1(v) * math.exp(v))
        for s in range(trend.size):
            level[s] = size * math.exp(log_amplitude * trend[s])
            scale[s] = level[s] * ratio
    else:
        for s in range(trend.size):
            level[s] = size * (base + trend[s])
            scale[s] = size * spread[i]


@njit(parallel=True, cache=True)
def _references(level, scale, starts, model, spread):
    for i in prange(starts.size - 1):
        a, b = starts[i], starts[i + 1]
        _reference(level[a:b], scale[a:b], trend(i, b - a, model), i, model, spread)


@njit(cache=True)
def trend(i, n, model):
    """T(0..n-1) of row i (model: TrendTable.arrays(), or a tuple starting with the same six)."""
    kind, gap_mean, slope_sd, width, spread, seed = model[0][i], model[1][i], model[2][i], model[3][i], model[4][i], model[5][i]
    t = np.arange(n) * 1.0
    if kind == FLAT or n == 0:
        return np.zeros(n)
    reach = C.RBF_REACH * width if kind == RBF else 0.0
    times, slopes = C._draw_knots(gap_mean, spread, seed, n - 1 + reach, slope_sd)
    return C._rbf(t, times, slopes, width) if kind == RBF else C._spline(t, times, slopes)


@njit(parallel=True, cache=True)
def _simulate(out, level_out, scale_out, starts, keys, model, shapes, sh, spread):
    _, _, _, _, _, _, sd, ar, level, scale, log_amplitude = model
    for i in prange(keys.size):
        n = starts[i + 1] - starts[i]
        x = trend(i, n, model)
        _reference(level_out[starts[i]:starts[i + 1]], scale_out[starts[i]:starts[i + 1]], x, i, model, spread)
        t = np.arange(n) * 1.0
        for m in range(shapes[0][i]):
            x += shape(t, i, m, shapes)
        # the irregular: sd * (unit-variance AR(1) of the shocks + jumps), as components.Irregular
        e = np.empty(n)
        st.fill_shocks(e, sh, i, keys[i])
        c, prev = math.sqrt(1 - ar[i] * ar[i]), e[0] if n else 0.0
        for s in range(n):  # x_0 = e_0, then x_t = ar x_{t-1} + sqrt(1 - ar^2) e_t (shocks.unit_ar1)
            prev = ar[i] * prev + c * e[s] if s else e[0]
            e[s] = prev
        st.add_jumps(e, sh, i, keys[i])
        for s in range(n):
            x[s] += sd[i] * e[s]
        if log_amplitude[i] > 0:
            out[starts[i]:starts[i + 1]] = scale[i] * np.exp(log_amplitude[i] * x)
        else:
            out[starts[i]:starts[i + 1]] = scale[i] * (level[i] + x)
