"""The augmentation steps. Each is a ``Step`` (core.py) with a prior of its own, by hand, and a
frozen settings dataclass drawn per series.

Sizes and thresholds are in units of the track's reference (the model's level and scale, see
core.py), never of anything measured on the finished series, so settings mean the same at any
length. Every step but ``Reverse`` keeps prefixes exact. Steps that only mark values missing are in
missingness.py.

| Step | What it does |
|---|---|
| Spikes | one-step outliers at random times |
| Flip | mirror around the model's level, or around zero (a sign flip) |
| Clip | floor and/or ceiling, hard or soft (saturating); thresholds from the reference, a causal running quantile, or a fixed value |
| Quantize | round to a grid, plainly or at random (up with probability equal to the remainder) |
| Reverse | time reversal (breaks prefixes and cause-before-effect) |
| Mix | a weighted blend with 1-2 more generated series (TSMixup) |
| Stretch | resample by a fixed factor (slower or faster) |
| Aggregate | sum or average blocks of steps |
| Warp | a random monotone map of the values (inverse Box-Cox, sinh-arcsinh) |
| Stuck | stretches where the value freezes |
| Dropout | stretches where the value drops to zero |
| LevelShift | permanent steps (or ratios) at random times |
| Smooth | trailing moving average or first-order lag |
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from .. import shocks
from .core import Context, Step, Track, log_uniform, running_quantile, running_quantiles

SIDES = ("lower", "upper")


def _check(cond: bool, settings, msg: str):
    if not cond:
        raise ValueError(f"{settings}: {msg}")


def _events(n: int, rate: float, rng) -> tuple[np.ndarray, np.ndarray]:
    """Steps where an event happens (each with probability ``rate``), and for each a fresh
    uniform to size it (``Noise.events``: one draw per event, the first n steps the same at
    any length)."""
    return rng.events(n, rate)


def _signed_laplace(v: np.ndarray, up: float) -> np.ndarray:
    """Unit-variance Laplace draws from uniforms v, positive with probability ``up``: the sign
    from v < up, the size (exponential, mean 1 / sqrt 2) from where v falls within its side."""
    pos = v < up
    w = np.where(pos, v / max(up, 1e-300), (v - up) / max(1 - up, 1e-300))
    return np.where(pos, 1.0, -1.0) * -np.log1p(-np.minimum(w, 1 - 1e-16)) / np.sqrt(2)


def _geometric_runs(n: int, rate: float, mean_duration: float, rng) -> np.ndarray:
    """A boolean mask of runs: each step starts a run with probability ``rate``; a run lasts a
    geometric number of steps (>= 1) with mean ``mean_duration``. The i-th run's duration comes
    from the i-th event's own uniform, so the mask's start doesn't depend on n; runs that
    overlap merge."""
    onsets, u = _events(n, rate, rng)
    p = 1.0 / max(mean_duration, 1.0)
    durations = np.maximum(np.ceil(np.log1p(-u) / np.log1p(-p)), 1).astype(np.int64) if p < 1 else np.ones(onsets.size, np.int64)
    return _cover(n, onsets, durations)


@njit(cache=True)
def _cover(n, onsets, durations):
    """True on the steps of each run (onsets[i] for durations[i] steps)."""
    mask = np.zeros(n, np.bool_)
    for a, d in zip(onsets, durations):
        mask[a:min(a + d, n)] = True
    return mask


@njit(cache=True)
def _hold(values, stuck):
    """Each stuck step shows the last value before it that wasn't stuck (the first value, if
    the series starts stuck)."""
    out, last = np.empty_like(values), 0
    for t in range(values.size):
        if not stuck[t]:
            last = t
        out[t] = values[last]
    return out


def _constant(a: np.ndarray, n: int) -> np.ndarray | None:
    """``a`` reshaped to n steps if all its values are equal (a model with a constant reference,
    e.g. a stationary one), else None. Saves work on the reference for steps that transform it."""
    if not len(a) or (a[0] != a[-1]) or np.any(a != a[0]):
        return None
    return np.full(n, a[0])


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, stop) of each run of True."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


# Spikes

@dataclass(frozen=True)
class SpikeSettings:
    """Each step gets a spike with probability ``rate``, of size scale_t * size * sign * |z|
    (z unit-variance Laplace, up with probability ``up``): one-step outliers."""

    rate: float
    size: float
    up: float = 0.5

    def check(self):
        _check(0 <= self.rate <= 1 and self.size >= 0 and 0 <= self.up <= 1, self, "need rate, up in [0, 1] and size >= 0")


class Spikes(Step):
    name = "spikes"
    PRIOR = {"rate": (0.001, 0.02), "size": (3.0, 10.0), "up": (0.25, 0.75)}
    param_types = (SpikeSettings,)

    def sample_params(self, rng):
        pr = self.prior
        return SpikeSettings(log_uniform(rng, pr["rate"]), log_uniform(rng, pr["size"]), float(rng.uniform(*pr["up"])))

    def apply(self, p, track, rng, context):
        hits, v = _events(len(track), p.rate, rng)
        if not hits.size:
            return track
        sizes = p.size * _signed_laplace(v, p.up)
        values = track.values.copy()
        values[hits] += sizes * track.scale[hits]
        return track.replace(values=values)


# Flip

@dataclass(frozen=True)
class FlipSettings:
    """y -> 2 c - y with c the model's level (``around="level"``) or 0 (``"zero"``, a sign flip).
    Around zero, a positive series turns negative."""

    around: str = "level"

    def check(self):
        _check(self.around in ("level", "zero"), self, "around must be level or zero")


class Flip(Step):
    name = "flip"
    PRIOR = {"around": {"level": 1.0, "zero": 0.0}}
    param_types = (FlipSettings,)

    def sample_params(self, rng):
        return FlipSettings(shocks.pick(rng, self.prior["around"]))

    def apply(self, p, track, rng, context):
        if p.around == "zero":
            return track.replace(values=-track.values, level=-track.level)
        return track.replace(values=2 * track.level - track.values)


# Clip

@dataclass(frozen=True)
class Bound:
    """One threshold. kind "reference": level_t + value * scale_t; "quantile": the causal running
    ``value``-quantile of the last ``window`` values (no clipping for the first ``min_count``
    steps); "absolute": the fixed ``value`` (e.g. 0). softness > 0 saturates smoothly over
    softness * scale_t instead of a flat cut (never quite reaching the bound)."""

    kind: str
    value: float
    softness: float = 0.0
    window: int = 256
    min_count: int = 16

    def check(self):
        _check(self.kind in ("reference", "quantile", "absolute") and self.softness >= 0, self,
               "kind must be reference, quantile or absolute, softness >= 0")
        if self.kind == "quantile":
            _check(0 <= self.value <= 1 and 1 <= self.min_count <= self.window, self, "need a quantile in [0, 1] and 1 <= min_count <= window")

    def threshold(self, track: Track, quantile: np.ndarray | None = None) -> np.ndarray:
        """The bound at each step (``quantile``: the running quantile, if already worked out)."""
        if self.kind == "reference":
            return track.level + self.value * track.scale
        if self.kind == "quantile":
            return running_quantile(track.values, self.value, self.window, self.min_count) if quantile is None else quantile
        return np.full(len(track), self.value)


@dataclass(frozen=True)
class ClipSettings:
    """A floor and / or a ceiling (None: no bound on that side). The floor is applied first."""

    lower: Bound | None = None
    upper: Bound | None = None

    def check(self):
        _check(self.lower is not None or self.upper is not None, self, "need at least one bound")
        for b in (self.lower, self.upper):
            if b is not None:
                b.check()


def _clip(y, bound: Bound, track: Track, side: str, quantile=None):
    c = bound.threshold(track, quantile)
    on = np.isfinite(c)
    c = np.where(on, c, y)
    if bound.softness > 0:
        w = bound.softness * track.scale
        out = c + w * np.logaddexp(0.0, (y - c) / w) if side == "lower" else c - w * np.logaddexp(0.0, (c - y) / w)
    else:
        out = np.maximum(y, c) if side == "lower" else np.minimum(y, c)
    return np.where(on, out, y)


class Clip(Step):
    name = "clip"
    # Sides: floor 40%, ceiling 30%, both 30%. Kind: 60% reference, 25% running quantile, 15%
    # absolute (a floor at 0 only; a ceiling has no natural absolute value). Reference
    # thresholds: floor at level + U(-2, 0.5) sd, ceiling at level + U(-0.5, 2) sd (when both,
    # the ceiling is at least 0.5 sd above the floor). Quantiles: floor U(0.02, 0.4), ceiling
    # U(0.6, 0.98), over windows LogU(32, 512) steps. 30% soft, over LogU(0.05, 0.5) sd.
    PRIOR = {"sides": {"lower": 0.4, "upper": 0.3, "both": 0.3},
             "kinds": {"reference": 0.6, "quantile": 0.25, "absolute": 0.15},
             "lower_sd": (-2.0, 0.5), "upper_sd": (-0.5, 2.0), "min_gap_sd": 0.5,
             "lower_q": (0.02, 0.4), "upper_q": (0.6, 0.98), "window": (32, 512),
             "soft_prob": 0.3, "softness": (0.05, 0.5)}
    param_types = (ClipSettings, Bound)

    def sample_params(self, rng):
        pr = self.prior
        sides = shocks.pick(rng, pr["sides"])
        lower = self._bound(rng, "lower") if sides in ("lower", "both") else None
        upper = self._bound(rng, "upper") if sides in ("upper", "both") else None
        if lower is not None and upper is not None and lower.kind == upper.kind == "reference":
            upper = Bound("reference", max(upper.value, lower.value + pr["min_gap_sd"]), upper.softness)
        return ClipSettings(lower, upper)

    def _bound(self, rng, side):
        pr = self.prior
        kinds = dict(pr["kinds"]) if side == "lower" else {k: v for k, v in pr["kinds"].items() if k != "absolute"}
        kind = shocks.pick(rng, kinds)
        softness = log_uniform(rng, pr["softness"]) if rng.random() < pr["soft_prob"] else 0.0
        if kind == "reference":
            return Bound(kind, float(rng.uniform(*pr[f"{side}_sd"])), softness)
        if kind == "quantile":
            return Bound(kind, float(rng.uniform(*pr[f"{side}_q"])), softness, int(round(log_uniform(rng, pr["window"]))))
        return Bound(kind, 0.0, softness)

    def apply(self, p, track, rng, context):
        return self.apply_rows([p], [track], [rng], [context])[0]

    def apply_rows(self, settings, tracks, noises, contexts):
        """Floors, then ceilings (measured on the floored values), each over all the rows, with
        the rows' running quantiles worked out together in one parallel compiled loop."""
        ys = [t.values for t in tracks]
        for side in SIDES:
            rows = [i for i, p in enumerate(settings) if getattr(p, side) is not None]
            bounds = [getattr(settings[i], side) for i in rows]
            on = [(i, b) for i, b in zip(rows, bounds) if b.kind == "quantile"]
            found = running_quantiles([ys[i] for i, _ in on], [b.value for _, b in on], [b.window for _, b in on],
                                      [b.min_count for _, b in on])
            quantiles = {i: q for (i, _), q in zip(on, found)}
            for i, b in zip(rows, bounds):
                ys[i] = _clip(ys[i], b, tracks[i].replace(values=ys[i]), side, quantiles.get(i))
        return [t.replace(values=y) for t, y in zip(tracks, ys)]


# Quantize

@dataclass(frozen=True)
class QuantizeSettings:
    """Round to multiples of ``step`` (times the reference scale at t = 0 when ``relative``,
    else in the series' own units): plainly, or at random (up with probability equal to the
    remainder, so a level of 0.3 gives scattered 1s rather than a flat 0)."""

    step: float
    stochastic: bool = False
    relative: bool = True

    def check(self):
        _check(self.step > 0, self, "need step > 0")


class Quantize(Step):
    name = "quantize"
    # Step LogU(0.005, 1) reference sds: from sensor resolution to coarse counts. 50% random rounding.
    PRIOR = {"step": (0.005, 1.0), "stochastic_prob": 0.5}
    param_types = (QuantizeSettings,)

    def sample_params(self, rng):
        return QuantizeSettings(log_uniform(rng, self.prior["step"]), bool(rng.random() < self.prior["stochastic_prob"]))

    def apply(self, p, track, rng, context):
        if not len(track):
            return track
        step = p.step * track.scale[0] if p.relative else p.step
        x = track.values / step
        u = rng.random(len(track))
        q = np.floor(x) + (u < x - np.floor(x)) if p.stochastic else np.round(x)
        return track.replace(values=q * step)


# Reverse

@dataclass(frozen=True)
class ReverseSettings:
    """Time reversal. No settings."""

    def check(self):
        pass


class Reverse(Step):
    """Time reversal. Breaks prefixes (a reversed short series isn't the start of a reversed
    long one) and turns causes into effects, so keep it out of anything relying on either
    (prefix-based training, the categorical generator's linked series)."""

    name = "reverse"
    prefix_exact = False
    param_types = (ReverseSettings,)

    def sample_params(self, rng):
        return ReverseSettings()

    def apply(self, p, track, rng, context):
        return Track(*(a[::-1].copy() for a in (track.values, track.observed, track.level, track.scale)))


# Mix

@dataclass(frozen=True)
class MixSettings:
    """TSMixup (Chronos): y = a_0 * sum_i w_i x_i / a_i over the series and len(seeds) more,
    each x_i scaled by a_i = sqrt(level_i(0)^2 + scale_i(0)^2) (its reference at t = 0, so the
    blend is in the first series' units). Extra series i is ``sources[i]``'s generate(n, seeds[i])
    ("" for the series' own generator); weights[0] is the series' own."""

    weights: tuple[float, ...]
    seeds: tuple[int, ...]
    sources: tuple[str, ...]

    def check(self):
        _check(len(self.weights) == len(self.seeds) + 1 == len(self.sources) + 1 and min(self.weights) >= 0
               and sum(self.weights) > 0, self, "need one weight per series, >= 0 and not all 0, and a source per seed")


class Mix(Step):
    name = "mix"
    # 2 series (70%) or 3; weights Dirichlet(1.5) as in Chronos. sources: generator names to
    # draw the extra series from, uniformly ("" = the series' own generator).
    PRIOR = {"extra": {1: 0.7, 2: 0.3}, "alpha": 1.5, "sources": ("",)}
    param_types = (MixSettings,)

    def sample_params(self, rng):
        k = shocks.pick(rng, self.prior["extra"])
        weights = rng.dirichlet(np.full(k + 1, self.prior["alpha"]))
        seeds = rng.integers(2**63, size=k)
        srcs = self.prior["sources"]
        sources = tuple(srcs[int(i)] for i in rng.integers(len(srcs), size=k))
        return MixSettings(tuple(float(w) for w in weights), tuple(int(s) for s in seeds), sources)

    def apply(self, p, track, rng, context):
        from .core import initial_track

        n = len(track)
        tracks = [track]
        for seed, source in zip(p.seeds, p.sources):
            gen = context.generator if source == "" else _generator(source)
            s = gen.generate(n, seed)
            tracks.append(initial_track(gen, s.params, s.values))
        if n == 0:
            return track
        a = [float(np.hypot(t.level[0], t.scale[0])) or 1.0 for t in tracks]
        w = np.asarray(p.weights) / sum(p.weights)
        c = a[0] * w / np.asarray(a)
        values = sum(ci * t.values for ci, t in zip(c, tracks))
        level = sum(ci * t.level for ci, t in zip(c, tracks))
        scale = np.sqrt(sum((ci * t.scale) ** 2 for ci, t in zip(c, tracks)))
        observed = np.logical_and.reduce([t.observed for t in tracks])
        return Track(values, observed, level, np.maximum(scale, 1e-12))


# Stretch

@dataclass(frozen=True)
class StretchSettings:
    """Resample by ``factor``: output step t is the input at t / factor, linearly interpolated.
    factor > 1 slows the series down (smoother, longer cycles), < 1 speeds it up."""

    factor: float

    def check(self):
        _check(self.factor > 0, self, "need factor > 0")


class Stretch(Step):
    name = "stretch"
    PRIOR = {"factor": (0.25, 4.0)}  # LogU
    param_types = (StretchSettings,)

    def sample_params(self, rng):
        return StretchSettings(log_uniform(rng, self.prior["factor"]))

    def input_length(self, p, n):
        return int(np.floor((n - 1) / p.factor)) + 2 if n else 0

    def apply(self, p, track, rng, context):
        m = len(track)
        n = context.length
        if n is None:  # the longest output the input allows
            n = int(np.floor(max(m - 2, 0) * p.factor)) + 1 if m >= 2 else 0
            while self.input_length(p, n + 1) <= m:
                n += 1
        if self.input_length(p, n) > m:
            raise ValueError(f"stretch by {p.factor} needs {self.input_length(p, n)} steps for {n}, got {m}")
        pos = np.arange(n) / p.factor
        lo = np.minimum(pos.astype(np.int64), max(m - 1, 0))
        hi = np.minimum(lo + 1, m - 1)
        w = pos - lo

        def at(a):
            a_lo = a[lo]
            return a_lo + w * (a[hi] - a_lo)

        level, scale = (_constant(track.level, n), _constant(track.scale, n))
        return Track(at(track.values), track.observed[lo] & track.observed[hi],
                     at(track.level) if level is None else level, at(track.scale) if scale is None else scale)


# Aggregate

@dataclass(frozen=True)
class AggregateSettings:
    """Each output step is the sum (or mean) of ``block`` input steps: a coarser frequency.
    Summing a low positive level gives count-like data. A block is observed if all of it is."""

    block: int
    how: str = "sum"

    def check(self):
        _check(self.block >= 1 and self.how in ("sum", "mean"), self, "need block >= 1 and how sum or mean")


class Aggregate(Step):
    name = "aggregate"
    PRIOR = {"block": (2, 24), "how": {"sum": 0.5, "mean": 0.5}}  # block: LogU, rounded
    param_types = (AggregateSettings,)

    def sample_params(self, rng):
        return AggregateSettings(int(round(log_uniform(rng, self.prior["block"]))), shocks.pick(rng, self.prior["how"]))

    def input_length(self, p, n):
        return n * p.block

    def apply(self, p, track, rng, context):
        b = p.block
        n = len(track) // b if context.length is None else context.length

        def blocks(a):
            return a[:n * b].reshape(n, b)

        k = 1.0 if p.how == "sum" else 1 / b
        values = blocks(track.values).sum(axis=1) * k
        # the spread of a sum of b roughly independent values grows like sqrt(b) (an upper
        # bound would be b, for perfectly correlated ones)
        lvl, scl = _constant(track.level, n), _constant(track.scale, n)
        level = blocks(track.level).sum(axis=1) * k if lvl is None else lvl * b * k
        scale = np.sqrt(np.einsum("ij,ij->i", blocks(track.scale), blocks(track.scale))) * k if scl is None else scl * np.sqrt(b) * k
        observed = blocks(track.observed).all(axis=1) if not track.observed.all() else np.ones(n, bool)
        return Track(values, observed, level, scale)


# Warp

@dataclass(frozen=True)
class WarpSettings:
    """A monotone map of u = gain * (y - level(0)) / scale(0) (the reference at t = 0, so a trend
    stays a trend). "boxcox": y = scale(0) * max(1 + lam u, 0) ^ (1 / lam), the inverse Box-Cox
    transform (exp(u) at lam = 0): positive and right-skewed like prices or demand, with exact
    zeros below -1 / lam. "sinh_arcsinh": y = level(0) + scale(0) (sinh(tail * asinh(u) + skew) -
    sinh(skew)) (Jones & Pewsey 2009): skew and heavier (tail > 1) or lighter tails, unbounded.
    The argument of exp / sinh is softly capped at +-20 so values stay finite."""

    kind: str
    gain: float = 1.0
    lam: float = 0.0
    tail: float = 1.0
    skew: float = 0.0

    def check(self):
        _check(self.kind in ("boxcox", "sinh_arcsinh") and self.gain > 0 and 0 <= self.lam <= 1 and self.tail > 0, self,
               "need kind boxcox or sinh_arcsinh, gain > 0, lam in [0, 1], tail > 0")

    def __call__(self, y, level0, scale0):
        u = self.gain * (y - level0) / scale0
        if self.kind == "boxcox":
            if self.lam == 0:
                return scale0 * np.exp(_softcap(u))
            return scale0 * np.exp(_softcap(np.log(np.maximum(1 + self.lam * u, 0.0) + 1e-300) / self.lam))
        return level0 + scale0 * (np.sinh(_softcap(self.tail * np.arcsinh(u) + self.skew)) - np.sinh(self.skew))


def _softcap(x, cap=20.0):
    return cap * np.tanh(x / cap)


class Warp(Step):
    name = "warp"
    # 60% inverse Box-Cox (40% of those exp, else lam U(0.1, 0.9)), 40% sinh-arcsinh (tail
    # LogU(0.5, 2), skew U(-1, 1)); gain LogU(0.2, 1.5).
    PRIOR = {"kinds": {"boxcox": 0.6, "sinh_arcsinh": 0.4}, "gain": (0.2, 1.5), "exp_prob": 0.4, "lam": (0.1, 0.9),
             "tail": (0.5, 2.0), "skew": (-1.0, 1.0)}
    param_types = (WarpSettings,)

    def sample_params(self, rng):
        pr = self.prior
        kind, gain = shocks.pick(rng, pr["kinds"]), log_uniform(rng, pr["gain"])
        if kind == "boxcox":
            lam = 0.0 if rng.random() < pr["exp_prob"] else float(rng.uniform(*pr["lam"]))
            return WarpSettings(kind, gain, lam=lam)
        return WarpSettings(kind, gain, tail=log_uniform(rng, pr["tail"]), skew=float(rng.uniform(*pr["skew"])))

    def apply(self, p, track, rng, context):
        if not len(track):
            return track
        l0, s0 = track.level[0], track.scale[0]
        n = len(track)
        lvl, scl = _constant(track.level, n), _constant(track.scale, n)
        if lvl is not None and scl is not None:  # a constant reference: warp three numbers, not three arrays
            lvl, lo, hi = p(np.array([l0, l0 - s0, l0 + s0]), l0, s0)
            level, scale = np.full(n, lvl), np.full(n, max(abs(hi - lo) / 2, 1e-12 * s0))
        else:
            level = p(track.level, l0, s0)
            scale = np.maximum(np.abs(p(track.level + track.scale, l0, s0) - p(track.level - track.scale, l0, s0)) / 2, 1e-12 * s0)
        return track.replace(values=p(track.values, l0, s0), level=level, scale=scale)


# Sensor faults

@dataclass(frozen=True)
class FaultSettings:
    """Fault runs: each step starts one with probability ``rate``, lasting a geometric number of
    steps with mean ``duration``."""

    rate: float
    duration: float

    def check(self):
        _check(0 <= self.rate <= 1 and self.duration >= 1, self, "need rate in [0, 1] and duration >= 1")


@dataclass(frozen=True)
class StuckSettings(FaultSettings):
    """The value freezes at the one before the run (the first value if the run starts at t = 0)."""


@dataclass(frozen=True)
class DropoutSettings(FaultSettings):
    """The value drops to ``value`` (0) and the sensor still reports it: observed stays True."""

    value: float = 0.0


class _Fault(Step):
    settings = FaultSettings

    def sample_params(self, rng):
        return self.settings(log_uniform(rng, self.prior["rate"]), log_uniform(rng, self.prior["duration"]))

    def runs(self, p, track, rng):
        return _geometric_runs(len(track), p.rate, p.duration, rng)


class Stuck(_Fault):
    name = "stuck"
    PRIOR = {"rate": (1e-4, 5e-3), "duration": (3.0, 100.0)}  # LogU per step; mean run length LogU
    param_types = (StuckSettings,)
    settings = StuckSettings

    def apply(self, p, track, rng, context):
        stuck = self.runs(p, track, rng)
        if not stuck.any():
            return track
        return track.replace(values=_hold(track.values, stuck))


class Dropout(_Fault):
    name = "dropout"
    PRIOR = {"rate": (1e-4, 5e-3), "duration": (1.0, 30.0)}
    param_types = (DropoutSettings,)
    settings = DropoutSettings

    def apply(self, p, track, rng, context):
        return track.replace(values=np.where(self.runs(p, track, rng), p.value, track.values))


# Level shifts

@dataclass(frozen=True)
class LevelShiftSettings:
    """Permanent breaks: each step has one with probability ``rate``. "add": the level moves by
    size * z * scale_t at that step (z unit-variance Laplace); "multiply": the series from then
    on is multiplied by exp(size * z) (for positive series)."""

    rate: float
    size: float
    mode: str = "add"

    def check(self):
        _check(0 <= self.rate <= 1 and self.size >= 0 and self.mode in ("add", "multiply"), self,
               "need rate in [0, 1], size >= 0 and mode add or multiply")


class LevelShift(Step):
    name = "level_shift"
    # rate LogU(2e-4, 5e-3) per step; 70% additive with size LogU(0.5, 5) sd, 30% multiplicative
    # with log size LogU(0.05, 0.7).
    PRIOR = {"rate": (2e-4, 5e-3), "modes": {"add": 0.7, "multiply": 0.3}, "add_size": (0.5, 5.0),
             "multiply_size": (0.05, 0.7)}
    param_types = (LevelShiftSettings,)

    def sample_params(self, rng):
        pr = self.prior
        rate, mode = log_uniform(rng, pr["rate"]), shocks.pick(rng, pr["modes"])
        return LevelShiftSettings(rate, log_uniform(rng, pr[f"{mode}_size"]), mode)

    def apply(self, p, track, rng, context):
        n = len(track)
        hits, v = _events(n, p.rate, rng)
        if not hits.size:
            return track
        jumps = np.zeros(n)
        jumps[hits] = p.size * _signed_laplace(v, 0.5)
        if p.mode == "add":
            shift = np.cumsum(jumps * track.scale)
            return track.replace(values=track.values + shift, level=track.level + shift)
        factor = np.exp(np.minimum(np.cumsum(jumps), 50.0))
        return track.replace(values=track.values * factor, level=track.level * factor, scale=track.scale * factor)


# Smoothing

@dataclass(frozen=True)
class SmoothSettings:
    """A causal filter: "mean", the trailing mean of the last ``window`` steps (fewer at the
    start); "lag", a first-order lag y'_t = y'_{t-1} + a (y_t - y'_{t-1}) with half-life
    ``half_life`` steps, started at y_0 (a slow sensor, a reported rolling figure)."""

    kind: str
    window: int = 1
    half_life: float = 1.0

    def check(self):
        _check(self.kind in ("mean", "lag") and self.window >= 1 and self.half_life > 0, self,
               "need kind mean or lag, window >= 1 and half_life > 0")


class Smooth(Step):
    name = "smooth"
    PRIOR = {"kinds": {"mean": 0.5, "lag": 0.5}, "window": (2, 12), "half_life": (0.5, 10.0)}  # LogU
    param_types = (SmoothSettings,)

    def sample_params(self, rng):
        pr = self.prior
        kind = shocks.pick(rng, pr["kinds"])
        if kind == "mean":
            return SmoothSettings(kind, window=int(round(log_uniform(rng, pr["window"]))))
        return SmoothSettings(kind, half_life=log_uniform(rng, pr["half_life"]))

    def apply(self, p, track, rng, context):
        y = track.values
        if not len(y):
            return track
        if p.kind == "mean":
            c = np.concatenate([[0.0], np.cumsum(y)])
            i = np.arange(1, len(y) + 1)
            k = np.minimum(i, p.window)
            return track.replace(values=(c[i] - c[i - k]) / k)
        a = 1 - 2.0 ** (-1 / p.half_life)
        from scipy.signal import lfilter

        out, _ = lfilter([a], [1, -(1 - a)], y, zi=[(1 - a) * y[0]])
        return track.replace(values=out)


_GENERATORS: dict = {}


def _generator(name):
    """A registered generator with its default prior, made once."""
    if name not in _GENERATORS:
        from .. import REGISTRY
        _GENERATORS[name] = REGISTRY[name]()
    return _GENERATORS[name]


# The steps that change values; the ones that only mark gaps are in missingness.py, and
# ``generators.augment.STEPS`` has both.
TRANSFORMS: dict[str, type[Step]] = {s.name: s for s in (Spikes, Flip, Clip, Quantize, Reverse, Mix, Stretch, Aggregate,
                                                         Warp, Stuck, Dropout, LevelShift, Smooth)}
