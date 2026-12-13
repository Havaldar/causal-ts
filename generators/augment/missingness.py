"""Missingness: steps that only mark values unobserved (``Track.observed``), leaving the values
in place, never NaN. ``AugmentedSeries.masked()`` gives the NaN view.

Gaps have causes, and each step is one cause, with a prior of its own (by hand):

| Step | Cause | Real case |
|---|---|---|
| RandomMissing | each step drops with a fixed chance (missing completely at random) | lost packets, typos |
| Missing | stretches from a two-state chain, observed <-> missing, with a heavy-tailed gap length | sensor and cloud outages: mostly brief, the odd long one |
| ScheduledGaps | a window repeating every period, or every k-th step | nights, weekends, market closures, a meter read every k-th step |
| StateGaps | gaps while another variable is in some states (a categorical chain) | no readings while a machine is off or the network is down |
| ValueGaps | gaps where the value itself is past a threshold | a sensor out of range, small sales not recorded (missing not at random) |
| LateStart | nothing observed before a start step | a store that opened later, a newly listed stock |
| ReportingRate | coarse reporting turning finer (or the reverse) at a change step | monthly figures that became weekly |
| Missingness | several of the above at once, each on or off per series | |

As with the other steps, settings never depend on the series' length, thresholds come from the
track's reference (the model's level and scale, never the finished series), and every draw is one
per step (or per window, per run) from a stream of its own, so prefixes stay exact.

``Missing`` reuses the categorical generator's dwell laws (``categorical.generator._hazard``):
the observed state lasts a geometric time and the missing state a Lomax, Weibull or geometric one
with a short mean, optionally capped at ``max_gap`` steps so a gap never lasts forever.
``StateGaps`` runs a whole categorical chain (``Categorical.simulate_paths``), or, when the series
being augmented is itself categorical, uses its own states.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numba import njit

from .. import shocks
from ..categorical.generator import LAWS, Categorical, CategoricalModel, CategoricalSeries, Dwell, _hazard
from .core import Context, Step, Track, log_uniform
from .steps import _check


def _int_log_uniform(rng, bounds) -> int:
    return int(round(log_uniform(rng, bounds)))


# Completely at random

@dataclass(frozen=True)
class RandomMissingSettings:
    """Each step is missing with probability ``rate``, independently of everything."""

    rate: float

    def check(self):
        _check(0 <= self.rate <= 1, self, "need rate in [0, 1]")


class RandomMissing(Step):
    name = "random_missing"
    PRIOR = {"rate": (0.002, 0.2)}  # LogU
    param_types = (RandomMissingSettings,)

    def sample_params(self, rng):
        return RandomMissingSettings(log_uniform(rng, self.prior["rate"]))

    def apply(self, p, track, rng, context):
        if p.rate <= 0:
            return track
        return track.replace(observed=track.observed & (rng.random(len(track)) >= p.rate))


# Stretches: a two-state chain

@dataclass(frozen=True)
class MissingSettings:
    """Stretches from a chain with two states, observed and missing, starting observed. An
    observed stretch lasts a geometric time with mean ``observed`` steps; a gap lasts a time from
    ``law`` (geometric, weibull with shape ``shape`` or lomax with tail index ``shape``, as in the
    categorical generator) with mean ``missing`` steps, cut at ``max_gap`` steps (0: no cut).
    Lomax and Weibull below shape 1 give mostly short gaps and the odd very long one."""

    observed: float
    missing: float
    law: str = "geometric"
    shape: float = 1.0
    max_gap: int = 0

    def check(self):
        _check(self.observed >= 1 and self.missing >= 1 and self.max_gap >= 0, self,
               "need mean stretches >= 1 and max_gap >= 0")
        Dwell(self.law, (self.missing,), self.shape).check(1)

    def scale(self) -> float:
        return float(Dwell(self.law, (self.missing,), self.shape).scales()[0])


@njit(cache=True)
def _two_state(u, leave_observed, law, scale, shape, max_gap):
    """True where missing. Step t > 0 switches state where u[t] < the hazard of the current
    stretch (its length so far tau): 1 / mean for observed, the dwell law for missing."""
    n = u.size
    out = np.zeros(n, np.bool_)
    missing, tau = False, 1
    for t in range(1, n):
        if missing:
            h = 1.0 if (max_gap > 0 and tau >= max_gap) else _hazard(law, scale, shape, tau)
        else:
            h = leave_observed
        if u[t] < h:
            missing, tau = not missing, 1
        else:
            tau += 1
        out[t] = missing
    return out


class Missing(Step):
    name = "missing"
    # Observed stretches LogU(30, 3000) steps. Gaps: mean LogU(1.5, 50); lomax 50% (tail index
    # U(1.2, 2.5)), weibull 25% (shape U(0.4, 0.9)), geometric 25%; cut at LogU(3, 30) times the
    # mean half the time.
    PRIOR = {"observed": (30.0, 3000.0), "missing": (1.5, 50.0),
             "laws": {"lomax": 0.5, "weibull": 0.25, "geometric": 0.25},
             "lomax_shape": (1.2, 2.5), "weibull_shape": (0.4, 0.9), "cap_prob": 0.5, "cap": (3.0, 30.0)}
    param_types = (MissingSettings,)

    def sample_params(self, rng):
        pr = self.prior
        observed, missing = log_uniform(rng, pr["observed"]), log_uniform(rng, pr["missing"])
        law = shocks.pick(rng, pr["laws"])
        shape = 1.0 if law == "geometric" else float(rng.uniform(*pr[f"{law}_shape"]))
        cap = rng.random() < pr["cap_prob"]
        max_gap = max(2, int(math.ceil(missing * log_uniform(rng, pr["cap"])))) if cap else 0
        return MissingSettings(observed, missing, law, shape, max_gap)

    def gaps(self, p: MissingSettings, n: int, rng) -> np.ndarray:
        return _two_state(rng.random(n), 1.0 / p.observed, LAWS.index(p.law), p.scale(), float(p.shape), int(p.max_gap))

    def apply(self, p, track, rng, context):
        return track.replace(observed=track.observed & ~self.gaps(p, len(track), rng))


# Scheduled gaps

@dataclass(frozen=True)
class Window:
    """Steps t with (t + offset) mod period < length are missing: one window per period. Each
    window is kept (observed after all) with probability ``skip``: the odd night the logger ran."""

    period: int
    length: int
    offset: int = 0
    skip: float = 0.0

    def check(self):
        _check(self.period >= 1 and 0 <= self.length <= self.period and self.offset >= 0 and 0 <= self.skip <= 1,
               self, "need period >= 1, 0 <= length <= period, offset >= 0 and skip in [0, 1]")


@dataclass(frozen=True)
class ScheduleSettings:
    """Gaps on a calendar: the union of ``windows`` (e.g. nights and weekends together)."""

    pattern: str
    windows: tuple[Window, ...]

    def check(self):
        for w in self.windows:
            w.check()


# Patterns: (period, missing length) per window. Lengths given as a range are drawn per series.
PATTERNS = {
    "every_k": None,                                      # every k-th step missing, k U{2..12}
    "nights_hourly": ((24, (6, 12)),),                    # hourly data, nights off
    "weekends_daily": ((7, 2),),                          # daily data, Saturday and Sunday
    "weekends_hourly": ((168, 48),),
    "nights_and_weekends_hourly": ((24, (6, 12)), (168, 48)),
    "market_minutes": ((1440, 1050), (10080, 2880)),      # minute data: 6.5 trading hours a day, 5 days
    "market_hourly": ((24, 17), (168, 48)),               # hourly bars: 7 trading hours, 5 days
    "nights_quarter_hourly": ((96, (24, 48)),),           # 15-minute data
    "shifts": "shifts",                                    # a generic duty cycle: period LogU(4, 500), off share U(0.1, 0.6)
}


class ScheduledGaps(Step):
    name = "scheduled"
    PRIOR = {"patterns": {"every_k": 0.15, "nights_hourly": 0.12, "weekends_daily": 0.15, "weekends_hourly": 0.08,
                          "nights_and_weekends_hourly": 0.1, "market_minutes": 0.08, "market_hourly": 0.07,
                          "nights_quarter_hourly": 0.07, "shifts": 0.18},
             "every": (2, 12), "shift_period": (4.0, 500.0), "shift_off": (0.1, 0.6),
             "skip_prob": 0.2, "skip": (0.02, 0.3)}  # 20% of series keep U(0.02, 0.3) of their windows
    param_types = (ScheduleSettings, Window)

    def sample_params(self, rng):
        pr = self.prior
        pattern = shocks.pick(rng, pr["patterns"])
        skip = float(rng.uniform(*pr["skip"])) if rng.random() < pr["skip_prob"] else 0.0
        if pattern == "every_k":
            k = int(rng.integers(pr["every"][0], pr["every"][1] + 1))
            shapes = ((k, 1),)
        elif pattern == "shifts":
            period = max(2, _int_log_uniform(rng, pr["shift_period"]))
            shapes = ((period, max(1, int(round(period * rng.uniform(*pr["shift_off"]))))),)
        else:
            shapes = tuple((period, int(rng.integers(length[0], length[1] + 1)) if isinstance(length, tuple) else length)
                           for period, length in PATTERNS[pattern])
        # One phase for the whole calendar (the series starts at a random hour of a random day).
        u = rng.random()
        windows = tuple(Window(period, length, int(u * max(period for period, _ in shapes)) % period, skip)
                        for period, length in shapes)
        return ScheduleSettings(pattern, windows)

    def apply(self, p, track, rng, context):
        n = len(track)
        gaps = np.zeros(n, bool)
        if not n:
            return track
        t = np.arange(n)
        streams = rng.spawn(len(p.windows)) if p.windows else []
        for w, r in zip(p.windows, streams):
            if w.length == 0:
                continue
            phase = t + w.offset
            inside = (phase % w.period) < w.length
            if w.skip > 0:
                occurrence = phase // w.period
                kept = r.random(int(occurrence[-1]) + 1) < w.skip  # one draw per window, in order
                inside &= ~kept[occurrence]
            gaps |= inside
        return track.replace(observed=track.observed & ~gaps)


# Gaps driven by another variable

@dataclass(frozen=True)
class StateGapSettings:
    """Missing while a categorical chain is in some states: the ``count`` states with the
    ``rule``-most numeric effect ("lowest" level: off, fault, offline; "highest"; "shortest" mean
    dwell: rare short states), each step in them missing with probability ``prob``. The chain is
    ``chain`` run from ``seed``, or, with ``own`` and a categorical series of the same length
    being augmented, that series' own states (its model picks the states then)."""

    rule: str
    count: int
    prob: float
    chain: CategoricalModel
    seed: int
    own: bool = False

    def check(self):
        _check(self.rule in ("lowest", "highest", "shortest") and self.count >= 1 and 0 <= self.prob <= 1, self,
               "need rule lowest, highest or shortest, count >= 1 and prob in [0, 1]")
        self.chain.check()


def gap_states(model: CategoricalModel, rule: str, count: int) -> np.ndarray:
    """The states marked missing: ``count`` of them (at most all but one) by ``rule``."""
    k = model.n_states
    if rule == "shortest":
        key = np.asarray(model.dwell.means, float)
    else:
        key = np.array([e.level for e in model.numeric.effects])
        key = key if rule == "lowest" else -key
    return np.argsort(key, kind="stable")[:min(count, k - 1)]


class StateGaps(Step):
    name = "state_gaps"
    # Rule lowest 60%, shortest 25%, highest 15%; one state 75%, two 25%; prob 1 for 60%, else
    # U(0.5, 1); the series' own states when it is categorical, 70%; otherwise a chain of its own.
    PRIOR = {"rules": {"lowest": 0.6, "shortest": 0.25, "highest": 0.15}, "two_states": 0.25,
             "always": 0.6, "prob": (0.5, 1.0), "own_prob": 0.7,
             # The driving chain's prior: the categorical generator's, with less drift and no
             # feedback or events (only its states matter here, and they are then cheap to run).
             "chain": {"drift_prob": 0.3, "feedback_prob": 0.0, "event_prob": 0.0}}
    param_types = (StateGapSettings, *Categorical.param_types.values())

    def __init__(self, prior: dict | None = None):
        super().__init__(prior)
        self.prior = {**self.prior, "chain": {**self.PRIOR["chain"], **(prior or {}).get("chain", {})}}
        self.chains = Categorical(self.prior["chain"])

    def sample_params(self, rng):
        pr = self.prior
        rule = shocks.pick(rng, pr["rules"])
        count = 2 if rng.random() < pr["two_states"] else 1
        prob = 1.0 if rng.random() < pr["always"] else float(rng.uniform(*pr["prob"]))
        own = bool(rng.random() < pr["own_prob"])
        seed = int(rng.integers(2**63))
        return StateGapSettings(rule, count, prob, self.chains.sample_params(rng), seed, own)

    def states(self, p: StateGapSettings, n: int, context: Context) -> tuple[np.ndarray, CategoricalModel]:
        base = getattr(context, "base", None)
        if p.own and isinstance(base, CategoricalSeries) and len(base.states) == n:
            return base.states, base.params
        states, _ = self.chains.simulate_paths(p.chain, n, np.random.default_rng(p.seed), numeric=False)
        return states, p.chain

    def apply(self, p, track, rng, context):
        n = len(track)
        if not n:
            return track
        states, model = self.states(p, n, context)
        gaps = np.isin(states, gap_states(model, p.rule, p.count))
        if p.prob < 1:
            gaps &= rng.random(n) < p.prob
        return track.replace(observed=track.observed & ~gaps)


# Gaps driven by the value

@dataclass(frozen=True)
class ValueGapSettings:
    """Missing where the value is past level_t + z * scale_t ("above": a sensor out of range;
    "below": small values not recorded), with probability ``prob`` there. softness > 0 makes the
    chance rise smoothly, prob * sigmoid(distance past the threshold / (softness * scale_t)),
    instead of a hard cut."""

    side: str
    z: float
    prob: float = 1.0
    softness: float = 0.0

    def check(self):
        _check(self.side in ("above", "below") and 0 <= self.prob <= 1 and self.softness >= 0, self,
               "need side above or below, prob in [0, 1] and softness >= 0")


class ValueGaps(Step):
    name = "value_gaps"
    # above / below 50 / 50; z U(0.5, 2.5) above, U(-2.5, -0.5) below; prob 1 for 70%, else
    # U(0.3, 1); soft half the time over LogU(0.05, 1) sd.
    PRIOR = {"sides": {"above": 0.5, "below": 0.5}, "z": (0.5, 2.5), "always": 0.7, "prob": (0.3, 1.0),
             "soft_prob": 0.5, "softness": (0.05, 1.0)}
    param_types = (ValueGapSettings,)

    def sample_params(self, rng):
        pr = self.prior
        side = shocks.pick(rng, pr["sides"])
        z = float(rng.uniform(*pr["z"])) * (1 if side == "above" else -1)
        prob = 1.0 if rng.random() < pr["always"] else float(rng.uniform(*pr["prob"]))
        softness = log_uniform(rng, pr["softness"]) if rng.random() < pr["soft_prob"] else 0.0
        return ValueGapSettings(side, z, prob, softness)

    def apply(self, p, track, rng, context):
        n = len(track)
        if not n:
            return track
        past = (track.values - (track.level + p.z * track.scale)) * (1 if p.side == "above" else -1)
        if p.softness > 0:
            chance = p.prob / (1 + np.exp(-np.clip(past / (p.softness * track.scale), -50, 50)))
        else:
            chance = np.where(past > 0, p.prob, 0.0)
        u = rng.random(n) if (p.softness > 0 or p.prob < 1) else np.zeros(n)
        gaps = u < chance
        return track.replace(observed=track.observed & ~gaps)


# Late starts

@dataclass(frozen=True)
class LateStartSettings:
    """Nothing is observed before step ``start``: the history begins partway through."""

    start: int

    def check(self):
        _check(self.start >= 0, self, "need start >= 0")


class LateStart(Step):
    name = "late_start"
    PRIOR = {"start": (5.0, 1000.0)}  # LogU steps
    param_types = (LateStartSettings,)

    def sample_params(self, rng):
        return LateStartSettings(_int_log_uniform(rng, self.prior["start"]))

    def apply(self, p, track, rng, context):
        if p.start <= 0:
            return track
        observed = track.observed.copy()
        observed[:p.start] = False
        return track.replace(observed=observed)


# Reporting rate

@dataclass(frozen=True)
class ReportingSettings:
    """Before step ``change`` only every ``before``-th step is reported ((t + offset) mod before
    == 0), from it on every ``after``-th: before > after is coarse reporting turning finer
    (monthly figures that became weekly), before < after the reverse. how "point" reports the
    value at that step; "mean" reports the trailing mean of the stride ending there (a monthly
    average rather than a month-end reading)."""

    before: int
    after: int
    change: int
    offset: int = 0
    how: str = "point"

    def check(self):
        _check(self.before >= 1 and self.after >= 1 and self.change >= 0 and self.offset >= 0
               and self.how in ("point", "mean"), self,
               "need strides >= 1, change >= 0, offset >= 0 and how point or mean")


class ReportingRate(Step):
    name = "reporting_rate"
    # Coarse stride LogU(2, 30); fine stride 1 for 75%, else U{2..coarse-1}; change at LogU(20, 2000);
    # 20% go the other way (fine turning coarse); 40% report stride means.
    PRIOR = {"coarse": (2.0, 30.0), "finest": 0.75, "change": (20.0, 2000.0), "coarser_later": 0.2,
             "hows": {"point": 0.6, "mean": 0.4}}
    param_types = (ReportingSettings,)

    def sample_params(self, rng):
        pr = self.prior
        coarse = max(2, _int_log_uniform(rng, pr["coarse"]))
        fine = 1 if (rng.random() < pr["finest"] or coarse == 2) else int(rng.integers(2, coarse))
        change = _int_log_uniform(rng, pr["change"])
        before, after = (fine, coarse) if rng.random() < pr["coarser_later"] else (coarse, fine)
        offset = int(rng.integers(0, before))
        return ReportingSettings(before, after, change, offset, shocks.pick(rng, pr["hows"]))

    def apply(self, p, track, rng, context):
        n = len(track)
        if not n:
            return track
        t = np.arange(n)
        stride = np.where(t < p.change, p.before, p.after)
        reported = (t + p.offset) % stride == 0
        values = track.values
        if p.how == "mean" and (p.before > 1 or p.after > 1):
            c = np.concatenate([[0.0], np.cumsum(values)])
            k = np.minimum(stride, t + 1)
            means = (c[t + 1] - c[t + 1 - k]) / k
            values = np.where(reported, means, values)
        return track.replace(values=values, observed=track.observed & reported)


# Several causes at once

MECHANISMS: tuple[type[Step], ...] = (ValueGaps, StateGaps, ScheduledGaps, Missing, RandomMissing, ReportingRate,
                                      LateStart)


@dataclass(frozen=True)
class MissingnessSettings:
    """The settings of each cause that is on for this series, in the order they apply
    (value-driven first, so it sees the values before a reporting step averages them)."""

    parts: tuple[Any, ...] = field(default=())

    def check(self):
        for part in self.parts:
            part.check()


class Missingness(Step):
    """Each cause in ``MECHANISMS`` is on for a series with its own probability (``on``), and
    the gaps of all that are on add up. A cause's settings and noise come from streams of its
    own, so turning another cause on or off leaves them as they were. Sub-priors go under each
    cause's name, e.g. ``Missingness({"missing": {"observed": (100, 1000)}})``."""

    name = "missingness"
    PRIOR = {"on": {"value_gaps": 0.15, "state_gaps": 0.1, "scheduled": 0.15, "missing": 0.4,
                    "random_missing": 0.3, "reporting_rate": 0.1, "late_start": 0.2},
             **{m.name: {} for m in MECHANISMS}}
    param_types = (MissingnessSettings,) + tuple(dict.fromkeys(c for m in MECHANISMS for c in m.param_types))

    def __init__(self, prior: dict | None = None):
        super().__init__(prior)
        unknown = set(self.prior["on"]) - {m.name for m in MECHANISMS}
        if unknown:
            raise ValueError(f"missingness: unknown causes {sorted(unknown)}")
        self.parts = tuple(m(self.prior[m.name]) for m in MECHANISMS)
        self._by_type = {s.param_types[0]: (i, s) for i, s in enumerate(self.parts)}

    def sample_params(self, rng):
        on = rng.random(len(self.parts))  # one draw per cause, whichever are on
        children = _children(int(rng.integers(2**63)), len(self.parts))
        return MissingnessSettings(tuple(s.sample_params(r) for s, u, r in zip(self.parts, on, children)
                                         if u < self.prior["on"].get(s.name, 0.0)))

    def apply(self, p, track, rng, context):
        if not p.parts:
            return track
        noise = _children(int(rng.integers(2**63)), len(self.parts))
        for settings in p.parts:
            i, step = self._by_type[type(settings)]
            track = step.apply(settings, track, noise[i], context)
        return track


def _children(key: int, n: int) -> list[np.random.Generator]:
    return [np.random.default_rng(s) for s in np.random.SeedSequence(key).spawn(n)]


MISSINGNESS: dict[str, type[Step]] = {s.name: s for s in (RandomMissing, Missing, ScheduledGaps, StateGaps, ValueGaps,
                                                          LateStart, ReportingRate, Missingness)}
