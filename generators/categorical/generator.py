"""Categorical series: a chain of labelled states, and the numeric series they drive.

At each step t the chain first decides whether to leave its state, then where to go:

    leave:   P(leave) = h_t = sigmoid(logit h_i(tau) + hazard drift_t + mobility_t)
    where:   P(j | leave) proportional to w_t(i -> j), j != i

  - h_i(tau) is the hazard of state i's dwell law after tau steps in it (geometric, Weibull or
    Lomax, with a mean of its own per state), so how long a state lasts is drawn from its own,
    possibly heavy-tailed, distribution (a semi-Markov chain) and not the geometric one a Markov
    chain implies. Machines run for hours and fault for minutes.
  - Ordered states (``Ordinal``): a move of d levels up has log-weight -e^{-x_t} (u_1 + ... + u_d)
    and d levels down -e^{x_t} (v_1 + ... + v_d), with every increment u_k, v_k >= 0. So any
    decreasing profile is possible, up and down have their own, and the user's rule holds by
    construction at every step whatever else is going on: P(i -> j) is non-increasing in |i - j|
    on each side. Staying counts as distance 0: h_t is capped so staying is never less likely
    than any single move. x_t is a push up (> 0) or down (< 0) that tilts both profiles at once:
    a pull toward a home level, momentum, the season, feedback and events add to it.
  - Unordered states (``Nominal``): log w = -cost_ij + attraction_j(t) (season, feedback, events)
    + a habit bonus for repeating the last move made out of i (so routines recur), where costs
    are random and some transitions rare. The current state's attraction also lowers the logit
    of leaving it, so an attractive state holds the chain as well as drawing it in.
  - The matrix drifts: every increment, cost and the hazard move as slow Ornstein-Uhlenbeck
    processes in logs, so the transitions change over time and stay monotone.
  - mobility_t raises or lowers the chance of leaving: the season, the size of the numeric
    series' last deviation (feedback) and the size of its last jump (events).

The numeric series is driven by the state and drives it back:

    y_t = scale * (level + S(t) + e_t + v_{s_t} n_t + J_t),   e_t = e_{t-1} + r_{s_t} (mu_{s_t} - e_{t-1})

each state j has an effect: a level mu_j (in noise sds) that e_t moves to with half-life
log 2 / -log(1 - r_j), and a noise multiple v_j. S is Fourier seasonality, n a unit-variance
noise (normal, t or Laplace, optional volatility model and AR(1), as in TSI) and J jumps
(Poisson or Hawkes). Feedback reads f_{t-1} = 3 tanh((e + v n)_{t-1} / 3) and events read
J_{t-1} / jump scale, both one step back: y_{t-1} and J_{t-1} -> s_t -> y_t is a causal loop
with known coefficients, and with feedback off the states still drive y (a one-way covariate).

Labels come from a small library of schemas (schemas.py): meaningful names with effects that
match them most of the time, and neutral or shuffled names some of the time.

Nothing depends on the series' length: the chain starts from a fixed distribution and every
random draw (leave, where to, each drift, noise, jumps) comes from its own stream, so a short
series and its states are exactly the start of a longer one. The step loop is compiled with numba.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numba import njit

from .. import shocks
from ..base import Generator, Seed, Series, streams
from ..tsi.components import Fourier
from ..tsi.generator import PRIOR as TSI_PRIOR
from .schemas import SCHEMAS, Schema

LAWS = ("geometric", "weibull", "lomax")
NAMINGS = ("meaningful", "neutral", "shuffled")
MAX_PUSH = 6.0    # |x_t| is clipped here
MAX_SHIFT = 20.0  # and the shift in the logit of leaving here

PRIOR = {
    # All by hand.
    # Domain: 75% one of the schemas (equally likely), 25% generic states with random effects
    # and neutral names, 2-8 of them, 60% ordered.
    "schema_prob": 0.75, "generic_states": (2, 8), "generic_ordered": 0.6,
    # Names: meaningful 70%, neutral 15% (letters in a random order, no hint of order or
    # meaning), shuffled 15% (the schema's names on the wrong states).
    "naming": {"meaningful": 0.7, "neutral": 0.15, "shuffled": 0.15},
    # Effects: a schema's levels times a size LogU(0.5, 2), plus N(0, 0.15) jitter per state, kept
    # in order for ordered schemas; noise multiples times LogU(0.8, 1.25). Generic: levels
    # N(0, 2) (sorted for ordered states), noise multiples LogU(0.5, 2). The level is reached
    # with half-life LogU(1, 30) steps, times LogU(0.5, 2) per state.
    "effect_size": (0.5, 2.0), "effect_jitter": 0.15, "noise_jitter": (0.8, 1.25),
    "generic_level_sd": 2.0, "generic_noise": (0.5, 2.0), "effect_half_life": (1.0, 30.0), "half_life_jitter": (0.5, 2.0),
    # Dwell: geometric 30% (a Markov chain), Weibull 35% (shape U(0.4, 0.9)), Lomax 35% (tail
    # index U(1.3, 3): finite mean, infinite variance below 2). Mean dwell LogU(5, 500) steps,
    # times the schema's dwell (or LogU(0.3, 3) for generic states), times LogU(0.6, 1.6) per
    # state; at least 1.5 steps.
    "dwell_laws": {"geometric": 0.3, "weibull": 0.35, "lomax": 0.35},
    "dwell_mean": (5.0, 500.0), "dwell_jitter": (0.6, 1.6), "generic_dwell": (0.3, 3.0),
    "weibull_shape": (0.4, 0.9), "lomax_shape": (1.3, 3.0),
    # Ordered moves: increments LogU(0.2, 4) each, so profiles of every decreasing shape.
    # 75% of the time down = up times exp(N(0, 0.3)) per increment (close, which keeps the
    # chain from piling up at one end); 25% drawn independently. A pull toward a home level
    # U(0, K - 1): 70% of series, strength U(0, 2) at an edge.
    "increment": (0.2, 4.0), "symmetric_prob": 0.75, "asymmetry_sd": 0.3,
    "pull_prob": 0.7, "pull": (0.0, 2.0),
    # Unordered moves: costs LogU(0.1, 3); each transition is rare (cost U(5, 8)) with
    # probability 0.2, keeping at least one common way out of every state.
    "cost": (0.1, 3.0), "rare_prob": 0.2, "rare_cost": (5.0, 8.0),
    # Drift: 75% of series, sd U(0.3, 1.2) in logs (the matrix changes visibly), half-life
    # LogU(30, 1000) steps.
    "drift_prob": 0.75, "drift_sd": (0.3, 1.2), "drift_half_life": (30.0, 1000.0),
    # Seasonal transitions: 0, 1 or 2 cycles with probabilities 0.5, 0.35, 0.15 (at least one
    # for schemas that follow a cycle). Periods from the schema's cycles, else TSI's pool, times
    # exp(N(0, 0.1)); shapes as TSI's, at unit amplitude. Loadings: push N(0, 1), mobility
    # N(0, 0.7), attraction N(0, 1.5) per state (unordered).
    "seasons": (0.5, 0.35, 0.15), "periods": TSI_PRIOR["periods"], "period_jitter": 0.1,
    "max_harmonics": 10, "harmonic_decay": (1.0, 3.0),
    "season_push": 1.5, "season_mobility": 1.0, "season_attraction": 2.0,
    # Momentum: 50% of series. Ordered: strength U(-0.5, 1.5) per recent move (negative: moves
    # reverse), memory half-life LogU(3, 100) steps. Unordered: a habit bonus U(0.5, 3).
    "momentum_prob": 0.5, "momentum": (-0.5, 1.5), "memory": (3.0, 100.0), "habit": (0.5, 3.0),
    # Feedback from the numeric series: 50% of series. Push N(0, 0.7) per noise sd of the last
    # deviation (positive: reinforcing, negative: stabilising), mobility U(0, 0.8) per sd of its
    # size, attraction N(0, 0.8) per state.
    "feedback_prob": 0.5, "feedback_push": 0.7, "feedback_mobility": (0.0, 0.8), "feedback_attraction": 0.8,
    # Numeric series, as TSI's irregular part: noise normal, t (df 3-12) or Laplace; volatility
    # 60% constant, else one of the shared models; 30% AR(1) U(0.3, 0.95). 0-2 seasonal shapes
    # of amplitude LogU(0.2, 3) noise sds; level U(-10, 10), scale LogU(0.1, 100).
    "innovations": TSI_PRIOR["innovations"], "t_df": TSI_PRIOR["t_df"],
    **{k: v for k, v in shocks.DEFAULTS.items()}, "volatility": TSI_PRIOR["volatility"],
    "ar_prob": 0.3, "ar": (0.3, 0.95), "numeric_seasons": (0.5, 0.35, 0.15), "amplitude": (0.2, 3.0),
    "level": (-10.0, 10.0), "scale": (0.1, 100.0),
    # Jumps: more often than TSI's (they are events that can switch states): 40% none, 30%
    # Poisson, 30% Hawkes; shared rates and sizes. Event links: 70% of series with jumps; push
    # +-U(0.5, 2) per jump-scale of the last jump's signed size, mobility U(1, 3) per unit of its
    # size, attraction N(0, 1) per state.
    "jumps": {"none": 0.4, "poisson": 0.3, "hawkes": 0.3},
    "event_prob": 0.7, "event_push": (0.5, 2.0), "event_mobility": (1.0, 3.0), "event_attraction": 1.0,
}


@dataclass(frozen=True)
class Dwell:
    """How long each state lasts: law geometric, weibull (shape k) or lomax (tail index alpha),
    with mean dwell ``means[i]`` steps (about: the continuous law's mean) per state."""

    law: str
    means: tuple[float, ...]
    shape: float = 1.0

    def check(self, k):
        if self.law not in LAWS or len(self.means) != k or min(self.means) < 1:
            raise ValueError(f"{self}: need a law in {LAWS} and {k} mean dwells >= 1")
        if (self.law == "weibull" and not 0 < self.shape <= 5) or (self.law == "lomax" and not self.shape > 1):
            raise ValueError(f"{self}: need Weibull shape in (0, 5] or Lomax tail index > 1")

    def scales(self):
        """Per state: the geometric hazard, or the Weibull / Lomax scale."""
        m = np.asarray(self.means, float)
        if self.law == "geometric":
            return 1 / m
        if self.law == "weibull":
            return m / math.gamma(1 + 1 / self.shape)
        return m * (self.shape - 1)


@dataclass(frozen=True)
class Ordinal:
    """Ordered states: a move of d up has log-weight -e^{-x} (up[0] + ... + up[d-1]), d down
    -e^{x} (down[0] + ... + down[d-1]); increments >= 0, so non-increasing in distance on each
    side. ``pull`` pushes toward the level ``home`` (x = pull at an edge)."""

    up: tuple[float, ...]
    down: tuple[float, ...]
    pull: float = 0.0
    home: float = 0.0

    def check(self, k):
        if len(self.up) != k - 1 or len(self.down) != k - 1 or min(self.up + self.down) < 0:
            raise ValueError(f"{self}: need {k - 1} non-negative increments each way")
        if not (self.pull >= 0 and 0 <= self.home <= k - 1):
            raise ValueError(f"{self}: need pull >= 0 and home in [0, {k - 1}]")


@dataclass(frozen=True)
class Nominal:
    """Unordered states: log-weight -costs[i][j] of moving from i to j (the diagonal is unused)."""

    costs: tuple[tuple[float, ...], ...]

    def check(self, k):
        if len(self.costs) != k or any(len(r) != k or min(r) < 0 for r in self.costs):
            raise ValueError(f"{self}: need a {k} x {k} matrix of costs >= 0")


@dataclass(frozen=True)
class Drift:
    """The increments or costs, and the hazard, each times exp(sd * an OU process of unit
    variance and this half-life): the transition matrix changes over time. sd = 0: fixed."""

    sd: float = 0.0
    half_life: float = 100.0

    def check(self):
        if not (self.sd >= 0 and self.half_life > 0):
            raise ValueError(f"{self}: need sd >= 0 and half_life > 0")


@dataclass(frozen=True)
class Season:
    """A cycle in the transitions: shape(t) times push (ordered: up or down), mobility (the
    chance of leaving) and attraction[j] (unordered: toward state j)."""

    shape: Fourier
    push: float = 0.0
    mobility: float = 0.0
    attraction: tuple[float, ...] = ()


@dataclass(frozen=True)
class Momentum:
    """Ordered: x gains strength * m_t, m_t = sum of recent move directions (+1 up, -1 down)
    decaying with half-life ``half_life``. Unordered: a bonus ``strength`` to the move last made
    out of the current state."""

    strength: float = 0.0
    half_life: float = 10.0

    def check(self):
        if not self.half_life > 0:
            raise ValueError(f"{self}: need half_life > 0")


@dataclass(frozen=True)
class Link:
    """How a signal of the numeric series moves the chain: push (ordered, per unit of the signed
    signal), mobility (per unit of its size) and attraction[j] (unordered, per unit of the signed
    signal). Feedback's signal is the last deviation, events' the last jump."""

    push: float = 0.0
    mobility: float = 0.0
    attraction: tuple[float, ...] = ()

    @property
    def on(self):
        return bool(self.push or self.mobility or any(self.attraction))


@dataclass(frozen=True)
class Effect:
    """A state's effect on the numeric series: its level (noise sds), its noise multiple, and
    the half-life (steps) with which the level is reached."""

    level: float
    noise: float = 1.0
    half_life: float = 1.0


@dataclass(frozen=True)
class Numeric:
    """The numeric series: scale * (level + seasonals + e + noise multiple * n + jumps)."""

    effects: tuple[Effect, ...]
    seasonals: tuple[Fourier, ...] = ()
    innovation: str = "normal"
    t_df: float = 0.0
    volatility: shocks.Constant | shocks.ARCH | shocks.GARCH | shocks.GJR | shocks.TGARCH | shocks.StochVol = shocks.Constant()
    ar: float = 0.0
    jumps: shocks.NoJumps | shocks.PoissonJumps | shocks.HawkesJumps = shocks.NoJumps()
    level: float = 0.0
    scale: float = 1.0

    def check(self, k):
        shocks.check_innovation(self.innovation, self.t_df)
        self.volatility.check(shocks.abs_moment(self.innovation, self.t_df))
        self.jumps.check()
        for s in self.seasonals:
            s.check()
        if len(self.effects) != k or any(not (e.noise >= 0 and e.half_life > 0 and np.isfinite(e.level)) for e in self.effects):
            raise ValueError(f"need {k} effects with noise >= 0 and half_life > 0")
        if not (self.scale > 0 and -1 < self.ar < 1):
            raise ValueError(f"{self}: need scale > 0 and |ar| < 1")


@dataclass(frozen=True)
class CategoricalModel:
    """One categorical series and the numeric series it drives (see the module docstring)."""

    labels: tuple[str, ...]
    moves: Ordinal | Nominal
    dwell: Dwell
    numeric: Numeric
    domain: str = "generic"
    naming: str = "neutral"
    drift: Drift = field(default_factory=Drift)
    seasons: tuple[Season, ...] = ()
    momentum: Momentum = field(default_factory=Momentum)
    feedback: Link = field(default_factory=Link)
    events: Link = field(default_factory=Link)

    @property
    def n_states(self) -> int:
        return len(self.labels)

    @property
    def ordered(self) -> bool:
        return isinstance(self.moves, Ordinal)

    def check(self) -> None:
        """Raise ValueError unless the model is well defined. Everything is bounded (the effect
        e between the states' levels, feedback through a tanh, pushes clipped), so a valid model
        stays finite however long it runs."""
        k = self.n_states
        if k < 2 or len(set(self.labels)) != k:
            raise ValueError(f"need two or more distinct labels, got {self.labels}")
        if self.naming not in NAMINGS:
            raise ValueError(f"naming must be one of {NAMINGS}")
        self.moves.check(k)
        self.dwell.check(k)
        self.drift.check()
        self.momentum.check()
        self.numeric.check(k)
        attraction = 0 if self.ordered else k
        for s in self.seasons:
            s.shape.check()
        for a in [s.attraction for s in self.seasons] + [self.feedback.attraction, self.events.attraction]:
            if len(a) not in (0, attraction):
                raise ValueError(f"attractions need {attraction} entries (none for ordered states), got {a}")

    def __repr__(self):
        kind = "ordered" if self.ordered else "unordered"
        extras = [self.dwell.law]
        extras += ["drift"] * bool(self.drift.sd) + ["season"] * bool(self.seasons) + ["momentum"] * bool(self.momentum.strength)
        extras += ["feedback"] * self.feedback.on + ["events"] * self.events.on
        name = self.domain if self.naming == "meaningful" else f"{self.domain}, {self.naming} names"
        return f"Categorical({name}; {self.n_states} {kind}; {', '.join(extras)})"


@dataclass(frozen=True)
class CategoricalSeries(Series):
    """A ``Series`` whose values are the numeric series, with the states that drove it."""

    states: np.ndarray = field(default=None)  # int64, shape (length,): indices into params.labels

    @property
    def labels(self) -> np.ndarray:
        return np.asarray(self.params.labels)[self.states]


# The step loop. Dwell hazards first, then the target.

@njit(cache=True)
def _hazard(law, scale, shape, tau):
    """P(leave after tau >= 1 steps | stayed tau - 1) for the dwell law."""
    if law == 0:
        return scale
    if law == 1:
        return 1 - math.exp((((tau - 1) / scale) ** shape) - ((tau / scale) ** shape))
    return 1 - ((1 + tau / scale) / (1 + (tau - 1) / scale)) ** -shape


@njit(cache=True)
def _pick(w, u):
    """Index drawn with probability proportional to w, from the uniform u."""
    target, cum = u * w.sum(), 0.0
    for j in range(w.size):
        cum += w[j]
        if target < cum and w[j] > 0:
            return j
    for j in range(w.size - 1, -1, -1):
        if w[j] > 0:
            return j
    return 0


@njit(cache=True)
def _ordinal_logw(s, x, up, down, logw):
    """Log-weights of moving from s: -e^{-x} (up[0] + ... + up[d-1]) for d levels up, -e^{x}
    (down[0] + ... + down[d-1]) for d down. Non-increasing in d on each side for increments >= 0."""
    cum = 0.0
    for j in range(s + 1, logw.size):
        cum += up[j - s - 1]
        logw[j] = -math.exp(-x) * cum
    cum = 0.0
    for j in range(s - 1, -1, -1):
        cum += down[s - j - 1]
        logw[j] = -math.exp(x) * cum


@njit(cache=True)
def _weights(s, logw, w):
    """w proportional to exp(logw) over j != s, the largest 1; w[s] = 0."""
    top = -np.inf
    for j in range(w.size):
        if j != s and logw[j] > top:
            top = logw[j]
    for j in range(w.size):
        w[j] = 0.0 if j == s else math.exp(logw[j] - top)


@njit(cache=True)
def _cap(h, w):
    """The largest leave probability <= h with which staying is no less likely than any one move:
    1 - h >= h max_j q_j, q = w / sum w (so max q = 1 / sum w)."""
    return min(h, 1 / (1 + 1 / w.sum()))


@njit(cache=True)
def _run(ordered, law, scales, shape, hazard_drift, up, down, costs, pull, home,
         momentum, memory, season_push, season_mobility, season_attraction,
         fb_push, fb_mobility, fb_attraction, ev_push, ev_mobility, ev_attraction,
         level, noise_mult, rate, noise, jumps, jump_scale, init, u_init, u_stay, u_move):
    n, k = noise.size, level.size
    states, part = np.empty(n, np.int64), np.empty(n)
    s, tau, m, f, jmp = _pick(init, u_init), 1, 0.0, 0.0, 0.0
    e = level[s]
    last = np.full(k, -1)
    logw, w = np.empty(k), np.empty(k)
    half = max(1.0, (k - 1) / 2)
    for t in range(n):
        if t > 0:
            m *= memory
            mob = season_mobility[t] + fb_mobility * abs(f) + ev_mobility * abs(jmp)
            if not ordered:  # an attractive state also holds the chain: attraction lowers the hazard
                mob -= season_attraction[t, s] + fb_attraction[s] * f + ev_attraction[s] * jmp
            h = min(max(_hazard(law, scales[s], shape, tau), 1e-12), 1 - 1e-12)
            shift = min(max(hazard_drift[t] + mob, -MAX_SHIFT), MAX_SHIFT)
            h = 1 / (1 + math.exp(-(math.log(h / (1 - h)) + shift)))
            if ordered:
                x = pull * (home - s) / half + momentum * m + season_push[t] + fb_push * f + ev_push * jmp
                _ordinal_logw(s, min(max(x, -MAX_PUSH), MAX_PUSH), up[t], down[t], logw)
            else:
                for j in range(k):
                    logw[j] = (-costs[t, s, j] + season_attraction[t, j] + fb_attraction[j] * f
                               + ev_attraction[j] * jmp + (momentum if j == last[s] else 0.0))
            _weights(s, logw, w)
            if ordered:
                h = _cap(h, w)
            if u_stay[t] < h:
                j = _pick(w, u_move[t])
                m += 1.0 if j > s else -1.0
                last[s], s, tau = j, j, 1
            else:
                tau += 1
        states[t] = s
        e += rate[s] * (level[s] - e)
        val = e + noise_mult[s] * noise[t]
        part[t] = val + jumps[t]
        f = 3 * math.tanh(val / 3)
        jmp = jumps[t] / jump_scale if jump_scale > 0 else 0.0
    return states, part


class Categorical(Generator):
    """A random categorical series per seed, with the numeric series it drives. Params are a
    ``CategoricalModel``; ``generate`` returns a ``CategoricalSeries`` (numeric values, plus
    ``states`` and ``labels``) and ``generate_frame`` adds state and label columns."""

    name = "categorical"
    param_types = {c.__name__: c for c in (CategoricalModel, Ordinal, Nominal, Dwell, Drift, Season, Momentum, Link,
                                           Effect, Numeric, Fourier, *shocks.TYPES, *shocks.JUMP_TYPES)}

    def __init__(self, prior: dict | None = None, schemas: tuple[Schema, ...] = SCHEMAS):
        self.prior = {**PRIOR, **(prior or {})}
        self.schemas = schemas

    # Sampling

    def sample_params(self, rng: np.random.Generator) -> CategoricalModel:
        pr = self.prior
        if self.schemas and rng.random() < pr["schema_prob"]:
            schema = self.schemas[int(rng.integers(len(self.schemas)))]
            labels, effects, dwell_rel = self._from_schema(rng, schema)
            naming, domain, ordered = shocks.pick(rng, pr["naming"]), schema.domain, schema.ordered
        else:
            schema, domain, naming = None, "generic", "neutral"
            k = int(rng.integers(pr["generic_states"][0], pr["generic_states"][1] + 1))
            ordered = bool(rng.random() < pr["generic_ordered"])
            labels, effects, dwell_rel = self._generic(rng, k, ordered)
        k = len(labels)
        if naming == "neutral":
            labels = tuple(chr(65 + i) for i in rng.permutation(k))
        elif naming == "shuffled":
            labels = tuple(labels[i] for i in _derangement(rng, k))

        law = shocks.pick(rng, pr["dwell_laws"])
        shape = 1.0 if law == "geometric" else float(rng.uniform(*pr[f"{law}_shape"]))
        base = _log_uniform(rng, pr["dwell_mean"])
        means = tuple(float(max(1.5, base * d * _log_uniform(rng, pr["dwell_jitter"]))) for d in dwell_rel)
        dwell = Dwell(law, means, shape)

        moves = self._ordinal(rng, k) if ordered else self._nominal(rng, k)
        drift = Drift()
        if rng.random() < pr["drift_prob"]:
            drift = Drift(float(rng.uniform(*pr["drift_sd"])), _log_uniform(rng, pr["drift_half_life"]))

        n_seasons = _count(rng, pr["seasons"], 1 if schema is not None and schema.seasonal else 0)
        periods = schema.periods if schema is not None and schema.periods else pr["periods"]
        seasons = tuple(self._season(rng, periods, k, ordered) for _ in range(n_seasons))

        momentum = Momentum()
        if rng.random() < pr["momentum_prob"]:
            momentum = (Momentum(float(rng.uniform(*pr["momentum"])), _log_uniform(rng, pr["memory"])) if ordered
                        else Momentum(float(rng.uniform(*pr["habit"]))))

        feedback = Link()
        if rng.random() < pr["feedback_prob"]:
            feedback = Link(float(rng.normal(0, pr["feedback_push"])) if ordered else 0.0,
                            float(rng.uniform(*pr["feedback_mobility"])),
                            () if ordered else _normals(rng, pr["feedback_attraction"], k))

        numeric = self._numeric(rng, effects)
        events = Link()
        if not isinstance(numeric.jumps, shocks.NoJumps) and rng.random() < pr["event_prob"]:
            push = float(rng.uniform(*pr["event_push"]) * rng.choice([-1, 1])) if ordered else 0.0
            events = Link(push, float(rng.uniform(*pr["event_mobility"])),
                          () if ordered else _normals(rng, pr["event_attraction"], k))
        return CategoricalModel(labels, moves, dwell, numeric, domain, naming, drift, seasons, momentum, feedback, events)

    def _from_schema(self, rng, schema: Schema):
        pr = self.prior
        level = np.asarray(schema.level) * _log_uniform(rng, pr["effect_size"])
        level = level + rng.normal(0, pr["effect_jitter"], level.size)
        if schema.ordered:  # keep the schema's order
            level = np.sort(level) if schema.level[-1] >= schema.level[0] else np.sort(level)[::-1]
        noise = np.asarray(schema.noise) * np.exp(rng.uniform(*np.log(pr["noise_jitter"]), level.size))
        return schema.labels, self._effects(rng, level, noise), schema.dwell

    def _generic(self, rng, k, ordered):
        pr = self.prior
        level = rng.normal(0, pr["generic_level_sd"], k)
        if ordered:
            level = np.sort(level) if rng.random() < 0.5 else np.sort(level)[::-1]
        noise = np.exp(rng.uniform(*np.log(pr["generic_noise"]), k))
        dwell = tuple(float(d) for d in np.exp(rng.uniform(*np.log(pr["generic_dwell"]), k)))
        return tuple(f"state_{i}" for i in range(k)), self._effects(rng, level, noise), dwell

    def _effects(self, rng, level, noise):
        pr = self.prior
        base = _log_uniform(rng, pr["effect_half_life"])
        half = base * np.exp(rng.uniform(*np.log(pr["half_life_jitter"]), len(level)))
        return tuple(Effect(float(a), float(b), float(c)) for a, b, c in zip(level, noise, half))

    def _ordinal(self, rng, k):
        pr = self.prior
        up = np.exp(rng.uniform(*np.log(pr["increment"]), k - 1))
        if rng.random() < pr["symmetric_prob"]:
            down = up * np.exp(rng.normal(0, pr["asymmetry_sd"], k - 1))
        else:
            down = np.exp(rng.uniform(*np.log(pr["increment"]), k - 1))
        pull, home = 0.0, 0.0
        if rng.random() < pr["pull_prob"]:
            pull, home = float(rng.uniform(*pr["pull"])), float(rng.uniform(0, k - 1))
        return Ordinal(tuple(float(x) for x in up), tuple(float(x) for x in down), pull, home)

    def _nominal(self, rng, k):
        pr = self.prior
        costs = np.exp(rng.uniform(*np.log(pr["cost"]), (k, k)))
        rare = rng.random((k, k)) < pr["rare_prob"]
        costs = np.where(rare, rng.uniform(*pr["rare_cost"], (k, k)), costs)
        np.fill_diagonal(costs, 0.0)
        for i in range(k):  # at least one common way out
            others = [j for j in range(k) if j != i]
            if all(rare[i, j] for j in others):
                costs[i, others[int(np.argmin(costs[i, others]))]] = pr["cost"][1]
        return Nominal(tuple(tuple(float(c) for c in row) for row in costs))

    def _season(self, rng, periods, k, ordered):
        pr = self.prior
        shape = _fourier(rng, pr, periods[int(rng.integers(len(periods)))], 1.0)
        return Season(shape, float(rng.normal(0, pr["season_push"])) if ordered else 0.0,
                      float(rng.normal(0, pr["season_mobility"])),
                      () if ordered else _normals(rng, pr["season_attraction"], k))

    def _numeric(self, rng, effects):
        pr = self.prior
        innovation = shocks.pick(rng, pr["innovations"])
        t_df = float(rng.uniform(*pr["t_df"])) if innovation == "t" else 0.0
        volatility = shocks.sample(rng, pr)
        ar = float(rng.uniform(*pr["ar"])) if rng.random() < pr["ar_prob"] else 0.0
        seasonals = tuple(_fourier(rng, pr, pr["periods"][int(rng.integers(len(pr["periods"])))], _log_uniform(rng, pr["amplitude"]))
                          for _ in range(_count(rng, pr["numeric_seasons"], 0)))
        level, scale = float(rng.uniform(*pr["level"])), _log_uniform(rng, pr["scale"])
        jumps = shocks.sample_jumps(rng, pr)
        return Numeric(effects, seasonals, innovation, t_df, volatility, ar, jumps, level, scale)

    # Simulation

    def simulate_paths(self, params: CategoricalModel, length: int, rng: np.random.Generator,
                       numeric: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
        """(states, numeric values) of length ``length``. With ``numeric=False``, (states, None):
        the same states, and the numeric series' noise is skipped when the chain doesn't read
        it (no feedback, no events)."""
        params.check()
        p, num, n, k = params, params.numeric, length, params.n_states
        chain_rng, drift_rng, noise_rng, jump_rng = rng.spawn(4)
        init_rng, stay_rng, move_rng = chain_rng.spawn(3)
        u_init, u_stay, u_move = init_rng.random(), stay_rng.random(n), move_rng.random(n)

        # Drift: one OU stream for the hazard, then one per increment (ordered) or cost (unordered).
        n_drift = 2 * (k - 1) if p.ordered else k * k
        drift_streams = drift_rng.spawn(1 + n_drift)
        a = 2.0 ** (-1 / p.drift.half_life)

        def ou(r):
            return p.drift.sd * shocks.unit_ar1(r.standard_normal(n), a) if p.drift.sd else np.zeros(n)

        hazard_drift = ou(drift_streams[0])
        cols = np.stack([ou(r) for r in drift_streams[1:]], axis=1) if n_drift else np.zeros((n, 0))
        if p.ordered:
            up = np.asarray(p.moves.up) * np.exp(cols[:, :k - 1])
            down = np.asarray(p.moves.down) * np.exp(cols[:, k - 1:])
            costs, pull, home = np.zeros((0, k, k)), p.moves.pull, p.moves.home
        else:
            costs = np.asarray(p.moves.costs) * np.exp(cols.reshape(n, k, k))
            up = down = np.zeros((0, max(k - 1, 1)))
            pull = home = 0.0

        t = np.arange(n, dtype=float)
        season_push, season_mobility, season_attraction = np.zeros(n), np.zeros(n), np.zeros((n, k))
        for s in p.seasons:
            shape = s.shape(t)
            season_push += s.push * shape
            season_mobility += s.mobility * shape
            if s.attraction:
                season_attraction += shape[:, None] * np.asarray(s.attraction)[None, :]

        states_only = not numeric and not (p.feedback.on or p.events.on)  # the chain never reads y
        if states_only:
            noise, jumps = np.zeros(n), np.zeros(n)
        else:
            noise = shocks.shocks(noise_rng, num.innovation, num.t_df, num.volatility, n)
            if num.ar:
                noise = shocks.unit_ar1(noise, num.ar)
            jumps = num.jumps(n, jump_rng)
        jump_scale = getattr(num.jumps, "scale", 0.0)

        level = np.array([e.level for e in num.effects])
        noise_mult = np.array([e.noise for e in num.effects])
        rate = np.array([1 - 2.0 ** (-1 / e.half_life) for e in num.effects])
        init = np.asarray(p.dwell.means, float)  # occupancy roughly in proportion to how long states last

        def attraction(link):
            return np.asarray(link.attraction, float) if link.attraction else np.zeros(k)

        states, part = _run(
            p.ordered, LAWS.index(p.dwell.law), p.dwell.scales(), float(p.dwell.shape), hazard_drift, up, down, costs,
            float(pull), float(home), float(p.momentum.strength), 2.0 ** (-1 / p.momentum.half_life),
            season_push, season_mobility, season_attraction,
            float(p.feedback.push), float(p.feedback.mobility), attraction(p.feedback),
            float(p.events.push), float(p.events.mobility), attraction(p.events),
            level, noise_mult, rate, noise, jumps, float(jump_scale), init, u_init, u_stay, u_move)
        if not numeric:
            return states, None
        y = part + num.level
        for s in num.seasonals:
            y = y + s(t)
        return states, num.scale * y

    def reference(self, params: CategoricalModel, length: int):
        """Constant: the states' levels averaged with weights in proportion to their mean dwells
        (a rough occupancy), and the sd of that mix plus seasonality and noise."""
        num = params.numeric
        w = np.asarray(params.dwell.means, float)
        w = w / w.sum()
        level = np.array([e.level for e in num.effects])
        noise = np.array([e.noise for e in num.effects])
        centre = w @ level
        var = w @ (level - centre) ** 2 + (w @ noise ** 2) * (1 + num.jumps.moments()[1])
        var += sum(s.amplitude ** 2 / 2 for s in num.seasonals)
        return np.full(length, num.scale * (num.level + centre)), np.full(length, num.scale * float(np.sqrt(var)))

    def simulate(self, params: CategoricalModel, length: int, rng: np.random.Generator) -> np.ndarray:
        return self.simulate_paths(params, length, rng)[1]

    def generate_from(self, params: CategoricalModel, length: int, seed: Seed) -> CategoricalSeries:
        states, values = self.simulate_paths(params, length, streams(seed)[1])
        values = np.asarray(values, dtype=float)
        if values.shape != (length,) or not np.all(np.isfinite(values)) or states.shape != (length,):
            raise ValueError(f"{self.name} broke the contract: shape {values.shape}, expected ({length},), all finite")
        return CategoricalSeries(values, params, seed, states)

    def generate_frame(self, n_series, length, seed, freq=None, start="2000-01-01"):
        """Long format (unique_id, ds, y, state, label): y the numeric series, state the index
        and label the name of the state that drove it."""
        series = self.generate_many(n_series, length, seed)
        df = self.frame(series, freq, start)
        df["state"] = np.concatenate([s.states for s in series])
        df["label"] = np.concatenate([s.labels for s in series])
        return df


def _derangement(rng, k):
    """A random permutation that moves every index (so shuffled names are all wrong)."""
    while True:
        perm = rng.permutation(k)
        if np.all(perm != np.arange(k)):
            return perm


def _count(rng, probs, minimum):
    return max(minimum, int(np.searchsorted(np.cumsum(probs), rng.random() * sum(probs), side="right")))


def _fourier(rng, pr, centre, amplitude):
    """A random periodic shape as TSI's: period near centre, harmonics with decaying coefficients."""
    period = float(centre * np.exp(rng.normal(0.0, pr["period_jitter"])))
    kk = np.arange(1, max(1, min(pr["max_harmonics"], int(period // 2))) + 1)
    sd = kk ** -rng.uniform(*pr["harmonic_decay"])
    cos, sin = rng.normal(0.0, sd), rng.normal(0.0, sd)
    norm = amplitude / np.sqrt(np.sum(cos ** 2) + np.sum(sin ** 2))
    return Fourier(period, tuple(float(x) for x in cos * norm), tuple(float(x) for x in sin * norm))


def _normals(rng, sd, k):
    x = rng.normal(0, sd, k)
    return tuple(float(v) for v in x - x.mean())


def _log_uniform(rng, bounds) -> float:
    return float(np.exp(rng.uniform(*np.log(bounds))))
