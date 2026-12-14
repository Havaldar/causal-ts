"""Categorical series: a chain of labelled states, and the numeric series they drive.

At each step t the chain first decides whether to leave its state, then where to go:

    leave:   P(leave) = h_t = sigmoid(logit h_i(tau) + hazard drift_t + mobility_t)
    where:   P(j | leave) proportional to w_t(i -> j), j != i

  - The matrix comes from a family (families.py): monotone in distance, asymmetric, mean
    reverting (Rouwenhorst or Tauchen), birth-death, embeddable e^{Q dt} with an absorbing state,
    lifecycle (upper-Hessenberg with churn), degradation (upper-triangular, absorbing or repaired),
    reversible gravity, periodic, circulant or nominal. Each builds a stochastic matrix P; the chain
    goes from i to j with log-weight log P_ij (zeros never happen, a row of zeros is absorbing),
    and families that set their diagonal set how long states last too.
  - h_i(tau) is the hazard of state i's dwell law after tau steps in it (geometric, Weibull or
    Lomax, with a mean of its own per state), so how long a state lasts is drawn from its own,
    possibly heavy-tailed, distribution (a semi-Markov chain) and not the geometric one a Markov
    chain implies. With geometric dwells of mean 1 / (1 - P_ii) the chain is P itself.
  - The extras move the matrix over time: log w_t(i -> j) = log P_ij + drift_ij(t) + x_t sign(j - i)
    + attraction_j(t) + a habit bonus for repeating the last move made out of i.
    Ordered states take a push x_t up (> 0) or down (< 0): a pull toward a home level, momentum,
    the season, feedback and events add to it. Unordered states take attraction toward each
    state instead (season, feedback, events), and the current state's attraction also lowers the
    logit of leaving it, so an attractive state holds the chain as well as drawing it in.
    drift_ij is a slow Ornstein-Uhlenbeck process per move, and the hazard drifts too.
  - For the monotone families the rule P(i -> j) non-increasing in |i - j| on each side holds at
    every step whatever the extras do (the weights are made monotone outward from i, and h_t is
    capped so staying is never less likely than any single move).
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

from .. import rand, shocks
from ..base import Generator, Seed, Series, streams
from ..tsi.components import Fourier
from ..tsi.generator import PRIOR as TSI_PRIOR
from . import table as T
from .families import FAMILIES
from .families import PRIOR as FAMILY_PRIOR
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
    # state; at least 1.5 steps. For a family that sets its diagonal (families.py) the per-state
    # part is the family's instead: mean dwell proportional to 1 / (1 - P_ii), at least 1 step.
    "dwell_laws": {"geometric": 0.3, "weibull": 0.35, "lomax": 0.35},
    "dwell_mean": (5.0, 500.0), "dwell_jitter": (0.6, 1.6), "generic_dwell": (0.3, 3.0),
    "weibull_shape": (0.4, 0.9), "lomax_shape": (1.3, 3.0),
    # The matrix: its family and the family's settings are in families.PRIOR. Ordered series
    # take a pull toward a home level U(0, K - 1): 70% of them, strength U(0, 2) at an edge.
    "pull_prob": 0.7, "pull": (0.0, 2.0),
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
class Moves:
    """Where the chain goes when it leaves: ``weights[i][j]`` >= 0 for moving from i to j (the
    diagonal is unused; 0: never; a row of zeros: i is absorbing), from the matrix family
    ``family``. Ordered families take a ``pull`` toward the level ``home`` (a push of ``pull``
    at an edge)."""

    family: str
    weights: tuple[tuple[float, ...], ...]
    pull: float = 0.0
    home: float = 0.0

    @property
    def ordered(self) -> bool:
        return FAMILIES[self.family].ordered

    @property
    def monotone(self) -> bool:
        return FAMILIES[self.family].monotone

    def check(self, k):
        if self.family not in FAMILIES:
            raise ValueError(f"family must be one of {tuple(FAMILIES)}, got {self.family}")
        w = np.asarray(self.weights, float)
        if w.shape != (k, k) or not np.all(np.isfinite(w)) or w.min() < 0:
            raise ValueError(f"{self.family}: need a {k} x {k} matrix of weights >= 0")
        if not (self.pull >= 0 and 0 <= self.home <= k - 1) or (self.pull and not self.ordered):
            raise ValueError(f"{self}: need pull >= 0 (ordered families only) and home in [0, {k - 1}]")

    def matrix(self) -> np.ndarray:
        """Where to go from each state, rows normalised (zero rows: absorbing)."""
        w = np.asarray(self.weights, float) * (1 - np.eye(len(self.weights)))
        total = w.sum(axis=1, keepdims=True)
        return np.divide(w, total, out=np.zeros_like(w), where=total > 0)


@dataclass(frozen=True)
class Drift:
    """Every move's weight, and the hazard, each times exp(sd * an OU process of unit variance
    and this half-life): the transition matrix changes over time. sd = 0: fixed."""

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
    moves: Moves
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
        return self.moves.ordered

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
        extras = [self.moves.family, self.dwell.law]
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
def _monotone(s, logw):
    """Make the log-weights out of s non-increasing in distance on each side (each one at most the
    one nearer s), which keeps the monotone families monotone whatever the extras add."""
    for j in range(s + 2, logw.size):
        logw[j] = min(logw[j], logw[j - 1])
    for j in range(s - 2, -1, -1):
        logw[j] = min(logw[j], logw[j + 1])


@njit(cache=True)
def _weights(s, logw, w):
    """w proportional to exp(logw) over j != s, the largest 1; w[s] = 0. Returns the sum of w, 0
    when there is nowhere to go (every log-weight -inf: an absorbing state)."""
    top = -np.inf
    for j in range(w.size):
        if j != s and logw[j] > top:
            top = logw[j]
    total = 0.0
    for j in range(w.size):
        w[j] = 0.0 if j == s or top == -np.inf else math.exp(logw[j] - top)
        total += w[j]
    return total


@njit(cache=True)
def _cap(h, w):
    """The largest leave probability <= h with which staying is no less likely than any one move:
    1 - h >= h max_j q_j, q = w / sum w (so max q = 1 / sum w)."""
    return min(h, 1 / (1 + 1 / w.sum()))


class Categorical(Generator):
    """A random categorical series per seed, with the numeric series it drives. Params are a
    ``CategoricalModel``; ``generate`` returns a ``CategoricalSeries`` (numeric values, plus
    ``states`` and ``labels``) and ``generate_frame`` adds state and label columns."""

    name = "categorical"
    param_types = {c.__name__: c for c in (CategoricalModel, Moves, Dwell, Drift, Season, Momentum, Link,
                                           Effect, Numeric, Fourier, *shocks.TYPES, *shocks.JUMP_TYPES)}

    def __init__(self, prior: dict | None = None, schemas: tuple[Schema, ...] = SCHEMAS):
        self.prior = {**PRIOR, **FAMILY_PRIOR, **(prior or {})}
        self.schemas = schemas

    # Sampling: the table's sampler (table.py), for a table of one row.

    def sample_params(self, rng: np.random.Generator) -> CategoricalModel:
        return self.sample_table(1, rng).row(0)

    # Simulation

    def simulate_paths(self, params: CategoricalModel, length: int, rng: np.random.Generator,
                       numeric: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
        """(states, numeric values) of length ``length``; with ``numeric=False``, (states, None).
        Runs the batch kernel (table.py) on a table of one row."""
        params.check()
        values, states = T.simulate(T.CategoricalTable.from_rows([params]), [length], [rand.key(rng)], numeric)
        return states, (values if numeric else None)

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

    def sample_table(self, n: int, rng: np.random.Generator) -> T.CategoricalTable:
        return T.sample(n, rng, self.prior, self.schemas)

    def simulate_table(self, table, lengths, keys) -> np.ndarray:
        return T.simulate(_table(table), lengths, keys)[0]

    def reference_table(self, table, lengths):
        return T.reference(_table(table), lengths)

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


def _table(table) -> T.CategoricalTable:
    return table if isinstance(table, T.CategoricalTable) else T.CategoricalTable.from_rows(table.rows())


def _derangement(rng, k):
    """A random permutation that moves every index (so shuffled names are all wrong)."""
    while True:
        perm = rng.permutation(k)
        if np.all(perm != np.arange(k)):
            return perm
