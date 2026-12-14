"""Categorical models for many series at once (generators/table.py): the model of generator.py
with its params as arrays padded to K states, and its step loop compiled for a whole batch.
``Categorical.simulate_paths`` runs a table of one row, so there is one implementation.

Two things make the loop cheap without changing the model:

  - The drifting move weights are OU processes, but the chain only reads a few of them at a step
    (the ones out of its current state, and only when it might leave). Each is kept
    lazily: when read Δ steps after its last read it moves to a^Δ x + sqrt(1 - a^{2Δ}) z, which
    is exactly the OU process seen at those steps.
  - Staying is decided before the move weights are worked out: the cap on leaving (monotone
    families) only ever lowers the chance, so a step whose uniform already says "stay" needs no
    weights.

The matrix families (families.py) build each row's matrix when it is sampled, so the loop reads
one weight matrix whatever the family.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit, prange
from scipy.special import gamma as gamma_fn

from .. import rand
from .. import shock_table as st
from ..table import ArrayTable, log_uniform, offsets, pick
from ..tsi.table import FourierTable, sample_shapes, shape
from . import families as F
from . import generator as G

CHAIN, DRIFT = 4, 5  # stream salts (shock_table uses 1-3)


@dataclass(frozen=True)
class CategoricalTable(ArrayTable):
    labels: np.ndarray        # (n,) object: a tuple of names per row
    domain: np.ndarray        # (n,) object
    naming: np.ndarray        # (n,) object
    ordered: np.ndarray       # (n,) bool
    states: np.ndarray        # (n,) int, how many of the K states are used
    law: np.ndarray           # (n,) int, an index into generator.LAWS
    dwell_mean: np.ndarray    # (n, K)
    dwell_shape: np.ndarray
    family: np.ndarray        # (n,) int, an index into families.NAMES
    weights: np.ndarray       # (n, K, K): where to go from each state (0: never)
    pull: np.ndarray
    home: np.ndarray
    drift_sd: np.ndarray
    drift_half_life: np.ndarray
    seasons: FourierTable     # the transitions' seasonal shapes (unit amplitude)
    season_push: np.ndarray   # (n, M)
    season_mobility: np.ndarray
    season_attraction: np.ndarray  # (n, M, K)
    momentum: np.ndarray
    memory: np.ndarray        # the momentum's half-life
    feedback: np.ndarray      # (n,) bool: feedback is on
    feedback_push: np.ndarray
    feedback_mobility: np.ndarray
    feedback_attraction: np.ndarray  # (n, K)
    events: np.ndarray        # (n,) bool: event links are on
    event_push: np.ndarray
    event_mobility: np.ndarray
    event_attraction: np.ndarray
    effect_level: np.ndarray  # (n, K)
    effect_noise: np.ndarray
    effect_half_life: np.ndarray
    numeric_seasons: FourierTable
    ar: np.ndarray
    shocks: st.ShockTable
    level: np.ndarray
    scale: np.ndarray

    def row(self, i: int) -> G.CategoricalModel:
        k, ordered = int(self.states[i]), bool(self.ordered[i])

        def floats(a):
            return tuple(float(x) for x in a)

        def attraction(a):
            return () if ordered else floats(a[:k])

        moves = G.Moves(F.NAMES[self.family[i]], tuple(floats(r[:k]) for r in self.weights[i, :k]),
                        float(self.pull[i]), float(self.home[i]))
        dwell = G.Dwell(G.LAWS[self.law[i]], floats(self.dwell_mean[i, :k]), float(self.dwell_shape[i]))
        seasons = tuple(G.Season(f, float(self.season_push[i, m]), float(self.season_mobility[i, m]),
                                 attraction(self.season_attraction[i, m])) for m, f in enumerate(self.seasons.row(i)))

        def link(on, push, mobility, attr):
            return G.Link(float(push[i]), float(mobility[i]), attraction(attr[i])) if on[i] else G.Link()

        innovation, t_df, volatility, jumps = self.shocks.row(i)
        effects = tuple(G.Effect(float(a), float(b), float(c)) for a, b, c in
                        zip(self.effect_level[i, :k], self.effect_noise[i, :k], self.effect_half_life[i, :k]))
        numeric = G.Numeric(effects, self.numeric_seasons.row(i), innovation, t_df, volatility, float(self.ar[i]), jumps,
                            float(self.level[i]), float(self.scale[i]))
        return G.CategoricalModel(tuple(self.labels[i]), moves, dwell, numeric, str(self.domain[i]), str(self.naming[i]),
                                  G.Drift(float(self.drift_sd[i]), float(self.drift_half_life[i])), seasons,
                                  G.Momentum(float(self.momentum[i]), float(self.memory[i])),
                                  link(self.feedback, self.feedback_push, self.feedback_mobility, self.feedback_attraction),
                                  link(self.events, self.event_push, self.event_mobility, self.event_attraction))

    @classmethod
    def from_rows(cls, models) -> "CategoricalTable":
        n, K = len(models), max(m.n_states for m in models)
        M = max([1] + [len(m.seasons) for m in models])

        def zeros(*shape, dtype=float):
            return np.zeros((n, *shape), dtype)

        def objects(values):
            out = np.empty(n, object)
            out[:] = values
            return out

        t = cls(objects([m.labels for m in models]), objects([m.domain for m in models]), objects([m.naming for m in models]),
                zeros(dtype=bool), zeros(dtype=np.int64), zeros(dtype=np.int64), zeros(K), zeros(), zeros(dtype=np.int64),
                zeros(K, K), zeros(), zeros(), zeros(), zeros(),
                FourierTable.from_rows([tuple(s.shape for s in m.seasons) for m in models]), zeros(M), zeros(M), zeros(M, K),
                zeros(), zeros(), zeros(dtype=bool), zeros(), zeros(), zeros(K), zeros(dtype=bool), zeros(), zeros(), zeros(K),
                zeros(K), zeros(K), zeros(K), FourierTable.from_rows([m.numeric.seasonals for m in models]), zeros(),
                st.ShockTable.from_rows([(m.numeric.innovation, m.numeric.t_df, m.numeric.volatility, m.numeric.jumps)
                                         for m in models]), zeros(), zeros())
        for i, m in enumerate(models):
            k = m.n_states
            t.ordered[i], t.states[i], t.law[i] = m.ordered, k, G.LAWS.index(m.dwell.law)
            t.dwell_mean[i, :k], t.dwell_shape[i] = m.dwell.means, m.dwell.shape
            t.family[i], t.weights[i, :k, :k] = F.NAMES.index(m.moves.family), m.moves.weights
            t.pull[i], t.home[i] = m.moves.pull, m.moves.home
            t.drift_sd[i], t.drift_half_life[i] = m.drift.sd, m.drift.half_life
            for j, s in enumerate(m.seasons):
                t.season_push[i, j], t.season_mobility[i, j] = s.push, s.mobility
                t.season_attraction[i, j, :len(s.attraction)] = s.attraction
            t.momentum[i], t.memory[i] = m.momentum.strength, m.momentum.half_life
            for on, push, mobility, attr, link in ((t.feedback, t.feedback_push, t.feedback_mobility, t.feedback_attraction, m.feedback),
                                                   (t.events, t.event_push, t.event_mobility, t.event_attraction, m.events)):
                on[i], push[i], mobility[i] = link != G.Link(), link.push, link.mobility
                attr[i, :len(link.attraction)] = link.attraction
            num = m.numeric
            t.effect_level[i, :k] = [e.level for e in num.effects]
            t.effect_noise[i, :k] = [e.noise for e in num.effects]
            t.effect_half_life[i, :k] = [e.half_life for e in num.effects]
            t.ar[i], t.level[i], t.scale[i] = num.ar, num.level, num.scale
        return t

    def dwell_scales(self) -> np.ndarray:
        """generator.Dwell.scales for every row: the geometric hazard or the Weibull / Lomax scale."""
        m, shape = self.dwell_mean, self.dwell_shape[:, None]
        weibull = m / gamma_fn(1 + 1 / np.where(self.law[:, None] == 1, shape, 1.0))
        return np.select([self.law[:, None] == 0, self.law[:, None] == 1], [1 / np.maximum(m, 1e-300), weibull], m * (shape - 1))


def _counts(rng, probs, n, minimum):
    """generator._count for n rows: 0, 1, 2... with probabilities ``probs``, at least ``minimum``."""
    c = np.cumsum(probs)
    return np.maximum(minimum, np.searchsorted(c, rng.random(n) * c[-1], side="right"))


def _centred(rng, sd, valid):
    """generator._normals per row: N(0, sd^2) for the used states, minus their mean."""
    x = rng.normal(0, sd, valid.shape) * valid
    return (x - x.sum(axis=-1, keepdims=True) / np.maximum(1, valid.sum(axis=-1, keepdims=True))) * valid


def sample(n: int, rng: np.random.Generator, pr: dict, schemas) -> CategoricalTable:
    """n models from the prior, drawn as Categorical.sample_params draws one."""
    K = max([pr["generic_states"][1]] + [len(s.labels) for s in schemas])
    S = max(1, len(schemas))
    pad = lambda xs, fill=0.0: np.array([list(x) + [fill] * (K - len(x)) for x in xs] or [[fill] * K])  # noqa: E731
    s_states = np.array([len(s.labels) for s in schemas] or [2])
    s_level, s_noise, s_dwell = pad([s.level for s in schemas]), pad([s.noise for s in schemas]), pad([s.dwell for s in schemas])
    s_ordered = np.array([s.ordered for s in schemas] or [False])
    s_rising = np.array([s.level[-1] >= s.level[0] for s in schemas] or [True])
    s_seasonal = np.array([s.seasonal for s in schemas] or [False])
    s_periods = np.array([list(s.periods) + [0.0] * (3 - len(s.periods)) for s in schemas] or [[0.0] * 3])
    s_nperiods = np.array([len(s.periods) for s in schemas] or [0])

    use = rng.random(n) < (pr["schema_prob"] if schemas else 0.0)
    which = rng.integers(S, size=n)
    k = np.where(use, s_states[which], rng.integers(pr["generic_states"][0], pr["generic_states"][1] + 1, n))
    ordered = np.where(use, s_ordered[which], rng.random(n) < pr["generic_ordered"])
    valid = np.arange(K)[None, :] < k[:, None]
    u = use[:, None]

    # Effects: schema levels times a size plus jitter, or generic N(0, sd^2); ordered ones sorted.
    level = np.where(u, s_level[which] * log_uniform(rng, pr["effect_size"], n)[:, None]
                     + rng.normal(0, pr["effect_jitter"], (n, K)), rng.normal(0, pr["generic_level_sd"], (n, K)))
    rising = np.where(use, s_rising[which], rng.random(n) < 0.5)[:, None]
    ascending = np.sort(np.where(valid, level, np.inf), axis=1)
    descending = -np.sort(np.where(valid, -level, np.inf), axis=1)
    level = np.where(valid, np.where(ordered[:, None], np.where(rising, ascending, descending), level), 0.0)
    noise = np.where(u, s_noise[which] * log_uniform(rng, pr["noise_jitter"], (n, K)), log_uniform(rng, pr["generic_noise"], (n, K)))
    dwell_rel = np.where(u, s_dwell[which], log_uniform(rng, pr["generic_dwell"], (n, K)))
    half_life = log_uniform(rng, pr["effect_half_life"], n)[:, None] * log_uniform(rng, pr["half_life_jitter"], (n, K))

    # Names.
    namings = np.array(list(pr["naming"]))[pick(rng, pr["naming"], n)]
    naming = np.where(use, namings, "neutral")
    labels, domain = np.empty(n, object), np.empty(n, object)
    for i in range(n):
        schema = schemas[which[i]] if use[i] else None
        domain[i] = schema.domain if schema else "generic"
        names = schema.labels if schema else tuple(f"state_{j}" for j in range(k[i]))
        if naming[i] == "neutral":
            names = tuple(chr(65 + j) for j in rng.permutation(k[i]))
        elif naming[i] == "shuffled":
            names = tuple(names[j] for j in G._derangement(rng, k[i]))
        labels[i] = names

    # The matrix: a family per row (ordered series from the ordered families), each row's built by
    # its family. ``exact`` rows are the family's matrix as drawn: no extras, and dwells below.
    def families(table):
        return np.array([F.NAMES.index(x) for x in table])[pick(rng, table, n)]

    family = np.where(ordered, families(pr["ordered_families"]), families(pr["unordered_families"]))
    own_diagonal = np.array([f.exact for f in F.FAMILIES.values()])[family]
    exact = own_diagonal & (rng.random(n) < pr["exact_prob"])
    free = ~exact
    weights = np.zeros((n, K, K))
    for i in range(n):
        weights[i, :k[i], :k[i]] = F.FAMILIES[F.NAMES[family[i]]].build(rng, int(k[i]), pr)
    weights *= 1 - np.eye(K)
    pulled = (rng.random(n) < pr["pull_prob"]) & ordered & free
    pull, home = np.where(pulled, rng.uniform(*pr["pull"], n), 0.0), np.where(pulled, rng.uniform(0, 1, n) * (k - 1), 0.0)

    # Dwell: the law, and a mean per state. A family that sets its diagonal sets the means in
    # proportion to 1 / (1 - P_ii) (exact rows: equal to it, with geometric dwells); the others
    # take the schema's relative dwells and jitter. Absorbing states never leave, whatever their mean.
    law = np.array([G.LAWS.index(x) for x in pr["dwell_laws"]])[pick(rng, pr["dwell_laws"], n)] * free
    shape_ = np.select([law == 1, law == 2], [rng.uniform(*pr["weibull_shape"], n), rng.uniform(*pr["lomax_shape"], n)], 1.0)
    leave = weights.sum(axis=2)
    exits = leave > 0
    typical = (leave * exits).sum(axis=1) / np.maximum(1, exits.sum(axis=1))
    base = np.where(exact, 1 / np.maximum(typical, 1e-300), log_uniform(rng, pr["dwell_mean"], n))[:, None]
    by_family = np.maximum(1.0, base * np.where(exits, typical[:, None] / np.where(exits, leave, 1.0), 1.0))
    by_prior = np.maximum(1.5, base * dwell_rel * log_uniform(rng, pr["dwell_jitter"], (n, K)))
    means = np.where(own_diagonal[:, None], by_family, by_prior)

    drifting = (rng.random(n) < pr["drift_prob"]) & free
    drift_sd = np.where(drifting, rng.uniform(*pr["drift_sd"], n), 0.0)
    drift_half_life = np.where(drifting, log_uniform(rng, pr["drift_half_life"], n), 100.0)

    # Seasonal transitions: the schema's cycles if it has them, else the shared pool.
    count = _counts(rng, pr["seasons"], n, (use & s_seasonal[which]).astype(int)) * free
    M = len(pr["seasons"]) - 1
    pool = np.asarray(pr["periods"], float)
    own = (u & (s_nperiods[which] > 0)[:, None])
    choice = (rng.random((n, M)) * np.maximum(s_nperiods[which], 1)[:, None]).astype(int)
    centre = np.where(own, s_periods[which[:, None], choice], pool[rng.integers(len(pool), size=(n, M))])
    seasons = sample_shapes(rng, count, centre, np.ones((n, M)), pr)
    used = np.arange(M)[None, :] < count[:, None]
    season_push = rng.normal(0, pr["season_push"], (n, M)) * used * ordered[:, None]
    season_mobility = rng.normal(0, pr["season_mobility"], (n, M)) * used
    season_attraction = _centred(rng, pr["season_attraction"], valid[:, None, :] & (used & ~ordered[:, None])[..., None])

    moving = (rng.random(n) < pr["momentum_prob"]) & free
    momentum = np.where(moving, np.where(ordered, rng.uniform(*pr["momentum"], n), rng.uniform(*pr["habit"], n)), 0.0)
    memory = np.where(moving & ordered, log_uniform(rng, pr["memory"], n), 10.0)

    feedback = (rng.random(n) < pr["feedback_prob"]) & free
    feedback_push = np.where(feedback & ordered, rng.normal(0, pr["feedback_push"], n), 0.0)
    feedback_mobility = np.where(feedback, rng.uniform(*pr["feedback_mobility"], n), 0.0)
    feedback_attraction = _centred(rng, pr["feedback_attraction"], valid & (feedback & ~ordered)[:, None])

    innovation, t_df = st.innovations(n, rng, pr["innovations"], pr["t_df"])
    shocks = st.sample(n, rng, pr, innovation, t_df)
    ar = np.where(rng.random(n) < pr["ar_prob"], rng.uniform(*pr["ar"], n), 0.0)
    numeric_count = _counts(rng, pr["numeric_seasons"], n, 0)
    Mn = len(pr["numeric_seasons"]) - 1
    numeric_seasons = sample_shapes(rng, numeric_count, pool[rng.integers(len(pool), size=(n, Mn))],
                                    log_uniform(rng, pr["amplitude"], (n, Mn)), pr)
    base_level, scale = rng.uniform(*pr["level"], n), log_uniform(rng, pr["scale"], n)

    events = (shocks.jump_kind != st.NO_JUMPS) & (rng.random(n) < pr["event_prob"]) & free
    sign = np.where(rng.random(n) < 0.5, -1.0, 1.0)
    event_push = np.where(events & ordered, rng.uniform(*pr["event_push"], n) * sign, 0.0)
    event_mobility = np.where(events, rng.uniform(*pr["event_mobility"], n), 0.0)
    event_attraction = _centred(rng, pr["event_attraction"], valid & (events & ~ordered)[:, None])

    return CategoricalTable(labels, domain, naming.astype(object), ordered, k, law, np.where(valid, means, 0.0), shape_,
                            family, weights, pull, home, drift_sd, drift_half_life, seasons, season_push,
                            season_mobility, season_attraction, momentum, memory, feedback, feedback_push,
                            feedback_mobility, feedback_attraction, events, event_push, event_mobility, event_attraction,
                            level, np.where(valid, noise, 0.0), np.where(valid, half_life, 0.0), numeric_seasons, ar, shocks,
                            base_level, scale)


def _arrays(t: CategoricalTable) -> tuple:
    moves = t.weights > 0
    log_weights = np.where(moves, np.log(np.where(moves, t.weights, 1.0)), -np.inf)
    start = t.dwell_mean * moves.any(axis=2)  # in proportion to how long states last, never absorbed
    monotone = np.array([f.monotone for f in F.FAMILIES.values()])[t.family]
    return (t.ordered, monotone, t.states, t.law, t.dwell_scales(), t.dwell_shape, start, log_weights, t.pull, t.home,
            t.drift_sd, 2.0 ** (-1 / t.drift_half_life), t.season_push, t.season_mobility, t.season_attraction,
            t.momentum, 2.0 ** (-1 / t.memory), t.feedback_push, t.feedback_mobility, t.feedback_attraction, t.event_push,
            t.event_mobility, t.event_attraction, t.effect_level, t.effect_noise,
            1 - 2.0 ** (-1 / np.where(t.effect_half_life > 0, t.effect_half_life, 1.0)), t.ar, t.shocks.scale * (t.shocks.jump_kind > 0),
            t.level, t.scale)


def simulate(table: CategoricalTable, lengths, keys, numeric: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """(values, states) of every row, end to end. With ``numeric=False`` only the states are
    finished (the values' seasonality and scaling, which never steer the chain, are skipped)."""
    n = int(np.sum(lengths))
    values, states = np.empty(n), np.empty(n, np.int64)
    _simulate(values, states, offsets(lengths), np.asarray(keys, np.uint64), _arrays(table), table.seasons.arrays(),
              table.numeric_seasons.arrays(), table.shocks.arrays(), numeric)
    return values, states


def reference(table: CategoricalTable, lengths) -> tuple[np.ndarray, np.ndarray]:
    """Categorical.reference for every row: constant, the states' levels weighted by their mean
    dwells, and the sd of that mix plus seasonality and noise."""
    t = table
    w = t.dwell_mean / t.dwell_mean.sum(axis=1, keepdims=True)
    centre = (w * t.effect_level).sum(axis=1)
    var = (w * (t.effect_level - centre[:, None]) ** 2).sum(axis=1) + (w * t.effect_noise**2).sum(axis=1) * (
        1 + t.shocks.jump_moments()[1]) + (t.numeric_seasons.amplitudes() ** 2).sum(axis=1) / 2
    return np.repeat(t.scale * (t.level + centre), lengths), np.repeat(t.scale * np.sqrt(var), lengths)


@njit(parallel=True, cache=True)
def _simulate(values, states, starts, keys, model, seasons, numeric_seasons, sh, numeric):
    for i in prange(keys.size):
        a, b = starts[i], starts[i + 1]
        _row(values[a:b], states[a:b], i, keys[i], model, seasons, numeric_seasons, sh, numeric)


@njit(cache=True)
def _drifted(x, last, j, t, a, stream):
    """Entry j of a set of unit-variance OU processes (coefficient a per step) at step t, kept lazily:
    drawn fresh the first time, then advanced over the steps since it was last read."""
    if last[j] < 0:
        x[j] = rand.normal(stream)
    elif last[j] < t:
        ad = a ** (t - last[j])
        x[j] = ad * x[j] + math.sqrt(1 - ad * ad) * rand.normal(stream)
    last[j] = t
    return x[j]


@njit(cache=True)
def _row(values, states, i, key, model, seasons, numeric_seasons, sh, numeric):
    """generator.py's step loop for row i."""
    (ordered_, monotone_, n_states, law_, scales_, shape_, start_, log_weights, pull_, home_, drift_sd_, drift_a_,
     s_push, s_mobility, s_attraction, momentum_, memory_, fb_push_, fb_mobility_, fb_attr, ev_push_, ev_mobility_,
     ev_attr, effect_level, effect_noise, effect_rate, ar_, jump_scale_, level_, scale_) = model
    n, k, ordered, monotone = values.size, n_states[i], ordered_[i], monotone_[i]
    law, scales, dwell_shape = law_[i], scales_[i], shape_[i]
    pull, home, memory = pull_[i], home_[i], memory_[i]
    momentum, habit = (momentum_[i], 0.0) if ordered else (0.0, momentum_[i])  # ordered: run on; unordered: repeat
    fb_push, fb_mobility, ev_push, ev_mobility = fb_push_[i], fb_mobility_[i], ev_push_[i], ev_mobility_[i]
    sd, a, jump_scale = drift_sd_[i], drift_a_[i], jump_scale_[i]
    t_all = np.arange(n) * 1.0

    # The numeric series' noise (as TSI's irregular) and jumps.
    noise = np.empty(n)
    st.fill_shocks(noise, sh, i, key)
    c = math.sqrt(1 - ar_[i] * ar_[i])
    for t in range(1, n):
        noise[t] = ar_[i] * noise[t - 1] + c * noise[t]
    jumps = np.zeros(n)
    st.add_jumps(jumps, sh, i, key)

    # The transitions' seasonal shapes.
    n_seasons = seasons[0][i]
    cycle = np.empty((n_seasons, n))
    for m in range(n_seasons):
        cycle[m] = shape(t_all, i, m, seasons)

    chain, drift = rand.stream(key, CHAIN), rand.stream(key, DRIFT)
    x_moves, last = np.zeros(k * k), np.full(k * k, -1)  # the lazy OU of each move's weight
    hazard_drift = rand.normal(drift)
    c_drift = math.sqrt(1 - a * a)
    logw, w = np.empty(k), np.empty(k)
    last_move = np.full(k, -1)
    half = max(1.0, (k - 1) / 2)

    s = G._pick(start_[i, :k], rand.uniform(chain))  # occupancy roughly in proportion to how long states last
    tau, mom, f, jmp, e = 1, 0.0, 0.0, 0.0, effect_level[i, s]
    for t in range(n):
        if t > 0:
            mom *= memory
            hazard_drift = a * hazard_drift + c_drift * rand.normal(drift)
            mob = fb_mobility * abs(f) + ev_mobility * abs(jmp)
            for m in range(n_seasons):
                mob += s_mobility[i, m] * cycle[m, t]
            if not ordered:  # an attractive state also holds the chain: attraction lowers the hazard
                mob -= fb_attr[i, s] * f + ev_attr[i, s] * jmp
                for m in range(n_seasons):
                    mob -= s_attraction[i, m, s] * cycle[m, t]
            h = min(max(G._hazard(law, scales[s], dwell_shape, tau), 1e-12), 1 - 1e-12)
            shift = min(max(sd * hazard_drift + mob, -G.MAX_SHIFT), G.MAX_SHIFT)
            h = 1 / (1 + math.exp(-(math.log(h / (1 - h)) + shift)))
            u = rand.uniform(chain)
            moved = False
            if u < h:  # the chain may leave: work out where to (the cap below only lowers h)
                x = pull * (home - s) / half + momentum * mom + fb_push * f + ev_push * jmp  # 0 when unordered
                for m in range(n_seasons):
                    x += s_push[i, m] * cycle[m, t]
                x = min(max(x, -G.MAX_PUSH), G.MAX_PUSH)
                for j in range(k):
                    lw = log_weights[i, s, j]
                    if j != s and lw > -np.inf:
                        if sd:
                            lw += sd * _drifted(x_moves, last, s * k + j, t, a, drift)
                        lw += (x if j > s else -x) + fb_attr[i, j] * f + ev_attr[i, j] * jmp + (habit if j == last_move[s] else 0.0)
                        for m in range(n_seasons):
                            lw += s_attraction[i, m, j] * cycle[m, t]
                    logw[j] = lw
                if monotone:
                    G._monotone(s, logw)
                total = G._weights(s, logw, w)
                moved = total > 0 and u < (G._cap(h, w) if monotone else h)
            if moved:
                j = G._pick(w, rand.uniform(chain))
                mom += 1.0 if j > s else -1.0
                last_move[s], s, tau = j, j, 1
            else:
                tau += 1
        states[t] = s
        e += effect_rate[i, s] * (effect_level[i, s] - e)
        val = e + effect_noise[i, s] * noise[t]
        values[t] = val + jumps[t]
        f = 3 * math.tanh(val / 3)
        jmp = jumps[t] / jump_scale if jump_scale > 0 else 0.0

    if not numeric:
        return
    for m in range(numeric_seasons[0][i]):
        values += shape(t_all, i, m, numeric_seasons)
    for t in range(n):
        values[t] = scale_[i] * (level_[i] + values[t])
