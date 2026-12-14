"""EventPulses for many series at once (generators/table.py): each setting an (n, MAX_TRAINS)
array (unused trains are 0), and one compiled loop over the rows that adds every train's pulses
to the row's baseline. ``EventPulses.simulate`` runs a table of one row, so there is one
implementation of the model. The baselines are TSI series, simulated by TSI's own batch loop.

A train is added in three small steps, each a compiled function of its own:

    times = _event_times(...)              # when: every event that can reach steps 0..n-1, in order
    amps, widths = _sizes(times, ...)      # how big and how wide each pulse is
    _add_pulses(y, times, amps, widths, ...)

Event times and sizes draw from two streams of the row's key, per train, in event order, from a
start that depends on the model only; so step t's value doesn't depend on the length.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from .. import rand, shocks
from ..table import ArrayTable, log_uniform, offsets, pick
from ..tsi.table import TSITable

MAX_TRAINS = 2
PERIODIC, POISSON, HAWKES, RENEWAL = range(4)                       # generator.TIMINGS
SPIKE, BOX, TRIANGLE, DECAY, BUMP, SAWTOOTH, STEP = range(7)         # generator.SHAPES
CONSTANT, IID, AR, TREND, CYCLE = range(5)                           # generator.AMPLITUDES
GAMMA, WEIBULL = range(2)                                            # generator.GAP_LAWS

DECAY_REACH = 14.0     # a decay is cut where exp(-u) < 1e-6
BUMP_REACH = 4.0       # a bump is cut at 4 widths either side
SAWTOOTH_HISTORY = 10  # a sawtooth's events start this many mean gaps before t = 0
JITTER_CUT = 0.45      # a tick moves by at most this much of a tick, so ticks keep their order


@dataclass(frozen=True)
class EventPulsesTable(ArrayTable):
    count: np.ndarray         # (n,) trains used
    # timing, (n, MAX_TRAINS) each
    timing: np.ndarray        # int: PERIODIC, POISSON, HAWKES or RENEWAL
    mean_gap: np.ndarray
    subdivisions: np.ndarray  # int
    fill: np.ndarray
    jitter: np.ndarray
    phase: np.ndarray
    branching: np.ndarray
    half_life: np.ndarray
    gap_law: np.ndarray       # int: GAMMA or WEIBULL
    gap_shape: np.ndarray
    # pulse shape
    shape: np.ndarray         # int: SPIKE ... STEP
    width: np.ndarray
    width_spread: np.ndarray
    attack: np.ndarray
    # amplitude
    size: np.ndarray
    up: np.ndarray
    amplitude: np.ndarray     # int: CONSTANT ... CYCLE
    spread: np.ndarray
    ar: np.ndarray
    amp_period: np.ndarray
    amp_phase: np.ndarray
    # the rest, (n,)
    has_baseline: np.ndarray  # bool
    baseline: TSITable        # every row has one; used where has_baseline
    scale: np.ndarray

    def row(self, i: int):
        from . import generator as G

        def train(j):
            timing = G.Timing(G.TIMINGS[self.timing[i, j]], float(self.mean_gap[i, j]), int(self.subdivisions[i, j]),
                              float(self.fill[i, j]), float(self.jitter[i, j]), float(self.phase[i, j]),
                              float(self.branching[i, j]), float(self.half_life[i, j]), G.GAP_LAWS[self.gap_law[i, j]],
                              float(self.gap_shape[i, j]))
            pulse = G.Pulse(G.SHAPES[self.shape[i, j]], float(self.width[i, j]), float(self.width_spread[i, j]),
                            float(self.attack[i, j]))
            amplitude = G.Amplitude(float(self.size[i, j]), float(self.up[i, j]), G.AMPLITUDES[self.amplitude[i, j]],
                                    float(self.spread[i, j]), float(self.ar[i, j]), float(self.amp_period[i, j]),
                                    float(self.amp_phase[i, j]))
            return G.Train(timing, pulse, amplitude)

        baseline = self.baseline.row(i) if self.has_baseline[i] else None
        return G.EventPulsesModel(tuple(train(j) for j in range(self.count[i])), baseline, float(self.scale[i]))

    @classmethod
    def from_rows(cls, models) -> "EventPulsesTable":
        from . import generator as G
        from ..tsi.generator import TSIModel

        n, M = len(models), MAX_TRAINS
        ints = ("timing", "subdivisions", "gap_law", "shape", "amplitude")
        floats = ("mean_gap", "fill", "jitter", "phase", "branching", "half_life", "gap_shape", "width", "width_spread",
                  "attack", "size", "up", "spread", "ar", "amp_period", "amp_phase")
        f = {k: np.zeros((n, M), np.int64) for k in ints} | {k: np.zeros((n, M)) for k in floats}
        for i, m in enumerate(models):
            for j, tr in enumerate(m.trains):
                t, p, a = tr.timing, tr.pulse, tr.amplitude
                f["timing"][i, j], f["gap_law"][i, j] = G.TIMINGS.index(t.kind), G.GAP_LAWS.index(t.gap_law)
                f["shape"][i, j], f["amplitude"][i, j] = G.SHAPES.index(p.kind), G.AMPLITUDES.index(a.kind)
                f["subdivisions"][i, j] = t.subdivisions
                for k, v in (("mean_gap", t.mean_gap), ("fill", t.fill), ("jitter", t.jitter), ("phase", t.phase),
                             ("branching", t.branching), ("half_life", t.half_life), ("gap_shape", t.gap_shape),
                             ("width", p.width), ("width_spread", p.width_spread), ("attack", p.attack),
                             ("size", a.size), ("up", a.up), ("spread", a.spread), ("ar", a.ar),
                             ("amp_period", a.period), ("amp_phase", a.phase)):
                    f[k][i, j] = v
        return cls(np.array([len(m.trains) for m in models], np.int64), **f,
                   has_baseline=np.array([m.baseline is not None for m in models], bool),
                   baseline=TSITable.from_rows([m.baseline or TSIModel() for m in models]),
                   scale=np.array([m.scale for m in models], float))


def sample(n: int, rng: np.random.Generator, pr: dict, baseline) -> EventPulsesTable:
    """n models from the prior (generator.PRIOR); ``baseline`` is the TSI generator for baselines."""
    M, shape2 = MAX_TRAINS, (n, MAX_TRAINS)

    def choose(table, names, size=shape2):
        codes = np.array([names.index(k) if isinstance(k, str) else k for k in table])
        return codes[pick(rng, table, int(np.prod(size)))].reshape(size)

    count = choose(pr["trains"], None, n).astype(np.int64)
    used = np.arange(M)[None, :] < count[:, None]

    # When
    shape = choose(pr["shapes"], ("spike", "box", "triangle", "decay", "bump", "sawtooth", "step"))
    timing = choose(pr["timings"], ("periodic", "poisson", "hawkes", "renewal"))
    gap = np.where(shape == STEP, log_uniform(rng, pr["step_gap"], shape2), log_uniform(rng, pr["mean_gap"], shape2))
    periodic, hawkes, renewal = timing == PERIODIC, timing == HAWKES, timing == RENEWAL
    subdivisions = np.where(periodic, choose(pr["subdivisions"], None), 1).astype(np.int64)
    fill = np.where(subdivisions > 1, rng.random(shape2), 0.0)
    jitter = np.where(periodic & (rng.random(shape2) < pr["jitter_prob"]), rng.uniform(*pr["jitter"], shape2), 0.0)
    phase = np.where(periodic, rng.random(shape2) * gap * (1 + (subdivisions - 1) * fill), 0.0)
    branching = np.where(hawkes, rng.uniform(*pr["hawkes_branching"], shape2), 0.0)
    half_life = np.where(hawkes, log_uniform(rng, pr["hawkes_half_life"], shape2), 0.0)
    gap_law = np.where(renewal, choose(pr["gap_laws"], ("gamma", "weibull")), GAMMA)
    gap_shape = np.where(renewal, log_uniform(rng, pr["gap_shape"], shape2), 1.0)

    # How wide: spikes are one step wide; a sawtooth's width is the gap and a step's is unused
    sized = (shape == BOX) | (shape == TRIANGLE) | (shape == DECAY) | (shape == BUMP)
    width = np.where(sized, np.maximum(1.0, gap * log_uniform(rng, pr["width"], shape2)), 1.0)
    width_spread = np.where(sized, rng.uniform(*pr["width_spread"], shape2), 0.0)
    attack = np.where(shape == DECAY, log_uniform(rng, pr["attack"], shape2), 0.0)

    # How big
    size = log_uniform(rng, pr["size"], shape2)
    signs = choose(pr["signs"], ("up", "down", "mixed"))
    up = np.select([shape == STEP, signs == 0, signs == 1], [rng.uniform(*pr["step_up"], shape2), 1.0, 0.0], rng.random(shape2))
    amplitude = choose(pr["amplitudes"], ("constant", "iid", "ar", "trend", "cycle"))
    spread = np.select([(amplitude == IID) | (amplitude == AR), amplitude == TREND, amplitude == CYCLE],
                       [rng.uniform(*pr["spread"], shape2), rng.uniform(*pr["trend_swing"], shape2),
                        rng.uniform(*pr["cycle_swing"], shape2)], 0.0)
    ar = np.where(amplitude == AR, rng.uniform(*pr["ar"], shape2), 0.0)
    amp_period = np.select([amplitude == TREND, amplitude == CYCLE],
                           [log_uniform(rng, pr["trend_horizon"], shape2), gap * log_uniform(rng, pr["cycle_gaps"], shape2)], 0.0)
    amp_phase = np.where(amplitude == CYCLE, rng.uniform(0, 2 * np.pi, shape2), 0.0)

    has_baseline = rng.random(n) < pr["baseline_prob"]
    tsi = baseline.sample_table(n, rng)
    scale = log_uniform(rng, pr["scale"], n)

    def only_used(x):
        return np.where(used, x, 0).astype(x.dtype)

    return EventPulsesTable(count, *(only_used(x) for x in (
        timing, gap, subdivisions, fill, jitter, phase, branching, half_life, gap_law, gap_shape, shape, width,
        width_spread, attack, size, up, amplitude, spread, ar, amp_period, amp_phase)), has_baseline, tsi, scale)


# Simulation

TIMES, SIZES, BASELINE = 1, 2, 1000  # stream salts: train j uses 10 j + TIMES and 10 j + SIZES


def simulate(table: EventPulsesTable, lengths, keys, baseline, with_reference=True):
    """The values of every row end to end, and with_reference, their (level, scale) too (else None)."""
    lengths, keys = np.asarray(lengths, np.int64), np.asarray(keys, np.uint64)
    out, base_ref = _baselines(table, lengths, keys, baseline)
    _simulate(out, offsets(lengths), keys, table.count, _timing(table), _pulse(table), _amplitude(table), table.scale)
    return out, (_reference(table, lengths, base_ref) if with_reference else None)


def reference(table: EventPulsesTable, lengths, baseline) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.asarray(lengths, np.int64)
    idx = np.flatnonzero(table.has_baseline)
    ref = baseline.reference_table(table.baseline.take(idx), lengths[idx]) if idx.size else (np.zeros(0), np.zeros(0))
    return _reference(table, lengths, _place(ref, idx, lengths))


def _baselines(table, lengths, keys, baseline):
    """The baseline of every row end to end (zero where it has none), and its (level, scale)."""
    idx = np.flatnonzero(table.has_baseline)
    if not idx.size:
        zero = np.zeros(int(lengths.sum()))
        return zero, (zero, zero)
    child = np.array([rand.child(k, BASELINE) for k in keys[idx]], np.uint64)
    values, ref = baseline.simulate_with_reference(table.baseline.take(idx), lengths[idx], child)
    out, level, scale = _place((values, *ref), idx, lengths)
    return out, (level, scale)


def _place(parts, idx, lengths):
    """Arrays holding rows idx end to end, spread out to all rows end to end (zeros elsewhere)."""
    starts, sub = offsets(lengths), offsets(lengths[idx])
    out = tuple(np.zeros(starts[-1]) for _ in parts)
    for k, i in enumerate(idx):
        for o, p in zip(out, parts):
            o[starts[i]:starts[i + 1]] = p[sub[k]:sub[k + 1]]
    return out


def _timing(t: EventPulsesTable) -> tuple:
    """Per train: kind, the start of its events (how far before t = 0 a pulse can still reach
    step 0), how far past the end a pulse can reach back, and each kind's settings."""
    period = t.mean_gap * (1 + (t.subdivisions - 1) * t.fill)
    reach = t.width * (1 + t.width_spread)
    ahead = np.select([t.shape == SPIKE, t.shape == STEP, t.shape == DECAY, t.shape == BUMP, t.shape == SAWTOOTH],
                      [1.0, 0.0, DECAY_REACH * reach, BUMP_REACH * reach, SAWTOOTH_HISTORY * t.mean_gap], reach)
    behind = np.where(t.shape == BUMP, BUMP_REACH * reach, 0.0)
    gap = np.where(t.mean_gap > 0, t.mean_gap, 1.0)  # unused trains have 0
    mu = (1 - t.branching) / gap  # the Hawkes baseline that gives a mean rate 1 / mean_gap
    decay = np.where(t.half_life > 0, np.log(2) / np.where(t.half_life > 0, t.half_life, 1.0), 0.0)
    return (t.timing, -np.ceil(ahead), behind, t.mean_gap, period, t.subdivisions, t.fill, t.jitter, t.phase, mu,
            t.branching, decay, t.gap_law, t.gap_shape)


def _pulse(t: EventPulsesTable) -> tuple:
    r = np.where(t.shape == DECAY, t.attack, 0.5)
    u = r * np.log(1 / r) / (1 - r)  # where exp(-u) - exp(-u / r) peaks
    return t.shape, t.width, t.width_spread, t.attack, np.exp(-u) - np.exp(-u / r)


def _amplitude(t: EventPulsesTable) -> tuple:
    return t.size, t.up, t.amplitude, t.spread, t.ar, t.amp_period, t.amp_phase


@njit(parallel=True, cache=True)
def _simulate(out, starts, keys, count, timing, pulse, amplitude, scale):
    for i in prange(keys.size):
        y = out[starts[i]:starts[i + 1]]
        for j in range(count[i]):
            times = _event_times(rand.stream(keys[i], 10 * j + TIMES), y.size, i, j, timing)
            amps, widths = _sizes(rand.stream(keys[i], 10 * j + SIZES), times, i, j, pulse, amplitude)
            _add_pulses(y, times, amps, widths, pulse[0][i, j], pulse[3][i, j], pulse[4][i, j])
        for s in range(y.size):
            y[s] *= scale[i]


@njit(cache=True)
def _event_times(st, n, i, j, timing):
    """Every event of train j that reaches steps 0..n-1, in time order, and one more after them
    (a sawtooth ramps up to it)."""
    kind, start, behind, gap, period, subdivisions, fill, jitter, phase, mu, branching, decay, law, shape = timing
    t0, t1 = start[i, j], n - 1 + behind[i, j]
    if kind[i, j] == PERIODIC:
        return _periodic(st, t0, t1, period[i, j], subdivisions[i, j], fill[i, j], jitter[i, j], phase[i, j])
    if kind[i, j] == RENEWAL:
        return _renewal(st, t0, t1, gap[i, j], law[i, j], shape[i, j])
    return _counted(st, t0, t1, mu[i, j], branching[i, j], decay[i, j])  # Poisson: branching 0


@njit(cache=True)
def _push(times, k, x):
    """times[k] = x, growing the array when it is full."""
    if k == times.size:
        bigger = np.empty(2 * times.size)
        bigger[:k] = times
        times = bigger
    times[k] = x
    return times, k + 1


@njit(cache=True)
def _periodic(st, t0, t1, period, subdivisions, fill, jitter, phase):
    """Ticks every period / subdivisions steps from phase; the first of each beat fires, the
    others with probability fill; each moved by jitter * N(0, 1) ticks (cut at JITTER_CUT)."""
    tick = period / subdivisions
    times, k = np.empty(16), 0
    j = int(math.floor((t0 - phase) / tick)) - 1
    while True:
        uniform = rand.uniform(st)  # both draws are taken every tick, fired or not
        offset = min(max(jitter * rand.normal(st), -JITTER_CUT), JITTER_CUT) * tick
        if j % subdivisions == 0 or uniform < fill:
            times, k = _push(times, k, phase + j * tick + offset)
            if times[k - 1] > t1:
                return times[:k]
        j += 1


@njit(cache=True)
def _renewal(st, t0, t1, mean_gap, law, shape):
    """Gaps of mean mean_gap, gamma or Weibull with the given shape, from part of a gap before t0."""
    times, k = np.empty(16), 0
    t = t0 - mean_gap * rand.uniform(st)
    weibull_mean = math.gamma(1 + 1 / shape)
    while True:
        if law == GAMMA:
            t += mean_gap * rand.gamma(st, shape) / shape
        else:
            t += mean_gap * (-math.log(1.0 - rand.uniform(st))) ** (1 / shape) / weibull_mean
        times, k = _push(times, k, t)
        if t > t1:
            return times[:k]


@njit(cache=True)
def _counted(st, t0, t1, mu, branching, decay):
    """N_t ~ Poisson(lam_t) events at each step t, as shocks.HawkesJumps counts its jumps: lam
    relaxes to mu at rate decay and each event adds branching (1 - exp(-decay)); started at the
    mean rate mu / (1 - branching). With branching 0, plain Poisson(mu) counts."""
    times, k = np.empty(16), 0
    delta = math.exp(-decay)
    lam = mu / (1 - branching)
    t = int(math.ceil(t0))
    while True:
        count = shocks._poisson(lam, rand.uniform(st))
        for _ in range(count):
            times, k = _push(times, k, float(t))
        if count and t > t1:
            return times[:k]
        lam = mu + delta * (lam - mu) + branching * (1 - delta) * count
        t += 1


@njit(cache=True)
def _sizes(st, times, i, j, pulse, amplitude):
    """Each pulse's amplitude size * sign * factor and width; three draws per pulse, in order."""
    shape, width, width_spread = pulse[0][i, j], pulse[1][i, j], pulse[2][i, j]
    size, up, kind, spread, ar, period, phase = amplitude
    size, up, kind, spread, ar, period, phase = (size[i, j], up[i, j], kind[i, j], spread[i, j], ar[i, j], period[i, j],
                                                 phase[i, j])
    amps, widths = np.empty(times.size), np.empty(times.size)
    x = 0.0
    for k in range(times.size):
        sign = 1.0 if rand.uniform(st) < up else -1.0
        z = rand.normal(st)
        x = z if k == 0 else ar * x + math.sqrt(1 - ar * ar) * z  # unit-variance AR(1) over events
        amps[k] = size * sign * _factor(kind, x, times[k], spread, period, phase)
        widths[k] = width * (1 + width_spread * (2 * rand.uniform(st) - 1))
        if shape == SAWTOOTH:
            widths[k] = times[k + 1] - times[k] if k + 1 < times.size else 1.0
    return amps, widths


@njit(inline="always")
def _factor(kind, x, tau, spread, period, phase):
    if kind == TREND:
        return math.exp(spread * math.tanh(tau / period))
    if kind == CYCLE:
        return math.exp(spread * math.sin(2 * math.pi * tau / period + phase))
    return math.exp(spread * x - spread * spread / 2)  # constant (spread 0), iid (ar 0) or AR


@njit(cache=True)
def _add_pulses(y, times, amps, widths, shape, attack, peak):
    """y_t += a_k h((t - tau_k) / w_k) over each pulse's reach; steps (events from t = 0 on) as a
    running sum."""
    n = y.size
    if shape == STEP:
        jumps = np.zeros(n)
        for k in range(times.size):  # the staircase starts at 0 at t = 0
            s = int(math.ceil(times[k]))
            if 0 <= times[k] and s < n:
                jumps[s] += amps[k]
        level = 0.0
        for s in range(n):
            level += jumps[s]
            y[s] += level
        return
    lo, hi = (-BUMP_REACH, BUMP_REACH) if shape == BUMP else (0.0, DECAY_REACH if shape == DECAY else 1.0)
    for k in range(times.size):
        w = widths[k]
        if w <= 0:
            continue
        first = max(0, int(math.ceil(times[k] + lo * w)))
        last = min(n, int(math.ceil(times[k] + hi * w)))
        for s in range(first, last):
            y[s] += amps[k] * _h(shape, (s - times[k]) / w, attack, peak)


@njit(inline="always")
def _h(shape, u, attack, peak):
    if shape == TRIANGLE:
        return 1.0 - abs(2.0 * u - 1.0)
    if shape == DECAY:
        return (math.exp(-u) - math.exp(-u / attack)) / peak
    if shape == BUMP:
        return math.exp(-0.5 * u * u)
    if shape == SAWTOOTH:
        return u
    return 1.0  # spike, box


# Reference: the baseline's, plus the pulses' mean and variance by Campbell's theorem:
# rate * E[a] * integral of h, and rate * E[a^2] * integral of h^2, per step. Exact for Poisson
# times and independent amplitudes; for the others (and trend and cycle factors, taken as 1)
# it is the right size but not exact.

def _reference(t: EventPulsesTable, lengths, base) -> tuple[np.ndarray, np.ndarray]:
    w, r = t.width, np.where(t.shape == DECAY, t.attack, 0.5)
    peak = _pulse(t)[4]
    shapes = [t.shape == SPIKE, t.shape == BOX, t.shape == TRIANGLE, t.shape == DECAY, t.shape == BUMP,
              t.shape == SAWTOOTH]
    h1 = np.select(shapes, [1.0, w, w / 2, w * (1 - r) / peak, w * np.sqrt(2 * np.pi), t.mean_gap / 2], 0.0)
    h2 = np.select(shapes, [1.0, w, w / 3, w * (0.5 - 2 * r / (1 + r) + r / 2) / peak**2, w * np.sqrt(np.pi),
                            t.mean_gap / 3], 0.0)
    a2 = np.where((t.amplitude == IID) | (t.amplitude == AR), np.exp(t.spread**2), 1.0)  # E f^2 (trend, cycle: about 1)
    rate = np.where(t.mean_gap > 0, 1 / np.where(t.mean_gap > 0, t.mean_gap, 1.0), 0.0)  # 0 for unused trains
    mean, var = rate * t.size * (2 * t.up - 1), rate * t.size**2 * a2
    # A sawtooth isn't shot noise: exactly one ramp covers each step, so its variance is
    # E[a^2] / 3 - E[a]^2 / 4 (the ramp is U(0, 1) at a random step).
    saw = t.shape == SAWTOOTH
    var_saw = (t.size**2 * a2 / 3 - (t.size * (2 * t.up - 1)) ** 2 / 4) * (t.mean_gap > 0)
    step = t.shape == STEP  # steps add up: their mean and variance grow by these each step
    m0, m1 = np.where(step, 0.0, mean * h1).sum(axis=1), np.where(step, mean, 0.0).sum(axis=1)
    v0, v1 = np.select([step, saw], [0.0, var_saw], var * h2).sum(axis=1), np.where(step, var, 0.0).sum(axis=1)
    level, scale = np.empty(int(np.sum(lengths))), np.empty(int(np.sum(lengths)))
    _fill_reference(level, scale, offsets(lengths), base[0], base[1], m0, m1, v0, v1, t.scale)
    return level, scale


@njit(parallel=True, cache=True)
def _fill_reference(level, scale, starts, base_level, base_scale, m0, m1, v0, v1, size):
    for i in prange(starts.size - 1):
        for s in range(starts[i], starts[i + 1]):
            steps = s - starts[i] + 1.0
            level[s] = size[i] * (base_level[s] + m0[i] + m1[i] * steps)
            scale[s] = size[i] * math.sqrt(base_scale[s] ** 2 + v0[i] + v1[i] * steps)
