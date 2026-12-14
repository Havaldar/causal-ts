"""Classical's stochastic dynamics for many series at once (generators/table.py): the model of
generator.py as padded arrays, sampled with a few vectorised draws and run by one compiled loop.

Per series, in order:

  1. the driving noise eps_t, unit variance: the noise model's own series (table.py) standardized
     by its own mean and sd, or fractional noise (ARFIMA(0, d, 0), below);
  2. the latent level x_t, one forward recursion (``_row``):

         x_t = x_{t-1} + kappa_r (target_t - x_{t-1}) + v_t + scale s_r eps_t
         target_t = level + scale (offset_r + T(t) + S(t))
         v_t = (1 - damping) v_{t-1} + scale slope_sd eta_t

     with r the regime at t, from a semi-Markov chain whose dwell laws are the categorical
     generator's;
  3. the observation y_t = g(z_t), z_t = (x_t - level) / scale + noise.

``Classical.simulate`` runs a table of one row, so there is one implementation. Each series draws
from its own key, in separate streams (regime chain, slope, observation noise, fractional noise)
and in time order, so the first n values don't depend on the length asked for.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numba
import scipy.fft
from numba import njit, prange

from .. import rand
from ..categorical.generator import LAWS, _pick
from ..table import ArrayTable, log_uniform, offsets, pick
from ..tsi import table as tsi
from . import table as T

NOISES = ("classical", "fractional")
DRIFTS = ("stationary", "reverting", "walk")
MAPS = ("identity", "exp", "logistic", "softplus")
CLASSICAL, FRACTIONAL = 0, 1
IDENTITY, EXP, LOGISTIC, SOFTPLUS = range(4)
CHAIN, SLOPE, OBSERVE, FGN = 6, 7, 8, 9  # stream salts (the noise model uses 1-5)
MAX_LOG = 30.0  # exp's exponent is clipped here, so a runaway walk stays finite


@dataclass(frozen=True)
class DynamicsTable(ArrayTable):
    core: T.ClassicalTable       # the noise model (unused on fractional rows)
    noise: np.ndarray            # (n,) int: CLASSICAL or FRACTIONAL
    hurst: np.ndarray
    level: np.ndarray
    scale: np.ndarray
    regimes: np.ndarray          # (n,) int, how many of the R columns are used
    reversion: np.ndarray        # (n, R) kappa per regime
    regime_scale: np.ndarray     # (n, R)
    offset: np.ndarray           # (n, R), in noise sds
    law: np.ndarray              # (n,) int, an index into categorical LAWS
    dwell_mean: np.ndarray       # (n, R)
    dwell_shape: np.ndarray
    trend: tsi.TrendTable
    seasonals: tsi.FourierTable
    slope_sd: np.ndarray
    damping: np.ndarray
    map: np.ndarray              # (n,) int, an index into MAPS
    gain: np.ndarray
    centre: np.ndarray
    size: np.ndarray
    observation_noise: np.ndarray

    def row(self, i: int):
        from ..categorical.generator import Dwell
        from .generator import Dynamics, Fractional, Observation, Regime, Slope

        k = self.regimes[i]
        noise = self.core.row(i) if self.noise[i] == CLASSICAL else Fractional(float(self.hurst[i]))
        regimes = tuple(Regime(float(self.reversion[i, r]), float(self.regime_scale[i, r]), float(self.offset[i, r]))
                        for r in range(k))
        dwell = Dwell(LAWS[self.law[i]], tuple(float(m) for m in self.dwell_mean[i, :k]), float(self.dwell_shape[i])) if k > 1 else None
        observation = Observation(MAPS[self.map[i]], float(self.gain[i]), float(self.centre[i]), float(self.size[i]),
                                  float(self.observation_noise[i]))
        return Dynamics(noise, float(self.level[i]), float(self.scale[i]), regimes, dwell, self.trend.row(i),
                        self.seasonals.row(i), Slope(float(self.slope_sd[i]), float(self.damping[i])), observation)

    @classmethod
    def from_rows(cls, models) -> "DynamicsTable":
        from .generator import PLACEHOLDER, Fractional

        n, R = len(models), max(len(m.regimes) for m in models)
        fractional = [isinstance(m.noise, Fractional) for m in models]
        t = cls(T.ClassicalTable.from_rows([PLACEHOLDER if f else m.noise for m, f in zip(models, fractional)]),
                np.array(fractional, np.int64), np.array([m.noise.hurst if f else 0.0 for m, f in zip(models, fractional)]),
                np.array([m.level for m in models], float), np.array([m.scale for m in models], float),
                np.zeros(n, np.int64), np.ones((n, R)), np.ones((n, R)), np.zeros((n, R)), np.zeros(n, np.int64),
                np.ones((n, R)), np.ones(n), tsi.TrendTable.from_rows([m.trend for m in models]),
                tsi.FourierTable.from_rows([m.seasonals for m in models]),
                np.array([m.slope.sd for m in models], float), np.array([m.slope.damping for m in models], float),
                np.array([MAPS.index(m.observation.map) for m in models], np.int64),
                *(np.array([getattr(m.observation, f) for m in models], float) for f in ("gain", "centre", "size", "noise")))
        for i, m in enumerate(models):
            k = t.regimes[i] = len(m.regimes)
            t.reversion[i, :k] = [r.reversion for r in m.regimes]
            t.regime_scale[i, :k] = [r.scale for r in m.regimes]
            t.offset[i, :k] = [r.offset for r in m.regimes]
            if m.dwell is not None:
                t.law[i], t.dwell_shape[i] = LAWS.index(m.dwell.law), m.dwell.shape
                t.dwell_mean[i, :k] = m.dwell.means
        return t

    def shares(self) -> np.ndarray:
        """(n, R): the share of time spent in each regime, proportional to its mean dwell."""
        w = self.dwell_mean * (np.arange(self.dwell_mean.shape[1]) < self.regimes[:, None])
        return w / w.sum(axis=1, keepdims=True)

    def dwell_scales(self) -> np.ndarray:
        """categorical Dwell.scales for every row: the geometric hazard or the Weibull / Lomax scale."""
        m, shape, law = self.dwell_mean, self.dwell_shape[:, None], self.law[:, None]
        weibull = m / np.vectorize(math.gamma)(1 + 1 / np.where(law == 1, shape, 1.0))
        return np.select([law == 0, law == 1], [1 / m, weibull], m * (shape - 1))

    def arrays(self) -> tuple:
        return (self.level, self.scale, self.regimes, self.reversion, self.regime_scale, self.offset, self.law,
                self.dwell_scales(), self.dwell_shape, self.shares(), self.slope_sd, self.damping, self.map, self.gain,
                self.centre, self.size, self.observation_noise)


# Sampling ------------------------------------------------------------------------------------

def _draw(rng, table: dict, names: tuple, shape) -> np.ndarray:
    """Codes (indices into ``names``) drawn with ``table``'s weights."""
    size = int(np.prod(shape))
    return np.array([names.index(k) for k in table])[pick(rng, table, size)].reshape(shape)


def sample(n: int, rng: np.random.Generator, pr: dict) -> DynamicsTable:
    """n models from the prior. The noise model is drawn first, exactly as before the dynamics
    existed, so with generator.STATIONARY the series are what they were."""
    return sample_dynamics(T.sample(n, rng, pr), rng, pr)


def sample_dynamics(core: T.ClassicalTable, rng: np.random.Generator, pr: dict) -> DynamicsTable:
    """The dynamics around ``core``'s noise models, one row each."""
    n, R = len(core), max(pr["regimes"])
    mean, var = core.moments()
    noise = _draw(rng, pr["noises"], NOISES, n)
    fractional = noise == FRACTIONAL
    hurst = np.where(fractional, rng.uniform(*pr["hurst"], n), 0.0)
    # Units: the noise is always standardized by its own mean and sd; the series is then put back in
    # the noise model's units (so kappa = 1 is today's series), and fractional noise gets a level and
    # scale drawn as the noise model's intercepts and noise scales are.
    level = np.where(fractional, rng.normal(0, pr["intercept_scale"], n), mean)
    scale = np.where(fractional, log_uniform(rng, pr["noise_scale"], n), np.sqrt(var))

    # Regimes: each draws its own drift; with two or more, scales and target offsets differ too.
    regimes = np.array(list(pr["regimes"]))[pick(rng, pr["regimes"], n)]
    used = np.arange(R)[None, :] < regimes[:, None]
    switching = (regimes > 1)[:, None]
    drift = _draw(rng, pr["drifts"], DRIFTS, (n, R))
    reversion = np.select([drift == 0, drift == 1], [1.0, log_uniform(rng, pr["reversion"], (n, R))], 0.0)
    regime_scale = np.exp(rng.normal(0, pr["regime_scale_sd"], (n, R)) * switching)
    offset = rng.normal(0, pr["regime_offset_sd"], (n, R)) * switching
    law = _draw(rng, pr["dwell_laws"], LAWS, n)
    dwell_shape = np.select([law == 1, law == 2], [rng.uniform(*pr["weibull_shape"], n), rng.uniform(*pr["lomax_shape"], n)], 1.0)
    dwell_mean = log_uniform(rng, pr["regime_dwell"], (n, R))

    # The target's moving part: TSI's trend and seasonal shapes, in noise sds.
    trend = tsi.sample_trends(n, rng, pr)
    count = np.searchsorted(np.cumsum(pr["seasons"]), rng.random(n) * sum(pr["seasons"]), side="right")
    M = len(pr["seasons"]) - 1
    centres = np.asarray(pr["periods"], float)[rng.integers(len(pr["periods"]), size=(n, max(M, 1)))]
    seasonals = tsi.sample_shapes(rng, count, centres, log_uniform(rng, pr["amplitude"], (n, max(M, 1))), pr)

    # A slope that wanders (local linear trend), damped in some series.
    sloped = rng.random(n) < pr["slope_prob"]
    slope_sd = np.where(sloped, log_uniform(rng, pr["slope_sd"], n), 0.0)
    damped = sloped & (rng.random(n) < pr["damped_prob"])
    damping = np.where(damped, math.log(2) / log_uniform(rng, pr["slope_half_life"], n), 0.0)

    # Observation map: steepness set by how far the latent moves in span_horizon steps ("span").
    reversion, regime_scale = np.where(used, reversion, 1.0), np.where(used, regime_scale, 1.0)
    shares = dwell_mean * used / (dwell_mean * used).sum(axis=1, keepdims=True)
    span = np.sqrt((shares * regime_scale**2).sum(axis=1) * _age_variance((shares * reversion).sum(axis=1), pr["span_horizon"]))
    kind = _draw(rng, pr["maps"], MAPS, n)
    gain = np.select([kind == EXP, kind >= LOGISTIC],
                     [log_uniform(rng, pr["exp_spread"], n), log_uniform(rng, pr["steepness"], n)], span) / span
    centre = np.where(kind >= LOGISTIC, rng.uniform(-1, 1, n) * span, 0.0)
    size = np.where((kind == EXP) | (kind == SOFTPLUS), log_uniform(rng, pr["size"], n), 1.0)
    noisy = rng.random(n) < pr["observation_noise_prob"]
    observation_noise = np.where(noisy, log_uniform(rng, pr["observation_noise"], n), 0.0)
    return DynamicsTable(core, noise, hurst, level, scale, regimes, reversion, regime_scale, np.where(used, offset, 0.0),
                         law, np.where(used, dwell_mean, 1.0), dwell_shape, trend, seasonals, slope_sd, damping, kind, gain,
                         centre, size, observation_noise)


def _age_variance(kappa, steps):
    """sum_{j < steps} (1 - kappa)^(2 j): the variance, per unit noise variance, that a level
    reverting at kappa reaches ``steps`` steps after a fixed start."""
    a = (1 - np.asarray(kappa, float)) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(a < 1, -np.expm1(steps * np.log(np.maximum(a, 1e-300))) / (1 - a), float(steps))


# Fractional noise ----------------------------------------------------------------------------

def fractional_noise(hurst, lengths, keys, memory: int) -> np.ndarray:
    """Unit-variance fractional noise per row, end to end: ARFIMA(0, d, 0) with d = H - 1/2
    (Hosking 1981), the discrete fractional Gaussian noise, whose correlations fall off as
    k^(2H - 2) like fGn's. It is white noise through the fractional-differencing filter
    psi_j = psi_{j-1} (j - 1 + d) / j, kept for ``memory`` lags:

        x_t = sum_{j < memory} psi_j w_{t-j} / sqrt(sum_j psi_j^2)

    The w come from the row's stream in time order (the memory - 1 before t = 0 first), so x_t
    depends on nothing after t and prefixes are exact at every length. The convolution runs by
    FFT, rows of the same size together."""
    lengths, keys = np.asarray(lengths, np.int64), np.asarray(keys, np.uint64)
    d = np.asarray(hurst, float) - 0.5
    j = np.arange(1, memory)
    psi = np.cumprod(np.concatenate([np.ones((d.size, 1)), (j - 1 + d[:, None]) / j], axis=1), axis=1)
    psi /= np.sqrt((psi**2).sum(axis=1, keepdims=True))
    w = _normals(np.array([rand.child(k, FGN) for k in keys], np.uint64), offsets(lengths + memory - 1))
    starts, out = offsets(lengths + memory - 1), np.empty(int(lengths.sum()))
    ends = offsets(lengths)
    for n in np.unique(lengths):
        rows = np.flatnonzero(lengths == n)
        size = scipy.fft.next_fast_len(int(n) + 2 * memory)
        noise = np.stack([w[starts[r]:starts[r + 1]] for r in rows])
        with scipy.fft.set_workers(numba.get_num_threads()):  # as many threads as the compiled loops
            x = scipy.fft.irfft(scipy.fft.rfft(noise, size, axis=1) * scipy.fft.rfft(psi[rows], size, axis=1), size, axis=1)
        for i, r in enumerate(rows):
            out[ends[r]:ends[r + 1]] = x[i, memory - 1:memory - 1 + n]
    return out


@njit(parallel=True, cache=True)
def _normals(keys, starts):
    """Row i's first starts[i + 1] - starts[i] standard normals from stream ``keys[i]``, end to end."""
    out = np.empty(starts[-1])
    for i in prange(keys.size):
        st = rand.stream(keys[i])
        for t in range(starts[i], starts[i + 1]):
            out[t] = rand.normal(st)
    return out


# Simulation ----------------------------------------------------------------------------------

def driving_noise(table: DynamicsTable, lengths, keys, prior: dict) -> np.ndarray:
    """eps_t of every row, end to end: unit variance, zero mean."""
    lengths, keys = np.asarray(lengths, np.int64), np.asarray(keys, np.uint64)
    eps, starts = np.empty(int(lengths.sum())), offsets(lengths)
    for kind in (CLASSICAL, FRACTIONAL):
        rows = np.flatnonzero(table.noise == kind)
        if rows.size == 0:
            continue
        if kind == CLASSICAL:
            core = table.core.take(rows)
            mean, var = core.moments()
            values = T.simulate(core, lengths[rows], keys[rows], prior)
        else:
            mean, var = np.zeros(rows.size), np.ones(rows.size)
            values = fractional_noise(table.hurst[rows], lengths[rows], keys[rows], prior["fractional_memory"])
        _place(eps, starts, rows, values, offsets(lengths[rows]), mean, np.sqrt(var))
    return eps


@njit(parallel=True, cache=True)
def _place(eps, starts, rows, values, sub, mean, sd):
    """Row rows[j]'s noise into eps, standardized: (values - mean_j) / sd_j."""
    for j in prange(rows.size):
        a = starts[rows[j]]
        for t in range(sub[j + 1] - sub[j]):
            eps[a + t] = (values[sub[j] + t] - mean[j]) / sd[j]


def simulate(table: DynamicsTable, lengths, keys, prior: dict) -> np.ndarray:
    """Every row's observed series, end to end."""
    eps = driving_noise(table, lengths, keys, prior)
    out = np.empty_like(eps)
    _simulate(out, eps, offsets(lengths), np.asarray(keys, np.uint64), table.arrays(), table.trend.arrays(),
              table.seasonals.arrays(), float(prior["start_age"]))
    return out


def reference(table: DynamicsTable, lengths, prior: dict) -> tuple[np.ndarray, np.ndarray]:
    """(level, scale) per step of every row: Generator.reference, end to end."""
    n = int(np.sum(lengths))
    level, scale = np.empty(n), np.empty(n)
    _references(level, scale, offsets(lengths), table.arrays(), table.trend.arrays(), table.seasonals.arrays(),
                float(prior["start_age"]))
    return level, scale


@njit(cache=True)
def _target(i, n, trend, shapes):
    """T(t) + S(t) for t = 0..n-1, in noise sds."""
    x = tsi.trend(i, n, trend)
    t = np.arange(n) * 1.0
    for m in range(shapes[0][i]):
        x += tsi.shape(t, i, m, shapes)
    return x


@njit(cache=True)
def _dwell(law, scale, shape, u):
    """Steps spent in a regime, drawn whole from the uniform u: the categorical generator's dwell
    laws (its _hazard), whose survival P(dwell > tau) is (1 - p)^tau, exp(-(tau / scale)^shape) or
    (1 + tau / scale)^-shape. The dwell is the first tau whose survival falls below u."""
    u = 1 - u  # in (0, 1]
    if law == 0:
        tau = math.log(u) / math.log1p(-scale) if scale < 1 else 0.0
    elif law == 1:
        tau = scale * (-math.log(u)) ** (1 / shape)
    else:
        tau = scale * (u ** (-1 / shape) - 1)
    return max(1, int(math.ceil(min(tau, 1e15))))


@njit(cache=True)
def _start_variance(kappa, age):
    """_age_variance for one kappa."""
    a = (1 - kappa) ** 2
    return age if a >= 1 else (1 - a**age) / (1 - a)


@njit(cache=True)
def _observe(kind, z, level, scale, gain, centre, size):
    """g(z): identity (the level in its own units), exp, logistic or softplus."""
    if kind == EXP:
        return size * math.exp(min(max(gain * z, -MAX_LOG), MAX_LOG))
    if kind == LOGISTIC:
        return 1 / (1 + math.exp(-min(max(gain * (z - centre), -MAX_LOG), MAX_LOG)))
    if kind == SOFTPLUS:
        a = gain * (z - centre)
        return size * (max(a, 0.0) + math.log1p(math.exp(-abs(a))))
    return level + scale * z


@njit(parallel=True, cache=True)
def _simulate(out, eps, starts, keys, model, trend, shapes, start_age):
    for i in prange(keys.size):
        a, b = starts[i], starts[i + 1]
        _row(out[a:b], eps[a:b], i, keys[i], model, _target(i, b - a, trend, shapes), start_age)


@njit(cache=True)
def _row(out, eps, i, key, model, target, start_age):
    """The latent level and its observation, step by step (the module docstring's recursion)."""
    (level, scale, regimes, reversion, regime_scale, offset, law, dwell_scale, dwell_shape, shares, slope_sd, damping,
     kind, gain, centre, size, observation_noise) = model
    k, lv, sc = regimes[i], level[i], scale[i]
    chain, slope, observe = rand.stream(key, CHAIN), rand.stream(key, SLOPE), rand.stream(key, OBSERVE)
    r = _pick(shares[i, :k], rand.uniform(chain)) if k > 1 else 0
    left = _dwell(law[i], dwell_scale[i, r], dwell_shape[i], rand.uniform(chain)) if k > 1 else -1
    v = 0.0
    # Start as though the level had run start_age steps from its target.
    start = target[0] if out.size else 0.0
    x = lv + sc * (offset[i, r] + start + regime_scale[i, r] * math.sqrt(_start_variance(reversion[i, r], start_age))
                   * rand.normal(chain))
    for t in range(out.size):
        if left == 0:  # the regime's dwell is over: move to one of the others
            r = (r + 1 + int(rand.uniform(chain) * (k - 1))) % k
            left = _dwell(law[i], dwell_scale[i, r], dwell_shape[i], rand.uniform(chain))
        left -= 1
        if slope_sd[i] > 0:
            v = (1 - damping[i]) * v + sc * slope_sd[i] * rand.normal(slope)
        goal = lv + sc * (offset[i, r] + target[t])
        x += reversion[i, r] * (goal - x) + v + sc * regime_scale[i, r] * eps[t]
        z = (x - lv) / sc
        if observation_noise[i] > 0:
            z += observation_noise[i] * rand.normal(observe)
        out[t] = _observe(kind[i], z, lv, sc, gain[i], centre[i], size[i])


@njit(parallel=True, cache=True)
def _references(level_out, scale_out, starts, model, trend, shapes, start_age):
    """Mean and sd of z per step, as the recursion's exact moments with white noise and the
    time-averaged regime; then level g(mean), scale half the spread of g over mean +- sd."""
    (level, scale, regimes, reversion, regime_scale, offset, _, _, _, shares, slope_sd, damping, kind, gain, centre,
     size, observation_noise) = model
    for i in prange(starts.size - 1):
        a, b = starts[i], starts[i + 1]
        target = _target(i, b - a, trend, shapes)
        p = shares[i, :regimes[i]]
        kappa = (p * reversion[i, :regimes[i]]).sum()
        s2 = (p * regime_scale[i, :regimes[i]] ** 2).sum()
        shift = (p * offset[i, :regimes[i]]).sum()
        d, q = 1 - damping[i], slope_sd[i] ** 2
        m = shift + (target[0] if b > a else 0.0)
        vx, cov, vv = s2 * _start_variance(kappa, start_age), 0.0, 0.0   # var x, cov(x, v), var v
        for t in range(b - a):
            m += kappa * (shift + target[t] - m)
            vx = (1 - kappa) ** 2 * vx + 2 * (1 - kappa) * d * cov + d * d * vv + q + s2
            cov = (1 - kappa) * d * cov + d * d * vv + q
            vv = d * d * vv + q
            sd = math.sqrt(vx + observation_noise[i] ** 2)
            hi = _observe(kind[i], m + sd, level[i], scale[i], gain[i], centre[i], size[i])
            lo = _observe(kind[i], m - sd, level[i], scale[i], gain[i], centre[i], size[i])
            level_out[a + t] = _observe(kind[i], m, level[i], scale[i], gain[i], centre[i], size[i])
            scale_out[a + t] = max(0.5 * (hi - lo), 1e-12)
