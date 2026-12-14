"""The shocks of shocks.py for many series at once: settings as arrays, and compiled steps.

Classical, TSI and the categorical generator all build their noise from the same parts: a
unit-variance innovation z_t (normal, t or Laplace), a volatility model s_t, and jumps J_t. Here
the settings of n series are arrays (``ShockTable``), and two compiled functions fill one series:

    sh = table.arrays()             # once, outside the compiled loop
    fill_shocks(e, sh, i, key)      # e_t = s_t z_t, unit variance
    add_jumps(j, sh, i, key)        # adds J_t (nothing for series without jumps)

Innovations, volatility noise and jumps each draw from their own stream of the series' key, in
time order, so prefixes stay exact. The dataclasses in shocks.py remain the readable definition of
each model; ``row`` turns a table row back into them and tests check the two agree.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.special import gammaln

from . import rand, shocks
from .table import ArrayTable, log_uniform, pick

VOLATILITY = ("constant", "arch", "garch", "gjr", "tgarch", "sv")
CONSTANT, ARCH, GARCH, GJR, TGARCH, SV = range(6)
JUMPS = ("none", "poisson", "hawkes")
NO_JUMPS, POISSON, HAWKES = range(3)


@dataclass(frozen=True)
class ShockTable(ArrayTable):
    """Per series: the innovation law, the volatility model and the jumps.

    vol holds the model's coefficients by kind: ARCH (alpha_1, alpha_2, alpha_3), GARCH (alpha,
    beta, 0), GJR (alpha, beta, gamma), TGARCH (alpha_pos, alpha_neg, beta), SV (phi, sigma, 0).
    Jumps: rate is the Poisson rate or the Hawkes baseline; sizes are scale * sign * |z| with z of
    law jump_law (an innovation code) and sign + with probability up."""

    innovation: np.ndarray  # int codes, rand.NORMAL / STUDENT_T / LAPLACE
    t_df: np.ndarray
    vol_kind: np.ndarray
    vol: np.ndarray         # (n, 3)
    jump_kind: np.ndarray
    rate: np.ndarray
    branching: np.ndarray
    decay: np.ndarray
    scale: np.ndarray
    up: np.ndarray
    jump_law: np.ndarray
    jump_df: np.ndarray

    def volatility(self, i: int):
        kind, (a, b, c) = self.vol_kind[i], (float(x) for x in self.vol[i])
        if kind == ARCH:
            return shocks.ARCH(tuple(float(x) for x in self.vol[i] if x > 0))
        return {CONSTANT: shocks.Constant(), GARCH: shocks.GARCH(a, b), GJR: shocks.GJR(a, c, b),
                TGARCH: shocks.TGARCH(a, b, c), SV: shocks.StochVol(a, b)}[kind]

    def jumps(self, i: int):
        law, df = shocks.INNOVATIONS[self.jump_law[i]], float(self.jump_df[i])
        if self.jump_kind[i] == POISSON:
            return shocks.PoissonJumps(float(self.rate[i]), float(self.scale[i]), float(self.up[i]), law, df)
        if self.jump_kind[i] == HAWKES:
            return shocks.HawkesJumps(float(self.rate[i]), float(self.branching[i]), float(self.decay[i]),
                                      float(self.scale[i]), float(self.up[i]), law, df)
        return shocks.NoJumps()

    def arrays(self) -> tuple:
        """The fields, plus the constants of ``constants``, as a tuple for ``fill_shocks`` and ``add_jumps``."""
        omega, start = self.constants()
        return (self.innovation, self.t_df, self.vol_kind, self.vol, omega, start, self.jump_kind, self.rate,
                self.branching, self.decay, self.scale, self.up, self.jump_law, self.jump_df)

    def row(self, i: int):
        """(innovation name, t_df, volatility model, jumps)."""
        return shocks.INNOVATIONS[self.innovation[i]], float(self.t_df[i]), self.volatility(i), self.jumps(i)

    @classmethod
    def from_rows(cls, rows) -> "ShockTable":
        """From (innovation, t_df, volatility, jumps) per series."""
        n = len(rows)
        out = {f: np.zeros(n) for f in ("t_df", "rate", "branching", "decay", "scale", "up", "jump_df")}
        ints = {f: np.zeros(n, np.int64) for f in ("innovation", "vol_kind", "jump_kind", "jump_law")}
        vol = np.zeros((n, 3))
        for i, (innovation, t_df, v, j) in enumerate(rows):
            ints["innovation"][i], out["t_df"][i] = shocks.INNOVATIONS.index(innovation), t_df
            ints["vol_kind"][i] = [shocks.Constant, shocks.ARCH, shocks.GARCH, shocks.GJR, shocks.TGARCH,
                                   shocks.StochVol].index(type(v))
            vol[i] = {shocks.Constant: lambda: (0, 0, 0), shocks.ARCH: lambda: tuple(v.alpha) + (0,) * (3 - len(v.alpha)),
                      shocks.GARCH: lambda: (v.alpha, v.beta, 0), shocks.GJR: lambda: (v.alpha, v.beta, v.gamma),
                      shocks.TGARCH: lambda: (v.alpha_pos, v.alpha_neg, v.beta),
                      shocks.StochVol: lambda: (v.phi, v.sigma, 0)}[type(v)]()
            ints["jump_kind"][i] = [shocks.NoJumps, shocks.PoissonJumps, shocks.HawkesJumps].index(type(j))
            if not isinstance(j, shocks.NoJumps):
                out["rate"][i] = j.rate if isinstance(j, shocks.PoissonJumps) else j.baseline
                if isinstance(j, shocks.HawkesJumps):
                    out["branching"][i], out["decay"][i] = j.branching, j.decay
                out["scale"][i], out["up"][i], out["jump_df"][i] = j.scale, j.up, j.t_df
                ints["jump_law"][i] = shocks.INNOVATIONS.index(j.size_law)
        return cls(vol=vol, **ints, **out)

    def abs_moment(self) -> np.ndarray:
        """E|z| of each series' innovation."""
        return abs_moment(self.innovation, self.t_df)

    def jump_moments(self) -> tuple[np.ndarray, np.ndarray]:
        """(mean, variance) of J_t per series, as the jump classes' ``moments``."""
        size_mean = (2 * self.up - 1) * self.scale * abs_moment(self.jump_law, self.jump_df)
        hawkes = self.jump_kind == HAWKES
        rate = np.where(hawkes, self.rate / np.where(hawkes, 1 - self.branching, 1.0), self.rate)
        delta = np.exp(-self.decay)
        a = self.branching * (1 - delta)
        r = (a + delta) ** 2
        count_var = np.where(hawkes, rate * (1 - r + a * a) / np.where(hawkes, 1 - r, 1.0), rate)
        on = self.jump_kind != NO_JUMPS
        mean = np.where(on, rate * size_mean, 0.0)
        var = np.where(on, rate * (self.scale**2 - size_mean**2) + size_mean**2 * count_var, 0.0)
        return mean, var

    def constants(self) -> tuple[np.ndarray, np.ndarray]:
        """(omega, start) per series: the volatility constant that gives unit variance (GARCH
        family: of h; TGARCH: of s) and where the model starts (TGARCH: E s; SV: the sd of log h)."""
        a, b, c = self.vol.T
        kind = self.vol_kind
        omega = np.select([kind == ARCH, kind == GARCH, kind == GJR], [1 - a - b - c, 1 - a - b, 1 - a - c / 2 - b], 1.0)
        start = np.ones(len(self))
        tg = np.flatnonzero(kind == TGARCH)
        if tg.size:  # TGARCH sets the scale of s: omega so that E s^2 = 1, started at E s
            a, b, c = self.vol[tg].T
            az = self.take(tg).abs_moment()
            ea = c + (a + b) * az / 2
            ea2 = c * c + c * (a + b) * az + (a * a + b * b) / 2
            omega[tg] = 1 / np.sqrt((1 + 2 * ea / (1 - ea)) / (1 - ea2))
            start[tg] = omega[tg] / (1 - ea)
        sv = np.flatnonzero(kind == SV)  # SV: start is the sd of x = log h + sd^2 / 2
        start[sv] = self.vol[sv, 1] / np.sqrt(1 - self.vol[sv, 0] ** 2)
        return omega, start


def sample(n: int, rng: np.random.Generator, prior: dict, innovation: np.ndarray | None = None,
           t_df: np.ndarray | None = None, jumps: bool = True) -> ShockTable:
    """n shock settings from a generator's prior (the keys of shocks.DEFAULTS), as
    shocks.sample and shocks.sample_jumps draw them. ``innovation`` and ``t_df`` are the
    generator's own draws (each generator has its own innovation prior)."""
    pr = prior
    if innovation is None:
        innovation = np.zeros(n, np.int64)
        t_df = np.zeros(n)
    kind = np.array([VOLATILITY.index(k) for k in pr["volatility"]])[pick(rng, pr["volatility"], n)]
    vol = np.zeros((n, 3))

    q = rng.integers(1, pr["arch_order"] + 1, n)
    g = rng.standard_gamma(1.0, (n, 3)) * (np.arange(3)[None, :] < np.minimum(q, 3)[:, None])
    arch = rng.uniform(*pr["arch_persistence"], n)[:, None] * g / g.sum(axis=1, keepdims=True)
    pers = rng.uniform(*pr["garch_persistence"], n)
    alpha = pers * rng.uniform(*pr["garch_alpha_share"], n)
    garch = np.stack([alpha, pers - alpha, np.zeros(n)], axis=1)
    ga, gg = rng.uniform(*pr["gjr_alpha"], n), rng.uniform(*pr["gjr_gamma"], n)
    gjr = np.stack([ga, rng.uniform(*pr["garch_persistence"], n) - ga - gg / 2, gg], axis=1)
    neg = rng.uniform(*pr["tgarch_alpha"], n)
    pos, beta = rng.uniform(0, neg), rng.uniform(*pr["tgarch_beta"], n)
    az = np.sqrt(2 / np.pi)  # E|z| of the normal, the largest of the three laws: safe for all
    while True:  # shrink beta until E a(z)^2 < 0.99, as shocks.sample does
        high = beta * beta + beta * (pos + neg) * az + (pos * pos + neg * neg) / 2 >= 0.99
        if not high.any():
            break
        beta = np.where(high, beta * 0.95, beta)
    tgarch = np.stack([pos, neg, beta], axis=1)
    sv = np.stack([rng.uniform(*pr["sv_phi"], n), rng.uniform(*pr["sv_sigma"], n), np.zeros(n)], axis=1)
    for code, values in ((ARCH, arch), (GARCH, garch), (GJR, gjr), (TGARCH, tgarch), (SV, sv)):
        vol = np.where((kind == code)[:, None], values, vol)

    jump_kind = np.array([JUMPS.index(k) for k in pr["jumps"]])[pick(rng, pr["jumps"], n)] if jumps else np.zeros(n, np.int64)
    law = np.array([shocks.INNOVATIONS.index(k) for k in pr["jump_sizes"]])[pick(rng, pr["jump_sizes"], n)]
    jump_df = np.where(law == rand.STUDENT_T, rng.uniform(*pr["jump_t_df"], n), 0.0)
    rate = np.where(jump_kind == POISSON, log_uniform(rng, pr["jump_rate"], n), log_uniform(rng, pr["hawkes_baseline"], n))
    branching = rng.uniform(*pr["hawkes_branching"], n)
    decay = np.log(2) / log_uniform(rng, pr["hawkes_half_life"], n)
    on, hawkes = jump_kind != NO_JUMPS, jump_kind == HAWKES
    return ShockTable(np.asarray(innovation, np.int64), np.asarray(t_df, float), kind, vol, jump_kind,
                      np.where(on, rate, 0.0), np.where(hawkes, branching, 0.0), np.where(hawkes, decay, 0.0),
                      np.where(on, log_uniform(rng, pr["jump_scale"], n), 0.0), np.where(on, rng.uniform(*pr["jump_up"], n), 0.0),
                      np.where(on, law, 0), np.where(on, jump_df, 0.0))


def abs_moment(code: np.ndarray, t_df: np.ndarray) -> np.ndarray:
    """shocks.abs_moment for arrays of innovation codes and t degrees of freedom."""
    v = np.where(code == rand.STUDENT_T, t_df, 3.0)
    t = 2 * np.sqrt(v - 2) * np.exp(gammaln((v + 1) / 2) - gammaln(v / 2)) / (np.sqrt(np.pi) * (v - 1))
    return np.select([code == rand.STUDENT_T, code == rand.LAPLACE], [t, 1 / np.sqrt(2)], np.sqrt(2 / np.pi))


def innovations(n: int, rng: np.random.Generator, table: dict, t_df: tuple) -> tuple[np.ndarray, np.ndarray]:
    """n innovation codes from a prior table like {"normal": 1, "t": 1, "laplace": 1}, and t's df."""
    code = np.array([shocks.INNOVATIONS.index(k) for k in table])[pick(rng, table, n)]
    return code, np.where(code == rand.STUDENT_T, rng.uniform(*t_df, n), 0.0)


# Compiled. Each model's loop runs over the whole series, as in shocks.py, so the branch on
# the kind is taken once per series.

INNOVATION, VOLATILITY_NOISE, JUMP_COUNTS = 1, 2, 3  # stream salts


@njit(cache=True)
def fill_shocks(e, sh, i, key):
    """Fill e with the unit-variance shocks e_t = s_t z_t of series i. Each loop is a function
    of its own: numba compiles small loops over one stream far better than one big body."""
    innovation, t_df, kind, vol, omega, start, _, _, _, _, _, _, _, _ = sh
    _innovations(e, rand.stream(key, INNOVATION), innovation[i], t_df[i])
    if kind[i] == SV:
        _stochastic_volatility(e, rand.stream(key, VOLATILITY_NOISE), vol[i, 0], vol[i, 1], start[i])
    elif kind[i] == TGARCH:
        _tgarch(e, omega[i], vol[i, 0], vol[i, 1], vol[i, 2], start[i])
    elif kind[i] != CONSTANT:
        _garch(e, kind[i], omega[i], vol[i])


@njit(cache=True)
def _innovations(e, st, innovation, t_df):
    for t in range(e.size):
        e[t] = rand.innovation(st, innovation, t_df)


@njit(cache=True)
def _stochastic_volatility(e, st, phi, sigma, start):
    """x_t = phi x_{t-1} + sigma eta_t from a stationary draw; log h_t = x_t - sd^2 / 2."""
    x = start * rand.normal(st)
    for t in range(e.size):
        x = phi * x + sigma * rand.normal(st)
        e[t] *= math.exp((x - start * start / 2) / 2)


@njit(cache=True)
def _tgarch(e, omega, alpha_pos, alpha_neg, beta, start):
    """s_t = omega + alpha_pos e+_{t-1} + alpha_neg e-_{t-1} + beta s_{t-1}."""
    s = start
    for t in range(e.size):
        e[t] *= s
        s = omega + beta * s + (alpha_pos * e[t] if e[t] > 0 else -alpha_neg * e[t])


@njit(cache=True)
def _garch(e, kind, omega, vol):
    """h_t = omega + sum_i alpha_i e_{t-i}^2 (+ gamma e_{t-1}^2 if e_{t-1} < 0) + beta h_{t-1}."""
    a1, a2, a3 = (vol[0], vol[1], vol[2]) if kind == ARCH else (vol[0], 0.0, 0.0)
    beta = 0.0 if kind == ARCH else vol[1]
    gamma = vol[2] if kind == GJR else 0.0
    h, e1, e2, e3 = 1.0, 1.0, 1.0, 1.0  # e1 = e_{t-1}, ...
    for t in range(e.size):
        h = omega + beta * h + a1 * e1 * e1 + a2 * e2 * e2 + a3 * e3 * e3 + (gamma * e1 * e1 if e1 < 0 else 0.0)
        e[t] *= math.sqrt(h)
        e1, e2, e3 = e[t], e1, e2


@njit(cache=True)
def add_jumps(out, sh, i, key):
    """Add the jumps J_t of series i to out: N_t ~ Poisson(lam_t) jumps at step t (lam_t constant,
    or the Hawkes intensity started at its mean), each scale * sign * |z|."""
    _, _, _, _, _, _, kind, rate, branching, decay, scale, up, law, df = sh
    kind, rate, branching, decay, scale, up, law, df = (kind[i], rate[i], branching[i], decay[i], scale[i], up[i],
                                                        law[i], df[i])
    if kind == NO_JUMPS:
        return
    st = rand.stream(key, JUMP_COUNTS)
    delta = math.exp(-decay)
    lam = rate if kind == POISSON else rate / (1 - branching)
    for t in range(out.size):
        count = shocks._poisson(lam, rand.uniform(st))
        for _ in range(count):
            size = scale * abs(rand.innovation(st, law, df))
            out[t] += size if rand.uniform(st) < up else -size
        if kind == HAWKES:
            lam = rate + delta * (lam - rate) + branching * (1 - delta) * count
