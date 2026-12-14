"""Classical models for many series at once (generators/table.py): the same model as
generator.py, its params as padded arrays and its step loop compiled for a whole batch.

A row holds up to K components (unused ones have weight 0) with AR coefficients padded to P
lags, a shared AR padded to S lags, and a softmax gate padded to Q lags. ``Classical.simulate``
runs a table of one row, so there is one implementation of the model.

Each series draws from its own key (generators/rand.py), in separate streams for innovations,
volatility noise, jumps, regime uniforms and segments, all in time order: the first n values
don't depend on the length asked for.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from .. import rand, shocks
from .. import shock_table as st
from ..table import ArrayTable, log_uniform, offsets, pick
from . import mixing as mx
from .ar import Component

INDEPENDENT, SEGMENTS, SOFTMAX = 0, 1, 2
MIXINGS = ("independent", "segments", "softmax")
REGIME, SEGMENT = 4, 5  # stream salts (shock_table uses 1-3)


@dataclass(frozen=True)
class ClassicalTable(ArrayTable):
    components: np.ndarray      # (n,) int, how many of the K columns are used
    weight: np.ndarray          # (n, K); the regime probabilities are weight / its row sum
    intercept: np.ndarray       # (n, K)
    noise_scale: np.ndarray     # (n, K)
    ar: np.ndarray              # (n, K, P)
    ar_order: np.ndarray        # (n, K) int, the length of each component's ar
    shared_ar: np.ndarray       # (n, S)
    shared_order: np.ndarray    # (n,) int
    seasonal_period: np.ndarray  # (n,) int, 0 for none
    seasonal_coef: np.ndarray
    mixing: np.ndarray          # (n,) int: INDEPENDENT, SEGMENTS or SOFTMAX
    segment_length: np.ndarray
    segment_concentration: np.ndarray
    gate: np.ndarray            # (n, K, Q), the softmax coefficients
    gate_lags: np.ndarray       # (n,) int
    shocks: st.ShockTable

    def row(self, i: int):
        from .generator import ClassicalModel

        k = self.components[i]
        comps = tuple(Component(float(self.weight[i, j]), float(self.intercept[i, j]), float(self.noise_scale[i, j]),
                                tuple(float(a) for a in self.ar[i, j, :self.ar_order[i, j]])) for j in range(k))
        mixing = {INDEPENDENT: lambda: mx.Independent(),
                  SEGMENTS: lambda: mx.Segments(float(self.segment_length[i]), float(self.segment_concentration[i])),
                  SOFTMAX: lambda: mx.Softmax(tuple(tuple(float(v) for v in r[:self.gate_lags[i]]) for r in self.gate[i, :k]))}
        innovation, t_df, volatility, jumps = self.shocks.row(i)
        return ClassicalModel(comps, mixing[self.mixing[i]](), volatility, innovation, t_df,
                              tuple(float(a) for a in self.shared_ar[i, :self.shared_order[i]]),
                              int(self.seasonal_period[i]), float(self.seasonal_coef[i]), jumps)

    @classmethod
    def from_rows(cls, models) -> "ClassicalTable":
        n = len(models)
        K = max(len(m.components) for m in models)
        P = max(1, max(len(c.ar) for m in models for c in m.components))
        S = max(1, max(len(m.shared_ar) for m in models))
        Q = max([1] + [len(m.mixing.coefs[0]) for m in models if isinstance(m.mixing, mx.Softmax)])
        t = cls(np.zeros(n, np.int64), np.zeros((n, K)), np.zeros((n, K)), np.zeros((n, K)), np.zeros((n, K, P)),
                np.zeros((n, K), np.int64), np.zeros((n, S)), np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n),
                np.zeros(n, np.int64), np.zeros(n), np.zeros(n), np.zeros((n, K, Q)), np.zeros(n, np.int64),
                st.ShockTable.from_rows([(m.innovation, m.t_df, m.volatility, m.jumps) for m in models]))
        for i, m in enumerate(models):
            w = np.array([c.weight for c in m.components])
            t.components[i] = len(w)
            t.weight[i, :len(w)] = w
            for j, c in enumerate(m.components):
                t.intercept[i, j], t.noise_scale[i, j], t.ar_order[i, j] = c.intercept, c.noise_scale, len(c.ar)
                t.ar[i, j, :len(c.ar)] = c.ar
            t.shared_order[i] = len(m.shared_ar)
            t.shared_ar[i, :len(m.shared_ar)] = m.shared_ar
            t.seasonal_period[i], t.seasonal_coef[i] = m.seasonal_period, m.seasonal_coef
            t.mixing[i] = [mx.Independent, mx.Segments, mx.Softmax].index(type(m.mixing))
            if isinstance(m.mixing, mx.Segments):
                t.segment_length[i], t.segment_concentration[i] = m.mixing.mean_length, m.mixing.concentration
            if isinstance(m.mixing, mx.Softmax):
                gate = np.asarray(m.mixing.coefs, float)
                t.gate_lags[i] = gate.shape[1]
                t.gate[i, :gate.shape[0], :gate.shape[1]] = gate
        return t

    def moments(self) -> tuple[np.ndarray, np.ndarray]:
        """Exact (mean, variance) per row, as ClassicalModel.moments."""
        m, v = self.shocks.jump_moments()
        c = self.intercept + self.noise_scale * m[:, None]
        s = self.noise_scale * np.sqrt(1 + v)[:, None]
        return _moments(self.probabilities(), c, s, self.ar, self.shared_ar, self.seasonal_period, self.seasonal_coef)

    def probabilities(self) -> np.ndarray:
        return self.weight / self.weight.sum(axis=1, keepdims=True)


def sample(n: int, rng: np.random.Generator, pr: dict) -> ClassicalTable:
    """n models from the prior, drawn as Classical.sample_params draws one."""
    K, P, S, Q = pr["max_components"], pr["max_core_order"], pr["max_shared_order"], pr["softmax_lags"]
    k = rng.integers(1, K + 1, n)
    used = np.arange(K)[None, :] < k[:, None]
    g = rng.standard_gamma(pr["weights_concentration"], (n, K)) * used
    weight = g / g.sum(axis=1, keepdims=True)

    order = rng.integers(1, P + 1, (n, K)) * used
    direction = rng.uniform(0, 1, (n, K, P)) * np.where(rng.random((n, K, P)) < pr["core_positive"], 1, -1)
    direction *= np.arange(P) < order[..., None]
    total = np.maximum(np.abs(direction).sum(axis=2, keepdims=True), 1e-300)
    ar = rng.uniform(*pr["core_persistence"], (n, K, 1)) * direction / total
    intercept = rng.normal(0, pr["intercept_scale"], (n, K)) * used
    noise = log_uniform(rng, pr["noise_scale"], (n, K)) * used

    shared_order = np.where(rng.random(n) < pr["shared_ar_prob"], rng.integers(1, S + 1, n), 0)
    pacf = rng.uniform(-pr["pacf_max"], pr["pacf_max"], (n, S)) * (np.arange(S) < shared_order[:, None])
    shared = np.zeros((n, 0))
    for j in range(S):  # Durbin-Levinson (ar.pacf_to_ar) on every row at once; zero pacf adds a zero lag
        shared = np.concatenate([shared - pacf[:, j:j + 1] * shared[:, ::-1], pacf[:, j:j + 1]], axis=1)

    periods = np.array(list(pr["calendar_periods"]))
    seasonal = rng.random(n) < pr["seasonal_prob"]
    period = np.where(seasonal, periods[pick(rng, pr["calendar_periods"], n)], 0)
    seasonal_coef = np.where(seasonal, rng.uniform(*pr["seasonal_coef"], n), 0.0)

    mixing = np.where(k == 1, INDEPENDENT, np.array([MIXINGS.index(m) for m in pr["mixing"]])[pick(rng, pr["mixing"], n)])
    segment = mixing == SEGMENTS
    seg_len = np.where(segment, log_uniform(rng, pr["segment_length"], n), 0.0)
    seg_conc = np.where(segment, log_uniform(rng, pr["segment_concentration"], n), 0.0)
    softmax = mixing == SOFTMAX
    lags = np.where(softmax, rng.integers(1, Q + 1, n), 0)
    gate = rng.normal(0, 1, (n, K, Q)) * log_uniform(rng, pr["softmax_scale"], n)[:, None, None]
    gate *= used[..., None] & (np.arange(Q) < lags[:, None, None])

    innovation, t_df = st.innovations(n, rng, pr["innovations"], pr["t_df"])
    return ClassicalTable(k, weight, intercept, noise, ar, order, shared, shared_order, period, seasonal_coef,
                          mixing, seg_len, seg_conc, gate, lags, st.sample(n, rng, pr, innovation, t_df))


def simulate(table: ClassicalTable, lengths, keys, prior: dict) -> np.ndarray:
    """Every row simulated past its burn-in (as generator.py's simulate), end to end."""
    t = table
    core_burn = prior["burn_in"] + prior["burn_in_per_lag"] * (np.maximum(1, t.ar_order.max(axis=1)) + t.shared_order)
    jump_mean = t.shocks.jump_moments()[0]
    w = t.probabilities()
    phibar = np.einsum("nk,nkp->np", w, t.ar).sum(axis=1)
    mu_u = ((w * (t.intercept + t.noise_scale * jump_mean[:, None])).sum(axis=1)) / (1 - phibar)
    mu_v = mu_u / (1 - t.shared_ar.sum(axis=1))
    y_mean, y_sd = mu_v / (1 - t.seasonal_coef), np.ones(len(t))
    gated = np.flatnonzero(t.mixing == SOFTMAX)  # the gate standardises with the exact moments
    if gated.size:
        mean, var = t.take(gated).moments()
        y_mean[gated], y_sd[gated] = mean, np.sqrt(var)
    model = (t.components, t.weight, t.intercept, t.noise_scale, t.ar, t.shared_ar, t.seasonal_period,
             t.seasonal_coef, t.mixing, t.segment_length, t.segment_concentration, t.gate, t.gate_lags)
    out = np.empty(int(np.sum(lengths)))
    _simulate(out, offsets(lengths), core_burn, np.asarray(keys, np.uint64), model, t.shocks.arrays(),
              mu_u, mu_v, y_mean, y_sd)
    return out


@njit(parallel=True, cache=True)
def _simulate(out, starts, core_burn, keys, model, sh, mu_u, mu_v, y_mean, y_sd):
    (components, weight, intercept, noise, ar, shared, period, phi_s, mixing, seg_len, seg_conc, gate,
     gate_lags) = model
    pad = max(ar.shape[2], shared.shape[1], gate.shape[2], 1)
    for i in prange(keys.size):
        burn = core_burn[i] + period[i]
        n = burn + starts[i + 1] - starts[i]
        e = np.empty(n)
        st.fill_shocks(e, sh, i, keys[i])
        st.add_jumps(e, sh, i, keys[i])
        regime = _regimes(n, i, keys[i], components, weight, mixing, seg_len, seg_conc)
        y = _run(n, pad, i, keys[i], regime, e, components, weight, intercept, noise, ar, shared, period[i], phi_s[i],
                 mixing[i] == SOFTMAX, gate, gate_lags[i], mu_u[i], mu_v[i], y_mean[i], y_sd[i], core_burn[i])
        out[starts[i]:starts[i + 1]] = y[pad + burn:]


@njit(cache=True)
def _pick(w, k, u):
    """The index j < k where the cumulative weights first pass u * sum(w)."""
    total = 0.0
    for j in range(k):
        total += w[j]
    target, acc = u * total, w[0]
    j = 0
    while acc <= target and j < k - 1:
        j += 1
        acc += w[j]
    return j


@njit(cache=True)
def _regimes(n, i, key, components, weight, mixing, seg_len, seg_conc):
    """The regime of each step for independent and segment mixing (-1: the gate decides)."""
    k = components[i]
    regime = np.full(n, -1)
    if mixing[i] == SOFTMAX:
        return regime
    u = rand.stream(key, REGIME)
    if mixing[i] == INDEPENDENT:
        for t in range(n):
            regime[t] = _pick(weight[i], k, rand.uniform(u))
        return regime
    seg = rand.stream(key, SEGMENT)  # segments: Geometric(1 / mean) lengths, Dirichlet(concentration) mixes
    w, t, p = np.empty(k), 0, 1 / seg_len[i]
    while t < n:
        length = 1 + int(math.log(1 - rand.uniform(seg)) / math.log(1 - p)) if p < 1 else 1
        for j in range(k):
            w[j] = rand.gamma(seg, seg_conc[i])
        for _ in range(length):
            if t < n:
                regime[t] = _pick(w, k, rand.uniform(u))
                t += 1
    return regime


@njit(cache=True)
def _run(n, pad, i, key, regime, e, components, weight, intercept, noise, ar, shared, period, phi_s, gated, gate, lags,
         mu_u, mu_v, y_mean, y_sd, season_start):
    """generator.py's step loop for row i. Arrays carry ``pad`` leading values at their means."""
    k = components[i]
    u, v, y = np.full(pad + n, mu_u), np.full(pad + n, mu_v), np.full(pad + n, y_mean)
    g = np.empty(k)
    init = 1 / math.sqrt(1 - phi_s * phi_s)
    draws = rand.stream(key, REGIME)
    for t in range(n):
        j = pad + t
        r = regime[t]
        if gated:  # softmax(log w + gate z), z the standardised lags of y
            for c in range(k):
                g[c] = math.log(weight[i, c])
                for l in range(lags):
                    g[c] += gate[i, c, l] * (y[j - 1 - l] - y_mean) / y_sd
            top = g.max()
            for c in range(k):
                g[c] = math.exp(g[c] - top)
            r = _pick(g, k, rand.uniform(draws))
        u[j] = intercept[i, r] + noise[i, r] * e[t]
        for l in range(ar.shape[2]):
            u[j] += ar[i, r, l] * u[j - 1 - l]
        v[j] = u[j]
        for l in range(shared.shape[1]):
            v[j] += shared[i, l] * v[j - 1 - l]
        if period == 0:
            y[j] = v[j]
        elif t < season_start:  # stationary start of the seasonal factor: each phase is an AR(1) in Phi
            y[j] = y_mean + (v[j] - mu_v) * init
        else:
            y[j] = phi_s * y[j - period] + v[j]
    return y


@njit(cache=True)
def _second_moments(w, c, s, coefs):
    """ar._second_moments: (mean, E[u_t u_{t-h}] for h = 0..p) with independent regime draws."""
    k, p = coefs.shape
    phibar = np.zeros(p)
    cbar = 0.0
    for j in range(k):
        phibar += w[j] * coefs[j]
        cbar += w[j] * c[j]
    mu = cbar / (1 - phibar.sum())
    a, rhs = np.eye(p + 1), np.full(p + 1, cbar * mu)
    for h in range(1, p + 1):
        for l in range(1, p + 1):
            a[h, abs(h - l)] -= phibar[l - 1]
    rhs[0] = 0.0
    for j in range(k):
        phi = coefs[j]
        for d in range(p):
            r = 0.0
            for l in range(p - d):
                r += phi[l] * phi[l + d]
            a[0, d] -= w[j] * (r if d == 0 else 2 * r)
        rhs[0] += w[j] * (c[j] * c[j] + 2 * c[j] * mu * phi.sum() + s[j] * s[j])
    return mu, np.linalg.solve(a, rhs)


@njit(parallel=True, cache=True)
def _moments(weight, c, s, ar, shared, period, phi_s):
    """ar.moments for every row: the core's mean and autocovariances, then the variance of y, an
    AR with polynomial (1 - phibar(B)) A(B) (1 - Phi B^s) driven by the core's innovations."""
    n, p = weight.shape[0], ar.shape[2]
    mean, var = np.empty(n), np.empty(n)
    for i in prange(n):
        mu, m = _second_moments(weight[i], c[i], s[i], ar[i])
        phibar = np.zeros(p)
        for j in range(weight.shape[1]):
            phibar += weight[i, j] * ar[i, j]
        gamma = m - mu * mu
        innovation_var = gamma[0] - (phibar * gamma[1:]).sum()
        f = np.zeros(1 + shared.shape[1] + period[i])  # A(B) (1 - Phi B^s)
        f[0] = 1.0
        f[1:1 + shared.shape[1]] = -shared[i]
        if period[i]:
            f[period[i]:] -= phi_s[i] * f[:f.size - period[i]].copy()
        total = np.convolve(np.concatenate((np.ones(1), -phibar)), f)
        _, my = _second_moments(np.ones(1), np.zeros(1), np.full(1, math.sqrt(innovation_var)), -total[1:].reshape(1, -1))
        mean[i], var[i] = mu / f.sum(), my[0]
    return mean, var
