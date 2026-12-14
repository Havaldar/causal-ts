"""KernelSynth in batches: kernels as a table, and one FFT call for many series.

Every kernel the grammar makes is a sum of terms plus noise,

    k = sum_j amp_j * base_j + noise * White,

with each base an RBF, a RationalQuadratic, a Matern or a seasonal Periodic * RBF envelope. So n
kernels fit in arrays of shape (n, max_terms): a base kind per term (NONE for unused slots), its
amplitude and its shape parameters. A batch then evaluates every kernel on its lags in one compiled
loop, takes all eigenvalue spectra with one FFT, and draws every series with one inverse FFT.

The draw is the same circulant embedding as ``sample_gp``, with half the noise: x = irfft(sqrt(m
lam) xi) with xi complex normal and Hermitian (real at 0 and m / 2) has covariance K exactly, where
``sample_gp`` takes the real part of a full complex draw.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.fft
from numba import njit, prange
from scipy.special import ive

from .. import rand
from ..table import ArrayTable, log_uniform
from .kernels import RBF, Kernel, Matern, Periodic, Product, RationalQuadratic, Scaled, Sum, White

NONE, SMOOTH_RBF, SMOOTH_RQ, MATERN, SEASONAL = 0, 1, 2, 3, 4


@dataclass(frozen=True)
class KernelTable(ArrayTable):
    """n kernels, one per row: sum_j amp[:, j] * base_j + noise * White. A base is, by ``kind``:
    RBF(ls), RationalQuadratic(ls, alpha), Matern(ls, nu) or Periodic(period, periodic_ls) *
    RBF(ls) (the envelope). Unused slots have kind NONE and amp 0."""

    kind: np.ndarray         # (n, terms) int64
    amp: np.ndarray          # (n, terms)
    ls: np.ndarray           # (n, terms): the lengthscale, or the envelope's for SEASONAL
    alpha: np.ndarray        # (n, terms): RationalQuadratic alpha, Matern nu
    period: np.ndarray       # (n, terms)
    periodic_ls: np.ndarray  # (n, terms)
    noise: np.ndarray        # (n,)

    def row(self, i: int) -> Kernel:
        k = self.noise[i] * White()
        for j in np.flatnonzero(self.kind[i] != NONE)[::-1]:
            k = Sum(self.amp[i, j] * _base(self.kind[i, j], self.ls[i, j], self.alpha[i, j], self.period[i, j],
                                            self.periodic_ls[i, j]), k)
        return k

    @classmethod
    def from_rows(cls, kernels, terms: int | None = None) -> "KernelTable":
        """The table of kernels that are sums of the bases above (any nesting of sums and scalings)."""
        parts = [_terms(k) for k in kernels]
        width = max([terms or 1] + [len([p for p in ps if not isinstance(p[1], White)]) for ps in parts])
        out = {f: np.zeros((len(parts), width)) for f in ("amp", "ls", "alpha", "period", "periodic_ls")}
        kind, noise = np.zeros((len(parts), width), np.int64), np.zeros(len(parts))
        for i, ps in enumerate(parts):
            j = 0
            for c, base in ps:
                if isinstance(base, White):
                    noise[i] += c
                    continue
                kind[i, j], out["amp"][i, j] = _kind(base), c
                if isinstance(base, tuple):  # (Periodic, RBF envelope)
                    out["period"][i, j], out["periodic_ls"][i, j], out["ls"][i, j] = base[0].period, base[0].ls, base[1].ls
                else:
                    out["ls"][i, j] = base.ls
                    out["alpha"][i, j] = getattr(base, "alpha", getattr(base, "nu", 0.0))
                j += 1
        return cls(kind, noise=noise, **out)


def _base(kind, ls, alpha, period, periodic_ls) -> Kernel:
    if kind == SMOOTH_RBF:
        return RBF(float(ls))
    if kind == SMOOTH_RQ:
        return RationalQuadratic(float(ls), float(alpha))
    if kind == MATERN:
        return Matern(float(ls), float(alpha))
    return Product(Periodic(float(period), float(periodic_ls)), RBF(float(ls)))


def _kind(base) -> int:
    if isinstance(base, tuple):
        return SEASONAL
    return {RBF: SMOOTH_RBF, RationalQuadratic: SMOOTH_RQ, Matern: MATERN}[type(base)]


def _terms(k: Kernel, c: float = 1.0, in_product: bool = False) -> list:
    """k as [(amplitude, base)], bases RBF, RationalQuadratic, Matern, White or (Periodic, RBF)."""
    if isinstance(k, Scaled):
        return _terms(k.k, c * k.c, in_product)
    if isinstance(k, Sum) and not in_product:
        return _terms(k.a, c) + _terms(k.b, c)
    if isinstance(k, Product) and not in_product:
        (ca, a), (cb, b) = (_terms(f, 1.0, True)[0] for f in (k.a, k.b))
        if isinstance(a, RBF) and isinstance(b, Periodic):
            a, b = b, a
        if isinstance(a, Periodic) and isinstance(b, RBF):
            return [(c * ca * cb, (a, b))]
    elif isinstance(k, (RBF, RationalQuadratic, Matern, White)) or (in_product and isinstance(k, Periodic)):
        return [(c, k)]
    raise ValueError(f"no batched form for {k}: a batch takes sums of RBF, RationalQuadratic, Matern, White "
                     "and Periodic * RBF")


def sample(n: int, rng: np.random.Generator, prior: dict, grammar: dict, max_terms: int) -> KernelTable:
    """n kernels from the grammar's default shape (Series = Sum + Noise, Sum = Term | Term + Sum,
    Term = Trend | Seasonal | Irregular, Irregular = Wiggle | Matern), with its probabilities,
    drawn for all rows at once. Same distribution as ``KernelSynth.sample_kernel``."""
    p_more = dict((r, w) for r, w in grammar["Sum"])
    p_more = p_more["Term + Sum"] / sum(p_more.values())
    more = rng.random((n, max_terms - 1)) < p_more
    count = 1 + np.cumprod(more, axis=1).sum(axis=1)
    used = np.arange(max_terms)[None, :] < count[:, None]

    shape = (n, max_terms)
    role = _choose(rng, grammar["Term"], ("Trend", "Seasonal", "Irregular"), shape)
    matern = _choose(rng, grammar["Irregular"], ("Wiggle", "Matern"), shape) == 1
    rq = rng.random(shape) >= 0.5  # trend and wiggle: RBF or RationalQuadratic, equally
    pr = prior
    trend, seasonal, irregular = role == 0, role == 1, role == 2  # the term's role in the grammar
    kind = np.where(trend | (irregular & ~matern), np.where(rq, SMOOTH_RQ, SMOOTH_RBF), np.where(seasonal, SEASONAL, MATERN))
    kind = np.where(used, kind, NONE)
    amp_key = np.where(trend, 0, np.where(seasonal, 1, np.where(matern, 3, 2)))
    amp = np.choose(amp_key, [log_uniform(rng, pr[k], shape) for k in ("trend_amp", "seasonal_amp", "wiggle_amp", "matern_amp")])
    ls = np.choose(amp_key, [log_uniform(rng, pr[k], shape) for k in ("trend_ls", "envelope_ls", "wiggle_ls", "matern_ls")])
    alpha = np.where(kind == MATERN, rng.uniform(*pr["matern_nu"], shape), log_uniform(rng, pr["rq_alpha"], shape))

    atoms, weights = zip(*pr["calendar_periods"].items())
    calendar = np.asarray(atoms, float)[np.searchsorted(np.cumsum(weights), rng.random(shape) * sum(weights), side="right")]
    calendar = calendar * np.exp(pr["period_jitter"] * rng.standard_normal(shape))
    period = np.where(rng.random(shape) < pr["calendar_prob"], calendar, log_uniform(rng, pr["period_range"], shape))
    periodic_ls = rng.uniform(*pr["periodic_ls"], shape)

    amp = np.where(used, amp, 0.0)
    noise = log_uniform(rng, pr["noise_amp"], n)
    total = amp.sum(axis=1) + noise  # every base has k(0) = 1: rescale to unit variance
    seasonal = kind == SEASONAL  # zero the settings a row's kind doesn't use
    return KernelTable(kind, amp / total[:, None], np.where(used, ls, 0.0),
                       np.where((kind == SMOOTH_RQ) | (kind == MATERN), alpha, 0.0),
                       np.where(seasonal, period, 0.0), np.where(seasonal, periodic_ls, 0.0), noise / total)


def _choose(rng, rules, names, shape):
    """Index into ``names`` of a production drawn with the rules' weights."""
    w = dict(rules)
    w = np.array([w.get(name, 0.0) for name in names], float)
    return np.minimum(np.searchsorted(np.cumsum(w), rng.random(shape) * w.sum(), side="right"), len(names) - 1)


@njit(parallel=True, cache=True)
def _lags(kind, amp, ls, alpha, period, periodic_ls, constant, noise, n_lags):
    """k(0..n_lags-1) for every row; Matern terms are left out (added by the caller). An RBF or
    an envelope is below 1e-17 past 8.9 lengthscales, so its loop stops there."""
    out = np.zeros((kind.shape[0], n_lags))
    for i in prange(kind.shape[0]):
        out[i, 0] += noise[i]
        for j in range(kind.shape[1]):
            a, l2, k = amp[i, j], ls[i, j] * ls[i, j], kind[i, j]
            reach = n_lags if k == SMOOTH_RQ else min(n_lags, int(8.9 * ls[i, j]) + 1)
            if k == SMOOTH_RBF:
                for t in range(reach):
                    out[i, t] += a * math.exp(-0.5 * t * t / l2)
            elif k == SMOOTH_RQ:
                for t in range(reach):
                    out[i, t] += a * (1.0 + t * t / (2.0 * alpha[i, j] * l2)) ** -alpha[i, j]
            elif k == SEASONAL:  # Periodic without its constant part, times the RBF envelope
                c, w = constant[i, j], -2.0 / periodic_ls[i, j] ** 2
                for t in range(reach):
                    s = math.sin(math.pi * t / period[i, j])
                    out[i, t] += a * (math.exp(w * s * s) - c) / (1.0 - c) * math.exp(-0.5 * t * t / l2)
    return out


def lags(table: KernelTable, n_lags: int) -> np.ndarray:
    """Every row's kernel at lags 0..n_lags-1, shape (n, n_lags)."""
    seasonal = table.kind == SEASONAL
    constant = np.where(seasonal, ive(0, np.where(seasonal, table.periodic_ls, 1.0) ** -2.0), 0.0)
    out = _lags(table.kind, table.amp, table.ls, table.alpha, table.period, table.periodic_ls, constant, table.noise, n_lags)
    tau = np.arange(n_lags, dtype=float)
    for i, j in zip(*np.nonzero(table.kind == MATERN)):  # rare (3% of irregular terms): scipy's Bessel K
        out[i] += table.amp[i, j] * Matern(table.ls[i, j], table.alpha[i, j])(tau)
    return out


@njit(parallel=True, cache=True)
def _hermitian_noise(keys, lam, m):
    """sqrt(m * lam) times complex normal noise with E|xi|^2 = 1, real at bin 0 and the last bin
    (m / 2); negative lam (float round-off) counts as 0. Returned as (n, bins, 2): real and
    imaginary parts."""
    n, bins = lam.shape
    out = np.zeros((n, bins, 2))
    for i in prange(n):
        st = rand.stream(keys[i])
        for k in range(bins):
            scale = math.sqrt(m * max(lam[i, k], 0.0))
            if k == 0 or k == bins - 1:
                out[i, k, 0] = scale * rand.normal(st)
            else:
                out[i, k, 0] = scale * rand.normal(st) / math.sqrt(2.0)
                out[i, k, 1] = scale * rand.normal(st) / math.sqrt(2.0)
    return out


def spectrum(table: KernelTable, m: int, workers: int = -1) -> np.ndarray:
    """The circulant embedding's eigenvalues lam_0..lam_{m/2} (the rest mirror them): for a
    symmetric first row they are the DCT-I of k(0..m/2)."""
    return scipy.fft.dct(lags(table, m // 2 + 1), type=1, axis=1, workers=workers)


def simulate(table: KernelTable, lengths, keys, workers: int = -1, max_doublings: int = 10) -> np.ndarray:
    """Draw row i for lengths[i] steps; rows end to end in one flat array. Rows with the same
    embedding size m share one transform."""
    lengths = np.asarray(lengths, np.int64)
    keys = np.asarray(keys, np.uint64)
    m = 1 << np.ceil(np.log2(np.maximum(2 * lengths, 2))).astype(np.int64)  # per row; doubled while lam < 0
    lam = [None] * len(table)
    for _ in range(max_doublings + 1):
        pending = np.array([i for i in range(len(table)) if lam[i] is None], np.int64)
        for size in np.unique(m[pending]):
            rows = pending[m[pending] == size]
            spec = spectrum(table.take(rows), size, workers)
            ok = spec.min(axis=1) >= -1e-8 * spec.max(axis=1)  # negatives this small are float round-off
            for r, s, good in zip(rows, spec, ok):
                lam[r] = s if good else None
            m[rows[~ok]] *= 2
    out = [None] * len(table)
    for size in np.unique(m):
        rows = np.flatnonzero(m == size)
        xi = _hermitian_noise(keys[rows], np.stack([lam[r] for r in rows]), size)
        x = scipy.fft.irfft(xi.view(np.complex128)[..., 0], size, axis=1, workers=workers)
        for j, r in enumerate(rows):
            out[r] = x[j, :lengths[r]]
    return np.concatenate(out or [np.zeros(0)])
