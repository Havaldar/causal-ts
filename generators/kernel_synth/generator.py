"""Stationary KernelSynth.

A variant of Chronos' KernelSynth (Ansari et al., 2024) with three changes:

1. Kernel hyperparameters are drawn from continuous ranges, not a discrete kernel bank.
2. Kernels are composed by a probabilistic context-free grammar: every kernel is a sum
   of trend / seasonal / irregular terms plus noise, not an arbitrary +/* tree.
3. Nothing depends on the series length. Hyperparameters are in absolute time steps and
   every kernel is stationary (no linear kernel), so a length-n sample has the same
   distribution as the first n points of a longer one.

The grammar composes the whole kernel first; a series is then one exact FFT draw of it
(circulant embedding). That needs the kernel to decay, so seasonality is always
Periodic * Envelope, never a bare Periodic.

Numbers marked "fitted" come from matching the training splits of the fev_bench tasks
a stationary GP can model (evaluation/, fit_fev.py); the rest are set by hand, with the
reason given.
"""

from __future__ import annotations

import numpy as np

from ..base import Generator
from . import table as T
from .kernels import RBF, Kernel, Matern, Periodic, Product, RationalQuadratic, Scaled, Sum, White

# "*_ls", "*_amp", "period_range": log-uniform (lo, hi). "periodic_ls", "matern_nu": uniform.
# Amplitudes are variance weights; the composed kernel is rescaled to unit variance, so only
# their ratios matter. Fitted amplitude ranges span x9 (a knob c gives (c/3, 3c)).
PRIOR = {
    # Trend. lo fitted; hi by hand: past 2000 steps a trend is a constant level over the
    # <= 1024-step windows fitted to, and only costs a bigger FFT. Its amplitude is fixed
    # (knob 0.5): the reference the other amplitudes are fitted relative to.
    "trend_ls": (228, 2000), "trend_amp": (0.17, 1.5),
    # Season period: with prob calendar_prob (fitted; it went to 1, the data has no
    # off-calendar seasons) a calendar period, weighted by how often each is the dominant
    # season in the fev data (floor 0.005); otherwise log-uniform on period_range (hand: 2 is
    # the shortest period on an integer grid, 400 > the longest calendar period).
    # Jitter (fitted): ~3%, inside the +-5% the period histogram counts as "on" a calendar period.
    "calendar_periods": {24: 0.264, 7: 0.059, 52: 0.036, 96: 0.033, 48: 0.029, 168: 0.022,
                         4: 0.008, 12: 0.005, 144: 0.005, 288: 0.005},
    "calendar_prob": 1.0, "period_jitter": 0.028, "period_range": (2, 400),
    # Season shape and persistence (fitted). ls in [0.94, 1.17]: a few harmonics, rounded
    # peaks. Envelope 24-236 steps (range a decade wide, by hand): real seasons drift in
    # shape within days to weeks, so a cycle repeats only ~1-10 times before it changes.
    "periodic_ls": (0.94, 1.17), "seasonal_amp": (0.24, 2.16), "envelope_ls": (24, 236),
    # Irregular. Wiggle lengthscale by hand: between noise (< 3 steps) and trend. Matern nu and
    # lengthscale fitted: the fit pushed nu to [2, 3.5], i.e. smooth, never OU-like. Amplitudes fitted.
    "wiggle_ls": (3, 50), "wiggle_amp": (0.012, 0.10),
    "matern_ls": (1, 19), "matern_nu": (2.0, 3.46), "matern_amp": (0.47, 4.25),
    "noise_amp": (0.013, 0.12),  # fitted
    # RationalQuadratic alpha, by hand: below 1 the tail is a power law that needs a huge
    # embedding; above 10 it is indistinguishable from RBF.
    "rq_alpha": (1, 10),
}

# One operator per production; recursion only through Sum. Probabilities fitted.
GRAMMAR = {
    "Series": [("Sum + Noise", 1.0)],
    "Sum": [("Term", 0.20), ("Term + Sum", 0.80)],
    "Term": [("Trend", 0.15), ("Seasonal", 0.25), ("Irregular", 0.60)],
    "Seasonal": [("Periodic * Envelope", 1.0)],
    "Irregular": [("Wiggle", 0.97), ("Matern", 0.03)],
}


def log_uniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def pick(rng: np.random.Generator, options, weights):
    """One of ``options`` with probability proportional to ``weights`` (cheaper than rng.choice)."""
    cum = np.cumsum(weights)
    return options[int(np.searchsorted(cum, rng.random() * cum[-1], side="right"))]


def _smooth(rng, prior, ls):
    return RBF(ls) if rng.random() < 0.5 else RationalQuadratic(ls, log_uniform(rng, *prior["rq_alpha"]))


def _period(rng, prior):
    if rng.random() < prior["calendar_prob"]:
        atoms, weights = zip(*prior["calendar_periods"].items())
        return pick(rng, atoms, weights) * float(np.exp(prior["period_jitter"] * rng.standard_normal()))
    return log_uniform(rng, *prior["period_range"])


# name: (sampler(rng, prior) -> Kernel, amplitude key or None). Factors of a product have
# no amplitude of their own; the other factor carries it.
TERMINALS = {
    "Trend": (lambda rng, p: _smooth(rng, p, log_uniform(rng, *p["trend_ls"])), "trend_amp"),
    "Periodic": (lambda rng, p: Periodic(_period(rng, p), rng.uniform(*p["periodic_ls"])), "seasonal_amp"),
    "Envelope": (lambda rng, p: RBF(log_uniform(rng, *p["envelope_ls"])), None),
    "Wiggle": (lambda rng, p: _smooth(rng, p, log_uniform(rng, *p["wiggle_ls"])), "wiggle_amp"),
    "Matern": (lambda rng, p: Matern(log_uniform(rng, *p["matern_ls"]), rng.uniform(*p["matern_nu"])), "matern_amp"),
    "Noise": (lambda rng, p: White(), "noise_amp"),
}


def sample_gp(kernel: Kernel, length: int, rng: np.random.Generator, max_doublings: int = 10) -> np.ndarray:
    """Exact draw of x ~ N(0, K), K_ij = k(|i - j|), by circulant embedding in O(m log m).

    K is embedded in an m x m circulant (m >= 2 * length) whose eigenvalues are the FFT of
    its first row; m doubles until they are non-negative, which makes the draw exact.
    10 doublings allow m up to 1024x the starting size, far past what any grammar kernel needs.
    """
    m = 1 << int(np.ceil(np.log2(max(2 * length, 2))))
    for _ in range(max_doublings + 1):
        # The first row k(min(j, m - j)) is symmetric: evaluate lags 0..m/2, mirror via hfft.
        lam = np.fft.hfft(kernel(np.arange(m // 2 + 1, dtype=float)), m)
        if lam.min() >= -1e-8 * lam.max():  # negatives this small are float round-off
            break
        m *= 2
    z = rng.standard_normal(m) + 1j * rng.standard_normal(m)
    return np.fft.fft(np.sqrt(np.clip(lam, 0, None) / m) * z).real[:length]


class KernelSynth(Generator):
    """Compose a stationary kernel with the grammar, then draw one exact GP sample of it.

    Params are the composed kernel (a tree of the classes in ``param_types``).
    """

    name = "kernel_synth"
    param_types = {c.__name__: c for c in (Sum, Product, Scaled, RBF, RationalQuadratic, Matern, Periodic, White)}

    def __init__(self, prior: dict | None = None, grammar: dict | None = None,
                 terminals: dict | None = None, max_terms: int = 5):
        self.prior = {**PRIOR, **(prior or {})}
        self.grammar = {**GRAMMAR, **(grammar or {})}
        self.terminals = {**TERMINALS, **(terminals or {})}
        self.max_terms = max_terms  # caps the Sum recursion (hand: with p = 0.8 per extra term it usually binds)

    def sample_kernel(self, rng: np.random.Generator, symbol: str = "Series", depth: int = 0) -> Kernel:
        """Expand ``symbol`` under the grammar; the full Series kernel has k(0) = 1."""
        if symbol in self.terminals:
            sampler, amp = self.terminals[symbol]
            k = sampler(rng, self.prior)
            return k if amp is None else log_uniform(rng, *self.prior[amp]) * k
        out_of_terms = depth >= self.max_terms - 1  # then only non-recursive productions
        rules, weights = zip(*[(r, w) for r, w in self.grammar[symbol] if not (out_of_terms and symbol in r.split())])
        rule = pick(rng, rules, weights)
        for op, combine in ((" + ", Kernel.__add__), (" * ", Kernel.__mul__)):
            if op in rule:
                left, right = (self.sample_kernel(rng, s, depth + (s == symbol)) for s in rule.split(op))
                k = combine(left, right)
                break
        else:
            k = self.sample_kernel(rng, rule, depth)
        return (1 / k(np.zeros(1))[0]) * k if symbol == "Series" else k

    def sample_params(self, rng: np.random.Generator) -> Kernel:
        return self.sample_kernel(rng)

    def simulate(self, params: Kernel, length: int, rng: np.random.Generator) -> np.ndarray:
        return sample_gp(params, length, rng)

    def reference(self, params: Kernel, length: int):
        """Zero mean and the kernel's sd, k(0) ** 0.5 (1 for sampled kernels)."""
        return np.zeros(length), np.full(length, float(np.sqrt(params(np.zeros(1))[0])))

    # Batches (table.py)

    def sample_table(self, n: int, rng: np.random.Generator) -> T.KernelTable:
        """n kernels at once. With the default grammar's shape (its probabilities may differ) and
        terminals, a few vectorised draws; otherwise each kernel from ``sample_kernel``."""
        default_shape = ({s: {r for r, _ in rules} for s, rules in self.grammar.items()}
                         == {s: {r for r, _ in rules} for s, rules in GRAMMAR.items()})
        if default_shape and self.terminals == TERMINALS:
            return T.sample(n, rng, self.prior, self.grammar, self.max_terms)
        return T.KernelTable.from_rows([self.sample_kernel(r) for r in rng.spawn(n)], self.max_terms)

    def simulate_table(self, table: T.KernelTable, lengths, keys) -> np.ndarray:
        return T.simulate(table, lengths, keys)

    def reference_table(self, table: T.KernelTable, lengths):
        """Zero mean, and the sd sqrt(k(0)) of each row's kernel."""
        sd = np.sqrt(table.amp.sum(axis=1) + table.noise)
        return np.zeros(int(np.sum(lengths))), np.repeat(sd, lengths)
