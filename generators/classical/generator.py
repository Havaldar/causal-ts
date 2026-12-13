"""Classical series: a mixture autoregressive (MAR) model, after Wong & Li (2000) and Nixtla
SynForecast's MARGenerator, with volatility models and jumps in its shocks.

A switching core, filtered by one shared linear filter (ar.py):

    u_t = c_k + sum_i phi_{k,i} u_{t-i} + sigma_k e_t,      e_t = s_t z_t + J_t
    A(B) (1 - Phi B^s) y_t = u_t

  - which regime k is active comes from a mixing scheme (mixing.py): an independent draw each
    step, contiguous segments with their own mix, or a softmax of the recent standardised y;
  - the shocks have a volatility model (shocks.py): constant, ARCH, GARCH, GJR, TGARCH or
    stochastic volatility, each with unit stationary variance, driven by normal, Student t
    or Laplace z_t;
  - jumps J_t (shocks.py) come from a Poisson or a self-exciting Hawkes process, with
    heavy-tailed sizes in units of the shocks' sd; a jump enters the core like a shock, so it
    is a spike that dies away through the AR filter, not a lasting shift in level;
  - stability is guaranteed by construction for every scheme: each core equation has
    sum |phi| < 1 and the shared filter is stationary (see ar.py for why that suffices).

The output is the stationary y itself. Nothing depends on the series length: the chain starts
at the model's mean and runs a burn-in set by the model, and shocks, regime draws, volatility
noise, segments and jumps each come from their own stream, so for a given seed the series of length n
is exactly the first n points of any longer one. Values are not standardised per series, since
that would tie every point's scale to the length. The step loop is compiled with numba.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from numba import njit

from .. import shocks
from ..base import Generator
from ..shocks import abs_moment, check_innovation, innovations
from . import mixing as mx
from .ar import Component, is_stationary_ar, moments, pacf_to_ar, stack

PRIOR = {
    # Fitted values come from generators/classical/fit_econ.py: a search minimising the distance
    # between synthetic and real feature distributions on ~970 stationary economic and financial
    # series (FRED-MD/QD transformed per McCracken & Ng, M4 Finance/Macro log-differences, FRED
    # daily returns; evaluation/econ.py), then rounded by hand: probabilities to round shares,
    # keeping two decimals only where rounding further cost fit (shared AR and seasonality,
    # where 0.05 or 0.1 scored 0.08-0.09). Held-out loss 0.069 (raw fit 0.067, the previous
    # hand-set prior 0.57). "fit:" marks a fitted number, "by hand:" a chosen one.
    "max_components": 3, "max_core_order": 5,  # by hand
    # fit: 0.2 makes most draws lean on one regime, with others switched in now and then; the
    # data rarely shows an even blend of several dynamics.
    "weights_concentration": 0.2,
    "intercept_scale": 0.5,  # fit (0.54): c_k ~ N(0, 0.5^2), regimes differ in level by about half a shock
    # fit: sigma_k log-uniform over a 17x range (spread 17 -> 1/sqrt(17)..sqrt(17)). Regimes
    # that differ a lot in noise level give the tail weight and bursts the returns have.
    "noise_scale": (0.24, 4.1),
    # Core coefficients: a random direction scaled to sum |phi| = rho ~ U(core_persistence).
    # rho < 1 is the stability guarantee. fit: 0.42 - growth rates and returns have short
    # memory (median lag-1 autocorrelation of the data is ~0), so the core stays weak.
    "core_persistence": (0.0, 0.42),
    "core_positive": 2 / 3,  # fit (0.65): mild preference for positive coefficients (momentum over reversal)
    # Shared AR filter of order 1-2 from partial autocorrelations ~ U(-pacf_max, pacf_max).
    # fit: rare (7%) but strong (0.88): the few smooth, persistent series (rates, spreads in
    # differences, monthly macro) need memory the weak core cannot give.
    "shared_ar_prob": 0.07, "max_shared_order": 2, "pacf_max": 0.88,
    # Seasonality. fit: only 7% of series - ~89% of the data has no dominant season once
    # transformed to growth rates. Periods: how often each is the dominant season in the data
    # (quarterly 4, monthly 12, weekly 52; 5 and 7 for business and calendar days). fit: Phi
    # ~ U(0.62, 0.92), a season that is clearly visible when present.
    "seasonal_prob": 0.07, "calendar_periods": {4: 0.3, 12: 0.3, 52: 0.25, 5: 0.05, 7: 0.1},
    "seasonal_coef": (0.62, 0.92),
    # Innovation law, each standardised to unit variance. fit: always heavy-tailed, t or
    # Laplace equally (the data's median kurtosis is ~7, normal is 3). t: df ~ U(3, 10); by
    # hand 3 rather than the fitted 2.2, which scored the same within noise and keeps the
    # fourth moment closer to finite.
    "innovations": {"normal": 0.0, "t": 0.5, "laplace": 0.5}, "t_df": (3, 10),
    # Volatility models. fit: every series has clustered volatility (the data's squared values
    # are autocorrelated, median 0.09 over lags 1-5); the five models are equally likely since
    # these features cannot tell them apart. fit: GARCH and stochastic-volatility persistence
    # 0.97-0.99, the usual range for daily returns (shocks to volatility last weeks). The
    # other ranges are the shared defaults (shocks.DEFAULTS), the usual empirical ones.
    **shocks.DEFAULTS,
    "volatility": {"constant": 0.0, "arch": 0.2, "garch": 0.2, "gjr": 0.2, "tgarch": 0.2, "sv": 0.2},
    "garch_persistence": (0.97, 0.99), "sv_phi": (0.97, 0.99),
    # Jumps: the shared defaults (shocks.DEFAULTS), by hand and not fitted: 60% none, 20%
    # Poisson, 20% Hawkes.
    # Mixing schemes. fit: mostly independent switching (60%), segments and softmax 20% each -
    # persistent regimes are present in the data but not the rule. By hand: segment
    # lengths 30-1000 steps (log-uniform mean), concentration 0.1-1 (one regime per segment to
    # an even mix); softmax up to 3 lags, coefficients ~ N(0, scale^2), scale 0.5-5 (a nearly
    # independent draw to a sharp, threshold-like switch).
    "mixing": {"independent": 0.6, "segments": 0.2, "softmax": 0.2},
    "segment_length": (30, 1000), "segment_concentration": (0.1, 1.0),
    "softmax_lags": 3, "softmax_scale": (0.5, 5.0),
    # Burn-in, by hand: 200 steps plus 5 per lag of the core and shared AR, plus enough for the
    # volatility models: persistence <= 0.99 has a half-life of ~70 steps, so 200 + 5/lag is
    # several half-lives. The seasonal factor is started from its stationary level instead
    # (see simulate), since its memory can be thousands of steps.
    "burn_in": 200, "burn_in_per_lag": 5,
}


@dataclass(frozen=True)
class ClassicalModel:
    """Switching core equations, how the active one is chosen, the shocks' volatility, and the
    shared filter A(B)(1 - seasonal_coef B^seasonal_period) applied to the core's output."""

    components: tuple[Component, ...]
    mixing: mx.Independent | mx.Segments | mx.Softmax = field(default_factory=mx.Independent)
    volatility: shocks.Constant | shocks.ARCH | shocks.GARCH | shocks.GJR | shocks.TGARCH | shocks.StochVol = field(
        default_factory=shocks.Constant)
    innovation: str = "normal"  # normal, t or laplace, each with unit variance
    t_df: float = 0.0           # degrees of freedom when innovation == "t"
    shared_ar: tuple[float, ...] = ()
    seasonal_period: int = 0
    seasonal_coef: float = 0.0
    jumps: shocks.NoJumps | shocks.PoissonJumps | shocks.HawkesJumps = field(default_factory=shocks.NoJumps)

    def shock_moments(self) -> tuple[float, float]:
        """(mean, variance) of the shocks e_t = s_t z_t + J_t."""
        jump_mean, jump_var = self.jumps.moments()
        return jump_mean, 1.0 + jump_var

    def moments(self) -> tuple[float, float]:
        """Exact (mean, variance) of y with independent regime draws (ar.moments). Shocks with a
        mean m and variance v act as intercepts c_k + sigma_k m and noise scales sigma_k sqrt(v);
        this is exact for jumps that are white noise (Poisson, or Hawkes with up = 1/2)."""
        m, v = self.shock_moments()
        comps = tuple(Component(c.weight, c.intercept + c.noise_scale * m, c.noise_scale * np.sqrt(v), c.ar)
                      for c in self.components)
        return moments(comps, self.shared_ar, self.seasonal_period, self.seasonal_coef)

    def __repr__(self):
        core = ", ".join(f"{c.weight:.2f}:AR({len(c.ar)})" for c in self.components)
        shared = (f" | AR({len(self.shared_ar)})" if self.shared_ar else "") + (f" S{self.seasonal_period}" if self.seasonal_period else "")
        jumps = "" if isinstance(self.jumps, shocks.NoJumps) else f", {type(self.jumps).__name__[:-5]} jumps"
        return f"Classical({core}{shared}; {type(self.mixing).__name__}, {type(self.volatility).__name__}, {self.innovation}{jumps})"


@lru_cache(maxsize=4096)  # models are hashable; generate() checks the same model when drawing and simulating
def check(model: ClassicalModel) -> None:
    """Raise ValueError unless the model satisfies the conditions that make it stable (ar.py)."""
    check_innovation(model.innovation, model.t_df)
    model.volatility.check(abs_moment(model.innovation, model.t_df))
    model.jumps.check()
    for c in model.components:
        if c.weight <= 0 or c.noise_scale < 0 or sum(abs(a) for a in c.ar) >= 1:
            raise ValueError(f"{c}: need weight > 0, noise_scale >= 0 and sum |ar| < 1")
    if not is_stationary_ar(model.shared_ar) or not abs(model.seasonal_coef) < 1 or model.seasonal_period < 0:
        raise ValueError(f"{model}: shared AR must be stationary, |seasonal_coef| < 1, seasonal_period >= 0")
    if isinstance(model.mixing, mx.Softmax) and np.shape(model.mixing.coefs)[0] != len(model.components):
        raise ValueError("Softmax.coefs needs one row per component")


def is_valid(model: ClassicalModel) -> bool:
    try:
        check(model)
        return True
    except ValueError:
        return False


@njit(cache=True)
def _gated_regime(logw, gate, y, i, y_mean, y_sd, u):
    """Draw k from softmax(log w_k + sum_l gate[k, l] z_{i-1-l}), z the standardised lags of y."""
    g = logw.copy()
    for j in range(g.size):
        for l in range(gate.shape[1]):
            g[j] += gate[j, l] * (y[i - 1 - l] - y_mean) / y_sd
    g = np.exp(g - g.max())
    target, acc, k = u * g.sum(), g[0], 0
    while acc < target and k < g.size - 1:
        k += 1
        acc += g[k]
    return k


@njit(cache=True)
def _run(n, pad, regime, gate, logw, u01, coefs, c, sigma, e, shared, period, phi_s, mu_u, mu_v, y_mean, y_sd, season_start):
    """The step loop. Arrays carry ``pad`` leading values at their means so lags never go out of range.
    gate.shape[1] == 0 means the regime comes from ``regime``; otherwise it is drawn by the gate."""
    p, pa = coefs.shape[1], shared.size
    u, v, y = np.full(pad + n, mu_u), np.full(pad + n, mu_v), np.full(pad + n, y_mean)
    init = 1 / np.sqrt(1 - phi_s * phi_s)
    for t in range(n):
        i = pad + t
        k = regime[t] if gate.shape[1] == 0 else _gated_regime(logw, gate, y, i, y_mean, y_sd, u01[t])
        u[i] = c[k] + sigma[k] * e[t]
        for l in range(p):
            u[i] += coefs[k, l] * u[i - 1 - l]
        v[i] = u[i]
        for l in range(pa):
            v[i] += shared[l] * v[i - 1 - l]
        if period == 0:
            y[i] = v[i]
        elif t < season_start:  # stationary start of the seasonal factor: each phase is an AR(1) in Phi
            y[i] = y_mean + (v[i] - mu_v) * init
        else:
            y[i] = phi_s * y[i - period] + v[i]
    return y[pad:]


class Classical(Generator):
    """A random mixture autoregressive model per series, simulated past a burn-in. Params are a ``ClassicalModel``."""

    name = "classical"
    param_types = {c.__name__: c for c in (ClassicalModel, Component, *mx.TYPES, *shocks.TYPES, *shocks.JUMP_TYPES)}

    def __init__(self, prior: dict | None = None):
        self.prior = {**PRIOR, **(prior or {})}

    def sample_params(self, rng: np.random.Generator) -> ClassicalModel:
        pr = self.prior
        k = int(rng.integers(1, pr["max_components"] + 1))
        components = tuple(self._component(rng, float(w)) for w in rng.dirichlet(np.full(k, pr["weights_concentration"])))
        shared = ()
        if rng.random() < pr["shared_ar_prob"]:
            pacf = rng.uniform(-pr["pacf_max"], pr["pacf_max"], rng.integers(1, pr["max_shared_order"] + 1))
            shared = tuple(float(a) for a in pacf_to_ar(pacf))
        period, phi_s = 0, 0.0
        if rng.random() < pr["seasonal_prob"]:
            period, phi_s = int(shocks.pick(rng, pr["calendar_periods"])), float(rng.uniform(*pr["seasonal_coef"]))
        innovation = shocks.pick(rng, pr["innovations"])
        mixing, volatility = mx.sample(rng, pr, k), shocks.sample(rng, pr)
        t_df = float(rng.uniform(*pr["t_df"])) if innovation == "t" else 0.0
        jumps = shocks.sample_jumps(rng, pr)  # drawn last, so the rest is what it was before jumps existed
        return ClassicalModel(components, mixing, volatility, innovation, t_df, shared, period, phi_s, jumps)

    def _component(self, rng: np.random.Generator, weight: float) -> Component:
        """Core coefficients: a random direction scaled to sum |phi| = rho ~ U(core_persistence)."""
        pr = self.prior
        size = rng.integers(1, pr["max_core_order"] + 1)
        direction = rng.uniform(0, 1, size) * np.where(rng.random(size) < pr["core_positive"], 1, -1)
        ar = rng.uniform(*pr["core_persistence"]) * direction / np.abs(direction).sum()
        return Component(weight, float(rng.normal(0, pr["intercept_scale"])),
                         float(np.exp(rng.uniform(*np.log(pr["noise_scale"])))), tuple(float(a) for a in ar))

    def reference(self, params: ClassicalModel, length: int):
        """The stationary mean and sd (ClassicalModel.moments)."""
        mean, var = params.moments()
        return np.full(length, float(mean)), np.full(length, float(np.sqrt(var)))

    def simulate(self, params: ClassicalModel, length: int, rng: np.random.Generator) -> np.ndarray:
        check(params)
        w, c, sigma, coefs = stack(params.components)
        shared = np.asarray(params.shared_ar, float)
        core_burn = self.prior["burn_in"] + self.prior["burn_in_per_lag"] * (coefs.shape[1] + shared.size)
        burn = core_burn + params.seasonal_period
        n = burn + length
        z_rng, u_rng, vol_rng, mix_rng, jump_rng = rng.spawn(5)  # separate streams: step t's draws don't depend on n
        z = innovations(z_rng, params.innovation, params.t_df, n)
        e = params.volatility.scales(z, vol_rng, abs_moment(params.innovation, params.t_df)) * z
        if not isinstance(params.jumps, shocks.NoJumps):
            e += params.jumps(n, jump_rng)
        u01 = u_rng.random(n)
        mu_u = (w @ c + (w @ sigma) * params.shock_moments()[0]) / (1 - (w @ coefs).sum())
        mu_v = mu_u / (1 - shared.sum())
        if isinstance(params.mixing, mx.Softmax):
            gate, regime = np.asarray(params.mixing.coefs, float), np.zeros(0, np.int64)
            y_mean, y_var = params.moments()
        else:
            gate, regime = np.zeros((len(w), 0)), params.mixing.regimes(w, u01, mix_rng)
            y_mean, y_var = mu_v / (1 - params.seasonal_coef), 1.0
        pad = max(coefs.shape[1], shared.size, gate.shape[1], 1)
        y = _run(n, pad, regime, gate, np.log(w), u01, coefs, c, sigma, e, shared, params.seasonal_period,
                 params.seasonal_coef, mu_u, mu_v, y_mean, np.sqrt(y_var), core_burn)
        return y[burn:]
