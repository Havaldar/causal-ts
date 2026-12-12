"""Mixture autoregressive (MAR) series, after Wong & Li (2000) and Nixtla SynForecast's MARGenerator.

A switching core, filtered by one shared linear filter (ar.py):

    u_t = c_k + sum_i phi_{k,i} u_{t-i} + sigma_k e_t,      e_t = s_t z_t
    A(B) (1 - Phi B^s) y_t = u_t

  - which regime k is active comes from a mixing scheme (mixing.py): an independent draw each
    step, contiguous segments with their own mix, or a softmax of the recent standardised y;
  - the shocks have a volatility model (volatility.py): constant, ARCH, GARCH, GJR, TGARCH or
    stochastic volatility, each with unit stationary variance, driven by normal, Student t
    or Laplace z_t;
  - stability is guaranteed by construction for every scheme: each core equation has
    sum |phi| < 1 and the shared filter is stationary (see ar.py for why that suffices).

Nothing depends on the series length. The chain starts at the model's mean and runs a
burn-in (set by the model, not the length). Shocks, regime draws, volatility noise and
segments each come from their own stream, one step at a time, so for a given seed the
series of length n is exactly the first n points of the series of any longer length.
Values are not standardised per series: that would tie every point's scale to the length.
The step loop is compiled with numba.

Ranges follow Nixtla's defaults unless commented otherwise; none are fitted to data yet.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np
from numba import njit
from scipy.signal import lfilter
from scipy.special import gammaln

from ..base import Generator
from . import mixing as mx
from . import volatility as vol
from .ar import Component, filter_poly, is_stationary_ar, moments, pacf_to_ar, stack

PRIOR = {
    # Fitted values come from generators/mar/fit_econ.py: a search minimising the distance
    # between synthetic and real feature distributions on ~970 stationary economic and financial
    # series (FRED-MD/QD transformed per McCracken & Ng, M4 Finance/Macro log-differences, FRED
    # daily returns; evaluation/econ.py), then rounded by hand: probabilities to round shares,
    # keeping two decimals only where rounding further cost fit (shared AR and seasonality,
    # where 0.05 or 0.1 scored 0.08-0.09). Held-out loss 0.069 for the stationary part (raw fit
    # 0.067, the previous hand-set prior 0.57); 0.10 with integration, whose persistent-growth
    # share is set above the fit for variety (see growth_ar_prob). "fit:" marks a fitted
    # number, "by hand:" a chosen one.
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
    # other ranges are by hand, the usual empirical ones (alpha small).
    "volatility": {"constant": 0.0, "arch": 0.2, "garch": 0.2, "gjr": 0.2, "tgarch": 0.2, "sv": 0.2},
    "arch_order": 3, "arch_persistence": (0.1, 0.7),
    "garch_persistence": (0.97, 0.99), "garch_alpha_share": (0.05, 0.3),
    "gjr_alpha": (0.01, 0.1), "gjr_gamma": (0.02, 0.2),
    "tgarch_alpha": (0.02, 0.2), "tgarch_beta": (0.6, 0.95),
    "sv_phi": (0.97, 0.99), "sv_sigma": (0.1, 0.5),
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
    # Integration, by hand: a third of series are the stationary output itself, a third its
    # cumulative sum (a level, like an index or a stock of something), a third the exponential
    # of that (a price: the output read as log returns). Before summing, y is centred on its
    # mean given the regimes (MARModel.integrate), scaled by its exact standard deviation, and
    # given a drift d ~ N(0, 0.05^2) per step in standard deviations, clipped to +-0.1: over
    # a few hundred steps the trend is visible but rarely swamps the noise. Exponentiated
    # series scale the summed path by a per-step log volatility LogU(0.003, 0.02): from a
    # quiet monthly macro series to a volatile daily stock (~2% a day).
    "integration": {"none": 1 / 3, "cumsum": 1 / 3, "exp_cumsum": 1 / 3},
    "drift_scale": 0.05, "drift_max": 0.1, "log_vol": (0.003, 0.02),
    # By hand, over the fit: half of integrated series get persistent growth, AR(1) coefficient
    # U(0.3, 0.9), so the level drifts locally before reverting (Nixtla-like wandering). The econ
    # data alone favours a fifth: daily growth rates have no memory, and only about a quarter of
    # monthly and quarterly macro series have lag-1 autocorrelation above 0.35. Half is chosen
    # for variety in pretraining; held-out loss 0.10 against 0.068 at a fifth (0.13 for all).
    "growth_ar_prob": 0.5, "growth_ar": (0.3, 0.9),
}

INTEGRATIONS = ("none", "cumsum", "exp_cumsum")
# By hand: the most a regime's level can add to the growth rate, in standard deviations per
# step. With |drift| <= 0.1 and log_vol <= 0.02 the trend moves the log level by at most
# 0.006 a step: at most 600 after 100k steps, under exp's overflow at 709 (tests: 100k).
REGIME_DRIFT_MAX = 0.2


@dataclass(frozen=True)
class MARModel:
    """Switching core equations, how the active one is chosen, the shocks' volatility, and the
    shared filter A(B)(1 - seasonal_coef B^seasonal_period) applied to the core's output."""

    components: tuple[Component, ...]
    mixing: mx.Independent | mx.Segments | mx.Softmax = field(default_factory=mx.Independent)
    volatility: vol.Constant | vol.ARCH | vol.GARCH | vol.GJR | vol.TGARCH | vol.StochVol = field(default_factory=vol.Constant)
    innovation: str = "normal"  # normal, t or laplace, each with unit variance
    t_df: float = 0.0           # degrees of freedom when innovation == "t"
    shared_ar: tuple[float, ...] = ()
    seasonal_period: int = 0
    seasonal_coef: float = 0.0
    integration: str = "none"  # none, cumsum or exp_cumsum (see integrate)
    drift: float = 0.0         # per step, in standard deviations of y, added before summing
    log_vol: float = 0.0       # exp_cumsum: standard deviation of one log increment
    growth_ar: float = 0.0     # persistence of the growth rate's noise when integrated, in [0, 1)

    def integrate(self, y: np.ndarray, regime_mean: np.ndarray) -> np.ndarray:
        """y as is, or x = cumsum of a growth rate g, or exp(log_vol * x).

        g_t = n_t + clip(r_t, -REGIME_DRIFT_MAX, REGIME_DRIFT_MAX) + drift, in standard
        deviations of y:
          - r_t = (regime_mean_t - mean) / sd is where the active regimes hold the level
            (regime_mean is y's exact mean given the regimes so far: the recursion without
            noise). Summed, it is a local trend for as long as those regimes last. It is
            capped: under segment or softmax mixing a stretch can sit several standard
            deviations off the overall mean for hundreds of steps, which summed is a steep
            straight line and exponentiated overflows.
          - n_t = (y_t - regime_mean_t) / sd is the noise around that, passed through a
            unit-variance AR(1) with coefficient growth_ar: persistent growth, so the level
            drifts for a while before reverting.
        Every piece is causal and uses exact moments, so prefixes stay exact."""
        if self.integration == "none":
            return y
        mean, var = self.moments()
        sd, rho = np.sqrt(var), self.growth_ar
        noise = (y - regime_mean) / sd
        if rho:
            noise = lfilter([np.sqrt(1 - rho * rho)], [1, -rho], noise, zi=[rho * noise[0]])[0]
        growth = noise + np.clip((regime_mean - mean) / sd, -REGIME_DRIFT_MAX, REGIME_DRIFT_MAX) + self.drift
        x = np.cumsum(growth)
        return x if self.integration == "cumsum" else np.exp(self.log_vol * x)

    def stationary(self, x: np.ndarray) -> np.ndarray:
        """Undo the integration up to scale and shift: differences, or log differences."""
        if self.integration == "none":
            return x
        return np.diff(x) if self.integration == "cumsum" else np.diff(np.log(x))

    def moments(self) -> tuple[float, float]:
        """Exact (mean, variance) of y with independent regime draws (ar.moments)."""
        return moments(self.components, self.shared_ar, self.seasonal_period, self.seasonal_coef)

    def __repr__(self):
        parts = [f"{c.weight:.2f}:AR({len(c.ar)})" for c in self.components]
        shared = (f" | AR({len(self.shared_ar)})" if self.shared_ar else "") + (f" S{self.seasonal_period}" if self.seasonal_period else "")
        integrated = {"none": "", "cumsum": "; cumsum", "exp_cumsum": "; exp cumsum"}[self.integration]
        if self.integration != "none":
            integrated += f" d={self.drift:+.2f}" + (f" growth AR {self.growth_ar:.2f}" if self.growth_ar else "")
        return (f"MAR({', '.join(parts)}{shared}; {type(self.mixing).__name__}, "
                f"{type(self.volatility).__name__}, {self.innovation}{integrated})")


def abs_moment(innovation: str, t_df: float) -> float:
    """E|z| of the unit-variance innovation."""
    if innovation == "t":
        v = t_df
        return float(2 * np.sqrt(v - 2) * np.exp(gammaln((v + 1) / 2) - gammaln(v / 2)) / (np.sqrt(np.pi) * (v - 1)))
    return 1 / np.sqrt(2) if innovation == "laplace" else np.sqrt(2 / np.pi)


def innovations(rng, model: MARModel, n: int) -> np.ndarray:
    if model.innovation == "t":
        return rng.standard_t(model.t_df, n) * np.sqrt((model.t_df - 2) / model.t_df)
    if model.innovation == "laplace":
        return rng.laplace(0, 1 / np.sqrt(2), n)
    return rng.standard_normal(n)


@lru_cache(maxsize=4096)  # models are hashable; generate() checks the same model when drawing and simulating
def check(model: MARModel) -> None:
    """Raise ValueError unless the model satisfies the conditions that make it stable (ar.py)."""
    if model.innovation not in ("normal", "t", "laplace") or (model.innovation == "t" and model.t_df <= 2):
        raise ValueError(f"innovation must be normal, laplace or t with df > 2, got {model.innovation}, {model.t_df}")
    model.volatility.check(abs_moment(model.innovation, model.t_df))
    for c in model.components:
        if c.weight <= 0 or c.noise_scale < 0 or sum(abs(a) for a in c.ar) >= 1:
            raise ValueError(f"{c}: need weight > 0, noise_scale >= 0 and sum |ar| < 1")
    if not is_stationary_ar(model.shared_ar) or not abs(model.seasonal_coef) < 1 or model.seasonal_period < 0:
        raise ValueError(f"{model}: shared AR must be stationary, |seasonal_coef| < 1, seasonal_period >= 0")
    if model.integration not in INTEGRATIONS or not np.isfinite(model.drift) or (
            model.integration == "exp_cumsum" and not model.log_vol > 0) or not 0 <= model.growth_ar < 1:
        raise ValueError(f"integration must be one of {INTEGRATIONS}, drift finite, log_vol > 0 for exp_cumsum, "
                         "0 <= growth_ar < 1")
    if isinstance(model.mixing, mx.Softmax) and np.shape(model.mixing.coefs)[0] != len(model.components):
        raise ValueError("Softmax.coefs needs one row per component")


def is_valid(model: MARModel) -> bool:
    try:
        check(model)
        return True
    except ValueError:
        return False


@njit(cache=True)
def _run(n, pad, regime, gate, logw, u01, coefs, c, sigma, e, shared, period, phi_s, mu_u, mu_v, y_mean, y_sd, season_start):
    """The step loop. Arrays carry ``pad`` leading values at their means so lags never go out of range.
    gate.shape[1] == 0 means the regime comes from ``regime``; otherwise from softmax(logw + gate z)."""
    k_count, p, q, pa = coefs.shape[0], coefs.shape[1], gate.shape[1], shared.size
    u, v, y = np.full(pad + n, mu_u), np.full(pad + n, mu_v), np.full(pad + n, y_mean)
    mu, mv, my = u.copy(), v.copy(), y.copy()  # the same recursion without noise: E[y | regimes so far]
    g = np.empty(k_count)
    init = 1 / np.sqrt(1 - phi_s * phi_s)
    for t in range(n):
        i = pad + t
        if q == 0:
            k = regime[t]
        else:
            for j in range(k_count):
                g[j] = logw[j]
                for l in range(q):
                    g[j] += gate[j, l] * (y[i - 1 - l] - y_mean) / y_sd
            g = np.exp(g - g.max())
            target, acc, k = u01[t] * g.sum(), g[0], 0
            while acc < target and k < k_count - 1:
                k += 1
                acc += g[k]
        ut, mut = c[k] + sigma[k] * e[t], c[k]
        for l in range(p):
            ut += coefs[k, l] * u[i - 1 - l]
            mut += coefs[k, l] * mu[i - 1 - l]
        u[i], mu[i] = ut, mut
        vt, mvt = ut, mut
        for l in range(pa):
            vt += shared[l] * v[i - 1 - l]
            mvt += shared[l] * mv[i - 1 - l]
        v[i], mv[i] = vt, mvt
        if period == 0:
            y[i], my[i] = vt, mvt
        elif t < season_start:  # stationary start of the seasonal factor: each phase is an AR(1) in Phi
            y[i], my[i] = y_mean + (vt - mu_v) * init, y_mean + (mvt - mu_v) * init
        else:
            y[i], my[i] = phi_s * y[i - period] + vt, phi_s * my[i - period] + mvt
    return y[pad:], my[pad:]


class MAR(Generator):
    """A random mixture autoregressive model per series, simulated past a burn-in. Params are a ``MARModel``."""

    name = "mar"
    param_types = {c.__name__: c for c in (MARModel, Component, *mx.TYPES, *vol.TYPES)}

    def __init__(self, prior: dict | None = None):
        self.prior = {**PRIOR, **(prior or {})}

    def sample_params(self, rng: np.random.Generator) -> MARModel:
        pr = self.prior
        k = int(rng.integers(1, pr["max_components"] + 1))
        comps = []
        for w in rng.dirichlet(np.full(k, pr["weights_concentration"])):
            size = rng.integers(1, pr["max_core_order"] + 1)
            direction = rng.uniform(0, 1, size) * np.where(rng.random(size) < pr["core_positive"], 1, -1)
            ar = rng.uniform(*pr["core_persistence"]) * direction / np.abs(direction).sum()
            comps.append(Component(float(w), float(rng.normal(0, pr["intercept_scale"])),
                                   float(np.exp(rng.uniform(*np.log(pr["noise_scale"])))), tuple(float(a) for a in ar)))
        shared = ()
        if rng.random() < pr["shared_ar_prob"]:
            pacf = rng.uniform(-pr["pacf_max"], pr["pacf_max"], rng.integers(1, pr["max_shared_order"] + 1))
            shared = tuple(float(a) for a in pacf_to_ar(pacf))
        period, phi_s = 0, 0.0
        if rng.random() < pr["seasonal_prob"]:
            period, phi_s = int(vol.pick(rng, pr["calendar_periods"])), float(rng.uniform(*pr["seasonal_coef"]))
        innovation = vol.pick(rng, pr["innovations"])
        model = MARModel(tuple(comps), mx.sample(rng, pr, k), vol.sample(rng, pr), innovation,
                         float(rng.uniform(*pr["t_df"])) if innovation == "t" else 0.0, shared, period, phi_s)
        integration = vol.pick(rng, pr["integration"])
        if integration == "none":
            return model
        log_vol = float(np.exp(rng.uniform(*np.log(pr["log_vol"])))) if integration == "exp_cumsum" else 0.0
        return replace(model, integration=integration, drift=float(np.clip(rng.normal(0, pr["drift_scale"]), -pr["drift_max"], pr["drift_max"])),
                       log_vol=log_vol, growth_ar=float(rng.uniform(*pr["growth_ar"])) if rng.random() < pr["growth_ar_prob"] else 0.0)

    def simulate(self, params: MARModel, length: int, rng: np.random.Generator) -> np.ndarray:
        check(params)
        w, c, sigma, coefs = stack(params.components)
        shared = np.asarray(params.shared_ar, float)
        core_burn = self.prior["burn_in"] + self.prior["burn_in_per_lag"] * (coefs.shape[1] + shared.size)
        burn = core_burn + params.seasonal_period
        n = burn + length
        z_rng, u_rng, vol_rng, mix_rng = rng.spawn(4)  # separate streams: step t's draws don't depend on n
        z = innovations(z_rng, params, n)
        e = params.volatility.scales(z, vol_rng, abs_moment(params.innovation, params.t_df)) * z
        u01 = u_rng.random(n)
        mu_u = (w @ c) / (1 - (w @ coefs).sum())
        mu_v = mu_u / (1 - shared.sum())
        if isinstance(params.mixing, mx.Softmax):
            gate, regime = np.asarray(params.mixing.coefs, float), np.zeros(0, np.int64)
            y_mean, y_var = params.moments()
        else:
            gate, regime = np.zeros((len(w), 0)), params.mixing.regimes(w, u01, mix_rng)
            y_mean, y_var = mu_v / (1 - params.seasonal_coef), 1.0
        pad = max(coefs.shape[1], shared.size, gate.shape[1], 1)
        y, regime_mean = _run(n, pad, regime, gate, np.log(w), u01, coefs, c, sigma, e, shared, params.seasonal_period,
                 params.seasonal_coef, mu_u, mu_v, y_mean, np.sqrt(y_var), core_burn)
        return params.integrate(y[burn:], regime_mean[burn:])
