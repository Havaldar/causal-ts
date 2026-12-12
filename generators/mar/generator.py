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

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from numba import njit
from scipy.special import gammaln

from ..base import Generator
from ..kernel_synth.generator import PRIOR as KS_PRIOR
from . import mixing as mx
from . import volatility as vol
from .ar import Component, filter_poly, is_stationary_ar, moments, pacf_to_ar, stack

PRIOR = {
    "max_components": 3, "max_core_order": 5,
    "weights_concentration": 1.0,  # symmetric Dirichlet: 1 = uniform over the simplex
    "intercept_scale": 1.0,        # c_k ~ N(0, intercept_scale^2)
    "noise_scale": (0.1, 2.0),     # sigma_k, log-uniform
    # Core coefficients: a random direction scaled to sum |phi| = rho ~ U(core_persistence).
    # By hand: rho < 1 is the stability guarantee; 0.95 keeps the core away from that edge.
    "core_persistence": (0.0, 0.95),
    # Shared AR filter, by hand: half the series get one, of order 1-2 (smooth or cyclic memory
    # the core cannot have), from partial autocorrelations ~ U(-pacf_max, pacf_max); 0.95 keeps
    # its roots off the unit circle so a few hundred steps of burn-in settle it.
    "shared_ar_prob": 0.5, "max_shared_order": 2, "pacf_max": 0.95,
    # Seasonality, by hand: half the series. The period uses KernelSynth's calendar weights,
    # fitted to fev; Phi ~ U(0.3, 0.95) so the season is visible.
    "seasonal_prob": 0.5, "calendar_periods": KS_PRIOR["calendar_periods"], "seasonal_coef": (0.3, 0.95),
    # Innovation law, each standardised to unit variance. Student t: df ~ U(3, 10) (finite
    # variance, visibly heavier tails than normal).
    "innovations": {"normal": 0.5, "t": 0.3, "laplace": 0.2}, "t_df": (3, 10),
    # Volatility models, all by hand (none fitted yet). Persistence ranges are the usual
    # empirical ones for financial returns (alpha + beta ~ 0.8-0.99, alpha small).
    "volatility": {"constant": 0.3, "arch": 0.1, "garch": 0.2, "gjr": 0.15, "tgarch": 0.1, "sv": 0.15},
    "arch_order": 3, "arch_persistence": (0.1, 0.7),
    "garch_persistence": (0.8, 0.99), "garch_alpha_share": (0.05, 0.3),
    "gjr_alpha": (0.01, 0.1), "gjr_gamma": (0.02, 0.2),
    "tgarch_alpha": (0.02, 0.2), "tgarch_beta": (0.6, 0.95),
    "sv_phi": (0.8, 0.99), "sv_sigma": (0.1, 0.5),
    # Mixing schemes, by hand. Segment lengths 30-1000 steps (log-uniform mean): from a few
    # weeks of daily data to most of a long window. Concentration 0.1-1: from one regime per
    # segment to an even mix. Softmax: up to 3 lags, gate coefficients ~ N(0, scale^2) with
    # scale 0.5-5: from a nearly independent draw to a sharp, threshold-like switch.
    "mixing": {"independent": 1 / 3, "segments": 1 / 3, "softmax": 1 / 3},
    "segment_length": (30, 1000), "segment_concentration": (0.1, 1.0),
    "softmax_lags": 3, "softmax_scale": (0.5, 5.0),
    # Burn-in, by hand: 200 steps plus 5 per lag of the core and shared AR (persistence <= 0.95:
    # half-life <= ~14 steps per lag), which also covers the volatility models (persistence
    # <= 0.99: half-life ~70). The seasonal factor is started from its stationary level
    # instead (see simulate), since its memory can be thousands of steps.
    "burn_in": 200, "burn_in_per_lag": 5,
}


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

    def moments(self) -> tuple[float, float]:
        """Exact (mean, variance) of y with independent regime draws (ar.moments)."""
        return moments(self.components, self.shared_ar, self.seasonal_period, self.seasonal_coef)

    def __repr__(self):
        parts = [f"{c.weight:.2f}:AR({len(c.ar)})" for c in self.components]
        shared = (f" | AR({len(self.shared_ar)})" if self.shared_ar else "") + (f" S{self.seasonal_period}" if self.seasonal_period else "")
        return (f"MAR({', '.join(parts)}{shared}; {type(self.mixing).__name__}, "
                f"{type(self.volatility).__name__}, {self.innovation})")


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
        ut = c[k] + sigma[k] * e[t]
        for l in range(p):
            ut += coefs[k, l] * u[i - 1 - l]
        u[i] = ut
        vt = ut
        for l in range(pa):
            vt += shared[l] * v[i - 1 - l]
        v[i] = vt
        if period == 0:
            y[i] = vt
        elif t < season_start:  # stationary start of the seasonal factor: each phase is an AR(1) in Phi
            y[i] = y_mean + (vt - mu_v) * init
        else:
            y[i] = phi_s * y[i - period] + vt
    return y[pad:]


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
            direction = rng.uniform(-1, 1, rng.integers(1, pr["max_core_order"] + 1))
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
        return MARModel(tuple(comps), mx.sample(rng, pr, k), vol.sample(rng, pr), innovation,
                        float(rng.uniform(*pr["t_df"])) if innovation == "t" else 0.0, shared, period, phi_s)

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
        y = _run(n, pad, regime, gate, np.log(w), u01, coefs, c, sigma, e, shared, params.seasonal_period,
                 params.seasonal_coef, mu_u, mu_v, y_mean, np.sqrt(y_var), core_burn)
        return y[burn:]
