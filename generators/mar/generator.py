"""Mixture autoregressive (MAR) series, after Wong & Li (2000) and Nixtla SynForecast's MARGenerator.

At every step one of K AR equations (regimes) is active:

    y_t = c_k + sum_i phi_{k,i} y_{t-i} + sigma_k e_t,     e_t = s_t z_t

  - which regime is active comes from a mixing scheme (mixing.py): an independent draw each
    step, contiguous segments with their own mix, or a softmax of the recent values;
  - the shocks e_t have a volatility model (volatility.py): constant, ARCH, GARCH, GJR,
    TGARCH or stochastic volatility, each with unit stationary variance, driven by
    normal, Student t or Laplace z_t;
  - each equation is stationary by construction (partial autocorrelations in (-1, 1) via
    Durbin-Levinson), optionally times a seasonal factor (1 - Phi B^s).

Nothing depends on the series length. The chain starts at the mixture mean and runs a
burn-in (set by the model's order, not the length). Shocks, regime draws, volatility noise
and segments each come from their own stream, one step at a time, so for a given seed the
series of length n is exactly the first n points of the series of any longer length.
Values are not standardised per series: that would tie every point's scale to the length.

Ranges follow Nixtla's defaults unless commented otherwise; none are fitted to data yet.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.special import gammaln

from ..base import Generator
from ..kernel_synth.generator import PRIOR as KS_PRIOR
from . import mixing as mx
from . import volatility as vol
from .ar import Component, moments, pacf_to_ar, stack, variance_ratio

PRIOR = {
    "max_components": 3, "max_ar_order": 5,
    "weights_concentration": 1.0,  # symmetric Dirichlet: 1 = uniform over the simplex
    "intercept_scale": 1.0,        # c_k ~ N(0, intercept_scale^2)
    "noise_scale": (0.1, 2.0),     # sigma_k, log-uniform
    # Partial autocorrelations ~ U(-pacf_max, pacf_max). By hand: 0.95 keeps every root
    # away from the unit circle, so no component is a near random walk the burn-in can't settle.
    "pacf_max": 0.95,
    # Seasonality, by hand: half of the series are seasonal, and then each component carries
    # the factor with prob 1/2 (so regimes differ in seasonality). The period uses KernelSynth's
    # calendar weights, fitted to fev; Phi ~ U(0.3, 0.95) so the season is visible.
    "seasonal_prob": 0.5, "seasonal_component_prob": 0.5,
    "calendar_periods": KS_PRIOR["calendar_periods"], "seasonal_coef": (0.3, 0.95),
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
    # Stability margin, by hand: a mixture whose stationary variance exceeds 1e4 x its shock
    # variance is a near unit root (e.g. AR(1) with phi = 0.99995); it would need a burn-in
    # longer than any series and is redrawn.
    "max_variance_ratio": 1e4,
    # Softmax gates can destabilise a mixture of stable equations (switching on the state can
    # pump energy in), and there is no cheap exact test (it is a joint spectral radius). So a
    # drawn softmax model is test-run for pilot_steps and redrawn if it passes divergence_sd
    # standard deviations of its analytic baseline; real paths stay far below that (t
    # innovations with GARCH reach ~20 sd), while divergent ones pass it within a few hundred steps.
    "pilot_steps": 2000, "divergence_sd": 1e3,
    # Burn-in, by hand: 200 steps, plus 5 per lag so a long seasonal memory (lag 168) also
    # settles. The 200 also covers the volatility models (persistence <= 0.99: half-life ~70).
    "burn_in": 200, "burn_in_per_lag": 5,
}


@dataclass(frozen=True)
class MARModel:
    """A mixture of AR equations, how the active one is chosen, and the shocks' volatility."""

    components: tuple[Component, ...]
    mixing: mx.Independent | mx.Segments | mx.Softmax = field(default_factory=mx.Independent)
    volatility: vol.Constant | vol.ARCH | vol.GARCH | vol.GJR | vol.TGARCH | vol.StochVol = field(default_factory=vol.Constant)
    innovation: str = "normal"  # normal, t or laplace, each with unit variance
    t_df: float = 0.0           # degrees of freedom when innovation == "t"

    def __repr__(self):
        parts = [f"{c.weight:.2f}:AR({len(c.ar)})" + (f"xS{c.seasonal_period}" if c.seasonal_period else "")
                 for c in self.components]
        return (f"MAR({', '.join(parts)}; {type(self.mixing).__name__}, "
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
    """Raise ValueError unless the model is usable.

    Independent mixing: second-order stationary (exact). Segments: every component is
    stationary on its own (segments fall back to one). Softmax: every component stationary
    and the gate's baseline mix (coefficients 0) second-order stationary; a state-dependent
    gate can in principle still destabilise, which this does not rule out.
    """
    if model.innovation not in ("normal", "t", "laplace") or (model.innovation == "t" and model.t_df <= 2):
        raise ValueError(f"innovation must be normal, laplace or t with df > 2, got {model.innovation}, {model.t_df}")
    model.volatility.check(abs_moment(model.innovation, model.t_df))
    w, _, _, coefs = stack(model.components)
    if isinstance(model.mixing, mx.Softmax) and np.shape(model.mixing.coefs)[0] != len(w):
        raise ValueError("Softmax.coefs needs one row per component")
    each = all(c.is_stationary() for c in model.components)
    mix = variance_ratio(w, coefs) <= PRIOR["max_variance_ratio"]
    ok = mix if isinstance(model.mixing, mx.Independent) else each and (mix or isinstance(model.mixing, mx.Segments))
    if not ok:
        raise ValueError(f"{model} is not stationary")


def is_stationary(model: MARModel) -> bool:
    try:
        check(model)
        return True
    except ValueError:
        return False


class MAR(Generator):
    """A random mixture autoregressive model per series, simulated past a burn-in. Params are a ``MARModel``."""

    name = "mar"
    param_types = {c.__name__: c for c in (MARModel, Component, *mx.TYPES, *vol.TYPES)}

    def __init__(self, prior: dict | None = None, max_tries: int = 20):
        self.prior = {**PRIOR, **(prior or {})}
        self.max_tries = max_tries  # redraws when a drawn model fails its check

    def sample_params(self, rng: np.random.Generator) -> MARModel:
        pr = self.prior
        for _ in range(self.max_tries):
            k = int(rng.integers(1, pr["max_components"] + 1))
            period = int(vol.pick(rng, pr["calendar_periods"])) if rng.random() < pr["seasonal_prob"] else 0
            comps = []
            for w in rng.dirichlet(np.full(k, pr["weights_concentration"])):
                seasonal = period and rng.random() < pr["seasonal_component_prob"]
                comps.append(Component(
                    weight=float(w),
                    intercept=float(rng.normal(0, pr["intercept_scale"])),
                    noise_scale=float(np.exp(rng.uniform(*np.log(pr["noise_scale"])))),
                    ar=tuple(float(a) for a in pacf_to_ar(rng.uniform(-pr["pacf_max"], pr["pacf_max"], rng.integers(1, pr["max_ar_order"] + 1)))),
                    seasonal_period=period if seasonal else 0,
                    seasonal_coef=float(rng.uniform(*pr["seasonal_coef"])) if seasonal else 0.0,
                ))
            innovation = vol.pick(rng, pr["innovations"])
            model = MARModel(tuple(comps), mx.sample(rng, pr, k), vol.sample(rng, pr), innovation,
                             float(rng.uniform(*pr["t_df"])) if innovation == "t" else 0.0)
            if is_stationary(model) and self._survives_pilot(model):
                return model
        raise RuntimeError(f"no usable model in {self.max_tries} draws; check the prior")

    def _survives_pilot(self, model: MARModel) -> bool:
        if not isinstance(model.mixing, mx.Softmax):
            return True
        try:
            self.simulate(model, self.prior["pilot_steps"], np.random.default_rng(0))
            return True
        except ValueError:
            return False

    def simulate(self, params: MARModel, length: int, rng: np.random.Generator) -> np.ndarray:
        check(params)
        w, c, sigma, coefs = stack(params.components)
        p = coefs.shape[1]
        burn = self.prior["burn_in"] + self.prior["burn_in_per_lag"] * p
        n = burn + length
        z_rng, u_rng, vol_rng, mix_rng = rng.spawn(4)  # separate streams: step t's draws don't depend on n
        z = innovations(z_rng, params, n)
        e = params.volatility.scales(z, vol_rng, abs_moment(params.innovation, params.t_df)) * z
        u = u_rng.random(n)
        gate = params.mixing if isinstance(params.mixing, mx.Softmax) else None
        lags = max(p, np.shape(gate.coefs)[1] if gate else 0)
        # Start every lag at the mixture mean: E y = sum w c / (1 - sum_k w_k sum_i phi_ki).
        y = np.full(lags + n, w @ c / (1 - w @ coefs.sum(1)))
        rev = coefs[:, ::-1]  # rev[k] @ y[t-p:t] = sum_i phi_{k,i} y_{t-i}
        if gate is None:
            regime = params.mixing.regimes(w, coefs, u, mix_rng)
            for t in range(n):
                k = regime[t]
                y[lags + t] = rev[k] @ y[lags + t - p : lags + t] + c[k] + sigma[k] * e[t]
            return y[lags + burn :]
        mean, var = moments(w, c, sigma, coefs)
        v, logw, q = np.asarray(gate.coefs)[:, ::-1], np.log(w), np.shape(gate.coefs)[1]  # v reversed: oldest lag first
        sd = np.sqrt(var)
        zs = (y - mean) / sd  # standardised values, the gate's input
        for t in range(n):
            g = logw + v @ zs[lags + t - q : lags + t]
            g = np.exp(g - g.max()).tolist()
            k, acc, target = 0, g[0], u[t] * sum(g)
            while acc < target and k < len(g) - 1:  # categorical draw; K <= a handful, a loop beats cumsum
                k += 1
                acc += g[k]
            y[lags + t] = rev[k] @ y[lags + t - p : lags + t] + c[k] + sigma[k] * e[t]
            zs[lags + t] = (y[lags + t] - mean) / sd
            if abs(zs[lags + t]) > self.prior["divergence_sd"]:
                raise ValueError(f"{params} diverges under its softmax gate")
        return y[lags + burn :]
