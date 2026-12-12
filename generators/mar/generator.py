"""Mixture autoregressive (MAR) series, after Wong & Li (2000) and Nixtla SynForecast's MARGenerator.

At every step one of K AR components is drawn with probabilities ``weights``:

    y_t = c_k + sum_i phi_{k,i} y_{t-i} + sigma_k e_t,      k ~ Categorical(weights)

so the series switches between regimes with different dynamics, means and noise levels.
Each component is stationary by construction: its coefficients come from partial
autocorrelations in (-1, 1) via Durbin-Levinson. A component may also carry a seasonal
factor (1 - Phi B^s). Stationary components do not make the *mixture* second-order
stationary, so that is checked exactly and the model redrawn if it fails.

Nothing depends on the series length. The chain starts at the mixture mean and runs a
burn-in before the kept part, so a series is (approximately, up to the burn-in)
a draw from the stationary process and its prefixes are shorter draws of it.
Unlike Nixtla's default, values are not standardised per series: that would tie the
scale of every point to the length.

Ranges follow Nixtla's defaults unless commented otherwise; none are fitted to data yet.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..base import Generator, Series
from ..kernel_synth.generator import PRIOR as KS_PRIOR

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
    # Burn-in, by hand: 200 steps, plus 5 per lag so a long seasonal memory (lag 168) also settles.
    "burn_in": 200, "burn_in_per_lag": 5,
}


@dataclass(frozen=True)
class MARModel:
    weights: np.ndarray      # (K,)
    intercepts: np.ndarray   # (K,)
    noise_scales: np.ndarray  # (K,)
    coefs: np.ndarray        # (K, p): phi_{k,1..p}, zero-padded to the longest component
    innovation: str
    t_df: float | None = None

    def __repr__(self):
        lags = [int(np.flatnonzero(c)[-1]) + 1 if c.any() else 0 for c in self.coefs]
        return f"MAR(K={len(self.weights)}, w={np.round(self.weights, 2).tolist()}, orders={lags}, {self.innovation})"


def pacf_to_ar(r: np.ndarray) -> np.ndarray:
    """Durbin-Levinson: partial autocorrelations in (-1, 1) -> coefficients of a stationary AR."""
    phi = np.zeros(0)
    for rk in r:
        phi = np.append(phi - rk * phi[::-1], rk)
    return phi


def second_order_radius(weights, coefs, iters: int = 300, tol: float = 1e-6) -> float:
    """Spectral radius of X -> sum_k w_k A_k X A_k^T (A_k = companion of component k).

    The mixture's second moments converge iff this is < 1 (Wong & Li 2000). Power iteration
    on the PSD cone, using the companion structure so each step is O(K p^2), not O(p^6);
    stops once the estimate changes by less than ``tol``.
    """
    p = coefs.shape[1]
    x = np.eye(p)

    def apply(x):
        out = np.zeros_like(x)
        for w, phi in zip(weights, coefs):
            ax = np.vstack([phi @ x, x[:-1]])          # A x
            out += w * np.vstack([ax @ phi, ax[:, :-1].T]).T  # (A x) A^T
        return out

    rho = 0.0
    for _ in range(iters):
        y = apply(x)
        new, x = np.trace(y) / np.trace(x), y / np.trace(y)
        if abs(new - rho) < tol:
            return float(new)
        rho = new
    return float(rho)


def innovations(rng, model: MARModel, n: int) -> np.ndarray:
    if model.innovation == "t":
        return rng.standard_t(model.t_df, n) * np.sqrt((model.t_df - 2) / model.t_df)
    if model.innovation == "laplace":
        return rng.laplace(0, 1 / np.sqrt(2), n)
    return rng.standard_normal(n)


class MAR(Generator):
    """A random mixture autoregressive model per series, simulated past a burn-in."""

    name = "mar"

    def __init__(self, prior: dict | None = None, max_tries: int = 20):
        self.prior = {**PRIOR, **(prior or {})}
        self.max_tries = max_tries  # redraws when the mixture isn't second-order stationary

    def _component(self, rng, seasonal: int | None) -> np.ndarray:
        pr = self.prior
        p = int(rng.integers(1, pr["max_ar_order"] + 1))
        phi = pacf_to_ar(rng.uniform(-pr["pacf_max"], pr["pacf_max"], p))
        if seasonal:  # (1 - sum phi_i B^i)(1 - Phi B^s): a product of stationary factors is stationary
            ar = np.convolve(np.r_[1.0, -phi], np.r_[1.0, np.zeros(seasonal - 1), -rng.uniform(*pr["seasonal_coef"])])
            phi = -ar[1:]
        return phi

    def sample_model(self, rng: np.random.Generator) -> MARModel:
        pr = self.prior
        for _ in range(self.max_tries):
            k = int(rng.integers(1, pr["max_components"] + 1))
            season = None
            if rng.random() < pr["seasonal_prob"]:
                periods, w = zip(*pr["calendar_periods"].items())
                season = int(periods[np.searchsorted(np.cumsum(w), rng.random() * sum(w), side="right")])
            phis = [self._component(rng, season if season and rng.random() < pr["seasonal_component_prob"] else None)
                    for _ in range(k)]
            coefs = np.zeros((k, max(len(f) for f in phis)))
            for row, f in zip(coefs, phis):
                row[: len(f)] = f
            weights = rng.dirichlet(np.full(k, pr["weights_concentration"]))
            if k == 1 or second_order_radius(weights, coefs) < 0.999:
                break
        else:
            raise RuntimeError(f"no second-order stationary mixture in {self.max_tries} draws; check the prior")
        names, probs = zip(*pr["innovations"].items())
        innovation = names[np.searchsorted(np.cumsum(probs), rng.random() * sum(probs), side="right")]
        return MARModel(
            weights=weights,
            intercepts=rng.normal(0, pr["intercept_scale"], k),
            noise_scales=np.exp(rng.uniform(*np.log(pr["noise_scale"]), k)),
            coefs=coefs, innovation=innovation,
            t_df=float(rng.uniform(*pr["t_df"])) if innovation == "t" else None,
        )

    def sample(self, length: int, rng: np.random.Generator) -> Series:
        m = self.sample_model(rng)
        p = m.coefs.shape[1]
        burn = self.prior["burn_in"] + self.prior["burn_in_per_lag"] * p
        n = burn + length
        regime = np.searchsorted(np.cumsum(m.weights), rng.random(n) * m.weights.sum(), side="right")
        shock = m.intercepts[regime] + m.noise_scales[regime] * innovations(rng, m, n)
        # Start every lag at the mixture mean: E y = sum w c / (1 - sum_k w_k sum_i phi_ki).
        y = np.full(p + n, m.weights @ m.intercepts / (1 - m.weights @ m.coefs.sum(1)))
        rev = m.coefs[:, ::-1]  # rev[k] @ y[t-p:t] = sum_i phi_{k,i} y_{t-i}
        for t in range(n):
            y[p + t] = rev[regime[t]] @ y[t : p + t] + shock[t]
        return Series(y[p + burn :], m)
