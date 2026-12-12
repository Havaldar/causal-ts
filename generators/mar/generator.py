"""Mixture autoregressive (MAR) series, after Wong & Li (2000) and Nixtla SynForecast's MARGenerator.

At every step one of K AR components is drawn with probabilities ``weights``:

    y_t = c_k + sum_i phi_{k,i} y_{t-i} + sigma_k e_t,      k ~ Categorical(weights)

so the series switches between regimes with different dynamics, means and noise levels.
Each component is stationary by construction: its coefficients come from partial
autocorrelations in (-1, 1) via Durbin-Levinson. A component may also carry a seasonal
factor (1 - Phi B^s). Stationary components do not make the *mixture* second-order
stationary, so that is checked exactly and the model redrawn if it fails.

Nothing depends on the series length. The chain starts at the mixture mean and runs a
burn-in (set by the model's order, not the length) before the kept part, and regimes and
shocks are drawn one step at a time from their own streams. So for a given seed, the series
of length n is exactly the first n points of the series of any longer length.
Unlike Nixtla's default, values are not standardised per series: that would tie the
scale of every point to the length.

Ranges follow Nixtla's defaults unless commented otherwise; none are fitted to data yet.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..base import Generator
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
class Component:
    """One regime's equation: y_t = intercept + sum_i ar_i y_{t-i} + noise_scale e_t, times an
    optional seasonal factor (1 - seasonal_coef B^seasonal_period) on the AR side."""

    weight: float
    intercept: float
    noise_scale: float
    ar: tuple[float, ...]
    seasonal_period: int = 0
    seasonal_coef: float = 0.0

    def coefs(self) -> np.ndarray:
        """phi_1..phi_p of the expanded equation (the seasonal factor multiplied out)."""
        phi = np.asarray(self.ar, float)
        if not self.seasonal_period:
            return phi
        season = np.r_[1.0, np.zeros(self.seasonal_period - 1), -self.seasonal_coef]
        return -np.convolve(np.r_[1.0, -phi], season)[1:]


@dataclass(frozen=True)
class MARModel:
    """A mixture of AR equations; one is picked at each step with probability ``weight``."""

    components: tuple[Component, ...]
    innovation: str = "normal"  # normal, t or laplace, each with unit variance
    t_df: float = 0.0           # degrees of freedom when innovation == "t"

    def arrays(self):
        """(weights, intercepts, noise scales, coefficient matrix zero-padded to the longest equation)."""
        phis = [c.coefs() for c in self.components]
        coefs = np.zeros((len(phis), max(1, max(len(f) for f in phis))))
        for row, f in zip(coefs, phis):
            row[: len(f)] = f
        w = np.array([c.weight for c in self.components], float)
        return (w / w.sum(), np.array([c.intercept for c in self.components], float),
                np.array([c.noise_scale for c in self.components], float), coefs)

    def __repr__(self):
        parts = [f"{c.weight:.2f}:AR({len(c.ar)})" + (f"xS{c.seasonal_period}" if c.seasonal_period else "")
                 for c in self.components]
        return f"MAR({', '.join(parts)}, {self.innovation})"


def pacf_to_ar(r: np.ndarray) -> np.ndarray:
    """Durbin-Levinson: partial autocorrelations in (-1, 1) -> coefficients of a stationary AR."""
    phi = np.zeros(0)
    for rk in r:
        phi = np.append(phi - rk * phi[::-1], rk)
    return phi


def second_order_radius(weights, coefs, iters: int = 2000, tol: float = 1e-6) -> float:
    """Spectral radius of T: X -> sum_k w_k A_k X A_k^T (A_k = companion of component k).

    The mixture's second moments converge iff this is < 1 (Wong & Li 2000). Power iteration
    on X -> X + T(X) from the identity: T maps PSD matrices to PSD matrices, so its radius rho
    is an eigenvalue with a PSD eigenvector, and the shift by I makes 1 + rho strictly dominant
    (a seasonal model has many eigenvalues of modulus rho, which make plain power iteration
    oscillate). The companion structure makes each step O(K p^2), not O(p^6).
    """
    p = coefs.shape[1]
    x = np.eye(p) / p

    def apply(x):
        out = x.copy()
        for w, phi in zip(weights, coefs):
            ax = np.vstack([phi @ x, x[:-1]])                  # A x
            out += w * np.vstack([ax @ phi, ax[:, :-1].T]).T   # (A x) A^T
        return out

    est = 0.0
    for _ in range(iters):
        y = apply(x)
        new, x = np.trace(y) - 1, y / np.trace(y)  # tr x = 1
        if abs(new - est) < tol:
            break
        est = new
    return float(new)


def innovations(rng, model: MARModel, n: int) -> np.ndarray:
    if model.innovation == "t":
        return rng.standard_t(model.t_df, n) * np.sqrt((model.t_df - 2) / model.t_df)
    if model.innovation == "laplace":
        return rng.laplace(0, 1 / np.sqrt(2), n)
    return rng.standard_normal(n)


class MAR(Generator):
    """A random mixture autoregressive model per series, simulated past a burn-in. Params are a ``MARModel``."""

    name = "mar"
    param_types = {"MARModel": MARModel, "Component": Component}

    def __init__(self, prior: dict | None = None, max_tries: int = 20):
        self.prior = {**PRIOR, **(prior or {})}
        self.max_tries = max_tries  # redraws when the mixture isn't second-order stationary

    def _pick(self, rng, table: dict):
        keys, w = zip(*table.items())
        return keys[int(np.searchsorted(np.cumsum(w), rng.random() * sum(w), side="right"))]

    def sample_params(self, rng: np.random.Generator) -> MARModel:
        pr = self.prior
        for _ in range(self.max_tries):
            k = int(rng.integers(1, pr["max_components"] + 1))
            period = int(self._pick(rng, pr["calendar_periods"])) if rng.random() < pr["seasonal_prob"] else 0
            weights = rng.dirichlet(np.full(k, pr["weights_concentration"]))
            comps = []
            for w in weights:
                seasonal = period and rng.random() < pr["seasonal_component_prob"]
                comps.append(Component(
                    weight=float(w),
                    intercept=float(rng.normal(0, pr["intercept_scale"])),
                    noise_scale=float(np.exp(rng.uniform(*np.log(pr["noise_scale"])))),
                    ar=tuple(pacf_to_ar(rng.uniform(-pr["pacf_max"], pr["pacf_max"], rng.integers(1, pr["max_ar_order"] + 1)))),
                    seasonal_period=period if seasonal else 0,
                    seasonal_coef=float(rng.uniform(*pr["seasonal_coef"])) if seasonal else 0.0,
                ))
            innovation = self._pick(rng, pr["innovations"])
            model = MARModel(tuple(comps), innovation, float(rng.uniform(*pr["t_df"])) if innovation == "t" else 0.0)
            if is_stationary(model):
                return model
        raise RuntimeError(f"no second-order stationary mixture in {self.max_tries} draws; check the prior")

    def simulate(self, params: MARModel, length: int, rng: np.random.Generator) -> np.ndarray:
        if not is_stationary(params):
            raise ValueError(f"{params} is not second-order stationary")
        w, c, sigma, coefs = params.arrays()
        p = coefs.shape[1]
        burn = self.prior["burn_in"] + self.prior["burn_in_per_lag"] * p
        n = burn + length
        regime_rng, shock_rng = rng.spawn(2)  # separate streams: step t's draws don't depend on n
        regime = np.searchsorted(np.cumsum(w), regime_rng.random(n), side="right")
        shock = c[regime] + sigma[regime] * innovations(shock_rng, params, n)
        # Start every lag at the mixture mean: E y = sum w c / (1 - sum_k w_k sum_i phi_ki).
        y = np.full(p + n, w @ c / (1 - w @ coefs.sum(1)))
        rev = coefs[:, ::-1]  # rev[k] @ y[t-p:t] = sum_i phi_{k,i} y_{t-i}
        for t in range(n):
            y[p + t] = rev[regime[t]] @ y[t : p + t] + shock[t]
        return y[p + burn :]


@lru_cache(maxsize=4096)  # models are hashable; generate() checks the same model when drawing and simulating
def is_stationary(model: MARModel) -> bool:
    """Second-order stationary. One equation: its AR roots lie outside the unit circle (checked
    per factor, exact); a mixture: ``second_order_radius`` < 1, with a small margin for its tolerance."""
    if len(model.components) == 1:
        c = model.components[0]
        roots = np.roots(np.r_[1.0, -np.asarray(c.ar, float)][::-1]) if np.any(c.ar) else np.array([np.inf])
        return bool(np.all(np.abs(roots) > 1) and abs(c.seasonal_coef) < 1)
    w, _, _, coefs = model.arrays()
    return second_order_radius(w, coefs) < 0.999
