"""AR pieces of the model, and its exact moments.

The series is a switching core filtered by one shared, linear, stationary filter:

    u_t = c_k + sum_i phi_{k,i} u_{t-i} + sigma_k e_t           (regime k = k_t; core)
    A(B) (1 - Phi B^s) y_t = u_t                                 (shared filter)

Stability is guaranteed by construction, for *any* rule choosing k_t (including one that
looks at y): every core equation has sum_i |phi_{k,i}| <= rho < 1, so pathwise
|u_t| <= rho max_{i <= p} |u_{t-i}| + |c_k| + sigma_k |e_t|, and u stays within the
noise's reach whatever the switching; y is then a stable linear filter of u. Seasonality
and long or oscillating AR memory, which need sum |phi| > 1, live in the shared filter,
where they cannot interact with the switching.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Component:
    """One regime's core equation: u_t = intercept + sum_i ar_i u_{t-i} + noise_scale e_t.
    Needs sum |ar_i| < 1 (what makes any switching between regimes stable)."""

    weight: float
    intercept: float
    noise_scale: float
    ar: tuple[float, ...] = ()


def pacf_to_ar(r: np.ndarray) -> np.ndarray:
    """Durbin-Levinson: partial autocorrelations in (-1, 1) -> coefficients of a stationary AR."""
    phi = np.zeros(0)
    for rk in r:
        phi = np.append(phi - rk * phi[::-1], rk)
    return phi


def is_stationary_ar(phi) -> bool:
    """Roots of 1 - sum_i phi_i z^i outside the unit circle."""
    phi = np.trim_zeros(np.asarray(phi, float), "b")
    return phi.size == 0 or bool(np.abs(np.roots(np.r_[1.0, -phi][::-1])).min() > 1)


def stack(components) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(weights summing to 1, intercepts, noise scales, AR coefficients zero-padded to the longest)."""
    p = max(1, max(len(c.ar) for c in components))
    coefs = np.array([np.r_[c.ar, np.zeros(p - len(c.ar))] for c in components], float)
    w = np.array([c.weight for c in components], float)
    return (w / w.sum(), np.array([c.intercept for c in components], float),
            np.array([c.noise_scale for c in components], float), coefs)


def filter_poly(shared_ar, seasonal_period: int, seasonal_coef: float) -> np.ndarray:
    """Coefficients of A(B)(1 - Phi B^s), starting with the 1."""
    season = np.r_[1.0, np.zeros(seasonal_period - 1), -seasonal_coef] if seasonal_period else np.ones(1)
    return np.convolve(np.r_[1.0, -np.asarray(shared_ar, float)], season)


def _second_moments(weights, intercepts, scales, coefs) -> tuple[float, np.ndarray]:
    """(mean, m) with m(h) = E[u_t u_{t-h}], h = 0..p, of a core with independent regime draws
    and unit-variance shocks.

    The regime at t is independent of the past, so
      h >= 1:  m(h) = cbar mu + sum_i phibar_i m(|h - i|)                    (Yule-Walker, mean coefficients)
      h  = 0:  m(0) = sum_k w_k (c_k^2 + 2 c_k mu sum_i phi_ki + sum_ij phi_ki phi_kj m(|i-j|) + sigma_k^2)
    a linear system in m(0..p).
    """
    k, p = coefs.shape
    phibar, cbar = weights @ coefs, weights @ intercepts
    mu = cbar / (1 - phibar.sum())
    a, rhs = np.eye(p + 1), np.full(p + 1, cbar * mu)
    h, i = np.meshgrid(np.arange(1, p + 1), np.arange(1, p + 1), indexing="ij")
    np.subtract.at(a, (h, np.abs(h - i)), phibar[i - 1])
    for w, c, s, phi in zip(weights, intercepts, scales, coefs):
        r = np.correlate(phi, phi, "full")[p - 1 :]  # r[d] = sum_i phi_i phi_{i+d}
        a[0, :p] -= w * np.r_[r[0], 2 * r[1:]]
        rhs[0] += w * (c * c + 2 * c * mu * phi.sum() + s * s)
    rhs[0] -= cbar * mu  # row 0 got the h >= 1 right-hand side above; take it back out
    return float(mu), np.linalg.solve(a, rhs)


def moments(components, shared_ar=(), seasonal_period: int = 0, seasonal_coef: float = 0.0) -> tuple[float, float]:
    """Exact stationary (mean, variance) of y when regimes are drawn independently each step.

    With independent draws the core's autocovariances obey Yule-Walker with the mean
    coefficients phibar for every lag >= 1, so u is (second-order) an AR(p) with
    coefficients phibar and white innovations of variance gamma(0) - sum_i phibar_i gamma(i).
    y is then an AR with polynomial (1 - phibar(B)) A(B) (1 - Phi B^s) and the same
    innovations, whose variance is one more Yule-Walker solve.
    """
    w, c, s, coefs = stack(components)
    mu, m = _second_moments(w, c, s, coefs)
    gamma, phibar = m - mu * mu, w @ coefs
    innovation_var = gamma[0] - phibar @ gamma[1:]
    f = filter_poly(shared_ar, seasonal_period, seasonal_coef)
    total = np.convolve(np.r_[1.0, -phibar], f)
    _, my = _second_moments(np.ones(1), np.zeros(1), np.array([np.sqrt(innovation_var)]), -total[None, 1:])
    return float(mu / f.sum()), float(my[0])
