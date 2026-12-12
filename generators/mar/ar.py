"""AR equations: one regime's equation, stationary coefficients, and the mixture's stability."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import toeplitz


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

    def is_stationary(self) -> bool:
        """Roots of each factor outside the unit circle (exact; the product of stationary factors is stationary)."""
        roots = np.roots(np.r_[1.0, -np.asarray(self.ar, float)][::-1]) if np.any(self.ar) else np.array([np.inf])
        return bool(np.all(np.abs(roots) > 1) and abs(self.seasonal_coef) < 1)


def pacf_to_ar(r: np.ndarray) -> np.ndarray:
    """Durbin-Levinson: partial autocorrelations in (-1, 1) -> coefficients of a stationary AR."""
    phi = np.zeros(0)
    for rk in r:
        phi = np.append(phi - rk * phi[::-1], rk)
    return phi


def stack(components) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(weights summing to 1, intercepts, noise scales, coefficients zero-padded to the longest equation)."""
    phis = [c.coefs() for c in components]
    coefs = np.zeros((len(phis), max(1, max(len(f) for f in phis))))
    for row, f in zip(coefs, phis):
        row[: len(f)] = f
    w = np.array([c.weight for c in components], float)
    return (w / w.sum(), np.array([c.intercept for c in components], float),
            np.array([c.noise_scale for c in components], float), coefs)


def _second_moments(weights, intercepts, scales, coefs) -> tuple[float, np.ndarray]:
    """(mean, m) with m(h) = E[y_t y_{t-h}], h = 0..p, of the mixture with independent regime
    draws and unit-variance shocks, *if* it is second-order stationary.

    Because the regime at t is independent of the past,
      h >= 1:  m(h) = cbar mu + sum_i phibar_i m(|h - i|)                    (Yule-Walker, mean coefficients)
      h  = 0:  m(0) = sum_k w_k (c_k^2 + 2 c_k mu sum_i phi_ki + sum_ij phi_ki phi_kj m(|i-j|) + sigma_k^2)
    a linear system in m(0..p), so O(p^3) rather than iterating the p x p second-moment map.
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


def variance_ratio(weights, coefs) -> float:
    """Stationary variance per unit shock variance, or inf if the mixture is not second-order stationary.

    Exact test, no iteration: the second-moment map T: X -> sum_k w_k A_k X A_k^T (A_k the
    companion matrices) has spectral radius < 1 iff X = T(X) + e1 e1^T has a positive-definite
    solution (Wong & Li 2000; T is a positive map and the companion pairs are controllable).
    That solution is the Toeplitz matrix of m(0..p-1) above with zero intercepts.
    """
    p = coefs.shape[1]
    _, m = _second_moments(weights, np.zeros(len(weights)), np.ones(len(weights)), coefs)
    try:
        np.linalg.cholesky(toeplitz(m[:p]))
    except np.linalg.LinAlgError:
        return np.inf
    return float(m[0])


def moments(weights, intercepts, scales, coefs) -> tuple[float, float]:
    """Exact stationary (mean, variance) of the mixture with independent regime draws (see ``_second_moments``)."""
    mu, m = _second_moments(weights, intercepts, scales, coefs)
    return mu, float(m[0] - mu * mu)
