"""Conditional volatility of the shocks: e_t = s_t z_t, z_t iid with unit variance.

Every model is parameterised so that the stationary E[e_t^2] = 1: the constant (omega) is
derived from the other parameters, not a parameter itself. So a component's noise_scale is
the shock's standard deviation whatever the volatility model, editing a parameter never
changes the series' overall scale, and the mixture's moments stay exact.

Each model is started at its stationary level; the generator's burn-in settles the rest.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter


@dataclass(frozen=True)
class Constant:
    """iid shocks: s_t = 1."""

    def check(self, abs_z: float):
        pass

    def scales(self, z, rng, abs_z):
        return np.ones_like(z)


def _garch(z, omega, alpha, gamma=0.0, beta=0.0):
    """s_t for h_t = omega + sum_i alpha_i e_{t-i}^2 + gamma 1[e_{t-1} < 0] e_{t-1}^2 + beta h_{t-1}."""
    out, past, h = np.empty(len(z)), [1.0] * len(alpha), 1.0
    for t, zt in enumerate(z.tolist()):  # plain floats: ~10x faster than numpy scalars here
        h = omega + beta * h + sum(a * e * e for a, e in zip(alpha, past)) + (gamma * past[0] ** 2 if past[0] < 0 else 0.0)
        s = h**0.5
        out[t] = s
        past = [s * zt] + past[:-1]
    return out


@dataclass(frozen=True)
class ARCH:
    """ARCH(q) (Engle 1982): h_t = omega + sum_i alpha_i e_{t-i}^2."""

    alpha: tuple[float, ...]

    def check(self, abs_z):
        if min(self.alpha) < 0 or sum(self.alpha) >= 1:
            raise ValueError(f"{self}: need alpha_i >= 0 and sum(alpha) < 1")

    def scales(self, z, rng, abs_z):
        return _garch(z, 1 - sum(self.alpha), self.alpha)


@dataclass(frozen=True)
class GARCH:
    """GARCH(1,1) (Bollerslev 1986): h_t = omega + alpha e_{t-1}^2 + beta h_{t-1}."""

    alpha: float
    beta: float

    def check(self, abs_z):
        if min(self.alpha, self.beta) < 0 or self.alpha + self.beta >= 1:
            raise ValueError(f"{self}: need alpha, beta >= 0 and alpha + beta < 1")

    def scales(self, z, rng, abs_z):
        return _garch(z, 1 - self.alpha - self.beta, (self.alpha,), beta=self.beta)


@dataclass(frozen=True)
class GJR:
    """GJR-GARCH(1,1) (Glosten, Jagannathan & Runkle 1993): negative shocks add gamma e_{t-1}^2.
    E[z^2 1(z < 0)] = 1/2 for the symmetric innovations used here, hence the gamma / 2."""

    alpha: float
    gamma: float
    beta: float

    def check(self, abs_z):
        if min(self.alpha, self.gamma, self.beta) < 0 or self.alpha + self.gamma / 2 + self.beta >= 1:
            raise ValueError(f"{self}: need non-negative coefficients and alpha + gamma/2 + beta < 1")

    def scales(self, z, rng, abs_z):
        return _garch(z, 1 - self.alpha - self.gamma / 2 - self.beta, (self.alpha,), self.gamma, self.beta)


@dataclass(frozen=True)
class TGARCH:
    """Threshold GARCH (Zakoian 1994), on the standard deviation:
    s_t = omega + alpha_pos e+_{t-1} + alpha_neg e-_{t-1} + beta s_{t-1}."""

    alpha_pos: float
    alpha_neg: float
    beta: float

    def _moments(self, abs_z):
        """(E a, E a^2) of the multiplier a(z) = beta + alpha_pos z+ + alpha_neg z-, z symmetric."""
        ap, an, b = self.alpha_pos, self.alpha_neg, self.beta
        return b + (ap + an) * abs_z / 2, b * b + b * (ap + an) * abs_z + (ap * ap + an * an) / 2

    def check(self, abs_z):
        if min(self.alpha_pos, self.alpha_neg, self.beta) < 0 or self._moments(abs_z)[1] >= 1:
            raise ValueError(f"{self}: need non-negative coefficients and E[a(z)^2] < 1")

    def scales(self, z, rng, abs_z):
        # s_t = omega + a(z_{t-1}) s_{t-1}: E s = omega / (1 - Ea), E s^2 = (omega^2 + 2 omega Ea Es) / (1 - Ea^2);
        # choose omega so that E s^2 = 1.
        ea, ea2 = self._moments(abs_z)
        omega = 1 / np.sqrt((1 + 2 * ea / (1 - ea)) / (1 - ea2))
        out, s = np.empty(len(z)), omega / (1 - ea)
        for t, zt in enumerate(z.tolist()):
            out[t] = s
            e = s * zt
            s = omega + self.beta * s + (self.alpha_pos * e if e > 0 else -self.alpha_neg * e)
        return out


@dataclass(frozen=True)
class StochVol:
    """Stochastic volatility (Taylor 1986): log h_t = mu + phi (log h_{t-1} - mu) + sigma eta_t,
    with its own noise eta. mu = -sigma^2 / (2 (1 - phi^2)) makes E h = 1."""

    phi: float
    sigma: float

    def check(self, abs_z):
        if abs(self.phi) >= 1 or self.sigma < 0:
            raise ValueError(f"{self}: need |phi| < 1 and sigma >= 0")

    def scales(self, z, rng, abs_z):
        sd = self.sigma / np.sqrt(1 - self.phi**2)
        eta = rng.standard_normal(len(z) + 1)  # eta[0] draws the stationary start
        x = lfilter([self.sigma], [1, -self.phi], eta[1:], zi=[self.phi * sd * eta[0]])[0]
        return np.exp((x - sd * sd / 2) / 2)


TYPES = (Constant, ARCH, GARCH, GJR, TGARCH, StochVol)


def sample(rng, pr):
    """A random volatility model from the prior (may violate its check; the caller redraws)."""
    kind = pick(rng, pr["volatility"])
    if kind == "arch":
        q = int(rng.integers(1, pr["arch_order"] + 1))
        return ARCH(tuple(float(a) for a in rng.uniform(*pr["arch_persistence"]) * rng.dirichlet(np.ones(q))))
    if kind == "garch":
        pers = rng.uniform(*pr["garch_persistence"])
        alpha = pers * rng.uniform(*pr["garch_alpha_share"])
        return GARCH(float(alpha), float(pers - alpha))
    if kind == "gjr":
        alpha, gamma = rng.uniform(*pr["gjr_alpha"]), rng.uniform(*pr["gjr_gamma"])
        return GJR(float(alpha), float(gamma), float(rng.uniform(*pr["garch_persistence"]) - alpha - gamma / 2))
    if kind == "tgarch":
        neg = rng.uniform(*pr["tgarch_alpha"])
        return TGARCH(float(rng.uniform(0, neg)), float(neg), float(rng.uniform(*pr["tgarch_beta"])))
    if kind == "sv":
        return StochVol(float(rng.uniform(*pr["sv_phi"])), float(rng.uniform(*pr["sv_sigma"])))
    return Constant()


def pick(rng, table: dict):
    """A key of ``table`` with probability proportional to its value."""
    keys, w = zip(*table.items())
    return keys[int(np.searchsorted(np.cumsum(w), rng.random() * sum(w), side="right"))]
