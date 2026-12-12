"""Stationary covariance functions of the lag tau >= 0, each with k(0) = 1, and their algebra."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import gamma, ive, kv


class Kernel:
    def __call__(self, tau: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def __add__(self, other: Kernel) -> Kernel:
        return Sum(self, other)

    def __mul__(self, other: Kernel) -> Kernel:
        return Product(self, other)

    def __rmul__(self, c: float) -> Kernel:
        return Scaled(c, self)

    def __repr__(self):  # leaves: RBF(ls=35.0)
        return f"{type(self).__name__}({', '.join(f'{k}={v:.3g}' for k, v in vars(self).items())})"


@dataclass(frozen=True, repr=False)
class Sum(Kernel):
    a: Kernel
    b: Kernel

    def __call__(self, tau):
        return self.a(tau) + self.b(tau)

    def __repr__(self):
        return f"{self.a} + {self.b}"


@dataclass(frozen=True, repr=False)
class Product(Kernel):
    a: Kernel
    b: Kernel

    def __call__(self, tau):
        return self.a(tau) * self.b(tau)

    def __repr__(self):
        return f"({self.a} * {self.b})"


@dataclass(frozen=True, repr=False)
class Scaled(Kernel):
    c: float
    k: Kernel

    def __call__(self, tau):
        return self.c * self.k(tau)

    def __repr__(self):
        return f"{self.c:.2f}*({self.k})" if isinstance(self.k, Sum) else f"{self.c:.2f}*{self.k}"


@dataclass(frozen=True, repr=False)
class RBF(Kernel):
    ls: float

    def __call__(self, tau):
        return np.exp(-0.5 * (tau / self.ls) ** 2)


@dataclass(frozen=True, repr=False)
class RationalQuadratic(Kernel):
    ls: float
    alpha: float

    def __call__(self, tau):
        return (1 + tau**2 / (2 * self.alpha * self.ls**2)) ** -self.alpha


@dataclass(frozen=True, repr=False)
class Matern(Kernel):
    ls: float
    nu: float

    def __call__(self, tau):
        r = np.sqrt(2 * self.nu) * np.abs(tau) / self.ls
        k = np.zeros_like(r)
        # k <= ~e^-r * r^(nu - 1/2) is below 1e-30 past r = 80; skipping kv there is most of its cost
        live = (r > 0) & (r < 80)
        k[live] = 2 ** (1 - self.nu) / gamma(self.nu) * r[live] ** self.nu * kv(self.nu, r[live])
        k[r == 0] = 1.0
        return k


@dataclass(frozen=True, repr=False)
class Periodic(Kernel):
    """ExpSineSquared with its constant part removed, so all of its variance is seasonal.

    ExpSineSquared = e^-s I_0(s) + 2 e^-s sum_n I_n(s) cos(2 pi n tau / p), s = ls^-2. The
    constant e^-s I_0(s) is a random level, not seasonality; dropping it and renormalising
    keeps the kernel PSD (the remaining Fourier weights are >= 0). ls then only shapes the
    season: large -> sinusoid, small -> sharp peaks.
    """

    period: float
    ls: float

    def __call__(self, tau):
        c = ive(0, self.ls**-2)
        return (np.exp(-2 * np.sin(np.pi * tau / self.period) ** 2 / self.ls**2) - c) / (1 - c)


@dataclass(frozen=True, repr=False)
class White(Kernel):
    def __call__(self, tau):
        return (tau == 0).astype(float)
