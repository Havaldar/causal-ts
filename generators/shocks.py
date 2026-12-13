"""Shocks shared by the generators: e_t = s_t z_t, with z_t iid unit-variance innovations
(normal, Student t or Laplace) and s_t a conditional volatility model.

Every model is parameterised so that the stationary E[e_t^2] = 1: the constant (omega) is
derived from the other parameters, not a parameter itself. So a component's noise_scale is
the shock's standard deviation whatever the volatility model, editing a parameter never
changes the series' overall scale, and the model's moments stay exact.

Each model is started at its stationary level; the generator's burn-in settles the rest.
Jumps (NoJumps, PoissonJumps, HawkesJumps) are a separate, additive term J_t: N_t jumps at
step t, counted by a Poisson or a self-exciting Hawkes process, each with a heavy-tailed size.
A generator adds J_t where its shocks enter, so the shocks' own model is unchanged.

The recursions are compiled with numba.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.special import gammaln
from scipy.signal import lfilter


@njit(cache=True)
def _garch(z, omega, alpha, gamma, beta):
    """s_t for h_t = omega + sum_i alpha_i e_{t-i}^2 + gamma 1[e_{t-1} < 0] e_{t-1}^2 + beta h_{t-1}."""
    q = alpha.size
    out, past, h = np.empty(z.size), np.ones(q), 1.0
    for t in range(z.size):
        h = omega + beta * h + (gamma * past[0] ** 2 if past[0] < 0 else 0.0)
        for i in range(q):
            h += alpha[i] * past[i] ** 2
        out[t] = np.sqrt(h)
        past[1:] = past[:-1].copy()
        past[0] = out[t] * z[t]
    return out


@njit(cache=True)
def _tgarch(z, omega, alpha_pos, alpha_neg, beta, s0):
    out, s = np.empty(z.size), s0
    for t in range(z.size):
        out[t] = s
        e = s * z[t]
        s = omega + beta * s + (alpha_pos * e if e > 0 else -alpha_neg * e)
    return out


@dataclass(frozen=True)
class Constant:
    """iid shocks: s_t = 1."""

    def check(self, abs_z: float):
        pass

    def scales(self, z, rng, abs_z):
        return np.ones_like(z)


@dataclass(frozen=True)
class ARCH:
    """ARCH(q) (Engle 1982): h_t = omega + sum_i alpha_i e_{t-i}^2."""

    alpha: tuple[float, ...]

    def check(self, abs_z):
        if not self.alpha or min(self.alpha) < 0 or sum(self.alpha) >= 1:
            raise ValueError(f"{self}: need alpha_i >= 0 and sum(alpha) < 1")

    def scales(self, z, rng, abs_z):
        return _garch(z, 1 - sum(self.alpha), np.array(self.alpha, float), 0.0, 0.0)


@dataclass(frozen=True)
class GARCH:
    """GARCH(1,1) (Bollerslev 1986): h_t = omega + alpha e_{t-1}^2 + beta h_{t-1}."""

    alpha: float
    beta: float

    def check(self, abs_z):
        if min(self.alpha, self.beta) < 0 or self.alpha + self.beta >= 1:
            raise ValueError(f"{self}: need alpha, beta >= 0 and alpha + beta < 1")

    def scales(self, z, rng, abs_z):
        return _garch(z, 1 - self.alpha - self.beta, np.array([self.alpha]), 0.0, self.beta)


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
        omega = 1 - self.alpha - self.gamma / 2 - self.beta
        return _garch(z, omega, np.array([self.alpha]), self.gamma, self.beta)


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
        return _tgarch(z, omega, self.alpha_pos, self.alpha_neg, self.beta, omega / (1 - ea))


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
    """A random volatility model from the prior; all draws pass their check."""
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
        # beta <= 0.95 and alpha <= 0.2: E a^2 <= 0.95^2 + 0.95 * 0.4 * 0.8 + 0.04 = 1.25 is possible,
        # so shrink beta until E a^2 < 1 (with the largest E|z|, 0.8 for the normal) instead of redrawing.
        neg = rng.uniform(*pr["tgarch_alpha"])
        pos, beta = rng.uniform(0, neg), rng.uniform(*pr["tgarch_beta"])
        while TGARCH(pos, neg, beta)._moments(np.sqrt(2 / np.pi))[1] >= 0.99:
            beta *= 0.95
        return TGARCH(float(pos), float(neg), float(beta))
    if kind == "sv":
        return StochVol(float(rng.uniform(*pr["sv_phi"])), float(rng.uniform(*pr["sv_sigma"])))
    return Constant()


def pick(rng, table: dict):
    """A key of ``table`` with probability proportional to its value."""
    keys, w = zip(*table.items())
    return keys[int(np.searchsorted(np.cumsum(w), rng.random() * sum(w), side="right"))]


INNOVATIONS = ("normal", "t", "laplace")


def abs_moment(innovation: str, t_df: float) -> float:
    """E|z| of the unit-variance innovation."""
    if innovation == "t":
        v = t_df
        return float(2 * np.sqrt(v - 2) * np.exp(gammaln((v + 1) / 2) - gammaln(v / 2)) / (np.sqrt(np.pi) * (v - 1)))
    return 1 / np.sqrt(2) if innovation == "laplace" else np.sqrt(2 / np.pi)


def innovations(rng, innovation: str, t_df: float, n: int) -> np.ndarray:
    """n iid unit-variance innovations."""
    if innovation == "t":
        return rng.standard_t(t_df, n) * np.sqrt((t_df - 2) / t_df)
    if innovation == "laplace":
        return rng.laplace(0, 1 / np.sqrt(2), n)
    return rng.standard_normal(n)


def check_innovation(innovation: str, t_df: float) -> None:
    if innovation not in INNOVATIONS or (innovation == "t" and not t_df > 2):
        raise ValueError(f"innovation must be normal, laplace or t with df > 2, got {innovation}, {t_df}")


def shocks(rng, innovation: str, t_df: float, volatility, n: int) -> np.ndarray:
    """n unit-variance shocks e_t = s_t z_t; the innovations and the volatility model draw
    from separate streams, so step t's values don't depend on n."""
    z_rng, vol_rng = rng.spawn(2)
    z = innovations(z_rng, innovation, t_df, n)
    return volatility.scales(z, vol_rng, abs_moment(innovation, t_df)) * z


# Default ranges for sampling a volatility model (sample above): the usual empirical ones
# for financial returns (persistence alpha + beta ~ 0.8-0.99, alpha small), and for jumps
# (sample_jumps below). Generators that fit these (Classical) override them in their own prior.
DEFAULTS = {
    "volatility": {"constant": 1.0},
    "arch_order": 3, "arch_persistence": (0.1, 0.7),
    "garch_persistence": (0.8, 0.99), "garch_alpha_share": (0.05, 0.3),
    "gjr_alpha": (0.01, 0.1), "gjr_gamma": (0.02, 0.2),
    "tgarch_alpha": (0.02, 0.2), "tgarch_beta": (0.6, 0.95),
    "sv_phi": (0.8, 0.99), "sv_sigma": (0.1, 0.5),
    # Jumps, all by hand. Most series have none; the rest Poisson or Hawkes equally.
    # Poisson: rate LogU(0.001, 0.02) per step, one jump every 50 to 1000 steps.
    # Hawkes: baseline LogU(0.0005, 0.005) per step, branching ratio U(0.3, 0.9) (each jump
    # triggers 0.4 to 9 more on average, mean rate baseline / (1 - n)), excitement half-life
    # LogU(2, 50) steps.
    # Sizes: LogU(3, 10) shock sds (root mean square), Laplace or t (df U(3, 6)) magnitudes,
    # upward with probability U(0.25, 0.75): from mostly crashes to mostly spikes up.
    "jumps": {"none": 0.6, "poisson": 0.2, "hawkes": 0.2},
    "jump_rate": (0.001, 0.02),
    "hawkes_baseline": (0.0005, 0.005), "hawkes_branching": (0.3, 0.9), "hawkes_half_life": (2.0, 50.0),
    "jump_scale": (3.0, 10.0), "jump_up": (0.25, 0.75),
    "jump_sizes": {"laplace": 0.5, "t": 0.5}, "jump_t_df": (3.0, 6.0),
}

def unit_ar1(e: np.ndarray, phi: float) -> np.ndarray:
    """x_t = phi x_{t-1} + sqrt(1 - phi^2) e_t from x_0 = e_0: unit variance from the first step
    for unit-variance e, and causal, so a prefix of e gives a prefix of x."""
    c = np.sqrt(1 - phi * phi)
    return lfilter([c], [1, -phi], e, zi=[(1 - c) * e[0]])[0]


# Jumps: J_t = X_1 + ... + X_{N_t}, N_t jumps at step t, each of size X = scale * sign * |z|
# with z a unit-variance innovation (so E X^2 = scale^2) and sign + with probability up.
# Counts come one uniform per step from their own stream, sizes in order of the jumps from
# another, so step t's jumps don't depend on the series' length.


@njit(cache=True)
def _poisson(lam, u):
    """Inverse CDF of Poisson(lam) at u."""
    p = np.exp(-lam)
    k, cdf = 0, p
    while u > cdf and (k < lam or p > 1e-17):
        k += 1
        p *= lam / k
        cdf += p
    return k


@njit(cache=True)
def _poisson_counts(u, rate):
    out = np.empty(u.size, np.int64)
    for t in range(u.size):
        out[t] = _poisson(rate, u[t])
    return out


@njit(cache=True)
def _hawkes_counts(u, baseline, branching, decay):
    """N_t ~ Poisson(lam_t), lam_{t+1} = baseline + exp(-decay) (lam_t - baseline) + a N_t,
    a = branching (1 - exp(-decay)): each jump adds a to the intensity, decaying at rate decay,
    so it triggers branching more jumps on average. Starts at the stationary mean intensity."""
    delta = np.exp(-decay)
    a, lam = branching * (1 - delta), baseline / (1 - branching)
    out = np.empty(u.size, np.int64)
    for t in range(u.size):
        out[t] = _poisson(lam, u[t])
        lam = baseline + delta * (lam - baseline) + a * out[t]
    return out


@dataclass(frozen=True)
class _Sizes:
    """How big jumps are: scale * sign * |z|, z unit-variance (law normal, t or laplace)."""

    scale: float
    up: float
    law: str
    t_df: float

    def check(self):
        check_innovation(self.law, self.t_df)
        if not (self.scale >= 0 and 0 <= self.up <= 1):
            raise ValueError(f"{self}: need scale >= 0 and 0 <= up <= 1")

    def mean(self):
        return (2 * self.up - 1) * self.scale * abs_moment(self.law, self.t_df)

    def add(self, counts, rng):
        mag_rng, sign_rng = rng.spawn(2)
        k = int(counts.sum())
        x = self.scale * np.abs(innovations(mag_rng, self.law, self.t_df, k)) * np.where(sign_rng.random(k) < self.up, 1.0, -1.0)
        out = np.zeros(counts.size)
        np.add.at(out, np.repeat(np.arange(counts.size), counts), x)
        return out


@dataclass(frozen=True)
class NoJumps:
    """No jumps: J_t = 0."""

    def check(self):
        pass

    def moments(self):
        return 0.0, 0.0

    def __call__(self, n, rng):
        return np.zeros(n)


@dataclass(frozen=True)
class PoissonJumps:
    """Compound Poisson jumps: N_t ~ Poisson(rate) per step, independent over time. Each jump
    is scale * sign * |z|: z unit-variance (size_law normal, t or laplace), sign + with
    probability up, so its root mean square size is scale (in units of the shocks' sd)."""

    rate: float
    scale: float
    up: float = 0.5
    size_law: str = "laplace"
    t_df: float = 0.0

    def _sizes(self):
        return _Sizes(self.scale, self.up, self.size_law, self.t_df)

    def check(self):
        self._sizes().check()
        if not 0 <= self.rate <= 1:
            raise ValueError(f"{self}: need 0 <= rate <= 1 jumps per step")

    def moments(self):
        """Exact (mean, variance) of J_t; J is white noise."""
        return self.rate * self._sizes().mean(), self.rate * self.scale**2

    def __call__(self, n, rng):
        count_rng, size_rng = rng.spawn(2)
        return self._sizes().add(_poisson_counts(count_rng.random(n), self.rate), size_rng)


@dataclass(frozen=True)
class HawkesJumps:
    """Self-exciting (Hawkes 1971) jumps in discrete time: N_t ~ Poisson(lam_t) with
    lam_{t+1} = baseline + exp(-decay) (lam_t - baseline) + branching (1 - exp(-decay)) N_t.
    Each jump raises the intensity, which relaxes back with half-life log 2 / decay steps; each
    triggers ``branching`` further jumps on average (< 1: stationary, mean rate
    baseline / (1 - branching)). So jumps come in clusters. Sizes as in PoissonJumps."""

    baseline: float
    branching: float
    decay: float
    scale: float
    up: float = 0.5
    size_law: str = "laplace"
    t_df: float = 0.0

    def _sizes(self):
        return _Sizes(self.scale, self.up, self.size_law, self.t_df)

    def mean_rate(self):
        return self.baseline / (1 - self.branching)

    def check(self):
        self._sizes().check()
        if not (self.baseline >= 0 and 0 <= self.branching < 1 and self.decay > 0):
            raise ValueError(f"{self}: need baseline >= 0, 0 <= branching < 1 and decay > 0")
        if self.mean_rate() > 1:
            raise ValueError(f"{self}: need a mean rate baseline / (1 - branching) <= 1 jump per step")

    def count_variance(self):
        """Var N_t, as for a Poisson INGARCH(1, 1) (Ferland, Latour & Oraichi 2006)."""
        delta = np.exp(-self.decay)
        a = self.branching * (1 - delta)
        r = (a + delta) ** 2
        return self.mean_rate() * (1 - r + a * a) / (1 - r)

    def moments(self):
        """(mean, variance) of J_t. Exact; but with up != 1/2 the J_t are also correlated over
        time (through the counts), which this doesn't describe."""
        m = self._sizes().mean()
        return self.mean_rate() * m, self.mean_rate() * (self.scale**2 - m * m) + m * m * self.count_variance()

    def __call__(self, n, rng):
        count_rng, size_rng = rng.spawn(2)
        counts = _hawkes_counts(count_rng.random(n), self.baseline, self.branching, self.decay)
        return self._sizes().add(counts, size_rng)


JUMP_TYPES = (NoJumps, PoissonJumps, HawkesJumps)


def sample_jumps(rng, pr):
    """A random jump model from the prior; all draws pass their check."""
    kind = pick(rng, pr["jumps"])
    if kind == "none":
        return NoJumps()
    law = pick(rng, pr["jump_sizes"])
    t_df = float(rng.uniform(*pr["jump_t_df"])) if law == "t" else 0.0
    scale, up = _log_uniform(rng, pr["jump_scale"]), float(rng.uniform(*pr["jump_up"]))
    if kind == "poisson":
        return PoissonJumps(_log_uniform(rng, pr["jump_rate"]), scale, up, law, t_df)
    baseline, branching = _log_uniform(rng, pr["hawkes_baseline"]), float(rng.uniform(*pr["hawkes_branching"]))
    return HawkesJumps(baseline, branching, float(np.log(2) / _log_uniform(rng, pr["hawkes_half_life"])), scale, up, law, t_df)


def _log_uniform(rng, bounds) -> float:
    return float(np.exp(rng.uniform(*np.log(bounds))))
