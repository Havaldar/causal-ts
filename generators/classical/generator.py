"""Classical series: stochastic dynamics around a mixture autoregressive noise model.

One latent level that can revert, wander or switch regimes, observed through a map:

    x_t = x_{t-1} + kappa_r (target_t - x_{t-1}) + v_t + scale s_r eps_t
    target_t = level + scale (offset_r + T(t) + S(t))
    y_t = g((x_t - level) / scale + noise)

  - reversion kappa per regime: 1 is no memory (x is the target plus noise, today's stationary
    series), small is an Ornstein-Uhlenbeck level, 0 a random walk; regimes switch kappa, the
    noise scale s and the target offset, by a two- or three-state chain with the categorical
    generator's dwell laws;
  - the target moves with TSI's trend and seasonal shapes; a slope v_t that wanders (optionally
    damped) gives local linear trends, as ETS with a trend or ARIMA with d = 2;
  - the driving noise eps_t is the mixture autoregressive model below in its own units, or
    fractional noise (ARFIMA(0, d, 0), the discrete fractional Gaussian noise: long memory, and
    fractional Brownian motion once it is walked);
  - g is the identity, exp (geometric Brownian motion and its kin: positive prices), logistic
    (bounded shares) or softplus (positive rates).

The noise model is a mixture autoregressive (MAR) model, after Wong & Li (2000) and Nixtla
SynForecast's MARGenerator, with volatility models and jumps in its shocks. A switching core,
filtered by one shared linear filter (ar.py):

    u_t = c_k + sum_i phi_{k,i} u_{t-i} + sigma_k e_t,      e_t = s_t z_t + J_t
    A(B) (1 - Phi B^s) y_t = u_t

  - which regime k is active comes from a mixing scheme (mixing.py): an independent draw each
    step, contiguous segments with their own mix, or a softmax of the recent standardised y;
  - the shocks have a volatility model (shocks.py): constant, ARCH, GARCH, GJR, TGARCH or
    stochastic volatility, each with unit stationary variance, driven by normal, Student t
    or Laplace z_t;
  - jumps J_t (shocks.py) come from a Poisson or a self-exciting Hawkes process, with
    heavy-tailed sizes in units of the shocks' sd; a jump enters the core like a shock, so it
    is a spike that dies away through the AR filter, not a lasting shift in level (until the
    dynamics walk it: then it is a jump diffusion's lasting jump);
  - stability is guaranteed by construction for every scheme: each core equation has
    sum |phi| < 1 and the shared filter is stationary (see ar.py for why that suffices).

With kappa = 1, one regime, a fixed target and the identity map, y is the noise model's own series
(``STATIONARY`` gives that prior: the fitted econometric model as it was). A ``ClassicalModel`` on
its own is simulated that way too.

Nothing depends on the series length: the noise model starts at its mean and runs a burn-in set by
the model; the level starts as though it had run ``start_age`` steps from its target. Every part
draws from its own stream in time order, so for a given seed the series of length n is exactly
the first n points of any longer one.
Values are not standardised per series, since that would tie every point's scale to the length.
The step loops are compiled with numba, for one series or a whole batch (table.py, dynamics.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .. import rand, shocks
from ..base import Generator
from ..categorical.generator import PRIOR as CATEGORICAL_PRIOR
from ..categorical.generator import Dwell
from ..shocks import abs_moment, check_innovation
from ..tsi.components import Flat, Fourier, RBFSpline, Spline
from ..tsi.generator import PRIOR as TSI_PRIOR
from . import dynamics as D
from . import mixing as mx
from . import table as T
from .ar import Component, is_stationary_ar, moments, pacf_to_ar, stack

PRIOR = {
    # Fitted values come from generators/classical/fit_econ.py: a search minimising the distance
    # between synthetic and real feature distributions on ~970 stationary economic and financial
    # series (FRED-MD/QD transformed per McCracken & Ng, M4 Finance/Macro log-differences, FRED
    # daily returns; evaluation/econ.py), then rounded by hand: probabilities to round shares,
    # keeping two decimals only where rounding further cost fit (shared AR and seasonality,
    # where 0.05 or 0.1 scored 0.08-0.09). Held-out loss 0.069 (raw fit 0.067, the previous
    # hand-set prior 0.57). "fit:" marks a fitted number, "by hand:" a chosen one.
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
    # other ranges are the shared defaults (shocks.DEFAULTS), the usual empirical ones.
    **shocks.DEFAULTS,
    "volatility": {"constant": 0.0, "arch": 0.2, "garch": 0.2, "gjr": 0.2, "tgarch": 0.2, "sv": 0.2},
    "garch_persistence": (0.97, 0.99), "sv_phi": (0.97, 0.99),
    # Jumps: the shared defaults (shocks.DEFAULTS), by hand and not fitted: 60% none, 20%
    # Poisson, 20% Hawkes.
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
    # The dynamics around the noise model, all by hand (not fitted). Every scale below is in the
    # noise model's own sds, and every step count in steps.
    # Driving noise: 80% the noise model above, 20% fractional noise with Hurst exponent
    # U(0.2, 0.95) (anti-persistent to strong long memory), its memory kept for 8192 lags.
    "noises": {"classical": 0.8, "fractional": 0.2}, "hurst": (0.2, 0.95), "fractional_memory": 8192,
    # Drift per regime: 40% stationary (kappa = 1, no memory: the target plus noise), 35%
    # reverting with kappa LogU(1e-4, 0.5) (half-lives of about 1 to 7000 steps), 25% a random
    # walk (kappa = 0).
    "drifts": {"stationary": 0.4, "reverting": 0.35, "walk": 0.25}, "reversion": (1e-4, 0.5),
    # Regimes: one 60%, two 30%, three 10%. With two or more, each has a noise scale exp(N(0, 0.5))
    # and a target offset N(0, 2); dwell laws as the categorical generator's, mean dwell
    # LogU(50, 2000) steps per regime.
    "regimes": {1: 0.6, 2: 0.3, 3: 0.1}, "regime_scale_sd": 0.5, "regime_offset_sd": 2.0,
    "dwell_laws": CATEGORICAL_PRIOR["dwell_laws"], "weibull_shape": CATEGORICAL_PRIOR["weibull_shape"],
    "lomax_shape": CATEGORICAL_PRIOR["lomax_shape"], "regime_dwell": (50.0, 2000.0),
    # The target's moving part: TSI's trend shapes (but 60% flat) and 0, 1 or 2 seasonal shapes
    # with probabilities 0.6, 0.3, 0.1, with TSI's periods, harmonics and amplitudes.
    "trends": {"flat": 0.6, "spline": 0.2, "rbf": 0.2}, "seasons": (0.6, 0.3, 0.1),
    **{k: TSI_PRIOR[k] for k in ("gap_horizon", "gap_rate", "gap_spread", "movement", "slope_scale", "rbf_width",
                                 "periods", "period_jitter", "max_harmonics", "harmonic_decay", "amplitude")},
    # A wandering slope in 15% of series, sd LogU(1e-5, 1e-3) per step (over 8192 steps an
    # undamped one moves the level about 4 to 400 sds); half of them damped, half-life
    # LogU(100, 10^5) steps.
    "slope_prob": 0.15, "slope_sd": (1e-5, 1e-3), "damped_prob": 0.5, "slope_half_life": (100.0, 1e5),
    # The level starts as though it had run 200 steps from its target (a random walk is about
    # 14 sds away from it at the start).
    "start_age": 200,
    # Observation: identity 55%, exp 25%, logistic 10%, softplus 10%. The maps' steepness comes
    # from the span, the sd the level reaches 1000 steps from a fixed start: exp moves the log
    # level by LogU(0.05, 1) per span (5% to 170%), around a size LogU(0.1, 1000); logistic and
    # softplus bend over LogU(0.5, 4) spans, centred U(-1, 1) spans from the level. 30% of series
    # get observation noise, sd LogU(0.05, 1).
    "maps": {"identity": 0.55, "exp": 0.25, "logistic": 0.1, "softplus": 0.1}, "span_horizon": 1000,
    "exp_spread": (0.05, 1.0), "steepness": (0.5, 4.0), "size": (0.1, 1000.0),
    "observation_noise_prob": 0.3, "observation_noise": (0.05, 1.0),
}

# The noise model alone: one stationary regime, a fixed target, the identity map. Classical with
# this prior draws the same models and series as the fitted econometric model did on its own.
STATIONARY = {"noises": {"classical": 1.0}, "drifts": {"stationary": 1.0}, "regimes": {1: 1.0},
              "trends": {"flat": 1.0}, "seasons": (1.0,), "slope_prob": 0.0, "maps": {"identity": 1.0},
              "observation_noise_prob": 0.0}


@dataclass(frozen=True)
class ClassicalModel:
    """Switching core equations, how the active one is chosen, the shocks' volatility, and the
    shared filter A(B)(1 - seasonal_coef B^seasonal_period) applied to the core's output."""

    components: tuple[Component, ...]
    mixing: mx.Independent | mx.Segments | mx.Softmax = field(default_factory=mx.Independent)
    volatility: shocks.Constant | shocks.ARCH | shocks.GARCH | shocks.GJR | shocks.TGARCH | shocks.StochVol = field(
        default_factory=shocks.Constant)
    innovation: str = "normal"  # normal, t or laplace, each with unit variance
    t_df: float = 0.0           # degrees of freedom when innovation == "t"
    shared_ar: tuple[float, ...] = ()
    seasonal_period: int = 0
    seasonal_coef: float = 0.0
    jumps: shocks.NoJumps | shocks.PoissonJumps | shocks.HawkesJumps = field(default_factory=shocks.NoJumps)

    def shock_moments(self) -> tuple[float, float]:
        """(mean, variance) of the shocks e_t = s_t z_t + J_t."""
        jump_mean, jump_var = self.jumps.moments()
        return jump_mean, 1.0 + jump_var

    def moments(self) -> tuple[float, float]:
        """Exact (mean, variance) of y with independent regime draws (ar.moments). Shocks with a
        mean m and variance v act as intercepts c_k + sigma_k m and noise scales sigma_k sqrt(v);
        this is exact for jumps that are white noise (Poisson, or Hawkes with up = 1/2)."""
        m, v = self.shock_moments()
        comps = tuple(Component(c.weight, c.intercept + c.noise_scale * m, c.noise_scale * np.sqrt(v), c.ar)
                      for c in self.components)
        return moments(comps, self.shared_ar, self.seasonal_period, self.seasonal_coef)

    def __repr__(self):
        core = ", ".join(f"{c.weight:.2f}:AR({len(c.ar)})" for c in self.components)
        shared = (f" | AR({len(self.shared_ar)})" if self.shared_ar else "") + (f" S{self.seasonal_period}" if self.seasonal_period else "")
        jumps = "" if isinstance(self.jumps, shocks.NoJumps) else f", {type(self.jumps).__name__[:-5]} jumps"
        return f"Classical({core}{shared}; {type(self.mixing).__name__}, {type(self.volatility).__name__}, {self.innovation}{jumps})"


@lru_cache(maxsize=4096)  # models are hashable; generate() checks the same model when drawing and simulating
def check(model: ClassicalModel) -> None:
    """Raise ValueError unless the model satisfies the conditions that make it stable (ar.py)."""
    check_innovation(model.innovation, model.t_df)
    model.volatility.check(abs_moment(model.innovation, model.t_df))
    model.jumps.check()
    for c in model.components:
        if c.weight <= 0 or c.noise_scale < 0 or sum(abs(a) for a in c.ar) >= 1:
            raise ValueError(f"{c}: need weight > 0, noise_scale >= 0 and sum |ar| < 1")
    if not is_stationary_ar(model.shared_ar) or not abs(model.seasonal_coef) < 1 or model.seasonal_period < 0:
        raise ValueError(f"{model}: shared AR must be stationary, |seasonal_coef| < 1, seasonal_period >= 0")
    if isinstance(model.mixing, mx.Softmax) and np.shape(model.mixing.coefs)[0] != len(model.components):
        raise ValueError("Softmax.coefs needs one row per component")


@dataclass(frozen=True)
class Fractional:
    """Fractional noise of unit variance, ARFIMA(0, H - 1/2, 0); Hurst exponent in (0, 1) (0.5 is
    white noise, above it long memory, below it anti-persistence)."""

    hurst: float


@dataclass(frozen=True)
class Regime:
    """How the level moves while this regime lasts: it closes ``reversion`` (kappa, in [0, 1]) of
    the gap to its target each step (1: none of the past carries over; 0: a random walk), with
    the noise times ``scale``, toward a target shifted by ``offset`` noise sds."""

    reversion: float = 1.0
    scale: float = 1.0
    offset: float = 0.0


@dataclass(frozen=True)
class Slope:
    """A slope added to the level each step, v_t = (1 - damping) v_{t-1} + sd eta_t (in noise sds)."""

    sd: float = 0.0
    damping: float = 0.0


@dataclass(frozen=True)
class Observation:
    """y = g(z), z = (x - level) / scale + N(0, noise^2): identity (level + scale z), exp
    (size exp(gain z)), logistic (1 / (1 + exp(-gain (z - centre)))) or softplus
    (size log(1 + exp(gain (z - centre))))."""

    map: str = "identity"
    gain: float = 1.0
    centre: float = 0.0
    size: float = 1.0
    noise: float = 0.0


@dataclass(frozen=True)
class Dynamics:
    """A Classical model: the driving noise, its units (``level`` and ``scale``: the noise
    model's own mean and sd), the regimes and how long each lasts (``dwell``, None for one
    regime), the target's trend and seasonal shapes, the slope and the observation map."""

    noise: ClassicalModel | Fractional
    level: float
    scale: float
    regimes: tuple[Regime, ...] = (Regime(),)
    dwell: Dwell | None = None
    trend: Flat | Spline | RBFSpline = field(default_factory=Flat)
    seasonals: tuple[Fourier, ...] = ()
    slope: Slope = field(default_factory=Slope)
    observation: Observation = field(default_factory=Observation)

    @classmethod
    def of(cls, noise: ClassicalModel) -> "Dynamics":
        """The noise model's own series: one stationary regime, a fixed target, the identity map."""
        check(noise)
        mean, var = noise.moments()
        return cls(noise, float(mean), float(np.sqrt(var)))

    def __repr__(self):
        noise = f"fGn(H={self.noise.hurst:.2f})" if isinstance(self.noise, Fractional) else repr(self.noise)
        kappa = "/".join(f"{r.reversion:.2g}" for r in self.regimes)
        extras = [type(self.trend).__name__] if not isinstance(self.trend, Flat) else []
        extras += [f"{len(self.seasonals)} seasonal"] if self.seasonals else []
        extras += ["slope"] if self.slope.sd else []
        return f"Dynamics(kappa {kappa}, {self.observation.map}{''.join(', ' + e for e in extras)}; {noise})"


# What a fractional row's noise-model columns hold in a table (never simulated).
PLACEHOLDER = ClassicalModel((Component(1.0, 0.0, 1.0),))


def is_valid(model) -> bool:
    try:
        check_dynamics(model) if isinstance(model, Dynamics) else check(model)
        return True
    except ValueError:
        return False


@lru_cache(maxsize=4096)
def check_dynamics(model: Dynamics) -> None:
    """Raise ValueError unless every part of the model is well defined."""
    if isinstance(model.noise, Fractional):
        if not 0 < model.noise.hurst < 1:
            raise ValueError(f"{model.noise}: need 0 < hurst < 1")
    else:
        check(model.noise)
    k = len(model.regimes)
    if not model.scale > 0 or not np.isfinite(model.level) or not 1 <= k:
        raise ValueError(f"{model}: need scale > 0, a finite level and at least one regime")
    for r in model.regimes:
        if not 0 <= r.reversion <= 1 or not r.scale > 0:
            raise ValueError(f"{r}: need 0 <= reversion <= 1 and scale > 0")
    if k > 1:
        if model.dwell is None:
            raise ValueError("several regimes need a dwell")
        model.dwell.check(k)
    model.trend.check()
    for f in model.seasonals:
        f.check()
    o = model.observation
    if not model.slope.sd >= 0 or not 0 <= model.slope.damping <= 1:
        raise ValueError(f"{model.slope}: need sd >= 0 and 0 <= damping <= 1")
    if o.map not in D.MAPS or not o.gain > 0 or not o.size > 0 or not o.noise >= 0:
        raise ValueError(f"{o}: need a map in {D.MAPS}, gain > 0, size > 0 and noise >= 0")


class Classical(Generator):
    """A random stochastic-dynamics model per series. Params are ``Dynamics``; a bare
    ``ClassicalModel`` is accepted too and simulated as the noise model's own series."""

    name = "classical"
    param_types = {c.__name__: c for c in (Dynamics, Regime, Slope, Observation, Fractional, Dwell, Flat, Spline,
                                           RBFSpline, Fourier, ClassicalModel, Component, *mx.TYPES, *shocks.TYPES,
                                           *shocks.JUMP_TYPES)}

    def __init__(self, prior: dict | None = None):
        self.prior = {**PRIOR, **(prior or {})}

    def sample_params(self, rng: np.random.Generator) -> Dynamics:
        """The noise model first (as it was always drawn), then the dynamics around it."""
        core = T.ClassicalTable.from_rows([self.sample_noise(rng)])
        return D.sample_dynamics(core, rng, self.prior).row(0)

    def sample_noise(self, rng: np.random.Generator) -> ClassicalModel:
        pr = self.prior
        k = int(rng.integers(1, pr["max_components"] + 1))
        components = tuple(self._component(rng, float(w)) for w in rng.dirichlet(np.full(k, pr["weights_concentration"])))
        shared = ()
        if rng.random() < pr["shared_ar_prob"]:
            pacf = rng.uniform(-pr["pacf_max"], pr["pacf_max"], rng.integers(1, pr["max_shared_order"] + 1))
            shared = tuple(float(a) for a in pacf_to_ar(pacf))
        period, phi_s = 0, 0.0
        if rng.random() < pr["seasonal_prob"]:
            period, phi_s = int(shocks.pick(rng, pr["calendar_periods"])), float(rng.uniform(*pr["seasonal_coef"]))
        innovation = shocks.pick(rng, pr["innovations"])
        mixing, volatility = mx.sample(rng, pr, k), shocks.sample(rng, pr)
        t_df = float(rng.uniform(*pr["t_df"])) if innovation == "t" else 0.0
        jumps = shocks.sample_jumps(rng, pr)  # drawn last, so the rest is what it was before jumps existed
        return ClassicalModel(components, mixing, volatility, innovation, t_df, shared, period, phi_s, jumps)

    def _component(self, rng: np.random.Generator, weight: float) -> Component:
        """Core coefficients: a random direction scaled to sum |phi| = rho ~ U(core_persistence)."""
        pr = self.prior
        size = rng.integers(1, pr["max_core_order"] + 1)
        direction = rng.uniform(0, 1, size) * np.where(rng.random(size) < pr["core_positive"], 1, -1)
        ar = rng.uniform(*pr["core_persistence"]) * direction / np.abs(direction).sum()
        return Component(weight, float(rng.normal(0, pr["intercept_scale"])),
                         float(np.exp(rng.uniform(*np.log(pr["noise_scale"])))), tuple(float(a) for a in ar))

    def reference(self, params, length: int):
        """Level and spread per step: the latent's mean and sd under white noise and the
        time-averaged regime (exact for one regime and white noise), through the map."""
        return D.reference(self._table([params]), [length], self.prior)

    def simulate(self, params, length: int, rng: np.random.Generator) -> np.ndarray:
        """A batch of one (dynamics.py has the step loop)."""
        return D.simulate(self._table([params]), [length], [rand.key(rng)], self.prior)

    def _table(self, models) -> D.DynamicsTable:
        models = [m if isinstance(m, Dynamics) else Dynamics.of(m) for m in models]
        for m in models:
            check_dynamics(m)
        return D.DynamicsTable.from_rows(models)

    # Batches: the same model, many rows at once (dynamics.py).
    def sample_table(self, n: int, rng: np.random.Generator) -> D.DynamicsTable:
        return D.sample(n, rng, self.prior)

    def simulate_table(self, table, lengths, keys) -> np.ndarray:
        if not isinstance(table, D.DynamicsTable):
            table = self._table(table.rows())
        return D.simulate(table, lengths, keys, self.prior)

    def reference_table(self, table, lengths):
        if not isinstance(table, D.DynamicsTable):
            table = self._table(table.rows())
        return D.reference(table, lengths, self.prior)
