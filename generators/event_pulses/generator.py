"""Events and pulses: a baseline plus trains of shaped pulses (shot noise).

    y_t = scale * (b_t + sum over trains of sum_k a_k h((t - tau_k) / w_k))

One formula covers spikes, plateaus, steps, sawtooth waves, heartbeat-like rhythms, bursts and
intermittent (sparse) demand. A series has one or two trains, and each train is three choices:

  - when events happen (``Timing``): evenly spaced with optional jitter and subdivisions (a
    metronome: ``subdivisions`` ticks per beat, the first always firing and the others with
    probability ``fill``), Poisson, self-exciting Hawkes (bursts), or a renewal process with
    gamma or Weibull gaps (Croston-style demand). Poisson and Hawkes are counted per step, as
    the shared jumps (shocks.py) are; the others give event times between steps.
  - the shape of each pulse (``Pulse``): a one-step spike, a box (plateau), a triangle, a fast
    rise with slow decay, a Gaussian bump, a ramp that resets at the next event (sawtooth), or a
    step (a box that never ends).
  - how big each pulse is (``Amplitude``): a size times a factor that is constant, independent
    log-normal, AR(1)-correlated over events, trending or cyclical in the event's time, with a
    random sign (+ with probability ``up``), so dips come free.

Two trains make layered rhythms, or spikes on top of steps. The baseline b is either absent
(intermittent demand, clicks) or a slow TSI series: a trend, up to two seasonal shapes and a
little noise (generators/tsi), drawn and simulated by TSI itself.

Everything is a function of the step, never of the series' length: events are drawn in time
order from streams of the series' key, starting before t = 0 far enough that pulses already
under way at t = 0 are there, so a short series is exactly the start of a longer one.

The model is simulated for many series at once (table.py); ``simulate`` runs a table of one row.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import rand, shocks
from ..base import Generator
from ..tsi import TSI
from ..tsi.generator import PRIOR as TSI_PRIOR
from ..tsi.generator import TSIModel
from . import table as T

TIMINGS = ("periodic", "poisson", "hawkes", "renewal")
SHAPES = ("spike", "box", "triangle", "decay", "bump", "sawtooth", "step")
AMPLITUDES = ("constant", "iid", "ar", "trend", "cycle")
GAP_LAWS = ("gamma", "weibull")


@dataclass(frozen=True)
class Timing:
    """When a train's events happen. ``mean_gap`` is the mean number of steps between events,
    whatever the kind; the other fields belong to one kind each (0 elsewhere).

    periodic: beats every ``period`` steps from ``phase``, each split into ``subdivisions`` ticks;
      the first tick of a beat always fires, the others with probability ``fill``; each tick is
      moved by N(0, jitter^2) tick lengths. mean_gap = period / (1 + (subdivisions - 1) fill).
    poisson: Poisson(1 / mean_gap) events per step.
    hawkes: Poisson(lam_t) events per step, each raising lam by branching (1 - exp(-decay)),
      which relaxes back with half-life ``half_life`` steps (as shocks.HawkesJumps); the
      baseline is set so that the mean rate is 1 / mean_gap.
    renewal: independent gaps of mean ``mean_gap``, gamma or Weibull (``gap_law``) with shape
      ``gap_shape`` (< 1: bursty and lumpy; > 1: more regular than Poisson)."""

    kind: str
    mean_gap: float
    subdivisions: int = 1
    fill: float = 0.0
    jitter: float = 0.0
    phase: float = 0.0
    branching: float = 0.0
    half_life: float = 0.0
    gap_law: str = "gamma"
    gap_shape: float = 1.0

    @property
    def period(self) -> float:
        return self.mean_gap * (1 + (self.subdivisions - 1) * self.fill)

    def check(self):
        if self.kind not in TIMINGS or self.gap_law not in GAP_LAWS or not self.mean_gap >= 1:
            raise ValueError(f"{self}: need a known kind and gap law, and mean_gap >= 1 step")
        if not (self.subdivisions >= 1 and 0 <= self.fill <= 1 and self.jitter >= 0 and self.gap_shape > 0):
            raise ValueError(f"{self}: need subdivisions >= 1, 0 <= fill <= 1, jitter >= 0 and gap_shape > 0")
        if self.kind == "hawkes" and not (0 <= self.branching < 1 and self.half_life > 0):
            raise ValueError(f"{self}: need 0 <= branching < 1 and half_life > 0")


@dataclass(frozen=True)
class Pulse:
    """The shape h of each pulse, on u = (t - tau) / w with w = width * U(1 - width_spread,
    1 + width_spread) per pulse:

    spike: 1 at the first step at or after tau (a box of width 1).
    box: 1 for 0 <= u < 1.            triangle: 1 - |2u - 1| for 0 <= u < 1.
    decay: exp(-u) - exp(-u / attack), scaled to peak at 1: a rise over about ``attack`` widths,
      then an exponential decay with time constant w (cut where it is below 1e-6).
    bump: exp(-u^2 / 2), centred on tau (cut at 4 widths).
    sawtooth: u for 0 <= u < 1, with w the gap to the next event: a ramp that resets there.
    step: 1 for u >= 0, forever; a staircase that starts at 0 at t = 0."""

    kind: str
    width: float = 1.0
    width_spread: float = 0.0
    attack: float = 0.0

    def check(self):
        if self.kind not in SHAPES or not (self.width > 0 and 0 <= self.width_spread < 1):
            raise ValueError(f"{self}: need a known shape, width > 0 and 0 <= width_spread < 1")
        if self.kind == "decay" and not 0 < self.attack < 1:
            raise ValueError(f"{self}: need 0 < attack < 1")


@dataclass(frozen=True)
class Amplitude:
    """a_k = size * sign_k * f_k, sign + with probability ``up``. The factor f_k:

    constant: 1.
    iid: exp(spread z_k - spread^2 / 2), z_k iid N(0, 1): log-normal with mean 1.
    ar: the same with z_k a unit-variance AR(1) over events, coefficient ``ar``.
    trend: exp(spread tanh(tau_k / period)): grows (spread > 0) or shrinks by up to e^|spread|
      over about ``period`` steps, then levels off, so it stays bounded however long the series.
    cycle: exp(spread sin(2 pi tau_k / period + phase))."""

    size: float
    up: float = 1.0
    kind: str = "constant"
    spread: float = 0.0
    ar: float = 0.0
    period: float = 0.0
    phase: float = 0.0

    def check(self):
        if self.kind not in AMPLITUDES or not (self.size > 0 and 0 <= self.up <= 1 and abs(self.ar) < 1):
            raise ValueError(f"{self}: need a known kind, size > 0, 0 <= up <= 1 and |ar| < 1")
        if self.kind in ("trend", "cycle") and not self.period > 0:
            raise ValueError(f"{self}: need period > 0")


@dataclass(frozen=True)
class Train:
    timing: Timing
    pulse: Pulse
    amplitude: Amplitude

    def check(self):
        self.timing.check()
        self.pulse.check()
        self.amplitude.check()


@dataclass(frozen=True)
class EventPulsesModel:
    """One or two trains on a baseline (None: zero), all times ``scale``."""

    trains: tuple[Train, ...]
    baseline: TSIModel | None = None
    scale: float = 1.0

    def check(self):
        if not (1 <= len(self.trains) <= T.MAX_TRAINS and self.scale > 0):
            raise ValueError(f"need 1 to {T.MAX_TRAINS} trains and scale > 0")
        for train in self.trains:
            train.check()
        if self.baseline is not None:
            self.baseline.check()

    def __repr__(self):
        def one(tr):
            when = f"{tr.timing.kind} {tr.timing.mean_gap:.3g}"
            return f"{tr.pulse.kind} @ {when}, {tr.amplitude.kind}{'' if tr.amplitude.up == 1 else f' up {tr.amplitude.up:.2f}'}"
        base = "none" if self.baseline is None else repr(self.baseline)[4:-1].split(";")[0]
        return f"EventPulses({' + '.join(one(t) for t in self.trains)}; base {base})"


PRIOR = {
    # All by hand, not fitted.
    # Trains: one (70%) or two (30%).
    "trains": {1: 0.7, 2: 0.3},
    # Timing: mean gap LogU(2, 500) steps between events, whatever the kind.
    # Periodic: 1-4 ticks per beat, the extra ticks firing with probability U(0, 1); half the
    # rhythms exact, the rest with each tick moved by N(0, U(0.01, 0.15)^2) tick lengths.
    # Hawkes: branching U(0.3, 0.9), excitement half-life LogU(2, 50) steps (the shared jump defaults).
    # Renewal: gamma or Weibull gaps with shape LogU(0.3, 4).
    "timings": {"periodic": 0.3, "poisson": 0.25, "hawkes": 0.2, "renewal": 0.25},
    "mean_gap": (2.0, 500.0),
    "subdivisions": {1: 0.5, 2: 0.2, 3: 0.1, 4: 0.2}, "jitter_prob": 0.5, "jitter": (0.01, 0.15),
    "hawkes_branching": shocks.DEFAULTS["hawkes_branching"], "hawkes_half_life": shocks.DEFAULTS["hawkes_half_life"],
    "gap_laws": {"gamma": 0.5, "weibull": 0.5}, "gap_shape": (0.3, 4.0),
    # Shapes. Widths are a fraction LogU(0.05, 1) of the mean gap (at least one step), so pulses
    # overlap little on average, each moved by U(-s, s) with s ~ U(0, 0.5). The decay's rise
    # takes LogU(0.02, 0.5) of its decay time.
    "shapes": {"spike": 0.25, "box": 0.1, "triangle": 0.1, "decay": 0.2, "bump": 0.15, "sawtooth": 0.1, "step": 0.1},
    "width": (0.05, 1.0), "width_spread": (0.0, 0.5), "attack": (0.02, 0.5),
    # Steps are level shifts: rarer (mean gap LogU(50, 2000)) and up or down (P(up) ~ U(0.2, 0.8)),
    # so they wander rather than climb like a trend.
    "step_gap": (50.0, 2000.0), "step_up": (0.2, 0.8),
    # Amplitudes: size LogU(0.5, 5) (the baseline's noise sd is at most 0.5). Signs all up 60%,
    # all down 15%, mixed with P(up) ~ U(0, 1) 25%. Factors: log-normal spread U(0.1, 1) (iid
    # and AR), AR coefficient U(0.5, 0.99); trend by up to e^U(-2, 2) over LogU(500, 20000)
    # steps; cycle swing U(0.2, 1) over LogU(4, 64) mean gaps.
    "size": (0.5, 5.0), "signs": {"up": 0.6, "down": 0.15, "mixed": 0.25},
    "amplitudes": {"constant": 0.35, "iid": 0.25, "ar": 0.15, "trend": 0.1, "cycle": 0.15},
    "spread": (0.1, 1.0), "ar": (0.5, 0.99), "trend_swing": (-2.0, 2.0), "trend_horizon": (500.0, 20000.0),
    "cycle_swing": (0.2, 1.0), "cycle_gaps": (4.0, 64.0),
    # Baseline: none 40%, else a slow TSI series (tsi_prior below). Overall scale LogU(0.1, 100).
    "baseline_prob": 0.6, "scale": (0.1, 100.0),
}

# The baseline's TSI prior: TSI's own, made slow and quiet next to the pulses: additive only,
# level U(-5, 5), trends 40% flat with knots every 64 to 1024 steps (1024 / LogU(1, 16)), moving
# LogU(0.5, 4) over their time scale, 0-2 smooth seasonal
# shapes (up to 4 harmonics) of amplitude LogU(0.1, 1), noise sd LogU(0.02, 0.5) with no jumps or
# clustered volatility.
TSI_BASELINE = {
    **TSI_PRIOR,
    "trends": {"flat": 0.4, "spline": 0.3, "rbf": 0.3}, "gap_rate": (1.0, 16.0), "movement": (0.5, 4.0),
    "seasonals": (0, 2), "amplitude": (0.1, 1.0), "max_harmonics": 4,
    "noise_sd": (0.02, 0.5), "volatility": {"constant": 1.0}, "jumps": {"none": 1.0}, "ar_prob": 0.3,
    "multiplicative_prob": 0.0, "level": (-5.0, 5.0), "scale": (1.0, 1.0),
}


class EventPulses(Generator):
    """A baseline plus one or two trains of shaped pulses. Params are an ``EventPulsesModel``."""

    name = "event_pulses"
    param_types = {**TSI.param_types,
                   **{c.__name__: c for c in (EventPulsesModel, Train, Timing, Pulse, Amplitude)}}

    def __init__(self, prior: dict | None = None, baseline_prior: dict | None = None):
        self.prior = {**PRIOR, **(prior or {})}
        self.baseline = TSI({**TSI_BASELINE, **(baseline_prior or {})})

    def sample_params(self, rng: np.random.Generator) -> EventPulsesModel:
        """A table of one row: one sampler for both."""
        return self.sample_table(1, rng).row(0)

    def simulate(self, params: EventPulsesModel, length: int, rng: np.random.Generator) -> np.ndarray:
        params.check()
        return self.simulate_table(T.EventPulsesTable.from_rows([params]), [length], [rand.key(rng)])

    def reference(self, params: EventPulsesModel, length: int):
        """The baseline's level and spread plus the pulses' mean and variance per step, by
        Campbell's theorem (exact for Poisson times and independent amplitudes; close otherwise).
        Steps add up, so their part grows with t."""
        return self.reference_table(T.EventPulsesTable.from_rows([params]), [length])

    # Batches (table.py)
    def sample_table(self, n: int, rng: np.random.Generator) -> T.EventPulsesTable:
        return T.sample(n, rng, self.prior, self.baseline)

    def simulate_table(self, table, lengths, keys) -> np.ndarray:
        return T.simulate(_table(table), lengths, keys, self.baseline, with_reference=False)[0]

    def reference_table(self, table, lengths):
        return T.reference(_table(table), lengths, self.baseline)

    def simulate_with_reference(self, table, lengths, keys):
        return T.simulate(_table(table), lengths, keys, self.baseline)


def _table(table) -> T.EventPulsesTable:
    return table if isinstance(table, T.EventPulsesTable) else T.EventPulsesTable.from_rows(table.rows())
