"""Attractors: series read off classic nonlinear dynamical systems with random settings, after
the system libraries of Gilpin's dysts (2021) and Panda (Lai et al. 2025).

Fifteen low-dimensional systems (systems.py) make shapes that Gaussian processes, autoregressions
and Fourier sums don't: chaos (Lorenz, Rossler, Chua, Thomas, Halvorsen, Lorenz-96), relaxation
cycles, spikes and bursts (Van der Pol, FitzHugh-Nagumo, Hindmarsh-Rose, Brusselator), a driven
spring (Duffing), populations and epidemics (Lotka-Volterra, four competing species, seasonal
SEIR) and delayed feedback (Mackey-Glass). A model is:

  - a system and its coefficients: the textbook values jittered (log-normal, per coefficient);
  - where it settled: the draw is run past its transient without noise, and kept only if it
    stays bounded and keeps moving (chaos, cycles and quasi-cycles; fixed points, which are
    constant once settled, and escapes are redrawn). Its series starts where that run ended, so
    it starts on the attractor, and the run's readout mean and sd are the model's reference;
  - a readout: one observed coordinate as it is, or random weights on all of them (each
    coordinate divided by its sd first);
  - a sample step dt in the system's time, so a cycle (the mean time between upward crossings
    of the readout's level) spans 10 to 2000 samples, and measurement noise in readout sds;
  - optionally a forcing: another generator's series (TSI by default), standardised by its own
    reference, added to one coordinate's rate (Panda's skew-product idea), which gives driven and
    coupled behaviour.

Nothing depends on the length: the state is stepped in time order from the settled start and
the noise comes from the row's own stream, so a series of length n is the first n values of any
longer one. Many series run at once in compiled loops (table.py); ``simulate`` runs a table of one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import rand
from ..base import Generator
from . import systems as S
from . import table as T

PRIOR = {
    # All by hand, not fitted to data.
    # Each system equally likely.
    "systems": {name: 1.0 for name in S.NAMES},
    # Coefficients: c = usual * exp(spread * U(0, jitter) * N(0, 1)), so some draws stay near the
    # textbook settings and some go as far as each system's spread (systems.py). A draw that
    # doesn't settle is redrawn, up to `tries` times; the last try is the textbook setting.
    "jitter": 1.0, "tries": 12,
    # Readout: half one coordinate as it is, half normal weights on all of them.
    "mixed_readout": 0.5,
    # Sample step: a cycle spans LogU(10, 2000) samples (Mackey-Glass is rounded to its grid).
    "points_per_cycle": (10.0, 2000.0),
    # Measurement noise: sd LogU(0.001, 0.2) times the readout's sd.
    "noise": (0.001, 0.2),
    # Forcing: 20% of series; the driven coordinate's rate moves by strength * its sd per
    # period for each unit (sd) of forcing, strength LogU(0.1, 5): from a slight wobble to a
    # cycle that follows the drive (examples/attractors_forcing.png).
    "forcing_prob": 0.2, "forcing_strength": (0.1, 5.0),
}


@dataclass(frozen=True)
class Settled:
    """What the system did when run without noise or forcing past its transient: the state it
    ended in (where the series starts), its readout's mean and sd (the reference), the mean time
    between upward crossings of that mean, and the largest |coordinate| it reached."""

    start: tuple[float, ...]
    level: float
    scale: float
    period: float
    bound: float


@dataclass(frozen=True)
class Forcing:
    """Another generator's series, standardised, pushing coordinate ``equation``'s rate by
    ``gain`` per unit."""

    equation: int
    gain: float
    model: object  # the forcing generator's params


@dataclass(frozen=True)
class AttractorModel:
    """A system (a name in systems.NAMES) with its coefficients, read out every ``dt`` of its time
    as readout . (observed coordinates) + noise * N(0, 1)."""

    system: str
    coefficients: tuple[float, ...]
    readout: tuple[float, ...]
    dt: float
    noise: float
    forcing: Forcing | None
    settled: Settled

    def check(self) -> None:
        if self.system not in S.INDEX:
            raise ValueError(f"unknown system {self.system!r}; known: {S.NAMES}")
        s = S.SYSTEMS[S.INDEX[self.system]]
        if len(self.coefficients) != len(s.defaults) or len(self.readout) != s.observed or len(self.settled.start) != s.dim:
            raise ValueError(f"{self.system} takes {len(s.defaults)} coefficients, {s.observed} readout weights "
                             f"and a {s.dim}-coordinate start")
        if not (self.dt > 0 and self.noise >= 0 and self.settled.bound > 0):
            raise ValueError("need dt > 0, noise >= 0 and bound > 0")
        if self.forcing is not None and not 0 <= self.forcing.equation < s.observed:
            raise ValueError(f"the forcing must drive one of {self.system}'s {s.observed} observed coordinates")

    def __repr__(self):
        steps = self.settled.period / self.dt
        forced = "" if self.forcing is None else f", forced on x{self.forcing.equation}"
        mixed = sum(w != 0 for w in self.readout) > 1
        read = "mixed" if mixed else f"x{int(np.flatnonzero(self.readout)[0])}"
        return (f"Attractors({self.system}; {steps:.0f} samples per cycle; readout {read}; "
                f"noise {self.noise / self.settled.scale:.3f} sd{forced})")


class Attractors(Generator):
    """Classic nonlinear systems with random settings, read out past their transient. Params are
    an ``AttractorModel``. ``forcing`` is the generator whose series drive the forced ones (TSI by
    default)."""

    name = "attractors"

    def __init__(self, prior: dict | None = None, forcing: Generator | None = None):
        from ..tsi import TSI

        self.prior = {**PRIOR, **(prior or {})}
        self.forcing = forcing if forcing is not None else TSI()
        self.param_types = {c.__name__: c for c in (AttractorModel, Settled, Forcing)} | dict(self.forcing.param_types)

    def sample_params(self, rng: np.random.Generator) -> AttractorModel:
        return self.sample_table(1, rng).row(0)

    def simulate(self, params: AttractorModel, length: int, rng: np.random.Generator) -> np.ndarray:
        """The model from its settled start: a batch of one (table.py has the loop)."""
        params.check()
        return T.simulate(T.AttractorTable.from_rows([params]), [length], [rand.key(rng)], self.forcing)

    def reference(self, params: AttractorModel, length: int):
        """The settled readout's mean and sd (without forcing, which can move both)."""
        return np.full(length, params.settled.level), np.full(length, params.settled.scale)

    def settle(self, params: AttractorModel) -> AttractorModel:
        """The same model with ``settled`` worked out again, e.g. after editing its coefficients:
        run from its old start, keeping its readout, dt, noise and forcing."""
        import dataclasses

        params.check()
        t = T.AttractorTable.from_rows([params])
        got = T.settle(t.system, t.coefficients, t.start, t.readout, np.zeros(1, bool))
        if not got["ok"][0]:
            raise ValueError(f"{params.system} with {params.coefficients} doesn't settle: it escapes, stops or fades")
        d = len(params.settled.start)
        return dataclasses.replace(params, settled=Settled(tuple(float(v) for v in got["start"][0, :d]),
                                                           *(float(got[k][0]) for k in ("level", "scale", "period", "bound"))))

    # Batches (table.py)
    def sample_table(self, n: int, rng: np.random.Generator) -> T.AttractorTable:
        return T.sample(n, rng, self.prior, self.forcing)

    def simulate_table(self, table, lengths, keys) -> np.ndarray:
        if not isinstance(table, T.AttractorTable):
            table = T.AttractorTable.from_rows(table.rows())
        return T.simulate(table, lengths, keys, self.forcing)

    def reference_table(self, table, lengths):
        if not isinstance(table, T.AttractorTable):
            table = T.AttractorTable.from_rows(table.rows())
        return np.repeat(table.level, lengths), np.repeat(table.scale, lengths)
