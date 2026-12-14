"""Attractor models for many series at once (generators/table.py): params as padded arrays, and
two compiled loops over the rows, one to settle each draw onto its attractor and one to simulate.

Settling (``settle``) runs a draw without noise or forcing: ``settle`` time to forget its start,
then a quarter of ``window`` to measure each observed coordinate's mean and sd (which weigh a mixed
readout), then the rest of the window to measure the readout's level, spread and period (the mean
time between upward crossings of its level). A draw is kept when it stayed finite and bounded,
kept moving (at least 4 crossings) and kept its spread (the window's second half has 0.5 to 2
times the first half's sd, so a spiral into a fixed point or a slow escape is thrown out). Where
it ended is where its series starts.

Simulating (``simulate``) reads the readout every dt, adds measurement noise from the row's own
stream (generators/rand.py), and steps the state in ceil(dt / step) RK4 steps. A forcing series
(another generator's, standardised by its own reference) is held for each sample's interval and
added to one equation's rate. The state is held within twice the largest coordinate seen while
settling, so a strong push can't make it blow up. Nothing depends on the length: the first n
values are the same for any longer series.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numba
import numpy as np
from numba import njit, prange, typeof, types

from .. import rand
from ..table import ArrayTable, log_uniform, offsets, pick
from . import systems as S

NOISE, FORCING = 1, 2  # stream salts of a row's key


@dataclass(frozen=True)
class AttractorTable(ArrayTable):
    system: np.ndarray        # (n,) int, an index into systems.SYSTEMS
    coefficients: np.ndarray  # (n, C), padded with 0
    readout: np.ndarray       # (n, D): weights on the observed coordinates, 0 past them
    dt: np.ndarray            # (n,) system time per sample
    noise: np.ndarray         # (n,) measurement noise sd
    equation: np.ndarray      # (n,) int, the coordinate the forcing drives (0 when unforced)
    gain: np.ndarray          # (n,) the forcing's effect on that rate per standardised unit (0 when unforced)
    forcing: np.ndarray       # (n,) object: the forcing generator's params, or None
    start: np.ndarray         # (n, D) the settled state where the series starts, padded with 0
    level: np.ndarray         # (n,) the readout's mean and sd while settling
    scale: np.ndarray
    period: np.ndarray        # (n,) system time between upward crossings of the level
    bound: np.ndarray         # (n,) the largest |coordinate| seen while settling

    def row(self, i: int):
        from .generator import AttractorModel, Forcing, Settled

        s = S.SYSTEMS[self.system[i]]
        forcing = None if self.forcing[i] is None else Forcing(int(self.equation[i]), float(self.gain[i]), self.forcing[i])
        settled = Settled(tuple(float(v) for v in self.start[i, :s.dim]), float(self.level[i]), float(self.scale[i]),
                          float(self.period[i]), float(self.bound[i]))
        return AttractorModel(s.name, tuple(float(v) for v in self.coefficients[i, :len(s.defaults)]),
                              tuple(float(v) for v in self.readout[i, :s.observed]), float(self.dt[i]),
                              float(self.noise[i]), forcing, settled)

    @classmethod
    def from_rows(cls, models) -> "AttractorTable":
        n = len(models)
        t = cls(np.zeros(n, np.int64), np.zeros((n, S.MAX_COEFFICIENTS)), np.zeros((n, S.MAX_DIM)), np.zeros(n),
                np.zeros(n), np.zeros(n, np.int64), np.zeros(n), np.empty(n, object), np.zeros((n, S.MAX_DIM)),
                np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n))
        for i, m in enumerate(models):
            t.system[i] = S.INDEX[m.system]
            t.coefficients[i, :len(m.coefficients)] = m.coefficients
            t.readout[i, :len(m.readout)] = m.readout
            t.dt[i], t.noise[i] = m.dt, m.noise
            if m.forcing is not None:
                t.equation[i], t.gain[i], t.forcing[i] = m.forcing.equation, m.forcing.gain, m.forcing.model
            t.start[i, :len(m.settled.start)] = m.settled.start
            t.level[i], t.scale[i], t.period[i], t.bound[i] = (m.settled.level, m.settled.scale, m.settled.period,
                                                               m.settled.bound)
        return t

    def steps(self) -> tuple[np.ndarray, np.ndarray]:
        """(RK4 step, steps per sample) of each row: dt split into steps no longer than the system's."""
        h = S.step_size(self.system, self.coefficients)
        n_sub = np.maximum(1, np.ceil(self.dt / h * (1 - 1e-9))).astype(np.int64)
        return self.dt / n_sub, n_sub


# Sampling --------------------------------------------------------------------------------------------

def sample(n: int, rng: np.random.Generator, pr: dict, forcing_generator) -> AttractorTable:
    """n models from the prior. Each row keeps its system and redraws its coefficients, start and
    readout until it settles (at most ``pr["tries"]`` times; the last try is the textbook settings)."""
    names = list(pr["systems"])
    system = np.array([S.INDEX[k] for k in names], np.int64)[pick(rng, pr["systems"], n)]
    coefficients, readout = np.zeros((n, S.MAX_COEFFICIENTS)), np.zeros((n, S.MAX_DIM))
    start, sd = np.zeros((n, S.MAX_DIM)), np.zeros((n, S.MAX_DIM))
    level, scale, period, bound = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    todo = np.arange(n)
    for attempt in range(pr["tries"]):
        if not todo.size:
            break
        jitter = 0.0 if attempt == pr["tries"] - 1 else pr["jitter"]
        c, x0, z, mixed = _draw(rng, system[todo], jitter, pr["mixed_readout"])
        got = settle(system[todo], c, x0, z, mixed)
        ok = got["ok"]
        done = todo[ok]
        coefficients[done], readout[done], start[done], sd[done] = c[ok], got["readout"][ok], got["start"][ok], got["sd"][ok]
        level[done], scale[done], period[done], bound[done] = (got[k][ok] for k in ("level", "scale", "period", "bound"))
        todo = todo[~ok]
    if todo.size:
        raise RuntimeError(f"{[S.NAMES[s] for s in system[todo]]} didn't settle even at the textbook settings")

    # How fast to sample: a cycle spans points_per_cycle samples. Mackey-Glass samples on its grid.
    dt = period / log_uniform(rng, pr["points_per_cycle"], n)
    h = S.step_size(system, coefficients)
    dt = np.where(system == S.MG, np.maximum(1, np.round(dt / h)) * h, dt)
    noise = log_uniform(rng, pr["noise"], n) * scale

    # Forcing: one observed coordinate's rate is pushed by strength * its sd per period, per unit of forcing.
    forced = rng.random(n) < pr["forcing_prob"]
    equation = np.where(forced, (rng.random(n) * S.OBSERVED[system]).astype(np.int64), 0)
    strength = log_uniform(rng, pr["forcing_strength"], n)
    gain = np.where(forced, strength * sd[np.arange(n), equation] / period, 0.0)
    forcing = np.empty(n, object)
    if forced.any():
        models = forcing_generator.sample_table(int(forced.sum()), rng).rows()
        for i, m in zip(np.flatnonzero(forced), models):
            forcing[i] = m
    return AttractorTable(system, coefficients, readout, dt, noise, equation, gain, forcing, start, level, scale,
                          period, bound)


def _draw(rng, system, jitter, mixed_prob):
    """Coefficients (the usual ones times a log-normal jitter of sd spread * U(0, jitter)), a start
    (the usual one, observed coordinates scaled by a log-normal of sd ``shake`` and moved by N(0, 0.05^2)),
    and a readout: one observed coordinate, or (with ``mixed_prob``) normal weights on all of them."""
    n = system.size
    u = rng.uniform(0, jitter, (n, 1))
    coefficients = S.DEFAULTS[system] * np.exp(S.SPREAD[system] * u * rng.normal(size=(n, S.MAX_COEFFICIENTS)))
    observed = np.arange(S.MAX_DIM)[None, :] < S.OBSERVED[system][:, None]
    shake = (S.START[system] * np.exp(S.SHAKE[system][:, None] * rng.normal(size=(n, S.MAX_DIM)))
             + 0.05 * rng.normal(size=(n, S.MAX_DIM)))
    x0 = np.where(observed, shake, S.START[system])
    mixed = rng.random(n) < mixed_prob
    one = (rng.random(n) * S.OBSERVED[system]).astype(np.int64)
    z = np.where(mixed[:, None], rng.normal(size=(n, S.MAX_DIM)), np.arange(S.MAX_DIM)[None, :] == one[:, None])
    return coefficients, x0, z * observed, mixed


def settle(system, coefficients, start, readout, normalise) -> dict:
    """Run each row to its attractor (the module docstring says how). ``readout`` is the weights,
    or with ``normalise`` raw normal weights to divide by each coordinate's sd and their norm."""
    n = system.size
    h = S.step_size(system, coefficients)
    out = {"start": np.zeros((n, S.MAX_DIM)), "sd": np.zeros((n, S.MAX_DIM)), "readout": np.zeros((n, S.MAX_DIM)),
           "level": np.zeros(n), "scale": np.zeros(n), "period": np.zeros(n), "bound": np.zeros(n),
           "ok": np.zeros(n, bool)}
    start, readout = np.ascontiguousarray(start, float), np.asarray(readout, float)
    normalise = np.array(np.broadcast_to(normalise, n), bool)
    for k, rows in _groups(system):
        _run(_settle, k, rows, coefficients, start, h, int(np.ceil(S.SETTLE[k] / h[rows].min())),
                int(np.ceil(S.WINDOW[k] / h[rows].min())), readout, normalise, out["start"], out["sd"],
                out["readout"], out["level"], out["scale"], out["period"], out["bound"], out["ok"])
    return out


def _groups(system):
    """(system, the rows using it) for each system present: the kernels are compiled once per system."""
    for k in np.unique(system):
        yield int(k), np.flatnonzero(system == k)


def _run(kernel, system, *args):
    """kernel(system, *args) with the system as a compile-time constant. numba's own dispatch tries
    the plain int signature first on every call (about 50 ms each), so once a system's version is
    compiled, call it straight."""
    key = (types.literal(system),) + tuple(typeof(a) for a in args)
    compiled = kernel.overloads.get(key)
    if compiled is None:
        kernel(system, *args)
    else:
        compiled.entry_point(system, *args)


LIMIT = 1e6  # a coordinate past this has escaped


@njit(cache=True, error_model="numpy")
def _escaped(x):
    for v in x:
        if not abs(v) < LIMIT:  # also catches nan
            return True
    return False


@njit(parallel=True, cache=True, error_model="numpy")
def _settle(system, rows, coefficients, start, h, n_settle, n_window, z, normalise,
            out_start, out_sd, out_readout, out_level, out_scale, out_period, out_bound, ok):
    numba.literally(system)
    d, m = S.DIM[system], S.OBSERVED[system]
    for r_ in prange(rows.size):
        i = rows[r_]
        # Every row of a system runs the same number of steps, each of its own size, so its settle
        # and window last at least the system's (rows with longer steps run a little longer).
        s, c, x = system, coefficients[i], start[i, :d].copy()
        hi = h[i]
        work = np.empty((5, d))
        escaped = False
        for t in range(n_settle):
            S.step(s, c, x, hi, 0, 0.0, work)
            if t % 64 == 0 and _escaped(x):
                escaped = True
                break
        if escaped:
            continue

        # The first quarter of the window: each observed coordinate's mean and sd, and the bound.
        quarter = n_window // 4
        mean, square, bound = np.zeros(m), np.zeros(m), 0.0
        for t in range(quarter):
            S.step(s, c, x, hi, 0, 0.0, work)
            for j in range(m):
                mean[j] += x[j]
                square[j] += x[j] * x[j]
            for j in range(d):
                bound = max(bound, abs(x[j]))
        if not bound < LIMIT:
            continue
        mean /= quarter
        sd = np.sqrt(np.maximum(square / quarter - mean * mean, 0.0))
        w = z[i, :m].copy()
        if normalise[i]:
            norm = math.sqrt((w * w).sum())
            for j in range(m):
                w[j] = w[j] / (sd[j] * norm) if sd[j] > 0 else 0.0

        # The rest: the readout's level, spread, period, and whether it kept moving.
        rest = n_window - quarter
        r = np.empty(rest)
        for t in range(rest):
            S.step(s, c, x, hi, 0, 0.0, work)
            v = 0.0
            for j in range(m):
                v += w[j] * x[j]
            r[t] = v
            for j in range(d):
                bound = max(bound, abs(x[j]))
        if not bound < LIMIT:
            continue
        level, scale = r.mean(), r.std()
        half = rest // 2
        ratio = r[half:].std() / max(r[:half].std(), 1e-300)
        band, below, ups, first, last = 0.25 * scale, False, 0, 0, 0
        for t in range(rest):
            if r[t] < level - band:
                below = True
            elif below and r[t] > level + band:
                below = False
                ups += 1
                if ups == 1:
                    first = t
                last = t
        if not (scale > 1e-9 * max(1.0, abs(level)) and ups >= 4 and 0.5 < ratio < 2.0):
            continue
        ok[i] = True
        out_start[i, :d] = x
        out_sd[i, :m] = sd
        out_readout[i, :m] = w
        out_level[i], out_scale[i], out_bound[i] = level, scale, bound
        out_period[i] = (last - first) / (ups - 1) * hi


# Simulating ------------------------------------------------------------------------------------------

def simulate(table: AttractorTable, lengths, keys, forcing_generator) -> np.ndarray:
    """Every row from its settled start, end to end (the module docstring says how)."""
    lengths, keys = np.asarray(lengths, np.int64), np.asarray(keys, np.uint64)
    h, n_sub = table.steps()
    forced = np.flatnonzero(np.array([f is not None for f in table.forcing], bool))
    drive, drive_start = np.zeros(0), np.full(len(table), -1, np.int64)
    if forced.size:
        drive = _forcing(forcing_generator, table.forcing[forced], lengths[forced], keys[forced])
        drive_start[forced] = offsets(lengths[forced])[:-1]
    out, starts = np.empty(int(lengths.sum())), offsets(lengths)
    for k, rows in _groups(table.system):
        _run(_simulate, k, rows, out, starts, keys, table.coefficients, table.readout, table.start, h, n_sub,
                  table.noise, 2 * table.bound, table.equation, table.gain, drive, drive_start)
    return out


def _forcing(generator, models, lengths, keys) -> np.ndarray:
    """The forcing rows: the generator's series from a child of each row's key, minus its reference
    level, over its reference scale (causal running statistics when it has no reference)."""
    from ..augment.core import running_reference
    from ..table import Rows

    child = np.array([rand.child(k, FORCING) for k in keys], np.uint64)
    values, ref = generator.simulate_with_reference(Rows(tuple(models)), lengths, child)
    if ref is None:
        starts = offsets(lengths)
        ref = tuple(np.concatenate(p) for p in zip(*(running_reference(values[a:b]) for a, b in zip(starts[:-1], starts[1:]))))
    return (values - ref[0]) / np.maximum(ref[1], 1e-12)


@njit(parallel=True, cache=True, error_model="numpy")
def _simulate(system, rows, out, starts, keys, coefficients, readout, start, h, n_sub, noise, limit,
              equation, gain, drive, drive_start):
    numba.literally(system)
    s, d, m = system, S.DIM[system], S.OBSERVED[system]
    for r_ in prange(rows.size):
        i = rows[r_]
        c, x = coefficients[i], start[i, :d].copy()
        work = np.empty((5, d))
        st = rand.stream(keys[i], NOISE)
        for t in range(starts[i + 1] - starts[i]):
            v = 0.0
            for j in range(m):
                v += readout[i, j] * x[j]
            out[starts[i] + t] = v + noise[i] * rand.normal(st)
            push = gain[i] * drive[drive_start[i] + t] if drive_start[i] >= 0 else 0.0
            for _ in range(n_sub[i]):
                S.step(s, c, x, h[i], equation[i], push, work)
                for j in range(d):
                    x[j] = min(max(x[j], -limit[i]), limit[i])
