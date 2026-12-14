"""The interface every augmentation step implements, and a way to apply a list of them.

A step is a random transformation of a finished series: a spike, a clip, a stretch, a fault. Like
a generator, it is a distribution over settings plus a way to apply one setting:

    sample_params(rng)                   -> this series' settings (a frozen dataclass with check())
    apply(params, track, rng, context)   -> the transformed track
    input_length(params, n)              -> how many steps it needs to make n (stretching and
                                            aggregation change the length; most steps keep it)

A ``Track`` is what flows from step to step: the values, which of them are observed, and a
reference (level and scale per step) that steps measure themselves against. The reference starts
as the generator's own (``Generator.reference``: the model's level and spread, worked out from its
params) and each step carries it along (a stretch stretches it, a level shift moves it), so no step
ever measures anything on the finished series. Where a generator has no reference, it falls back
to causal running statistics (``running_reference``).

Settings never depend on the series' length, and random draws are made per step from streams of
their own, so a step keeps prefixes exact (the first n values of a long augmented series are the
augmented series of length n) when the series it is given does. Steps that can't say so with
``prefix_exact = False`` (time reversal). A step's noise is a ``Noise``: a key for compiled
streams of uniforms (``generators/rand.py``), so making one per series and step costs nothing.

Batches (``generators/batch.py``) run each step over all their rows at once:
``sample_rows(n, rng)`` and ``apply_rows(settings, tracks, noises, contexts)``. By default these
loop over the rows; a step whose rows are faster done together (StateGaps runs all its chains in
one compiled loop) overrides ``apply_rows``, and its ``apply`` is then ``apply_rows`` on one row,
so each step still has one implementation.

``Augmented(generator, steps)`` applies a list of steps in order to every series of a generator,
and is itself a ``Generator``. How to choose, branch or weigh steps per generator is left out on
purpose.
"""

from __future__ import annotations

import dataclasses
import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numba import njit, prange

from .. import params as P
from .. import rand
from ..base import Generator, Seed, Series
from ..table import offsets


@dataclass
class Track:
    """A series on its way through the steps."""

    values: np.ndarray    # float64, shape (n,)
    observed: np.ndarray  # bool, shape (n,): False where a value is missing (the value is kept, not NaN)
    level: np.ndarray     # the reference: where the model centres the series at each step
    scale: np.ndarray     # and its typical spread there (> 0)

    def __len__(self):
        return len(self.values)

    def replace(self, **changes) -> "Track":
        return dataclasses.replace(self, **changes)


@dataclass(frozen=True)
class Context:
    """What a step may need besides the series: the generator it came from (Mix draws more
    series from it), the seed of the series, the length the step should return (None: as long
    as its input allows), and the base series before any step (None when not known; StateGaps
    reads a categorical series' states from it)."""

    generator: Generator
    seed: Seed
    length: int | None = None
    base: Series | None = None


class Step(ABC):
    """One augmentation. A subclass sets ``name``, ``PRIOR``, ``param_types`` and implements
    ``sample_params`` and ``apply``; ``prior`` overrides entries of ``PRIOR``."""

    name: str = "step"
    PRIOR: dict = {}
    param_types: tuple[type, ...] = ()
    prefix_exact: bool = True

    def __init__(self, prior: dict | None = None):
        unknown = set(prior or {}) - set(self.PRIOR)
        if unknown:
            raise ValueError(f"{self.name}: unknown prior entries {sorted(unknown)}")
        self.prior = {**self.PRIOR, **(prior or {})}

    @abstractmethod
    def sample_params(self, rng: np.random.Generator) -> Any:
        """This series' settings; must not depend on any length."""

    @abstractmethod
    def apply(self, params: Any, track: Track, rng: np.random.Generator, context: Context) -> Track:
        """The track after this step. Draw from ``rng`` in a way that keeps step t's draws the
        same whatever the length (``rng`` is a ``Noise``: one call per kind of draw, each from a
        stream of its own, with one draw per time step or per event)."""

    def input_length(self, params: Any, n: int) -> int:
        """Steps this step needs as input to return n."""
        return n

    def sample_rows(self, n: int, rng: np.random.Generator) -> list:
        """The settings of n rows (a batch's), drawn one after another from ``rng``."""
        return [self.sample_params(rng) for _ in range(n)]

    def apply_rows(self, settings: Sequence[Any], tracks: Sequence[Track], noises: Sequence["Noise"],
                   contexts: Sequence[Context]) -> list[Track]:
        """``apply`` on many rows (a batch's). Steps whose rows are faster done together
        override this."""
        return [self.apply(p, t, r, c) for p, t, r, c in zip(settings, tracks, noises, contexts)]

    def __repr__(self):
        return f"{type(self).__name__}()"


@dataclass(frozen=True)
class AugmentedParams:
    """A base series' params and the settings of each step, in order."""

    base: Any
    steps: tuple[Any, ...] = ()


@dataclass(frozen=True)
class AugmentedSeries(Series):
    """A ``Series`` after augmentation. ``observed`` is False where a value is missing (the value
    itself is left in place, finite); ``base`` is the series before the steps (e.g. a
    CategoricalSeries with its states), which may be longer when a step changes the length."""

    observed: np.ndarray = field(default=None)
    base: Series = field(default=None)

    def masked(self) -> np.ndarray:
        """The values with NaN where missing."""
        return np.where(self.observed, self.values, np.nan)


class Augmented(Generator):
    """A generator whose series go through ``steps`` in order. Params are ``AugmentedParams``.

    The base series is exactly ``generator``'s for the same seed (its params are drawn first from
    the same stream, its path from the same stream), so augmenting changes nothing upstream. Each
    step's settings come from a stream of its own, and so does its noise: adding a step at the end
    leaves the earlier steps' settings and draws as they were."""

    def __init__(self, generator: Generator, steps: Sequence[Step]):
        self.base = generator
        self.steps = tuple(steps)
        self.name = f"{generator.name}+" + "+".join(s.name for s in self.steps)
        types = {c.__name__: c for s in self.steps for c in s.param_types}
        clash = {k for k in set(types) & set(generator.param_types) if types[k] is not generator.param_types[k]}
        if clash:  # the same name for two different classes (sharing a class, e.g. Fourier, is fine)
            raise ValueError(f"param type names used by both the generator and a step: {sorted(clash)}")
        self.param_types = {**generator.param_types, **types, "AugmentedParams": AugmentedParams}

    def sample_params(self, rng: np.random.Generator) -> AugmentedParams:
        base = self.base.sample_params(rng)
        step_rngs = _children(int(rng.integers(2**63)), len(self.steps))
        return AugmentedParams(base, tuple(s.sample_params(r) for s, r in zip(self.steps, step_rngs)))

    def simulate(self, params: AugmentedParams, length: int, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError("Augmented draws from the seed itself: use generate or generate_from")

    def input_lengths(self, params: AugmentedParams, length: int) -> list[int]:
        """The length before each step, and last the length asked for."""
        lengths = [length]
        for step, p in zip(reversed(self.steps), reversed(params.steps)):
            lengths.append(step.input_length(p, lengths[-1]))
        return lengths[::-1]

    def generate_from(self, params: AugmentedParams, length: int, seed: Seed) -> AugmentedSeries:
        if len(params.steps) != len(self.steps):
            raise ValueError(f"need settings for {len(self.steps)} steps, got {len(params.steps)}")
        for p in params.steps:
            p.check()
        lengths = self.input_lengths(params, length)
        base = self.base.generate_from(params.base, lengths[0], seed)
        track = initial_track(self.base, params.base, base.values)
        for step, p, r, n in zip(self.steps, params.steps, noise_streams(seed, len(self.steps)), lengths[1:]):
            track = step.apply(p, track, r, Context(self.base, seed, n, base))
        check_track(track, length, self.name)
        return AugmentedSeries(track.values, params, seed, track.observed, base)

    def reference(self, params: AugmentedParams, length: int):
        return None  # the steps carry it along; it isn't kept

    def generate_frame(self, n_series, length, seed, freq=None, start="2000-01-01"):
        """Long format (unique_id, ds, y, observed)."""
        series = self.generate_many(n_series, length, seed)
        df = self.frame(series, freq, start)
        df["observed"] = np.concatenate([s.observed for s in series])
        return df


def initial_track(generator: Generator, params: Any, values: np.ndarray) -> Track:
    """The track a step list starts from: the values, all observed, and the generator's
    reference (or the running one)."""
    values = np.asarray(values, dtype=float)
    ref = generator.reference(params, len(values))
    level, scale = ref if ref is not None else running_reference(values)
    return Track(values, np.ones(len(values), bool), np.asarray(level, float), np.asarray(scale, float))


def apply_steps(steps: Sequence[Step], settings: Sequence[Any], track: Track, seed: Seed,
                context: Context) -> Track:
    """Apply steps with given settings to a track, with the same noise streams as Augmented."""
    for step, p, r in zip(steps, settings, noise_streams(seed, len(steps))):
        p.check()
        track = step.apply(p, track, r, context)
    return track


def check_track(track: Track, length: int, name: str) -> None:
    ok = (track.values.shape == (length,) and np.all(np.isfinite(track.values)) and track.observed.shape == (length,)
          and track.level.shape == (length,) and track.scale.shape == (length,))
    if not ok:
        raise ValueError(f"{name} broke the contract: shape {track.values.shape}, expected ({length},), all finite")


def noise_streams(seed: Seed, n: int) -> list["Noise"]:
    """One noise stream per step, from the third child of the seed (generators use the first
    two), split per step, so step i's noise doesn't depend on how many steps there are."""
    key = np.random.SeedSequence(seed, spawn_key=(2,)).generate_state(1, np.uint64)[0]
    return [Noise(rand.child(key, i)) for i in range(n)]


class Noise:
    """A step's noise for one series: a 64-bit key for compiled streams of uniforms (rand.py).
    Each call to ``random(n)`` gives the first n uniforms of a stream of its own (the i-th call
    from the i-th stream), so a step that draws once per kind of draw, one uniform per time
    step, keeps prefixes exact. ``spawn(k)`` gives k independent children (a noise per window,
    per cause)."""

    __slots__ = ("key", "_calls")
    SPAWN = 1 << 32  # children's salts, far from the streams' own

    def __init__(self, key):
        self.key, self._calls = np.uint64(key), 0

    def random(self, n: int | None = None):
        u = rand.uniforms(self.key, self._calls, 1 if n is None else int(n))
        self._calls += 1
        return float(u[0]) if n is None else u

    def events(self, n: int, rate: float) -> tuple[np.ndarray, np.ndarray]:
        """The steps (of n) where an event happens, each step with probability ``rate``, and a
        fresh uniform per event to size it. Drawn by skipping ahead (the gap to the next event
        is geometric), so it costs a draw per event rather than per step, and the events of the
        first n steps don't depend on n."""
        hits, u = _events(self.key, self._calls, int(n), float(rate))
        self._calls += 1
        return hits, u

    def child(self, i: int) -> "Noise":
        return Noise(rand.child(self.key, self.SPAWN + i))

    def spawn(self, k: int) -> list["Noise"]:
        return [self.child(i) for i in range(k)]


@njit(cache=True)
def _events(key, salt, n, rate):
    st = rand.stream(key, salt)
    hits, sizes, k, t = np.empty(16, np.int64), np.empty(16), 0, -1
    log_stay = math.log1p(-rate) if rate < 1 else -np.inf
    while rate > 0:
        gap = math.log(1.0 - rand.uniform(st)) / log_stay  # failures before the next event
        if t + 1 + gap >= n:
            break
        t += 1 + int(gap)
        if k == hits.size:
            hits, sizes = np.concatenate((hits, hits)), np.concatenate((sizes, sizes))
        hits[k], sizes[k] = t, rand.uniform(st)
        k += 1
    return hits[:k], sizes[:k]


def _children(key: int, n: int) -> list[np.random.Generator]:
    return [np.random.default_rng(s) for s in np.random.SeedSequence(key).spawn(n)]


# Causal running statistics

def running_reference(x: np.ndarray, window: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Mean and sd of the last ``window`` values up to and including each step (fewer at the
    start). Causal, so prefixes stay exact; the sd is floored at 1e-3 * (|mean| + mean |x|) so it
    is never zero (it is 0 at the first step)."""
    x = np.asarray(x, float)
    n = np.minimum(np.arange(1, len(x) + 1), window)
    c1, c2 = np.concatenate([[0.0], np.cumsum(x)]), np.concatenate([[0.0], np.cumsum(x * x)])
    i = np.arange(1, len(x) + 1)
    mean = (c1[i] - c1[i - n]) / n
    var = np.maximum((c2[i] - c2[i - n]) / n - mean ** 2, 0.0)
    floor = 1e-3 * (np.abs(mean) + np.cumsum(np.abs(x)) / i) + 1e-12
    return mean, np.maximum(np.sqrt(var), floor)


def running_quantile(x, q, window, min_count):
    """The q-quantile (linear interpolation) of the last ``window`` values up to and including
    each step; NaN until ``min_count`` values have been seen. Causal. Windows up to 1024 keep a
    sorted copy of the window (O(n window) but fast); longer ones rank all values once and count
    those in the window with a Fenwick tree (O(n log n) whatever the window)."""
    return running_quantiles([x], [q], [window], [min_count])[0]


def running_quantiles(xs, qs, windows, min_counts) -> list[np.ndarray]:
    """``running_quantile`` of many series at once (each with its own q, window and min_count),
    in one parallel compiled loop."""
    xs = [np.asarray(x, dtype=float) for x in xs]
    if not xs:
        return []
    starts = offsets([len(x) for x in xs])
    flat, out = np.concatenate(xs), np.empty(starts[-1])
    _running_quantiles(flat, starts, np.asarray(qs, float), np.asarray(windows, np.int64),
                       np.asarray(min_counts, np.int64), out)
    return [out[a:b] for a, b in zip(starts[:-1], starts[1:])]


@njit(parallel=True, cache=True)
def _running_quantiles(x, starts, q, window, min_count, out):
    for i in prange(q.size):
        a, b = starts[i], starts[i + 1]
        if window[i] <= 1024:
            out[a:b] = _running_quantile_sorted(x[a:b], q[i], window[i], min_count[i])
        else:
            order = np.argsort(x[a:b], kind="mergesort")
            rank = np.empty(b - a, np.int64)
            rank[order] = np.arange(b - a)
            out[a:b] = _running_quantile(x[a:b], order, rank, q[i], window[i], min_count[i])


@njit(cache=True)
def _running_quantile_sorted(x, q, window, min_count):
    """A sorted copy of the window, updated in place: O(n window) moves, fast for short windows."""
    n = x.size
    out = np.full(n, np.nan)
    buf = np.empty(window)
    m = 0
    for t in range(n):
        v = x[t]
        if m == window:  # replace the value leaving the window by v, keeping buf sorted
            old = x[t - window]
            lo, hi = 0, m
            while lo < hi:  # first index with buf >= old
                mid = (lo + hi) // 2
                if buf[mid] < old:
                    lo = mid + 1
                else:
                    hi = mid
            j = lo
            if v >= old:
                while j + 1 < m and buf[j + 1] < v:
                    buf[j] = buf[j + 1]
                    j += 1
            else:
                while j > 0 and buf[j - 1] > v:
                    buf[j] = buf[j - 1]
                    j -= 1
            buf[j] = v
        else:
            j = m
            while j > 0 and buf[j - 1] > v:
                buf[j] = buf[j - 1]
                j -= 1
            buf[j] = v
            m += 1
        if m >= min_count:
            pos = q * (m - 1)
            lo = int(np.floor(pos))
            hi = min(lo + 1, m - 1)
            out[t] = buf[lo] + (pos - lo) * (buf[hi] - buf[lo])
    return out


@njit(cache=True)
def _running_quantile(x, order, rank, q, window, min_count):
    n = x.size
    out = np.full(n, np.nan)
    tree = np.zeros(n + 1, np.int64)
    top = 1
    while top * 2 <= n:
        top *= 2
    for t in range(n):
        i = rank[t] + 1
        while i <= n:
            tree[i] += 1
            i += i & -i
        if t >= window:
            i = rank[t - window] + 1
            while i <= n:
                tree[i] -= 1
                i += i & -i
        m = min(t + 1, window)
        if m >= min_count:
            pos = q * (m - 1)
            lo = int(np.floor(pos))
            hi = min(lo + 1, m - 1)
            a = x[order[_kth(tree, top, n, lo + 1)]]
            b = x[order[_kth(tree, top, n, hi + 1)]] if hi != lo else a
            out[t] = a + (pos - lo) * (b - a)
    return out


@njit(cache=True)
def _kth(tree, top, n, k):
    """The rank (0-based) of the k-th smallest counted value, by binary lifting."""
    pos, step = 0, top
    while step > 0:
        nxt = pos + step
        if nxt <= n and tree[nxt] < k:
            pos = nxt
            k -= tree[nxt]
        step //= 2
    return pos


def log_uniform(rng, bounds) -> float:
    return float(np.exp(rng.uniform(*np.log(bounds))))


def schema(steps: Sequence[Step]) -> dict:
    """Every step's settings classes with their fields and types."""
    return P.schema({c.__name__: c for s in steps for c in s.param_types})

