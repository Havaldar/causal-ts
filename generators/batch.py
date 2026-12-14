"""Training batches: many series from several generators at once, as one [batch, length] array.

    sampler = BatchSampler({"kernel_synth": KernelSynth(), "classical": Classical(), "tsi": TSI(),
                            "categorical": Source(Categorical(), weight=0.5, steps=(Missingness(),))},
                           batch_size=512, length=8192)
    batch = sampler.sample(seed)        # or: for batch in sampler.batches(seed): ...
    batch.values, batch.observed        # (512, 8192) float64 and bool
    batch.params(i)                     # the model behind row i, as the generator's params object

How a batch is made:

  1. How many rows each generator gets: the weights times the batch size, rounded down, and the
     rows left over drawn at random by weight. So a batch's mix is fixed up to a few rows.
  2. Each generator draws all its models at once (``sample_table``: params as arrays) and
     simulates them all at once (``simulate_table``: one compiled loop over the rows, in
     parallel threads). Generators without a batched form go one series at a time.
  3. Augmentation steps, where a source has them, run on the finished series step by step,
     each step over all the rows (``Step.sample_rows`` and ``Step.apply_rows``), with noise from
     compiled streams keyed by the row.
  4. The rows are shuffled (each generator writes its rows straight to their shuffled places),
     so generators are mixed within the batch.

Every row has its own random stream keyed by the batch seed, so a batch is the same every time for
the same seed and sampler. A row's path depends only on its model and its key: the same model
and key give the same series at any length (prefixes are exact) and in any batch. Which models a
batch draws depends on the batch seed and on how many rows each generator gets.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numba
import numpy as np

from . import rand
from .augment.core import AugmentedParams, Context, Noise, Step, Track, check_track, running_reference
from .base import Generator, Seed
from .table import offsets


@dataclass(frozen=True)
class Source:
    """A generator in a batch: its share of the rows (``weight``, relative to the others) and
    the augmentation steps its series go through, in order."""

    generator: Generator
    weight: float = 1.0
    steps: Sequence[Step] = ()


@dataclass(frozen=True)
class Batch:
    """A batch of series. Row i came from ``names[source[i]]``; it is that generator's model
    ``params(i)`` simulated from the stream ``keys[i]``."""

    values: np.ndarray     # (batch, length) float64
    observed: np.ndarray   # (batch, length) bool: False where an augmentation marked a value missing
    source: np.ndarray     # (batch,) int, an index into names
    names: tuple[str, ...]
    keys: np.ndarray       # (batch,) uint64
    _tables: tuple = field(repr=False, default=())   # per source: its table of models
    _rows: np.ndarray = field(repr=False, default=None)  # row i's row in its source's table
    _steps: tuple = field(repr=False, default=())    # per source: each row's step settings

    def params(self, i: int) -> Any:
        """Row i's model: the generator's params object, or ``AugmentedParams`` when its source
        has steps."""
        j, r = self.source[i], self._rows[i]
        base = self._tables[j].row(r)
        return AugmentedParams(base, self._steps[j][r]) if self._steps[j] else base


class BatchSampler:
    """Batches of ``batch_size`` series of ``length`` steps from ``sources`` (a name -> generator
    or ``Source``). ``threads`` sets how many threads the compiled loops use (numba's setting,
    for the whole process); None leaves it as it is."""

    def __init__(self, sources: Mapping[str, Generator | Source], batch_size: int, length: int,
                 threads: int | None = None):
        self.sources = {k: s if isinstance(s, Source) else Source(s) for k, s in sources.items()}
        self.names = tuple(self.sources)
        self.batch_size, self.length, self.threads = int(batch_size), int(length), threads
        w = np.array([s.weight for s in self.sources.values()], float)
        if not (len(w) and np.all(w >= 0) and w.sum() > 0):
            raise ValueError("need at least one source and non-negative weights that sum to more than 0")
        self.weights = w / w.sum()

    def counts(self, rng: np.random.Generator) -> np.ndarray:
        """Rows per source: floor(weight * batch size), and the rest drawn by weight."""
        quota = self.weights * self.batch_size
        counts = np.floor(quota).astype(np.int64)
        extra = rng.choice(len(counts), self.batch_size - counts.sum(), p=self.weights)
        return counts + np.bincount(extra, minlength=len(counts))

    def batches(self, seed: int) -> Iterator[Batch]:
        """Batch i is ``sample((seed, i))``, for i = 0, 1, 2, ..."""
        i = 0
        while True:
            yield self.sample((seed, i))
            i += 1

    def sample(self, seed: Seed) -> Batch:
        if self.threads is not None:
            numba.set_num_threads(self.threads)
        plan, *children = np.random.SeedSequence(seed).spawn(1 + len(self.sources))
        plan = np.random.default_rng(plan)
        counts = self.counts(plan)
        place = plan.permutation(self.batch_size)  # source j's rows go to these places, shuffled

        values = np.empty((self.batch_size, self.length))
        observed = np.ones((self.batch_size, self.length), bool)
        source, keys, rows = np.empty(self.batch_size, np.int64), np.empty(self.batch_size, np.uint64), np.empty(self.batch_size, np.int64)
        tables, steps = [], []
        for j, (src, at, child) in enumerate(zip(self.sources.values(), np.split(place, np.cumsum(counts)[:-1]), children)):
            table_seed, key_seed, settings_seed = child.spawn(3)
            source[at], rows[at] = j, np.arange(len(at))
            keys[at] = key_seed.generate_state(len(at), np.uint64) if len(at) else []
            table = src.generator.sample_table(len(at), np.random.default_rng(table_seed))
            steps.append(self._simulate(src, table, keys[at], settings_seed, values, observed, at))
            tables.append(table)
        return Batch(values, observed, source, self.names, keys, tuple(tables), rows, tuple(steps))

    def _simulate(self, src: Source, table, keys, settings_seed, values, observed, at) -> tuple:
        """Simulate the table's rows into ``values[at]`` (and ``observed[at]``); returns each row's
        step settings (empty when the source has no steps)."""
        n, L = len(keys), self.length
        if not src.steps:
            values[at] = src.generator.simulate_table(table, np.full(n, L), keys).reshape(n, L)
            return ()

        # Each step's settings for every row, from a stream of the step's own; then per row.
        per_step = [step.sample_rows(n, np.random.default_rng(s))
                    for step, s in zip(src.steps, settings_seed.spawn(len(src.steps)))]
        settings = tuple(zip(*per_step)) if n else ()
        lengths = [_input_lengths(src.steps, s, L) for s in settings]  # per row: before each step, then L
        flat, ref = src.generator.simulate_with_reference(table, [m[0] for m in lengths], keys)
        starts = offsets([m[0] for m in lengths])
        tracks = []
        for a, b in zip(starts[:-1], starts[1:]):
            level, scale = (ref[0][a:b], ref[1][a:b]) if ref is not None else running_reference(flat[a:b])
            tracks.append(Track(flat[a:b], np.ones(b - a, bool), level, scale))

        # Step by step, each over all the rows.
        noises = [_noise(key, len(src.steps)) for key in keys]
        for j, step in enumerate(src.steps):
            contexts = [Context(src.generator, int(key), m[j + 1]) for key, m in zip(keys, lengths)]
            tracks = step.apply_rows(per_step[j], tracks, [r[j] for r in noises], contexts)
        for i, track in enumerate(tracks):
            check_track(track, L, src.generator.name)
            values[at[i]], observed[at[i]] = track.values, track.observed
        return settings


def _noise(key, n: int) -> list[Noise]:
    """A row's noise per step: children of the row's key, apart from the generator's streams."""
    return Noise(rand.child(key, NOISE)).spawn(n)


NOISE = 1 << 40  # the salt of a row's step noise


def _input_lengths(steps: Sequence[Step], settings: tuple, length: int) -> list[int]:
    """The length before each step, and last the length asked for (as Augmented.input_lengths)."""
    lengths = [length]
    for step, p in zip(reversed(steps), reversed(settings)):
        lengths.append(step.input_length(p, lengths[-1]))
    return lengths[::-1]
