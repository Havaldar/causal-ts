"""The interface every generator implements.

A generator is a distribution over models (a kernel, a set of mixture-AR equations, ...) plus a way
to simulate a series from one model. It never holds a length: length is an argument, and
nothing a generator draws depends on it.

    generate(length, seed)                -> one series, the same every time for (length, seed)
    generate_from(params, length, seed)   -> the same, for a model you give it

``generate(length, seed)`` is ``generate_from(sample_params(<params stream of seed>), length, seed)``:
a seed splits into a params stream and a path stream, so editing the params of a series and
re-simulating with its seed keeps the same noise (useful for diagnostics).

A subclass implements:
  - ``sample_params(rng)``: a random model, independent of length;
  - ``simulate(params, length, rng)``: a finite float array of exactly ``length``;
  - ``param_types``: the dataclasses params are built from, for (de)serialisation and ``param_schema``.
and may implement ``reference(params, length)``: the model's own level and spread per step, which
augmentations (generators/augment) use in place of anything measured on the finished series.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import params as P

Seed = int | Sequence[int]  # e.g. 7, or (7, i) for the i-th series of run 7


@dataclass(frozen=True)
class Series:
    values: np.ndarray  # float64, shape (length,)
    params: Any         # the model that produced it
    seed: Seed


def streams(seed: Seed) -> tuple[np.random.Generator, np.random.Generator]:
    """Independent (params, path) random streams of a seed."""
    a, b = np.random.SeedSequence(seed).spawn(2)
    return np.random.default_rng(a), np.random.default_rng(b)


class Generator(ABC):
    name: str = "generator"
    param_types: dict[str, type] = {}

    @abstractmethod
    def sample_params(self, rng: np.random.Generator) -> Any:
        """A random model; must not depend on any length."""

    @abstractmethod
    def simulate(self, params: Any, length: int, rng: np.random.Generator) -> np.ndarray:
        """``length`` values of the series ``params`` describes, drawing noise from ``rng``."""

    def reference(self, params: Any, length: int) -> tuple[np.ndarray, np.ndarray] | None:
        """(level, scale) per step: where the model centres the series and its typical spread
        around that centre, worked out from ``params`` alone (no noise), so step t's values don't
        depend on ``length``. None when the generator can't say; augmentations then fall back to
        causal running statistics of the series."""
        return None

    def generate(self, length: int, seed: Seed) -> Series:
        return self.generate_from(self.sample_params(streams(seed)[0]), length, seed)

    def generate_from(self, params: Any, length: int, seed: Seed) -> Series:
        values = np.asarray(self.simulate(params, length, streams(seed)[1]), dtype=float)
        if values.shape != (length,) or not np.all(np.isfinite(values)):
            raise ValueError(f"{self.name} broke the contract: shape {values.shape}, expected ({length},), all finite")
        return Series(values, params, seed)

    def generate_many(self, n_series: int, length: int | tuple[int, int], seed: int) -> list[Series]:
        """Series i is ``generate(length_i, (seed, i))``; with a (min, max) range the lengths are
        drawn uniformly from ``seed`` in order, so a bigger run extends a smaller one."""
        lengths = (np.full(n_series, length) if isinstance(length, int)
                   else np.random.default_rng(seed).integers(length[0], length[1] + 1, n_series))
        return [self.generate(int(n), (seed, i)) for i, n in enumerate(lengths)]

    def generate_frame(self, n_series: int, length: int | tuple[int, int], seed: int,
                       freq: str | None = None, start: str = "2000-01-01"):
        """Long format (unique_id, ds, y), as Nixtla's tools expect. ``ds`` is an integer
        index, or timestamps from ``start`` when ``freq`` (a pandas alias) is given."""
        return self.frame(self.generate_many(n_series, length, seed), freq, start)

    @staticmethod
    def frame(series: list[Series], freq: str | None = None, start: str = "2000-01-01"):
        """The long-format frame of a list of series (see ``generate_frame``)."""
        import pandas as pd

        ids = np.repeat(np.arange(len(series)), [len(s.values) for s in series])
        steps = np.concatenate([np.arange(len(s.values)) for s in series])
        ds = steps if freq is None else pd.date_range(start, periods=steps.max() + 1, freq=freq)[steps]
        return pd.DataFrame({"unique_id": ids, "ds": ds, "y": np.concatenate([s.values for s in series])})

    # Params as data
    def params_to_dict(self, params: Any) -> dict:
        return P.to_dict(params)

    def params_from_dict(self, data: dict) -> Any:
        return P.from_dict(data, self.param_types)

    def param_schema(self) -> dict:
        return P.schema(self.param_types)
