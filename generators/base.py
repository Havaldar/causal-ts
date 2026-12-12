"""The interface every generator implements.

A generator is a distribution over univariate series. It implements one method,
``sample(length, rng)``; everything else (seeding, length ranges, batching, data
frames) is shared and lives here, so all generators behave the same way.

Contract for ``sample``:
  - returns a ``Series`` whose ``values`` is a finite float64 array of exactly ``length``;
  - draws all randomness from ``rng`` (no global state), so a seed reproduces a series;
  - the generator's configuration (priors, orders, ...) lives on the instance and is
    not mutated by sampling.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Series:
    values: np.ndarray  # float64, shape (length,)
    params: Any = None  # what produced it (a kernel, a MAR model), for inspection


class Generator(ABC):
    name: str = "generator"

    @abstractmethod
    def sample(self, length: int, rng: np.random.Generator) -> Series:
        """One series of ``length`` points."""

    def generate(self, n_series: int, length: int | tuple[int, int], seed: int | None = None) -> list[Series]:
        """``n_series`` independent series; ``length`` is fixed or drawn uniformly from [min, max].

        Series i is seeded by (seed, i) alone, so a run can be split across workers or
        extended without changing the series already produced.
        """
        out = []
        for child in np.random.SeedSequence(seed).spawn(n_series):
            rng = np.random.default_rng(child)
            n = length if isinstance(length, int) else int(rng.integers(length[0], length[1] + 1))
            series = self.sample(n, rng)
            if series.values.shape != (n,) or not np.all(np.isfinite(series.values)):
                raise ValueError(f"{self.name} broke the contract: shape {series.values.shape}, expected ({n},), all finite")
            out.append(series)
        return out

    def generate_frame(self, n_series: int, length: int | tuple[int, int], seed: int | None = None,
                       freq: str | None = None, start: str = "2000-01-01"):
        """Long format (unique_id, ds, y), as Nixtla's tools expect. ``ds`` is an integer
        index, or timestamps from ``start`` when ``freq`` (a pandas alias) is given."""
        import pandas as pd

        series = self.generate(n_series, length, seed)
        ids = np.repeat(np.arange(n_series), [len(s.values) for s in series])
        steps = np.concatenate([np.arange(len(s.values)) for s in series])
        ds = steps if freq is None else pd.date_range(start, periods=steps.max() + 1, freq=freq)[steps]
        return pd.DataFrame({"unique_id": ids, "ds": ds, "y": np.concatenate([s.values for s in series])})
