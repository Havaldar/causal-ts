"""Many models at once: params as a table, one row per series.

A table holds the settings of n series as arrays (padded where a model has a variable number of
parts: unused AR lags are 0, unused terms have weight 0), so a whole batch is sampled with a few
vectorised draws and simulated by one compiled loop. ``row(i)`` turns a row back into the usual
params dataclass, for logging, tests or ``generate_from``; ``from_rows`` does the reverse.

``Rows`` is the fallback table: a plain list of params, for generators and steps that don't have
a batched form.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np


class ArrayTable:
    """Mixin for a frozen dataclass whose fields are arrays with one row per series (first axis)."""

    def __len__(self) -> int:
        return len(getattr(self, dataclasses.fields(self)[0].name))

    def take(self, idx) -> "ArrayTable":
        """The rows ``idx`` (an index array or a boolean mask), in that order. A field may itself be a
        table (a generator's shocks), which is taken the same way."""
        def rows_of(x):
            return x.take(idx) if isinstance(x, ArrayTable) else x[idx]
        return dataclasses.replace(self, **{f.name: rows_of(getattr(self, f.name)) for f in dataclasses.fields(self)})

    def rows(self) -> list:
        return [self.row(i) for i in range(len(self))]

    def row(self, i: int) -> Any:
        raise NotImplementedError


@dataclasses.dataclass(frozen=True)
class Rows:
    """A table that is just a list of params."""

    items: tuple

    def __len__(self) -> int:
        return len(self.items)

    def take(self, idx) -> "Rows":
        idx = np.flatnonzero(idx) if np.asarray(idx).dtype == bool else np.asarray(idx, int)
        return Rows(tuple(self.items[i] for i in idx))

    def row(self, i: int) -> Any:
        return self.items[i]

    def rows(self) -> list:
        return list(self.items)


def offsets(lengths) -> np.ndarray:
    """Where each row starts in a flat array of rows stored end to end (and, last, the total)."""
    return np.concatenate([[0], np.cumsum(np.asarray(lengths, np.int64))])


def pick(rng: np.random.Generator, table: dict, n: int) -> np.ndarray:
    """n keys of ``table``, each with probability proportional to its value (as indices into
    the keys, in order)."""
    w = np.asarray(list(table.values()), float)
    return np.minimum(np.searchsorted(np.cumsum(w), rng.random(n) * w.sum(), side="right"), len(w) - 1)


def log_uniform(rng: np.random.Generator, bounds, size=None) -> np.ndarray:
    lo, hi = np.log(bounds[0]), np.log(bounds[1])
    return np.exp(rng.uniform(lo, hi, size))
