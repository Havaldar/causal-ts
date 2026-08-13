# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Column grouping and the CI-test adapter behind vector-level discovery."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from ..ci_tests.cit_test import CIT_Base


def normalize_groups(groups, columns):
    """Resolve a group specification into names and column-index blocks.

    Parameters
    ----------
    groups : Mapping or Sequence
        ``{group_name: [col, ...]}`` or a sequence of column collections
        (auto-named ``G0``, ``G1``, ...). Columns may be names or positions.
    columns : list of str
        Column names of the source DataFrame, in order.

    Returns
    -------
    names : list of str
    blocks : list of list of int
        Positional column indices for each group.

    Raises
    ------
    ValueError
        If a group is empty, a column is unknown, or a column is claimed by
        more than one group.
    """
    if isinstance(groups, Mapping):
        items = list(groups.items())
    elif isinstance(groups, Sequence) and not isinstance(groups, (str, bytes)):
        items = [(f"G{i}", cols) for i, cols in enumerate(groups)]
    else:
        raise TypeError(
            "groups must be a mapping {name: columns} or a sequence of column lists"
        )
    if not items:
        raise ValueError("groups must define at least one group.")

    lookup = {name: i for i, name in enumerate(columns)}
    names, blocks, seen = [], [], {}
    for name, cols in items:
        if isinstance(cols, (str, bytes)) or not isinstance(
            cols, (Sequence, np.ndarray)
        ):
            cols = [cols]
        block = []
        for c in cols:
            if isinstance(c, (int, np.integer)):
                idx = int(c)
                if not 0 <= idx < len(columns):
                    raise ValueError(
                        f"Group {name!r}: column index {idx} out of range."
                    )
            elif c in lookup:
                idx = lookup[c]
            else:
                raise ValueError(f"Group {name!r}: unknown column {c!r}.")
            if idx in seen:
                raise ValueError(
                    f"Column {columns[idx]!r} appears in both group {seen[idx]!r} "
                    f"and group {name!r}; groups must be disjoint."
                )
            seen[idx] = name
            block.append(idx)
        if not block:
            raise ValueError(f"Group {name!r} is empty.")
        names.append(str(name))
        blocks.append(block)
    return names, blocks


def group_representatives(df, blocks, names):
    """Build a ``T x n_groups`` frame with one scalar stand-in per group.

    Each column is the mean of the standardized group. These values never
    enter a CI decision — :class:`VectorCIT` always tests the full blocks —
    they give the discovery machinery a matrix of the right shape and make a
    row missing anywhere in a group missing for the whole node.

    Parameters
    ----------
    df : pd.DataFrame, shape (T, d)
    blocks : list of list of int
        Positional column indices per group.
    names : list of str

    Returns
    -------
    pd.DataFrame, shape (T, n_groups)
    """
    out = np.empty((df.shape[0], len(blocks)), dtype=float)
    for g, block in enumerate(blocks):
        # Only grouped columns are read, so ungrouped ones may be non-numeric
        sub = df.iloc[:, block].to_numpy(dtype=float)
        std = np.nanstd(sub, axis=0)
        std[(std == 0) | ~np.isfinite(std)] = 1.0
        out[:, g] = ((sub - np.nanmean(sub, axis=0)) / std).mean(axis=1)
    return pd.DataFrame(out, columns=names, index=df.index)


class VectorCIT(CIT_Base):
    """Adapter presenting a vector-capable CI test as a scalar-node test.

    Discovery calls this object with integer node indices into the
    *group-level* lag-embedded matrix. The adapter maps each index back to the
    block of real columns it stands for — group ``g`` at lag ``tau`` — and
    forwards the expanded column lists to ``inner_cit``. C (nonstationarity)
    columns are one-dimensional nodes and pass through unchanged.

    Parameters
    ----------
    df : pd.DataFrame, shape (T, d)
        The original, un-embedded data.
    groups : Mapping or Sequence
        Group specification; see :func:`normalize_groups`.
    inner_cit : CIT_Base, optional
        A CI test accepting vector-valued ``X`` and ``Y`` (lists of column
        indices). Defaults to :class:`~causalts.ci_tests.cca_gpu.CCAGPU`.

    Notes
    -----
    The adapter deliberately has no ``batch_test``: batching is defined over
    scalar column pairs and does not carry over to blocks of varying width, so
    skeleton discovery takes its sequential path. Results are identical; only
    throughput differs.
    """

    def __init__(self, df, groups, inner_cit=None, **kwargs):
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame.")
        self.group_names, self.group_cols = normalize_groups(groups, list(df.columns))
        # Only grouped columns are ever tested, so the expansion carries just
        # those — ungrouped ones may be non-numeric. Blocks are re-indexed.
        used = sorted({c for block in self.group_cols for c in block})
        position = {col: i for i, col in enumerate(used)}
        self._block_pos = [[position[c] for c in block] for block in self.group_cols]
        self._source = df.iloc[:, used].reset_index(drop=True)
        self._width = len(used)

        if inner_cit is None:
            from ..ci_tests.cca_gpu import CCAGPU

            inner_cit = CCAGPU(data=np.zeros((2, 2)))
        self.inner_cit = inner_cit

        # Lag structure, announced by set_lag_structure() during discovery
        self._lags = [0]
        self._n_vars = len(self.group_names)
        self._group_embedded = None
        self._col_map = None
        super().__init__(data=None, method="vector", **kwargs)

    @property
    def data(self):
        return self._group_embedded

    @data.setter
    def data(self, d):
        """Receive the group-level embedded matrix built by the discovery run."""
        self._group_embedded = d
        self._has_nan = bool(np.isnan(d).any()) if d is not None else False
        self._col_map = None
        if d is not None:
            self.sample_size, self.num_features = d.shape

    def set_lag_structure(self, n_vars, lags):
        """Record the caller's embedding: ``n_vars`` per lag block, over ``lags``."""
        self._n_vars = int(n_vars)
        self._lags = list(lags)
        self._col_map = None

    def _resolve_lags(self, n_cols):
        """Infer which lags a group-level matrix of ``n_cols`` columns holds.

        CDNOTS+ deepens the embedding between its two phases without
        re-announcing it, so the declared lags apply only while the block count
        still matches; otherwise the blocks are a contiguous lag range.
        """
        if self._n_vars <= 0 or n_cols % self._n_vars:
            raise ValueError(
                f"Group-level matrix has {n_cols} columns, not a multiple of the "
                f"{self._n_vars} variables per lag block."
            )
        n_blocks = n_cols // self._n_vars
        return (
            list(self._lags) if n_blocks == len(self._lags) else list(range(n_blocks))
        )

    def _build(self):
        """Expand the source data to the embedded, per-group column layout."""
        if self._group_embedded is None:
            raise RuntimeError(
                "VectorCIT has no data yet — assign the group-level embedded "
                "matrix to .data before running tests."
            )
        n_groups = len(self.group_names)
        n_c = self._n_vars - n_groups
        if n_c < 0:
            raise ValueError(
                f"Lag structure reports {self._n_vars} variables per lag block, "
                f"fewer than the {n_groups} groups defined."
            )
        lags = self._resolve_lags(self._group_embedded.shape[1])
        n_lags, d, n_rows = len(lags), self._width, self._group_embedded.shape[0]

        # Mirror the embedding the caller performed on the group-level frame.
        # Rows are dropped from the front to align lagged copies, so keeping
        # the trailing rows reproduces that alignment for any drop count.
        embedded = pd.concat([self._source.shift(lag) for lag in lags], axis=1)
        if n_rows > embedded.shape[0]:
            raise ValueError(
                f"Group-level matrix has {n_rows} rows, more than the "
                f"{embedded.shape[0]} available in the source data."
            )
        expanded = embedded.iloc[embedded.shape[0] - n_rows :].to_numpy(dtype=float)

        # C columns have no expansion — carry them over from the group matrix
        if n_c > 0:
            c_idx = [
                lag_i * self._n_vars + n_groups + j
                for lag_i in range(n_lags)
                for j in range(n_c)
            ]
            expanded = np.hstack([expanded, self._group_embedded[:, c_idx]])

        col_map = {}
        for i in range(self._n_vars * n_lags):
            lag_i, var = divmod(i, self._n_vars)
            if var < n_groups:
                col_map[i] = [lag_i * d + c for c in self._block_pos[var]]
            else:
                col_map[i] = [d * n_lags + lag_i * n_c + (var - n_groups)]

        self._col_map = col_map
        self.inner_cit.data = expanded

    def node_columns(self, nodes):
        """Map group-level node indices to expanded-matrix column indices."""
        if self._col_map is None:
            self._build()
        if nodes is None:
            return []
        if isinstance(nodes, (int, np.integer)):
            nodes = [nodes]
        cols = []
        for n in nodes:
            key = int(n)
            if key not in self._col_map:
                raise KeyError(f"Node {key} is outside the group-level layout.")
            cols.extend(self._col_map[key])
        return cols

    def __call__(self, X, Y, condition_set=None):
        """Test vector node ``X`` against vector node ``Y`` given a node set."""
        self.n_tests += 1
        result = self.inner_cit(
            self.node_columns(X),
            self.node_columns(Y),
            self.node_columns(condition_set),
        )
        self.n_actual_tests = self.inner_cit.n_actual_tests
        return result
