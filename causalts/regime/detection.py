# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Regime detection strategies."""

from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd


class RegimeDetector(Protocol):
    """Protocol for regime assignment strategies.

    Any object with an ``assign(df)`` method returning one integer label per
    row can be passed as ``detector`` to
    :func:`~causalts.regime.run_regime_discovery`. The detectors in
    ``causalts.regime`` implement this protocol; they do not subclass it.
    """

    def assign(self, df: pd.DataFrame) -> np.ndarray:
        """Return int array of length T with labels in [0, n_regimes)."""
        ...


class QuantileRegimeDetector:
    """Assign regimes by quantile thresholds of a summary statistic.

    Each row is reduced to one number (``stat`` across ``columns``), and the
    rows are split into ``n_regimes`` equal-count bins by the quantiles of
    that number: label 0 holds the lowest values, label ``n_regimes - 1`` the
    highest. Labels are per row, so consecutive rows can change regime.

    This is the default detector of
    :func:`~causalts.regime.run_regime_discovery`.

    Parameters
    ----------
    n_regimes : int
        Number of quantile bins.
    columns : list of int or str, or None
        Columns the statistic is computed over. None = all columns.
    stat : str
        Row statistic: ``"mean"``, ``"max"`` or ``"sum"``.
    """

    def __init__(
        self,
        n_regimes: int = 3,
        columns: list[int | str] | None = None,
        stat: str = "mean",
    ):
        self.n_regimes = n_regimes
        self.columns = columns
        self.stat = stat

    def assign(self, df: pd.DataFrame) -> np.ndarray:
        """Label each row by the quantile bin of its statistic.

        Parameters
        ----------
        df : DataFrame
            Data of shape ``(T, d)``.

        Returns
        -------
        ndarray
            ``int32`` array of length T with labels in ``[0, n_regimes)``.

        Raises
        ------
        ValueError
            If ``stat`` is not one of the supported values.
        """
        if self.columns is not None:
            sub = df[self.columns]
        else:
            sub = df

        if self.stat == "mean":
            indicator = sub.mean(axis=1)
        elif self.stat == "max":
            indicator = sub.max(axis=1)
        elif self.stat == "sum":
            indicator = sub.sum(axis=1)
        else:
            raise ValueError(f"Unknown stat: {self.stat!r}")

        thresholds = np.nanquantile(
            indicator, np.linspace(0, 1, self.n_regimes + 1)[1:-1]
        )
        return np.digitize(indicator, thresholds).astype(np.int32)


class ColumnRegimeDetector:
    """Assign regimes from an explicit indicator array or column name.

    Use this when the regimes are already known (for example a policy flag or
    an exogenous state variable). The labels are passed through as given: they
    are cast to ``int32`` but not validated or renumbered, so they should
    already be integers in ``[0, n_regimes)``.

    Parameters
    ----------
    indicator : ndarray or str
        Either an array of length T with one label per row, or the name of a
        column of the DataFrame passed to :meth:`assign` that holds the labels.
    n_regimes : int or None
        Number of regimes the labels span. Stored for reference only; it is
        not used to check the labels.
    """

    def __init__(self, indicator: np.ndarray | str, n_regimes: int | None = None):
        self._indicator = indicator
        self._n_regimes = n_regimes

    def assign(self, df: pd.DataFrame) -> np.ndarray:
        """Return the indicator labels as an ``int32`` array.

        Parameters
        ----------
        df : DataFrame
            Data of shape ``(T, d)``. Only read when ``indicator`` is a
            column name.

        Returns
        -------
        ndarray
            ``int32`` array of the indicator's labels, unchanged in value.
        """
        if isinstance(self._indicator, str):
            labels = df[self._indicator].values.astype(np.int32)
        else:
            labels = np.asarray(self._indicator, dtype=np.int32)
        return labels


class SeasonalRegimeDetector:
    """Assign regimes based on calendar season or month grouping.

    Requires a DataFrame with a ``DatetimeIndex``. The labels for each
    ``grouping`` are:

    - ``"season"``: 4 labels, meteorological (Northern Hemisphere) seasons:
      0 = Dec/Jan/Feb, 1 = Mar/Apr/May, 2 = Jun/Jul/Aug, 3 = Sep/Oct/Nov.
    - ``"quarter"``: 4 labels, calendar quarters: 0 = Jan-Mar, ...,
      3 = Oct-Dec.
    - ``"month"``: 12 labels, 0 = January, ..., 11 = December.

    Parameters
    ----------
    grouping : str
        ``"season"``, ``"quarter"`` or ``"month"``.
    """

    _SEASON_MAP = {
        12: 0,
        1: 0,
        2: 0,
        3: 1,
        4: 1,
        5: 1,
        6: 2,
        7: 2,
        8: 2,
        9: 3,
        10: 3,
        11: 3,
    }

    def __init__(self, grouping: str = "season"):
        self.grouping = grouping

    def assign(self, df: pd.DataFrame) -> np.ndarray:
        """Label each row by the calendar group of its timestamp.

        Parameters
        ----------
        df : DataFrame
            Data of shape ``(T, d)`` with a ``DatetimeIndex``.

        Returns
        -------
        ndarray
            ``int32`` array of length T with labels in ``[0, 4)`` for
            ``"season"`` and ``"quarter"``, or ``[0, 12)`` for ``"month"``.

        Raises
        ------
        ValueError
            If ``df`` has no ``DatetimeIndex`` or ``grouping`` is unknown.
        """
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("SeasonalRegimeDetector requires DatetimeIndex")

        if self.grouping == "season":
            return np.array(
                [self._SEASON_MAP[m] for m in df.index.month], dtype=np.int32
            )
        elif self.grouping == "month":
            return (df.index.month.values - 1).astype(np.int32)
        elif self.grouping == "quarter":
            return (df.index.quarter.values - 1).astype(np.int32)
        else:
            raise ValueError(f"Unknown grouping: {self.grouping!r}")


class ChangePointRegimeDetector:
    """Detect regimes via rolling statistic changepoints.

    Computes a rolling variance or mean of every column, averages it across
    columns, and splits the rows into ``n_regimes`` equal-count bins by the
    quantiles of that average (label 0 = lowest). The first rows, before the
    window holds ``window // 2`` observations, take the label of the first
    defined row.

    Despite the name, no changepoint test is run; for test-based detection
    see :class:`~causalts.regime.PeltRegimeDetector`,
    :class:`~causalts.regime.LeveneRegimeDetector` and the other detectors
    in ``causalts.regime``.

    Parameters
    ----------
    n_regimes : int
        Number of quantile bins.
    window : int
        Rolling window length in rows.
    stat : str
        Rolling statistic: ``"variance"`` or ``"mean"``.
    """

    def __init__(
        self,
        n_regimes: int = 3,
        window: int = 50,
        stat: str = "variance",
    ):
        self.n_regimes = n_regimes
        self.window = window
        self.stat = stat

    def assign(self, df: pd.DataFrame) -> np.ndarray:
        """Label each row by the quantile bin of its rolling statistic.

        Parameters
        ----------
        df : DataFrame
            Data of shape ``(T, d)``.

        Returns
        -------
        ndarray
            ``int32`` array of length T with labels in ``[0, n_regimes)``.

        Raises
        ------
        ValueError
            If ``stat`` is not one of the supported values.
        """
        if self.stat == "variance":
            rolling = df.rolling(self.window, min_periods=self.window // 2).var()
            indicator = rolling.mean(axis=1).bfill()
        elif self.stat == "mean":
            rolling = df.rolling(self.window, min_periods=self.window // 2).mean()
            indicator = rolling.mean(axis=1).bfill()
        else:
            raise ValueError(f"Unknown stat: {self.stat!r}")

        thresholds = np.nanquantile(
            indicator, np.linspace(0, 1, self.n_regimes + 1)[1:-1]
        )
        return np.digitize(indicator, thresholds).astype(np.int32)
