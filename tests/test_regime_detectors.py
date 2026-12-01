# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the quantile, seasonal and column regime detectors."""

import numpy as np
import pandas as pd
import pytest

from causalts.regime import (
    ColumnRegimeDetector,
    QuantileRegimeDetector,
    SeasonalRegimeDetector,
)


def _assert_labels(labels, length, n_regimes):
    assert isinstance(labels, np.ndarray)
    assert labels.dtype == np.int32
    assert labels.shape == (length,)
    assert labels.min() >= 0 and labels.max() < n_regimes


# ---------------------------------------------------------------------------
# QuantileRegimeDetector
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_regimes", [2, 3, 4])
@pytest.mark.parametrize("stat", ["mean", "max", "sum"])
def test_quantile_labels_dtype_length_range(n_regimes, stat):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.standard_normal((120, 3)), columns=["a", "b", "c"])

    labels = QuantileRegimeDetector(n_regimes=n_regimes, stat=stat).assign(df)

    _assert_labels(labels, 120, n_regimes)
    assert set(labels) == set(range(n_regimes))


def test_quantile_bins_on_known_series():
    # A ramp 0..99: quartile thresholds sit at 24.75, 49.5 and 74.25, so
    # each block of 25 consecutive rows lands in its own bin, lowest first.
    df = pd.DataFrame({"x": np.arange(100.0)})

    labels = QuantileRegimeDetector(n_regimes=4).assign(df)

    np.testing.assert_array_equal(labels, np.repeat(np.arange(4), 25))


def test_quantile_bins_follow_the_value_not_the_position():
    # Bins are by value, so a high-then-low series is labelled high-then-low.
    df = pd.DataFrame({"x": np.r_[np.full(10, 5.0), np.full(10, -5.0)]})

    labels = QuantileRegimeDetector(n_regimes=2).assign(df)

    np.testing.assert_array_equal(labels, np.r_[np.ones(10), np.zeros(10)])


@pytest.mark.parametrize(
    "stat, expected",
    [
        ("mean", [0, 0, 1, 1]),  # row means 1, 2, 3, 4
        ("max", [0, 1, 0, 1]),  # row maxes 2, 4, 3, 5
        ("sum", [0, 0, 1, 1]),  # row sums 2, 4, 6, 8
    ],
)
def test_quantile_stat_reduces_each_row(stat, expected):
    df = pd.DataFrame({"a": [0.0, 0.0, 3.0, 3.0], "b": [2.0, 4.0, 3.0, 5.0]})

    labels = QuantileRegimeDetector(n_regimes=2, stat=stat).assign(df)

    np.testing.assert_array_equal(labels, expected)


@pytest.mark.parametrize("columns", [["a"], [0]])
def test_quantile_columns_restricts_the_statistic(columns):
    # "a" rises and "b" falls; over both the mean is constant, so the labels
    # come from "a" alone only if ``columns`` is honoured.
    df = pd.DataFrame({"a": np.arange(10.0), "b": -np.arange(10.0)})
    if columns == [0]:
        df.columns = [0, 1]

    labels = QuantileRegimeDetector(n_regimes=2, columns=columns).assign(df)

    np.testing.assert_array_equal(labels, np.repeat([0, 1], 5))


def test_quantile_unknown_stat_raises():
    df = pd.DataFrame({"x": np.arange(10.0)})

    with pytest.raises(ValueError, match="Unknown stat"):
        QuantileRegimeDetector(stat="median").assign(df)


# ---------------------------------------------------------------------------
# SeasonalRegimeDetector
# ---------------------------------------------------------------------------


@pytest.fixture
def monthly_df():
    """One row on the first of every month of 2021, January first."""
    index = pd.date_range("2021-01-01", periods=12, freq="MS")
    return pd.DataFrame({"x": np.arange(12.0)}, index=index)


@pytest.mark.parametrize(
    "grouping, expected",
    [
        #           J  F  M  A  M  J  J  A  S  O  N  D
        ("season", [0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 0]),
        ("quarter", [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]),
        ("month", list(range(12))),
    ],
)
def test_seasonal_labels_per_grouping(monthly_df, grouping, expected):
    labels = SeasonalRegimeDetector(grouping=grouping).assign(monthly_df)

    _assert_labels(labels, 12, 12 if grouping == "month" else 4)
    np.testing.assert_array_equal(labels, expected)


def test_seasonal_default_grouping_is_season(monthly_df):
    np.testing.assert_array_equal(
        SeasonalRegimeDetector().assign(monthly_df),
        SeasonalRegimeDetector(grouping="season").assign(monthly_df),
    )


def test_seasonal_uses_the_timestamp_not_the_row_position():
    index = pd.DatetimeIndex(["2021-12-31", "2021-03-01", "2021-07-15"])
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=index)

    labels = SeasonalRegimeDetector(grouping="season").assign(df)

    np.testing.assert_array_equal(labels, [0, 1, 2])


def test_seasonal_requires_datetime_index():
    df = pd.DataFrame({"x": np.arange(12.0)})

    with pytest.raises(ValueError, match="DatetimeIndex"):
        SeasonalRegimeDetector().assign(df)


def test_seasonal_unknown_grouping_raises(monthly_df):
    with pytest.raises(ValueError, match="Unknown grouping"):
        SeasonalRegimeDetector(grouping="week").assign(monthly_df)


# ---------------------------------------------------------------------------
# ColumnRegimeDetector
# ---------------------------------------------------------------------------


def test_column_from_array_passes_labels_through():
    df = pd.DataFrame({"x": np.arange(6.0)})
    indicator = np.array([0, 0, 1, 1, 2, 2])

    labels = ColumnRegimeDetector(indicator, n_regimes=3).assign(df)

    _assert_labels(labels, 6, 3)
    np.testing.assert_array_equal(labels, indicator)


def test_column_from_column_name():
    df = pd.DataFrame({"x": np.arange(6.0), "state": [1, 1, 0, 0, 1, 0]})

    labels = ColumnRegimeDetector("state").assign(df)

    _assert_labels(labels, 6, 2)
    np.testing.assert_array_equal(labels, [1, 1, 0, 0, 1, 0])


def test_column_casts_float_and_list_labels_to_int32():
    df = pd.DataFrame({"x": np.arange(4.0), "state": [0.0, 1.0, 1.0, 0.0]})

    from_column = ColumnRegimeDetector("state").assign(df)
    from_list = ColumnRegimeDetector([0, 1, 1, 0]).assign(df)

    for labels in (from_column, from_list):
        assert labels.dtype == np.int32
        np.testing.assert_array_equal(labels, [0, 1, 1, 0])


def test_column_missing_column_raises():
    df = pd.DataFrame({"x": np.arange(4.0)})

    with pytest.raises(KeyError):
        ColumnRegimeDetector("state").assign(df)
