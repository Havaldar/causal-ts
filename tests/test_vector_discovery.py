# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for vector-level (group-level) causal discovery."""

import numpy as np
import pandas as pd
import pytest

from causalts import run_cdnots, run_vector_cdnots
from causalts.ci_tests import CCAGPU, ParCorrGPU
from causalts.vector import VectorCIT, group_representatives, normalize_groups

DEVICE = "cpu"
GROUPS = {"A": ["a1", "a2"], "B": ["b1", "b2", "b3"], "C": ["c1", "c2"]}


@pytest.fixture
def vector_var_df():
    """Vector VAR(1): block A -> block B at lag 1; block C is independent."""
    rng = np.random.default_rng(0)
    T = 400
    a = rng.standard_normal((T, 2))
    b, c = np.zeros((T, 3)), np.zeros((T, 2))
    w = rng.standard_normal((2, 3))
    for t in range(1, T):
        a[t] = 0.4 * a[t - 1] + rng.standard_normal(2)
        b[t] = 0.8 * (a[t - 1] @ w) + 0.5 * rng.standard_normal(3)
        c[t] = 0.3 * c[t - 1] + rng.standard_normal(2)
    return pd.DataFrame(
        np.hstack([a, b, c]), columns=["a1", "a2", "b1", "b2", "b3", "c1", "c2"]
    )


def _edges(result):
    """Set of (cause, effect, lag) name tuples in a group-level result."""
    graph = np.asarray(result.cg_tig)
    names = list(result.var_names)
    return {
        (names[i], names[j], tau)
        for i in range(len(names))
        for j in range(len(names))
        for tau in range(graph.shape[2])
        if graph[i, j, tau] == 1
    }


# --- group specification ---------------------------------------------------
def test_normalize_groups():
    assert normalize_groups({"A": ["x", "y"], "B": ["z"]}, ["x", "y", "z", "w"]) == (
        ["A", "B"],
        [[0, 1], [2]],
    )
    # Sequences are auto-named, and columns may be given positionally
    assert normalize_groups([[0, 1], [3]], ["x", "y", "z", "w"]) == (
        ["G0", "G1"],
        [[0, 1], [3]],
    )


def test_normalize_groups_rejects_bad_specs():
    with pytest.raises(ValueError, match="disjoint"):
        normalize_groups({"A": ["x", "y"], "B": ["y"]}, ["x", "y", "z"])
    with pytest.raises(ValueError, match="unknown column"):
        normalize_groups({"A": ["nope"]}, ["x", "y"])
    with pytest.raises(ValueError, match="empty"):
        normalize_groups({"A": []}, ["x"])
    with pytest.raises(ValueError):
        normalize_groups({}, ["x"])


def test_group_representatives_shape_and_nan_propagation():
    df = pd.DataFrame(
        np.random.default_rng(0).standard_normal((50, 4)), columns=list("abcd")
    )
    df.iloc[3, 1] = np.nan
    names, blocks = normalize_groups(
        {"A": ["a", "b"], "B": ["c", "d"]}, list(df.columns)
    )
    rep = group_representatives(df, blocks, names)
    assert rep.shape == (50, 2) and list(rep.columns) == ["A", "B"]
    # A row missing anywhere in a group is missing for the whole node
    assert np.isnan(rep.iloc[3, 0]) and not np.isnan(rep.iloc[3, 1])


# --- the CI adapter --------------------------------------------------------
def test_vector_cit_maps_nodes_to_column_blocks():
    df = pd.DataFrame(
        np.random.default_rng(0).standard_normal((40, 3)), columns=["a1", "a2", "b1"]
    )
    ci = VectorCIT(df, {"A": ["a1", "a2"], "B": ["b1"]})
    ci.set_lag_structure(n_vars=2, lags=[0, 1])  # 2 groups, no C -> 4 nodes
    ci.data = np.zeros((38, 4))

    assert ci.node_columns(0) == [0, 1]  # A at lag 0
    assert ci.node_columns(1) == [2]  # B at lag 0
    assert ci.node_columns(2) == [3, 4]  # A at lag 1
    with pytest.raises(KeyError):
        ci.node_columns(99)


def test_vector_cit_passes_c_columns_through():
    df = pd.DataFrame(
        np.random.default_rng(0).standard_normal((40, 3)), columns=["a1", "a2", "b1"]
    )
    ci = VectorCIT(df, {"A": ["a1", "a2"], "B": ["b1"]})
    ci.set_lag_structure(n_vars=3, lags=[0, 1])  # 2 groups + one C column
    ci.data = np.tile(np.arange(6, dtype=float), (38, 1))
    assert len(ci.node_columns(2)) == 1  # the C node stays one-dimensional


def test_vector_cit_rejects_unusable_data():
    df = pd.DataFrame(
        np.random.default_rng(0).standard_normal((30, 2)), columns=["a", "b"]
    )
    ci = VectorCIT(df, {"A": ["a"], "B": ["b"]})
    with pytest.raises(RuntimeError, match="no data"):
        ci(0, 1)
    ci.set_lag_structure(n_vars=2, lags=[0, 1])
    ci.data = np.zeros((28, 5))  # 5 is not a multiple of 2
    with pytest.raises(ValueError, match="multiple"):
        ci(0, 1)


# --- end-to-end discovery --------------------------------------------------
def test_recovers_vector_edges(vector_var_df):
    res = run_vector_cdnots(vector_var_df, GROUPS, num_lags=1, include_C=False)
    assert res.var_names == ["A", "B", "C"]
    assert res.cg_tig.shape == (3, 3, 2)
    assert res.groups == GROUPS
    # A -> B at lag 1, plus the two autoregressive self-loops; the independent
    # block C picks up no cross-block edges.
    assert _edges(res) == {("A", "A", 1), ("A", "B", 1), ("C", "C", 1)}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_lags": 1, "include_C": True},  # C node in the graph
        {"num_lags": 1, "include_C": False, "algorithm": "cdnots+"},
        {"lag_list": [1, 2], "include_C": False},
        {"num_lags": 1, "include_C": False, "impute": "pairwise_complete"},
    ],
)
def test_recovery_across_configurations(vector_var_df, kwargs):
    res = run_vector_cdnots(vector_var_df, GROUPS, **kwargs)
    assert ("A", "B", 1) in _edges(res)


def test_width_one_groups_match_column_level_discovery():
    """Groups of width 1 must behave like ordinary scalar nodes."""
    rng = np.random.default_rng(5)
    T = 300
    x = rng.standard_normal(T)
    y = np.zeros(T)
    for t in range(1, T):
        y[t] = 0.8 * x[t - 1] + 0.3 * rng.standard_normal()
    df = pd.DataFrame({"x": x, "y": y})

    vector_res = run_vector_cdnots(
        df, {"x": ["x"], "y": ["y"]}, num_lags=1, include_C=False
    )
    scalar_res = run_cdnots(
        df, ParCorrGPU(np.zeros((2, 2)), device=DEVICE), num_lags=1, include_C=False
    )
    np.testing.assert_array_equal(vector_res.cg_tig, scalar_res.cg_tig)


def test_custom_inner_ci_test(vector_var_df):
    ci = CCAGPU(np.zeros((2, 2)), device=DEVICE)
    res = run_vector_cdnots(
        vector_var_df, GROUPS, indep_test=ci, num_lags=1, include_C=False
    )
    assert ci.n_actual_tests > 0
    assert ("A", "B", 1) in _edges(res)


def test_missing_values(vector_var_df):
    df = vector_var_df.copy()
    df.iloc[10:15, 1] = np.nan
    res = run_vector_cdnots(df, GROUPS, num_lags=1, include_C=False)
    assert ("A", "B", 1) in _edges(res)


def test_ungrouped_columns_are_ignored_even_if_non_numeric(vector_var_df):
    df = vector_var_df.copy()
    df["label"] = ["batch-a"] * len(df)
    res = run_vector_cdnots(df, GROUPS, num_lags=1, include_C=False)
    assert res.var_names == ["A", "B", "C"]
    assert ("A", "B", 1) in _edges(res)


def test_group_columns_need_not_be_ordered(vector_var_df):
    reordered = {"B": ["b3", "b1", "b2"], "A": ["a2", "a1"], "C": ["c1", "c2"]}
    res = run_vector_cdnots(vector_var_df, reordered, num_lags=1, include_C=False)
    assert res.var_names == ["B", "A", "C"]
    assert ("A", "B", 1) in _edges(res)


def test_sequence_groups_get_default_names(vector_var_df):
    res = run_vector_cdnots(
        vector_var_df,
        [["a1", "a2"], ["b1", "b2", "b3"], ["c1", "c2"]],
        num_lags=1,
        include_C=False,
    )
    assert res.var_names == ["G0", "G1", "G2"]
    assert ("G0", "G1", 1) in _edges(res)


def test_invalid_arguments(vector_var_df):
    with pytest.raises(ValueError, match="algorithm"):
        run_vector_cdnots(vector_var_df, GROUPS, algorithm="nope")
    with pytest.raises(ValueError, match="impute"):
        run_vector_cdnots(vector_var_df, GROUPS, impute="var_em")
    with pytest.raises(TypeError):
        run_vector_cdnots(np.zeros((10, 2)), {"A": [0], "B": [1]})
