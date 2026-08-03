# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the unified edge-confidence accessor on CausalResult."""

import numpy as np
import pandas as pd
import pytest

from causalts.cdnots.phase3_utils import run_cdnots
from causalts.cdnots.result import CdnotsResult
from causalts.cedar.discovery import run_cedar
from causalts.ci_tests import ParCorrGPU

DEVICE = "cpu"


def _ci():
    return ParCorrGPU(np.zeros((2, 2)), device=DEVICE)


# ---------------------------------------------------------------------------
# CEDAR: intrinsic p-value source
# ---------------------------------------------------------------------------


def test_cedar_edge_confidence_from_pvalues(small_df):
    res = run_cedar(
        df=small_df, ci_test=_ci(), max_lag=2, include_C=False, verbose=False
    )
    assert res.confidence_source() == "1 - pvalue_matrix"

    conf = res.edge_confidence()
    assert conf.shape == res.cg_tig.shape
    # In [0, 1]; zero where there is no edge.
    assert np.all((conf >= 0) & (conf <= 1))
    assert np.all(conf[res.cg_tig == 0] == 0)
    # 1 - p should match the p-value matrix on present edges.
    present = res.cg_tig != 0
    if present.any():
        expected = 1.0 - np.clip(res.pvalue_matrix[present], 0, 1)
        assert np.allclose(conf[present], expected)


def test_cedar_confidence_table(small_df):
    res = run_cedar(
        df=small_df, ci_test=_ci(), max_lag=2, include_C=False, verbose=False
    )
    tbl = res.edge_confidence_table()
    assert list(tbl.columns) == [
        "cause",
        "effect",
        "lag",
        "confidence",
        "cause_idx",
        "effect_idx",
    ]
    assert len(tbl) == int((res.cg_tig != 0).sum())
    # Sorted descending by confidence.
    assert tbl["confidence"].is_monotonic_decreasing
    for _, row in tbl.iterrows():
        assert row["cause"] in res.var_names
        assert 0 <= row["confidence"] <= 1


def test_unmasked_returns_raw_scores(small_df):
    res = run_cedar(
        df=small_df, ci_test=_ci(), max_lag=2, include_C=False, verbose=False
    )
    raw = res.edge_confidence(masked=False)
    masked = res.edge_confidence(masked=True)
    # Raw may have nonzero confidence on non-edges; masked zeroes them out.
    assert raw.shape == masked.shape
    assert np.all(masked[res.cg_tig == 0] == 0)


# ---------------------------------------------------------------------------
# custom / bootstrap-style source
# ---------------------------------------------------------------------------


def test_custom_source_array(small_df):
    res = run_cdnots(
        df=small_df,
        indep_test=_ci(),
        num_lags=1,
        include_C=False,
        alpha=0.05,
        show_progress=False,
        verbose=False,
    )
    persistence = np.full(res.cg_tig.shape, 0.75)
    conf = res.edge_confidence(source=persistence)
    assert res.confidence_source(source=persistence) == "custom"
    present = res.cg_tig != 0
    assert np.allclose(conf[present], 0.75)
    assert np.all(conf[~present] == 0)


def test_custom_source_shape_mismatch(small_df):
    res = run_cdnots(
        df=small_df,
        indep_test=_ci(),
        num_lags=1,
        include_C=False,
        alpha=0.05,
        show_progress=False,
        verbose=False,
    )
    with pytest.raises(ValueError, match="shape"):
        res.edge_confidence(source=np.zeros((2, 2, 2)))


# ---------------------------------------------------------------------------
# error handling on missing intrinsic source
# ---------------------------------------------------------------------------


def test_no_source_raises_with_guidance():
    # Bare result with no confidence-bearing attributes.
    graph = np.zeros((2, 2, 2), dtype=int)
    graph[0, 1, 1] = 1
    res = CdnotsResult(
        graph=None,
        cg_tig=graph,
        pvalue_matrix=None,
        pvals=[],
        var_names=["X0", "X1"],
        num_lags=1,
        lag_list=None,
        include_C=False,
        alpha=0.05,
        priority=0,
        stable=False,
        lag_verify_stats=None,
        df=pd.DataFrame({"X0": [0.0], "X1": [0.0]}),
    )
    with pytest.raises(AttributeError, match="temporal_bootstrap"):
        res.edge_confidence()
    with pytest.raises(AttributeError, match="stability_scores"):
        res.edge_confidence(source="stability")


def test_invalid_source_name(small_df):
    res = run_cedar(
        df=small_df, ci_test=_ci(), max_lag=2, include_C=False, verbose=False
    )
    with pytest.raises(ValueError, match="source must be one of"):
        res.edge_confidence(source="bogus")


# ---------------------------------------------------------------------------
# GRACE-style gate/stability sources (synthetic, no torch training needed)
# ---------------------------------------------------------------------------


def test_grace_gate_and_stability_priority():
    from causalts.grace.result import GraceResult

    graph = np.zeros((2, 2, 2), dtype=int)
    graph[0, 1, 1] = 1
    gates = np.zeros((2, 2, 2))
    gates[0, 1, 1] = 0.9
    scores = np.zeros((2, 2, 2))
    scores[0, 1, 1] = 0.6
    df = pd.DataFrame({"X0": [0.0, 1.0], "X1": [0.0, 1.0]})

    # gate only
    r_gate = GraceResult(graph=graph, df=df, var_names=["X0", "X1"], gate_values=gates)
    assert r_gate.confidence_source() == "gate_values"
    assert r_gate.edge_confidence()[0, 1, 1] == pytest.approx(0.9)

    # stability wins over gate under "auto"
    r_both = GraceResult(
        graph=graph,
        df=df,
        var_names=["X0", "X1"],
        gate_values=gates,
        stability_scores=scores,
    )
    assert r_both.confidence_source() == "stability_scores"
    assert r_both.edge_confidence()[0, 1, 1] == pytest.approx(0.6)
    assert r_both.edge_confidence(source="gate")[0, 1, 1] == pytest.approx(0.9)
