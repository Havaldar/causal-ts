# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for graph serialization / interchange (causalts.io)."""

import json

import numpy as np
import pytest

from causalts.io import (
    graph_from_json,
    graph_to_json,
    graph_to_networkx,
    list_formats,
    load_graph,
    save_graph,
)


@pytest.fixture
def binary_graph():
    """3-var, max_lag=2 binary graph with a few edges."""
    g = np.zeros((3, 3, 3), dtype=int)
    g[0, 1, 1] = 1  # X0(t-1) -> X1
    g[1, 2, 1] = 1  # X1(t-1) -> X2
    g[2, 2, 2] = 1  # X2(t-2) -> X2 (self, lag 2)
    g[0, 2, 0] = 1  # contemporaneous X0 -> X2
    return g


@pytest.fixture
def float_graph():
    """Continuous-valued graph (e.g. gate/persistence values)."""
    g = np.zeros((2, 2, 2), dtype=float)
    g[0, 1, 1] = 0.87
    g[1, 0, 0] = 0.42
    return g


# ---------------------------------------------------------------------------
# JSON round-trips
# ---------------------------------------------------------------------------


def test_json_roundtrip_binary(binary_graph):
    text = graph_to_json(binary_graph, var_names=["A", "B", "C"])
    graph, names = graph_from_json(text)
    assert np.array_equal(graph, binary_graph)
    assert names == ["A", "B", "C"]
    assert graph.dtype == binary_graph.dtype


def test_json_roundtrip_float_preserves_values(float_graph):
    graph, _ = graph_from_json(graph_to_json(float_graph))
    assert np.allclose(graph, float_graph)
    assert graph.dtype == float_graph.dtype


def test_json_only_stores_nonzero_edges(binary_graph):
    payload = json.loads(graph_to_json(binary_graph))
    assert len(payload["edges"]) == int((binary_graph != 0).sum())
    assert payload["max_lag"] == 2
    assert payload["n_vars"] == 3


def test_json_default_var_names(binary_graph):
    _, names = graph_from_json(graph_to_json(binary_graph))
    assert names == ["X0", "X1", "X2"]


def test_json_appends_c_node_when_names_short():
    g = np.zeros((3, 3, 2), dtype=int)
    text = graph_to_json(g, var_names=["X0", "X1"])
    names = json.loads(text)["var_names"]
    assert names == ["X0", "X1", "C"]


def test_json_carries_val_matrix_and_metadata(binary_graph):
    vm = np.random.default_rng(0).random(binary_graph.shape)
    text = graph_to_json(binary_graph, val_matrix=vm, metadata={"algorithm": "cdnots"})
    payload = json.loads(text)
    assert payload["metadata"]["algorithm"] == "cdnots"
    for edge in payload["edges"]:
        expected = vm[edge["cause_idx"], edge["effect_idx"], edge["lag"]]
        assert edge["strength"] == pytest.approx(expected)


def test_graph_from_json_rejects_foreign_document():
    with pytest.raises(ValueError, match="causalts graph"):
        graph_from_json(json.dumps({"format": "something-else"}))


# ---------------------------------------------------------------------------
# save/load dispatch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ext", ["json", "npz", "npy"])
def test_save_load_roundtrip(binary_graph, tmp_path, ext):
    path = str(tmp_path / f"graph.{ext}")
    save_graph(binary_graph, path, var_names=["A", "B", "C"])
    graph = load_graph(path)
    assert np.array_equal(graph, binary_graph)


@pytest.mark.parametrize("ext", ["json", "npz"])
def test_save_load_returns_names(binary_graph, tmp_path, ext):
    path = str(tmp_path / f"graph.{ext}")
    save_graph(binary_graph, path, var_names=["A", "B", "C"])
    graph, names = load_graph(path, return_names=True)
    assert np.array_equal(graph, binary_graph)
    assert names == ["A", "B", "C"]


def test_load_npy_has_no_names(binary_graph, tmp_path):
    path = str(tmp_path / "graph.npy")
    save_graph(binary_graph, path)
    _, names = load_graph(path, return_names=True)
    assert names is None


def test_fmt_override(binary_graph, tmp_path):
    path = str(tmp_path / "graph.data")
    save_graph(binary_graph, path, fmt="json")
    assert np.array_equal(load_graph(path, fmt="json"), binary_graph)


def test_save_creates_parent_dirs(binary_graph, tmp_path):
    path = str(tmp_path / "nested" / "dir" / "graph.json")
    save_graph(binary_graph, path)
    assert np.array_equal(load_graph(path), binary_graph)


def test_unknown_extension_raises(binary_graph, tmp_path):
    with pytest.raises(ValueError, match="infer format"):
        save_graph(binary_graph, str(tmp_path / "graph.bogus"))


def test_unknown_fmt_raises(binary_graph, tmp_path):
    with pytest.raises(ValueError, match="Unknown format"):
        save_graph(binary_graph, str(tmp_path / "g.json"), fmt="xml")


def test_non_square_graph_rejected(tmp_path):
    with pytest.raises(ValueError, match="shape"):
        save_graph(np.zeros((3, 2, 2)), str(tmp_path / "g.json"))


# ---------------------------------------------------------------------------
# interchange (export-only) formats
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ext", ["graphml", "gml", "dot"])
def test_export_formats_write_file(binary_graph, tmp_path, ext):
    path = str(tmp_path / f"graph.{ext}")
    save_graph(binary_graph, path, var_names=["A", "B", "C"])
    with open(path) as f:
        content = f.read()
    assert len(content) > 0


def test_export_formats_not_loadable(binary_graph, tmp_path):
    path = str(tmp_path / "graph.graphml")
    save_graph(binary_graph, path)
    with pytest.raises(ValueError, match="export-only"):
        load_graph(path)


def test_graph_to_networkx_structure(binary_graph):
    dag = graph_to_networkx(binary_graph, var_names=["A", "B", "C"])
    # X0(t-1) -> X1 becomes A_lag1 -> B
    assert dag.has_edge("A_lag1", "B")
    assert dag.has_edge("A", "C")  # contemporaneous
    assert dag.edges["A_lag1", "B"]["lag"] == 1


def test_networkx_edge_carries_strength(float_graph):
    vm = np.zeros_like(float_graph)
    vm[0, 1, 1] = 3.14
    dag = graph_to_networkx(float_graph, val_matrix=vm)
    assert dag.edges["X0_lag1", "X1"]["strength"] == pytest.approx(3.14)


def test_dot_contains_edges(binary_graph, tmp_path):
    path = str(tmp_path / "graph.dot")
    save_graph(binary_graph, path, var_names=["A", "B", "C"])
    with open(path) as f:
        content = f.read()
    assert "digraph" in content
    assert '"A_lag1" -> "B"' in content


# ---------------------------------------------------------------------------
# misc
# ---------------------------------------------------------------------------


def test_list_formats():
    fmts = list_formats()
    for f in ("json", "npz", "npy", "graphml", "gml", "dot"):
        assert f in fmts


# ---------------------------------------------------------------------------
# CausalResult.save integration
# ---------------------------------------------------------------------------


def test_result_save_roundtrip(small_df, tmp_path):
    import numpy as np

    from causalts.cdnots.phase3_utils import run_cdnots
    from causalts.ci_tests import ParCorrGPU

    ci = ParCorrGPU(np.zeros((2, 2)), device="cpu")
    res = run_cdnots(
        df=small_df,
        indep_test=ci,
        num_lags=1,
        include_C=False,
        alpha=0.05,
        show_progress=False,
        verbose=False,
    )
    path = str(tmp_path / "result.json")
    res.save(path, metadata={"note": "smoke"})

    graph, names = load_graph(path, return_names=True)
    assert np.array_equal(graph, res.cg_tig)
    assert names == list(res.var_names)

    payload = json.loads(open(path).read())
    assert payload["metadata"]["algorithm"] == "CdnotsResult"
    assert payload["metadata"]["note"] == "smoke"
