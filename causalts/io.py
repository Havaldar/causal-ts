# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Serialization and interchange for causal-ts graphs.

Discovered graphs are ``(d, d, max_lag+1)`` numpy arrays where
``graph[i, j, tau] != 0`` means variable *i* at lag *tau* causes variable *j*
at lag 0.  This module reads and writes those arrays in several formats:

* ``.json`` / ``.npz`` — lossless, self-describing round-trips that also carry
  ``var_names``, an optional ``val_matrix`` (edge strengths), and free-form
  metadata.
* ``.graphml`` / ``.gml`` — time-expanded graphs for visualization tools such
  as Gephi and Cytoscape (via NetworkX, already a core dependency).
* ``.dot`` — Graphviz source, written directly with no extra dependency.

The format is chosen from the file extension, or overridden with ``fmt=``::

    from causalts.io import save_graph, load_graph

    save_graph(res.cg_tig, "graph.json", var_names=res.var_names)
    graph = load_graph("graph.json")
    graph, names = load_graph("graph.json", return_names=True)

Result objects expose :meth:`~causalts.result.CausalResult.save` as a shortcut
that fills in ``var_names``, ``val_matrix`` and algorithm metadata for you.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

__all__ = [
    "save_graph",
    "load_graph",
    "graph_to_json",
    "graph_from_json",
    "graph_to_networkx",
    "list_formats",
]

JSON_FORMAT = "causalts-graph"
JSON_VERSION = 1

_EXT_TO_FMT = {
    ".json": "json",
    ".npz": "npz",
    ".npy": "npy",
    ".graphml": "graphml",
    ".gml": "gml",
    ".dot": "dot",
    ".gv": "dot",
}


def list_formats() -> list[str]:
    """Return the graph serialization formats supported by :func:`save_graph`."""
    return sorted(set(_EXT_TO_FMT.values()))


def _infer_fmt(path: str, fmt: str | None) -> str:
    if fmt is not None:
        fmt = fmt.lower().lstrip(".")
        if fmt not in list_formats():
            raise ValueError(f"Unknown format {fmt!r}. Supported: {list_formats()}")
        return fmt
    ext = os.path.splitext(path)[1].lower()
    if ext not in _EXT_TO_FMT:
        raise ValueError(
            f"Cannot infer format from extension {ext!r}. "
            f"Pass fmt= explicitly. Supported: {list_formats()}"
        )
    return _EXT_TO_FMT[ext]


def _nonzero_mask(graph: np.ndarray) -> np.ndarray:
    """Boolean mask of present edges, handling string-typed graphs."""
    if graph.dtype.kind in ("U", "S"):
        return graph != ""
    return graph != 0


def _default_var_names(d: int) -> list[str]:
    return [f"X{i}" for i in range(d)]


def _validate_graph(graph: np.ndarray) -> np.ndarray:
    graph = np.asarray(graph)
    if graph.ndim != 3 or graph.shape[0] != graph.shape[1]:
        raise ValueError(
            "graph must have shape (d, d, max_lag+1); " f"got {graph.shape}."
        )
    return graph


def _resolve_names(graph: np.ndarray, var_names) -> list[str]:
    d = graph.shape[0]
    if var_names is None:
        return _default_var_names(d)
    var_names = list(var_names)
    if len(var_names) == d:
        return var_names
    if len(var_names) < d:
        # CDNOTS/CEDAR append C node(s) beyond the named variables.
        extra = d - len(var_names)
        suffix = ["C"] if extra == 1 else [f"C{i + 1}" for i in range(extra)]
        return var_names + suffix
    raise ValueError(
        f"var_names has {len(var_names)} entries but graph has {d} variables."
    )


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------


def graph_to_json(
    graph: np.ndarray,
    var_names: list[str] | None = None,
    val_matrix: np.ndarray | None = None,
    metadata: dict | None = None,
    indent: int | None = 2,
) -> str:
    """Serialize a graph to a self-describing JSON string.

    Only non-zero edges are stored, so the representation is compact even for
    large sparse graphs.  ``var_names``, an optional ``val_matrix`` of edge
    strengths, and arbitrary ``metadata`` are preserved for a lossless
    round-trip via :func:`graph_from_json`.

    Parameters
    ----------
    graph : ndarray, shape (d, d, max_lag+1)
        Adjacency array. May be binary, continuous (gate/persistence values),
        or string-typed (causal-learn edge marks).
    var_names : list[str], optional
        Variable names. Defaults to ``["X0", "X1", ...]``. If fewer names than
        variables are given, trailing nonstationarity nodes are named ``C``.
    val_matrix : ndarray, optional
        Edge-strength matrix (same shape as ``graph``); stored per edge as
        ``strength``.
    metadata : dict, optional
        JSON-serializable extra fields (algorithm, alpha, ...).
    indent : int or None, default 2
        Passed to :func:`json.dumps`.

    Returns
    -------
    str
    """
    graph = _validate_graph(graph)
    names = _resolve_names(graph, var_names)
    max_lag = graph.shape[2] - 1

    if val_matrix is not None:
        val_matrix = np.asarray(val_matrix)
        if val_matrix.shape != graph.shape:
            raise ValueError(
                f"val_matrix shape {val_matrix.shape} != graph shape {graph.shape}."
            )

    edges = []
    for i, j, tau in zip(*np.where(_nonzero_mask(graph))):
        i, j, tau = int(i), int(j), int(tau)
        weight = graph[i, j, tau]
        edge: dict[str, Any] = {
            "cause": names[i],
            "effect": names[j],
            "lag": tau,
            "cause_idx": i,
            "effect_idx": j,
            "weight": weight.item() if hasattr(weight, "item") else weight,
        }
        if val_matrix is not None:
            edge["strength"] = float(val_matrix[i, j, tau])
        edges.append(edge)

    payload = {
        "format": JSON_FORMAT,
        "version": JSON_VERSION,
        "n_vars": graph.shape[0],
        "max_lag": max_lag,
        "shape": list(graph.shape),
        "dtype": str(graph.dtype),
        "var_names": names,
        "edges": edges,
    }
    if metadata:
        payload["metadata"] = metadata
    return json.dumps(payload, indent=indent, default=str)


def graph_from_json(text: str) -> tuple[np.ndarray, list[str]]:
    """Reconstruct ``(graph, var_names)`` from a :func:`graph_to_json` string.

    Returns
    -------
    graph : ndarray, shape (d, d, max_lag+1)
    var_names : list[str]
    """
    payload = json.loads(text)
    if payload.get("format") != JSON_FORMAT:
        raise ValueError(
            f"Not a causalts graph document (format={payload.get('format')!r})."
        )
    shape = tuple(payload["shape"])
    dtype = np.dtype(payload["dtype"])
    graph = np.zeros(shape, dtype=dtype)
    for edge in payload["edges"]:
        graph[edge["cause_idx"], edge["effect_idx"], edge["lag"]] = edge["weight"]
    return graph, list(payload["var_names"])


# ---------------------------------------------------------------------------
# NetworkX (time-expanded) for GraphML / GML / DOT
# ---------------------------------------------------------------------------


def _lag_node(name: str, lag: int) -> str:
    return name if lag == 0 else f"{name}_lag{lag}"


def graph_to_networkx(
    graph: np.ndarray,
    var_names: list[str] | None = None,
    val_matrix: np.ndarray | None = None,
):
    """Build a time-expanded :class:`networkx.DiGraph` for interchange/viz.

    Unlike :func:`causalts.effects.graph_bridge.graph_to_networkx`, this keeps
    every node and edge (including lag-0 cycles and C nodes) — it is meant for
    export to visualization tools, not for DoWhy's acyclic requirement.

    Each node carries ``variable`` and ``lag`` attributes; each edge carries
    ``lag``, ``weight`` and (if ``val_matrix`` is given) ``strength``.
    """
    import networkx as nx

    graph = _validate_graph(graph)
    names = _resolve_names(graph, var_names)
    max_lag = graph.shape[2] - 1
    if val_matrix is not None:
        val_matrix = np.asarray(val_matrix)

    dag = nx.DiGraph()
    for lag in range(max_lag + 1):
        for idx, name in enumerate(names):
            node = _lag_node(name, lag)
            if node not in dag:
                dag.add_node(node, variable=name, lag=lag)

    for i, j, tau in zip(*np.where(_nonzero_mask(graph))):
        i, j, tau = int(i), int(j), int(tau)
        weight = graph[i, j, tau]
        attrs = {
            "lag": tau,
            "weight": weight.item() if hasattr(weight, "item") else weight,
        }
        if val_matrix is not None:
            attrs["strength"] = float(val_matrix[i, j, tau])
        dag.add_edge(_lag_node(names[i], tau), names[j], **attrs)
    return dag


def _write_dot(graph: np.ndarray, path: str, var_names, val_matrix) -> None:
    """Write a minimal Graphviz .dot file (no pydot/pygraphviz dependency)."""
    graph = _validate_graph(graph)
    names = _resolve_names(graph, var_names)
    if val_matrix is not None:
        val_matrix = np.asarray(val_matrix)

    def _q(s: str) -> str:
        return '"' + str(s).replace('"', '\\"') + '"'

    lines = ["digraph causal_graph {", "  rankdir=LR;", "  node [shape=ellipse];"]
    for i, j, tau in zip(*np.where(_nonzero_mask(graph))):
        i, j, tau = int(i), int(j), int(tau)
        src = _lag_node(names[i], tau)
        dst = names[j]
        label = f"lag {tau}"
        if val_matrix is not None:
            label += f"\\n{float(val_matrix[i, j, tau]):.3g}"
        lines.append(f"  {_q(src)} -> {_q(dst)} [label={_q(label)}];")
    lines.append("}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# save / load dispatch
# ---------------------------------------------------------------------------


def save_graph(
    graph: np.ndarray,
    path: str,
    var_names: list[str] | None = None,
    val_matrix: np.ndarray | None = None,
    metadata: dict | None = None,
    fmt: str | None = None,
) -> str:
    """Save a causal graph to ``path`` in a format inferred from its extension.

    Parameters
    ----------
    graph : ndarray, shape (d, d, max_lag+1)
        The adjacency array to save.
    path : str
        Destination file. Extension selects the format unless ``fmt`` is given.
    var_names : list[str], optional
        Variable names (stored for json/npz/graphml/gml/dot).
    val_matrix : ndarray, optional
        Edge-strength matrix stored alongside the graph (json/npz/graphml/gml/dot).
    metadata : dict, optional
        Extra JSON-serializable fields (json/npz only).
    fmt : str, optional
        Force a format: one of :func:`list_formats`. Overrides the extension.

    Returns
    -------
    str
        The path written.

    Notes
    -----
    ``json`` and ``npz`` are lossless and round-trip with :func:`load_graph`.
    ``graphml``, ``gml`` and ``dot`` are time-expanded interchange formats for
    visualization tools and do not round-trip back to the exact 3D array.
    """
    graph = _validate_graph(graph)
    resolved = _infer_fmt(path, fmt)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    if resolved == "json":
        with open(path, "w") as f:
            f.write(graph_to_json(graph, var_names, val_matrix, metadata))
    elif resolved == "npy":
        np.save(path, graph)
    elif resolved == "npz":
        arrays = {
            "graph": graph,
            "var_names": np.array(_resolve_names(graph, var_names)),
        }
        if val_matrix is not None:
            arrays["val_matrix"] = np.asarray(val_matrix)
        if metadata:
            arrays["metadata"] = np.array(json.dumps(metadata, default=str))
        np.savez(path, **arrays)
    elif resolved in ("graphml", "gml"):
        import networkx as nx

        dag = graph_to_networkx(graph, var_names, val_matrix)
        if resolved == "graphml":
            nx.write_graphml(dag, path)
        else:
            nx.write_gml(dag, path)
    elif resolved == "dot":
        _write_dot(graph, path, var_names, val_matrix)
    else:  # pragma: no cover - guarded by _infer_fmt
        raise ValueError(f"Unsupported format {resolved!r}.")
    return path


def load_graph(
    path: str,
    fmt: str | None = None,
    return_names: bool = False,
):
    """Load a causal graph saved by :func:`save_graph` (or a plain ``.npy``).

    Parameters
    ----------
    path : str
        File to read. Extension selects the format unless ``fmt`` is given.
    fmt : str, optional
        Force a format: one of :func:`list_formats`.
    return_names : bool, default False
        If True, return ``(graph, var_names)``. ``var_names`` is ``None`` when
        the format does not store names (plain ``.npy``).

    Returns
    -------
    ndarray or tuple(ndarray, list[str] | None)

    Notes
    -----
    Only the lossless formats (``json``, ``npz``, ``npy``) can be loaded back.
    ``graphml``/``gml``/``dot`` are export-only interchange formats.
    """
    resolved = _infer_fmt(path, fmt)
    names: list[str] | None = None

    if resolved == "json":
        with open(path) as f:
            graph, names = graph_from_json(f.read())
    elif resolved == "npy":
        graph = np.load(path, allow_pickle=True)
    elif resolved == "npz":
        with np.load(path, allow_pickle=True) as data:
            graph = data["graph"]
            if "var_names" in data:
                names = list(data["var_names"])
    else:
        raise ValueError(
            f"Format {resolved!r} is export-only and cannot be loaded. "
            "Use json, npz or npy for round-trips."
        )

    return (graph, names) if return_names else graph
