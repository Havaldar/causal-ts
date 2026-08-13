# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Vector-level (group-level) causal discovery."""

from __future__ import annotations

import pandas as pd

from ..cdnots.phase3_utils import run_cdnots, run_cdnots_plus
from .grouping import VectorCIT, group_representatives, normalize_groups

_ALGORITHMS = {"cdnots": run_cdnots, "cdnots+": run_cdnots_plus}


def run_vector_cdnots(
    df,
    groups,
    indep_test=None,
    num_lags=1,
    algorithm="cdnots",
    **kwargs,
):
    """Run CDNOTS over vector nodes — groups of columns tested as one unit.

    Use this when the columns are not themselves the causal objects: the
    tenors of a yield curve, the axes of a sensor, the dimensions of an
    embedding. Discovery runs on a group-level matrix with one slot per vector
    node, while every CI test is expanded back to the full column blocks by
    :class:`~causalts.vector.grouping.VectorCIT`.

    Parameters
    ----------
    df : pd.DataFrame, shape (T, d)
        Time series data. Columns are the *members* of the vector nodes.
    groups : Mapping or Sequence
        ``{node_name: [col, ...]}`` or a sequence of column lists (auto-named
        ``G0``, ``G1``, ...). Columns must not repeat across groups; columns in
        no group are ignored. Width-1 groups behave as ordinary scalar nodes.
    indep_test : CIT_Base, optional
        A CI test accepting vector-valued ``X`` and ``Y``. Defaults to
        :class:`~causalts.ci_tests.cca_gpu.CCAGPU` (partial canonical
        correlation).
    num_lags : int, optional
        Maximum lag for the time embedding. Default 1.
    algorithm : {"cdnots", "cdnots+"}, optional
        Which skeleton phase to run. Default ``"cdnots"``.
    **kwargs
        Forwarded to :func:`~causalts.run_cdnots` /
        :func:`~causalts.run_cdnots_plus` (``alpha``, ``include_C``,
        ``lag_list``, ``max_degree``, ``background_knowledge``, ...).

    Returns
    -------
    CdnotsResult
        Graph over the vector nodes: ``var_names`` holds the group names and
        ``cg_tig`` is indexed by group, not column. ``result.groups`` carries
        the resolved ``{name: [column names]}`` mapping.

    Raises
    ------
    ValueError
        If the group spec is empty, names unknown columns, repeats a column,
        or if a model-based ``impute`` strategy is requested (it would impute
        the group stand-ins, not the member columns).

    Notes
    -----
    A ``p``-wide against ``q``-wide test spends ``p * q`` degrees of freedom
    before the conditioning set, so wide blocks on short series lose power
    quickly — narrow the blocks or drop lags rather than raising ``alpha``.

    Examples
    --------
    >>> res = run_vector_cdnots(  # doctest: +SKIP
    ...     df, {"A": ["a1", "a2"], "B": ["b1", "b2", "b3"]}, num_lags=1
    ... )
    >>> res.var_names  # doctest: +SKIP
    ['A', 'B']
    """
    if algorithm not in _ALGORITHMS:
        raise ValueError(
            f"algorithm must be one of {sorted(_ALGORITHMS)}, got {algorithm!r}"
        )
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if kwargs.get("impute") in ("var_em", "causal_iterative"):
        raise ValueError(
            f"impute={kwargs['impute']!r} is not supported for vector discovery: "
            "it would impute the group stand-ins, leaving the member columns "
            "the CI tests actually read untouched. Impute df beforehand, or use "
            "impute='pairwise_complete'."
        )

    columns = list(df.columns)
    names, blocks = normalize_groups(groups, columns)
    ci = VectorCIT(df=df, groups=groups, inner_cit=indep_test)

    # discrete_cols=[] opts out of auto-detection: the stand-ins are continuous
    # projections, and blocks are tested as whole vectors anyway.
    kwargs.setdefault("discrete_cols", [])
    result = _ALGORITHMS[algorithm](
        df=group_representatives(df, blocks, names),
        indep_test=ci,
        num_lags=num_lags,
        **kwargs,
    )
    result.groups = {
        name: [columns[c] for c in block] for name, block in zip(names, blocks)
    }
    return result
