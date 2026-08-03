# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import numpy as np


class CausalResult:
    """Base result object for all causal discovery algorithms.

    Subclasses must set at minimum:

    * ``cg_tig`` — np.ndarray of shape ``(d, d, max_lag+1)``
    * ``var_names`` — list of variable name strings
    * ``_df`` — the original input DataFrame (used by the DoWhy bridge)

    All plotting and DoWhy bridge methods are inherited automatically.
    """

    cg_tig: np.ndarray
    var_names: list[str]

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # Ensure every concrete subclass has _scm_cache as an instance dict,
        # not shared at the class level. Subclasses set self._scm_cache = {}
        # in their own __init__; this guard catches any that forget.
        original_init = cls.__init__

        def _patched_init(self, *args, **kw):
            original_init(self, *args, **kw)
            if not hasattr(self, "_scm_cache"):
                self._scm_cache = {}

        cls.__init__ = _patched_init

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def plot(self, var_names=None, **kwargs):
        from .plotting._core import plot_graph

        return plot_graph(
            graph=self.cg_tig,
            var_names=list(var_names or self.var_names),
            **kwargs,
        )

    # ------------------------------------------------------------------
    # DoWhy bridge
    # ------------------------------------------------------------------

    def _bridge(self):
        from .effects.wrap import wrap_graph

        return wrap_graph(self.cg_tig, self._df, self.var_names)

    def estimate_effect(self, treatment, outcome, treatment_lag=1, **kwargs):
        return self._bridge().estimate_effect(
            treatment, outcome, treatment_lag, **kwargs
        )

    def fit_scm(self, mechanism_type="auto", force=False):
        if not force and mechanism_type in self._scm_cache:
            return self._scm_cache[mechanism_type]
        result = self._bridge().fit_scm(mechanism_type=mechanism_type)
        self._scm_cache[mechanism_type] = result
        return result

    def counterfactual(self, intervention, target, mechanism_type="auto"):
        from .effects.scm import counterfactual

        scm, _, lagged_df = self.fit_scm(mechanism_type=mechanism_type)
        return counterfactual(scm, lagged_df, intervention=intervention, target=target)

    def attribute_anomaly(self, anomaly, target, mechanism_type="auto", n_samples=2000):
        from .effects.root_cause import attribute_anomaly

        scm, _, lagged_df = self.fit_scm(mechanism_type=mechanism_type)
        return attribute_anomaly(
            scm, lagged_df, anomaly=anomaly, target=target, n_samples=n_samples
        )

    def falsify(self, **kwargs):
        return self._bridge().falsify(**kwargs)

    def refute_structure(self, **kwargs):
        return self._bridge().refute_structure(**kwargs)

    def evaluate_model(self, mechanism_type="auto", **kwargs):
        return self._bridge().evaluate_model(mechanism_type=mechanism_type, **kwargs)

    def arrow_strength(self, target, **kwargs):
        return self._bridge().arrow_strength(target, **kwargs)

    def causal_influence(self, target, **kwargs):
        return self._bridge().causal_influence(target, **kwargs)

    def parent_relevance(self, target, **kwargs):
        return self._bridge().parent_relevance(target, **kwargs)

    def distribution_change(self, data_new, target, **kwargs):
        return self._bridge().distribution_change(data_new, target, **kwargs)

    def summary(self, mechanism_type="linear", top_k=5):
        return self._bridge().summary(mechanism_type=mechanism_type, top_k=top_k)

    # ------------------------------------------------------------------
    # Edge confidence
    # ------------------------------------------------------------------

    _CONFIDENCE_SOURCES = ("auto", "stability", "gate", "pvalue")

    def _padded_var_names(self) -> list[str]:
        """var_names padded to cg_tig's first dimension (CDNOTS appends C)."""
        names = list(self.var_names)
        d = self.cg_tig.shape[0]
        if len(names) >= d:
            return names[:d]
        extra = d - len(names)
        suffix = ["C"] if extra == 1 else [f"C{i + 1}" for i in range(extra)]
        return names + suffix

    def _resolve_confidence(self, source):
        """Return ``(confidence_array, source_name)`` in cg_tig's shape.

        ``confidence_array`` holds a per-edge score in ``[0, 1]`` (higher =
        more confident) for every cell of ``cg_tig`` — masking to the
        discovered edges happens in :meth:`edge_confidence`.
        """
        shape = self.cg_tig.shape

        def _check(arr, name):
            arr = np.asarray(arr, dtype=float)
            if arr.shape != shape:
                raise ValueError(
                    f"confidence source {name!r} has shape {arr.shape}, "
                    f"expected {shape} to match cg_tig."
                )
            return arr, name

        # User-supplied array (e.g. temporal_bootstrap persistence).
        if not isinstance(source, str):
            if source is None:
                raise ValueError("source must be a string or an ndarray, not None.")
            return _check(source, "custom")

        if source not in self._CONFIDENCE_SOURCES:
            raise ValueError(
                f"source must be one of {self._CONFIDENCE_SOURCES} or an "
                f"ndarray, got {source!r}."
            )

        stability = getattr(self, "stability_scores", None)
        gates = getattr(self, "gate_values", None)
        pvalues = getattr(self, "pvalue_matrix", None)

        if source in ("auto", "stability") and stability is not None:
            return _check(stability, "stability_scores")
        if source == "stability":
            raise AttributeError(
                "This result has no stability_scores "
                "(available from run_stability_selection)."
            )

        if source in ("auto", "gate") and gates is not None:
            return _check(gates, "gate_values")
        if source == "gate":
            raise AttributeError(
                "This result has no gate_values (available from run_cdnots_gated)."
            )

        if source in ("auto", "pvalue") and pvalues is not None:
            conf = 1.0 - np.clip(np.asarray(pvalues, dtype=float), 0.0, 1.0)
            return _check(conf, "1 - pvalue_matrix")
        if source == "pvalue":
            raise AttributeError(
                "This result has no pvalue_matrix. For CDNOTS, p-values are "
                "recorded only in certain modes."
            )

        raise AttributeError(
            "No intrinsic per-edge confidence is available for this result. "
            "Estimate edge stability with causalts.temporal_bootstrap and pass "
            "its 'persistence' array via source=..., e.g. "
            "result.edge_confidence(source=boot['persistence'])."
        )

    def edge_confidence(self, source="auto", masked=True):
        """Per-edge confidence scores aligned with :attr:`cg_tig`.

        Returns an array the same shape as ``cg_tig`` giving a confidence
        score in ``[0, 1]`` for each edge (higher = more confident). The score
        is drawn from the best intrinsic source available for the algorithm:

        * ``stability_scores`` — GRACE stability selection (edge frequency);
        * ``gate_values`` — GRACE gated refinement (continuous gate);
        * ``1 - pvalue_matrix`` — CEDAR (and CDNOTS when p-values were recorded).

        When no intrinsic source exists (e.g. plain CDNOTS), pass a
        bootstrap-persistence array via ``source`` — see
        :func:`causalts.temporal_bootstrap`.

        Parameters
        ----------
        source : {"auto", "stability", "gate", "pvalue"} or ndarray, default "auto"
            Which score to use. ``"auto"`` picks the best available in the
            order above. An ndarray (same shape as ``cg_tig``) is used directly.
        masked : bool, default True
            If True, cells where ``cg_tig`` has no edge are set to 0 so the
            result reflects confidence of the *discovered* edges. If False,
            the raw score array is returned.

        Returns
        -------
        ndarray, shape (d, d, max_lag+1)

        Raises
        ------
        AttributeError
            If the requested/only source is unavailable.
        ValueError
            If a supplied array does not match ``cg_tig``'s shape.
        """
        conf, _ = self._resolve_confidence(source)
        if not masked:
            return conf
        out = np.zeros(self.cg_tig.shape, dtype=float)
        present = self.cg_tig != 0
        out[present] = conf[present]
        return out

    def confidence_source(self, source="auto") -> str:
        """Name of the confidence source that ``edge_confidence`` would use."""
        return self._resolve_confidence(source)[1]

    def edge_confidence_table(self, source="auto", sort=True):
        """Tidy table of discovered edges and their confidence scores.

        Parameters
        ----------
        source : {"auto", "stability", "gate", "pvalue"} or ndarray, default "auto"
            Passed to :meth:`edge_confidence`.
        sort : bool, default True
            Sort by descending confidence.

        Returns
        -------
        pandas.DataFrame
            Columns ``cause``, ``effect``, ``lag``, ``confidence`` (plus
            ``cause_idx``/``effect_idx``), one row per discovered edge.
        """
        import pandas as pd

        conf = self.edge_confidence(source=source, masked=True)
        names = self._padded_var_names()
        rows = []
        for i, j, tau in np.argwhere(self.cg_tig != 0):
            i, j, tau = int(i), int(j), int(tau)
            rows.append(
                {
                    "cause": names[i],
                    "effect": names[j],
                    "lag": tau,
                    "confidence": float(conf[i, j, tau]),
                    "cause_idx": i,
                    "effect_idx": j,
                }
            )
        df = pd.DataFrame(
            rows,
            columns=["cause", "effect", "lag", "confidence", "cause_idx", "effect_idx"],
        )
        if sort and len(df):
            df = df.sort_values("confidence", ascending=False).reset_index(drop=True)
        return df
