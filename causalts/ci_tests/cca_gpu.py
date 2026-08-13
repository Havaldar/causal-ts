# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Canonical correlation (CCA) conditional independence test."""

from collections.abc import Iterable

import numpy as np
import torch
from scipy import stats

from .cit_test import CIT_Base


def _cols(idx):
    """Normalize an index spec (int, list, tuple, ndarray) to a list of ints."""
    if idx is None:
        return []
    if isinstance(idx, Iterable) and not isinstance(idx, (str, bytes)):
        return [int(i) for i in idx]
    return [int(idx)]


class CCAGPU(CIT_Base):
    """Vector-valued CI test via partial canonical correlation analysis.

    Tests ``X ⫫ Y | Z`` where X and Y may each be a *block* of columns (widths
    p and q). Both blocks are residualized on Z, their canonical correlations
    ``rho_i`` are computed, and Wilks' Lambda ``prod(1 - rho_i**2)`` becomes a
    p-value through Bartlett's chi-square approximation with ``p * q`` degrees
    of freedom. The reported statistic is the largest canonical correlation.
    For ``p = q = 1`` this is the partial correlation test.

    Rank-deficient blocks (collinear or duplicated columns) are handled by
    truncating the whitening spectrum at ``tol``; degrees of freedom then use
    the effective ranks rather than the nominal widths.

    Parameters
    ----------
    data : np.ndarray, shape (T, n_features)
        Input data array.
    device : str or None
        Torch device ('cuda', 'mps', 'cpu'). Auto-detected if None.
    reg : float, optional
        Ridge added to the within-block covariances, as a fraction of the mean
        eigenvalue. Default 1e-6.
    tol : float, optional
        Relative eigenvalue cutoff for a block's effective rank. Default 1e-8.
    """

    def __init__(self, data, device=None, reg=1e-6, tol=1e-8, **kwargs):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.reg = float(reg)
        self.tol = float(tol)
        # float64 everywhere except MPS, which does not support it
        self._dtype = (
            torch.float32 if str(self.device).startswith("mps") else torch.float64
        )
        self._data = None
        self._data_t = None
        super().__init__(data=data, method="cca", **kwargs)
        self.param_hash = f"cca-{self.reg}"

    @property
    def data(self):
        return self._data

    @data.setter
    def data(self, d):
        self._data = d
        self._data_t = None
        self._has_nan = bool(np.isnan(d).any()) if d is not None else False
        if d is not None:
            self.sample_size, self.num_features = d.shape
        # Cache keys are column indices, so they go stale when data changes
        self.pvalue_cache = {}

    def _get_array_hash(self, X, Y, Z):
        """Order-independent cache key from column indices (the data is fixed)."""
        x, y = tuple(sorted(_cols(X))), tuple(sorted(_cols(Y)))
        lo, hi = (x, y) if x <= y else (y, x)
        return f"{lo}_{hi}_{tuple(sorted(_cols(Z)))}"

    def __call__(self, X, Y, condition_set=None):
        """Test ``X ⫫ Y | condition_set``.

        Parameters
        ----------
        X, Y : int or sequence of int
            Column index (scalar node) or column indices (vector node).
        condition_set : sequence of int, optional
            Conditioning column indices.

        Returns
        -------
        tuple
            ``(p_value, largest canonical correlation)``.
        """
        self.n_tests += 1
        x_cols, y_cols, z_cols = _cols(X), _cols(Y), _cols(condition_set)
        if not x_cols or not y_cols:
            raise ValueError("X and Y must each contain at least one column.")
        shared = set(x_cols) & set(y_cols)
        if shared:
            raise ValueError(
                f"X and Y blocks must be disjoint; shared columns: {sorted(shared)}"
            )

        key = (self._get_array_hash(x_cols, y_cols, z_cols), self.param_hash)
        cached = self.pvalue_cache.get(key)
        if cached is not None:
            return cached[0], cached[1]

        if self._has_nan:
            mask = self._pairwise_complete(x_cols, y_cols, z_cols)
            if int(mask.sum()) < self._min_samples:
                self.pvalue_cache[key] = [1.0, 0.0]
                return 1.0, 0.0
            data_t = self._tensor(self._data[mask])
        else:
            if self._data_t is None:
                self._data_t = self._tensor(self._data)
            data_t = self._data_t

        self.n_actual_tests += 1
        pval, stat = self._cca_test(data_t, x_cols, y_cols, z_cols)
        self.pvalue_cache[key] = [pval, stat]
        self.save_incremental_cache(key[0], self.param_hash, pval, stat)
        return pval, stat

    def _tensor(self, arr):
        return torch.as_tensor(
            np.ascontiguousarray(arr), dtype=self._dtype, device=self.device
        )

    def _residualize(self, z, target):
        """Residuals of ``target`` after OLS on ``z`` plus an intercept."""
        ones = torch.ones(z.shape[0], 1, dtype=z.dtype, device=z.device)
        design = torch.cat([ones, z], dim=1)
        return target - design @ torch.linalg.lstsq(design, target).solution

    def _whitener(self, a):
        """Return ``(S^-1/2, effective rank)`` for the covariance of ``a``.

        A symmetric eigendecomposition lets collinear columns inside a block
        drop out instead of blowing up the inverse.
        """
        cov = (a.T @ a) / max(a.shape[0] - 1, 1)
        evals, evecs = torch.linalg.eigh(0.5 * (cov + cov.T))
        trace_mean = float(evals.clamp(min=0).mean())
        if trace_mean > 0 and self.reg > 0:
            evals = evals + self.reg * trace_mean
        keep = evals > max(self.tol * float(evals.max()), 0.0)
        if not int(keep.sum()):
            return None, 0
        return evecs[:, keep] * evals[keep].rsqrt().unsqueeze(0), int(keep.sum())

    def _cca_test(self, data_t, x_cols, y_cols, z_cols):
        """Partial CCA. Returns ``(p_value, largest canonical correlation)``."""
        T = data_t.shape[0]
        p, q, r = len(x_cols), len(y_cols), len(z_cols)
        # Too few samples to estimate the joint covariance — call it
        # independent rather than report a spurious near-zero p-value.
        if T - r - p - q - 2 < 1:
            return 1.0, 0.0

        x, y = data_t[:, x_cols], data_t[:, y_cols]
        if r:
            z = data_t[:, z_cols]
            x, y = self._residualize(z, x), self._residualize(z, y)
        else:
            x = x - x.mean(dim=0, keepdim=True)
            y = y - y.mean(dim=0, keepdim=True)

        wx, p_eff = self._whitener(x)
        wy, q_eff = self._whitener(y)
        if wx is None or wy is None:
            return 1.0, 0.0
        cross = (x.T @ y) / max(T - 1, 1)
        rhos = torch.linalg.svdvals(wx.T @ cross @ wy).clamp(0.0, 1.0)
        rho_max = float(rhos.max())

        # Wilks' Lambda, then Bartlett's chi-square approximation
        log_lambda = float((1.0 - rhos.pow(2)).clamp(min=1e-30).log().sum())
        df = p_eff * q_eff
        multiplier = T - r - 1 - (p_eff + q_eff + 1) / 2.0
        if df < 1 or multiplier <= 0:
            return np.nan, rho_max
        chi2 = -multiplier * log_lambda
        if not np.isfinite(chi2):
            return 0.0, rho_max
        return float(stats.chi2.sf(chi2, df)), rho_max
