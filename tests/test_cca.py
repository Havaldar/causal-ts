# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the CCA (canonical correlation) vector CI test."""

import numpy as np
import pytest

from causalts.ci_tests import CCAGPU, ParCorrGPU, create_ci_test, list_ci_tests

DEVICE = "cpu"


def _blocks(n=400, seed=0, p=3, q=4, r=2, link=0.0):
    """X and Y blocks, both driven by Z, optionally linked to each other."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, r))
    x = z @ rng.standard_normal((r, p)) + rng.standard_normal((n, p))
    y = z @ rng.standard_normal((r, q)) + rng.standard_normal((n, q))
    if link:
        y = y + link * (x @ rng.standard_normal((p, q)))
    data = np.hstack([x, y, z])
    return data, list(range(p)), list(range(p, p + q)), list(range(p + q, p + q + r))


def test_scalar_matches_partial_correlation(dependent_data):
    """With p = q = 1, CCA reduces to the partial correlation test."""
    data = dependent_data(n=300).astype(np.float64)
    p_cca, rho = CCAGPU(data, device=DEVICE)(0, 1, [2])
    p_pc, val = ParCorrGPU(data, device=DEVICE)(0, 1, [2])
    assert p_cca == pytest.approx(p_pc, abs=1e-4)
    assert rho == pytest.approx(abs(val), abs=1e-4)


def test_vector_blocks_independent_and_dependent():
    rng = np.random.default_rng(3)
    p_ind, rho = CCAGPU(rng.standard_normal((300, 7)), device=DEVICE)(
        [0, 1, 2], [3, 4, 5, 6]
    )
    assert p_ind > 0.05 and 0 <= rho <= 1

    data, x, y, _ = _blocks(link=0.8)
    p_dep, rho_dep = CCAGPU(data, device=DEVICE)(x, y)
    assert p_dep < 1e-6 and rho_dep > 0.3


def test_conditioning_removes_and_preserves_dependence():
    """X ⫫ Y | Z when Z is the only path; the direct link survives it."""
    data, x, y, z = _blocks(link=0.0)
    ci = CCAGPU(data, device=DEVICE)
    assert ci(x, y)[0] < 0.01
    assert ci(x, y, z)[0] > 0.05

    linked, x, y, z = _blocks(link=0.8)
    assert CCAGPU(linked, device=DEVICE)(x, y, z)[0] < 1e-6


def test_asymmetric_widths_and_argument_order():
    rng = np.random.default_rng(11)
    x = rng.standard_normal((300, 1))
    y = x @ rng.standard_normal((1, 5)) + rng.standard_normal((300, 5))
    data = np.hstack([x, y])
    p_xy = CCAGPU(data, device=DEVICE)(0, [1, 2, 3, 4, 5])
    p_yx = CCAGPU(data, device=DEVICE)([1, 2, 3, 4, 5], 0)
    assert p_xy[0] < 1e-6
    assert p_xy == pytest.approx(p_yx, rel=1e-9)


def test_rank_deficient_block():
    """A duplicated column must not change the result or blow up the inverse."""
    data, x, y, _ = _blocks(link=0.6, seed=9)
    p_full, rho_full = CCAGPU(data, device=DEVICE)(x, y)

    dup = np.hstack([data, data[:, [x[0]]]])
    p_dup, rho_dup = CCAGPU(dup, device=DEVICE)(x + [dup.shape[1] - 1], y)

    assert rho_dup == pytest.approx(rho_full, abs=1e-6)
    assert (p_dup < 0.05) == (p_full < 0.05)


def test_constant_column_block():
    rng = np.random.default_rng(4)
    data = np.column_stack(
        [rng.standard_normal((200, 2)), np.ones(200), rng.standard_normal(200)]
    )
    p, _ = CCAGPU(data, device=DEVICE)([0, 1, 2], 3)
    assert np.isfinite(p) and 0 <= p <= 1


def test_insufficient_samples_returns_independent():
    data = np.random.default_rng(6).standard_normal((12, 10))
    assert CCAGPU(data, device=DEVICE)([0, 1, 2, 3], [4, 5, 6, 7], [8, 9]) == (1.0, 0.0)


def test_null_pvalues_are_calibrated():
    """Under the null the analytic p-value should reject at about alpha."""
    trials, rejections = 80, 0
    for seed in range(trials):
        rng = np.random.default_rng(1000 + seed)
        data = rng.standard_normal((200, 7))
        rejections += CCAGPU(data, device=DEVICE)([0, 1, 2], [3, 4], [5, 6])[0] < 0.05
    assert rejections / trials < 0.15


def test_cache_and_data_invalidation():
    data, x, y, z = _blocks(link=0.0, seed=8)
    ci = CCAGPU(data, device=DEVICE)
    first = ci(x, y, z)
    n_computed = ci.n_actual_tests
    assert ci(x, y, z) == first
    ci(y, x, z)  # argument order must hit the same cache entry
    assert ci.n_actual_tests == n_computed
    assert ci.n_tests == 3

    ci.data = _blocks(link=1.5, seed=8)[0]
    assert first[0] > 0.05
    assert ci(x, y, z)[0] < 0.01


def test_nan_handling():
    data, x, y, z = _blocks(link=0.8, seed=10)
    data = data.copy()
    data[5:20, x[0]] = np.nan
    assert CCAGPU(data, device=DEVICE)(x, y, z)[0] < 0.01

    data[:, x[0]] = np.nan  # nothing left to test on
    assert CCAGPU(data, device=DEVICE)(x, y, z) == (1.0, 0.0)


def test_invalid_blocks_rejected():
    data, x, y, _ = _blocks(seed=1)
    ci = CCAGPU(data, device=DEVICE)
    with pytest.raises(ValueError):
        ci(x, x[:1] + y)  # overlapping blocks
    with pytest.raises(ValueError):
        ci([], y)


def test_registry():
    assert "cca" in list_ci_tests()
    data = np.random.default_rng(0).standard_normal((100, 4))
    ci = create_ci_test("cca", data, device=DEVICE)
    assert isinstance(ci, CCAGPU)
    assert 0 <= ci([0, 1], [2, 3])[0] <= 1
