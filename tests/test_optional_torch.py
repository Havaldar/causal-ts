# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""PyTorch is an optional dependency.

These tests confirm the core constraint-based path works without torch and that
torch-only features raise a clear, actionable error. Because torch is installed
in the test/CI environment, the torch-absent scenario runs in a subprocess that
blocks ``torch`` / ``pytorch_lightning`` imports via a meta-path finder.
"""

import subprocess
import sys
import textwrap

from causalts._optional import (
    lightning_available,
    require_torch,
    torch_available,
)


def test_availability_helpers_return_bool():
    assert isinstance(torch_available(), bool)
    assert isinstance(lightning_available(), bool)


def test_require_torch_returns_module_when_present():
    if not torch_available():
        return  # nothing to assert without torch installed
    torch = require_torch("unit test")
    assert hasattr(torch, "tensor")


# ---------------------------------------------------------------------------
# torch-absent scenario (isolated subprocess)
# ---------------------------------------------------------------------------

_SUBPROCESS = textwrap.dedent("""
    import sys, importlib.abc

    class _Block(importlib.abc.MetaPathFinder):
        BLOCKED = ("torch", "pytorch_lightning")
        def find_spec(self, name, path, target=None):
            root = name.split(".")[0]
            if root in self.BLOCKED:
                raise ModuleNotFoundError("blocked: " + root, name=root)
            return None

    sys.meta_path.insert(0, _Block())

    import numpy as np
    import pandas as pd
    import causalts

    assert causalts.torch_available() is False, "torch should look absent"

    # Build a tiny time series with a clear X0 -> X1 -> X2 chain.
    rng = np.random.default_rng(0)
    T = 80
    x0 = rng.standard_normal(T)
    x1 = np.zeros(T)
    x2 = np.zeros(T)
    for t in range(1, T):
        x1[t] = 0.7 * x0[t - 1] + 0.3 * rng.standard_normal()
        x2[t] = 0.5 * x1[t - 1] + 0.3 * rng.standard_normal()
    df = pd.DataFrame({"X0": x0, "X1": x1, "X2": x2})

    from causalts.ci_tests import PartialCorr
    ci = PartialCorr(data=np.zeros((2, 2)))

    # Core CPU discovery must work without torch.
    res = causalts.run_cdnots(
        df=df, indep_test=ci, num_lags=1, include_C=False,
        alpha=0.05, show_progress=False, verbose=False,
    )
    assert res.cg_tig.shape == (3, 3, 2)

    rc = causalts.run_cedar(
        df=df, ci_test=ci, max_lag=2, include_C=False, verbose=False,
    )
    assert rc.cg_tig.shape[0] == 3

    # The CPU path must not have imported torch.
    assert "torch" not in sys.modules, "torch was imported on the CPU path"

    # GRACE excluded from the algorithm list without torch.
    algos = causalts.list_algorithms()
    assert "cdnots" in algos and "cedar" in algos
    assert "grace" not in algos and "grace-ss" not in algos

    # A GPU CI test raises a helpful error mentioning installation.
    from causalts.ci_tests import create_ci_test
    try:
        create_ci_test("splitkci", np.zeros((2, 2)), device="cpu")
    except ImportError as e:
        assert "causalts[torch]" in str(e)
    else:
        raise AssertionError("splitkci should have raised ImportError")

    # GRACE raises a helpful error mentioning installation.
    try:
        causalts.run_cdnots_gated
    except ImportError as e:
        assert "causalts[grace]" in str(e)
    else:
        raise AssertionError("GRACE should have raised ImportError")

    print("OK")
    """)


def test_core_path_works_without_torch():
    result = subprocess.run(
        [sys.executable, "-c", _SUBPROCESS],
        capture_output=True,
        text=True,
    )
    assert (
        result.returncode == 0
    ), f"subprocess failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    assert result.stdout.strip().endswith("OK")
