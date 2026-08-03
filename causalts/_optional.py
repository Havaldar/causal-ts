# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Helpers for optional heavy dependencies (PyTorch / PyTorch Lightning).

PyTorch is only needed for the GPU conditional-independence tests, the GRACE
neural algorithm, and CDNOTS's nonstationarity-based orientation. The core
constraint-based path (CDNOTS/CEDAR with the CPU ``parcorr`` test) runs without
it, so torch is an optional install::

    pip install causalts          # core, no torch
    pip install "causalts[torch]" # GPU CI tests + CDNOTS orientation
    pip install "causalts[grace]" # GRACE (torch + pytorch-lightning)

:func:`require_torch` raises a single, actionable error when a torch-only
feature is used without torch installed.
"""

from __future__ import annotations

import importlib


def _spec_exists(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def torch_available() -> bool:
    """Return True if PyTorch can be imported."""
    return _spec_exists("torch")


def lightning_available() -> bool:
    """Return True if PyTorch Lightning can be imported."""
    return _spec_exists("pytorch_lightning")


def require_torch(feature: str, need_lightning: bool = False):
    """Import and return :mod:`torch`, or raise a helpful error.

    Parameters
    ----------
    feature : str
        Human-readable name of the feature requiring torch, used in the error
        message (e.g. ``"GRACE"`` or ``"the splitkci CI test"``).
    need_lightning : bool, default False
        Also require :mod:`pytorch_lightning` (used by GRACE).

    Returns
    -------
    module
        The imported :mod:`torch` module.

    Raises
    ------
    ImportError
        If torch (or lightning, when requested) is not installed.
    """
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - exercised without torch
        extra = "grace" if need_lightning else "torch"
        raise ImportError(
            f"{feature} requires PyTorch, which is not installed. "
            f'Install it with:  pip install "causalts[{extra}]"  '
            "(or `pip install torch`)."
        ) from exc

    if need_lightning:
        try:
            import pytorch_lightning  # noqa: F401
        except ImportError as exc:  # pragma: no cover - exercised without lightning
            raise ImportError(
                f"{feature} requires PyTorch Lightning, which is not installed. "
                'Install it with:  pip install "causalts[grace]"  '
                "(or `pip install pytorch-lightning`)."
            ) from exc

    return torch
