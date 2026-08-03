# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

import importlib
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("causalts")
except PackageNotFoundError:
    __version__ = "0.14.0-dev"

from ._optional import lightning_available, torch_available  # noqa: F401

# Public names are imported lazily (PEP 562) so that ``import causalts`` does
# not eagerly pull in optional heavy dependencies. In particular, GRACE
# (``run_cdnots_gated`` / ``run_stability_selection``) requires PyTorch, which
# is an optional install — importing the package must not fail without it.
_LAZY_ATTRS = {
    "list_algorithms": "causalts.algorithms",
    "register_algorithm": "causalts.algorithms",
    "temporal_bootstrap": "causalts.bootstrap",
    "AncestralKnowledge": "causalts.cdnots.ancestral",
    "make_c_array": "causalts.cdnots.phase3_utils",
    "run_cdnots": "causalts.cdnots.phase3_utils",
    "run_cdnots_plus": "causalts.cdnots.phase3_utils",
    "cdnots_discovery": "causalts.cdnots.phase3_utils",  # deprecated
    "CdnotsResult": "causalts.cdnots.result",
    "Cedar": "causalts.cedar.discovery",
    "run_cedar": "causalts.cedar.discovery",
    "SYPI": "causalts.cedar.legacy",
    "CedarResult": "causalts.cedar.result",
    "run_cdnots_gated": "causalts.grace.gated_discovery",
    "run_stability_selection": "causalts.grace.gated_discovery",
    "GraceResult": "causalts.grace.result",
    "CausalResult": "causalts.result",
    "run_lpcmci": "causalts.tigramite_discovery",
    "run_pcmci": "causalts.tigramite_discovery",
    "run_pcmciplus": "causalts.tigramite_discovery",
    "run_tigramite": "causalts.tigramite_discovery",
}

__all__ = sorted(_LAZY_ATTRS) + [
    "__version__",
    "torch_available",
    "lightning_available",
]


def __getattr__(name):
    """Lazily resolve public names from their submodules (PEP 562)."""
    module_path = _LAZY_ATTRS.get(name)
    if module_path is None:
        raise AttributeError(f"module 'causalts' has no attribute {name!r}")
    module = importlib.import_module(module_path)
    value = getattr(module, name)
    globals()[name] = value  # cache for subsequent lookups
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY_ATTRS))
