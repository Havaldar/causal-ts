# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Vector-level (group-level) causal discovery."""

from .discovery import run_vector_cdnots  # noqa: F401
from .grouping import (  # noqa: F401
    VectorCIT,
    group_representatives,
    normalize_groups,
)
