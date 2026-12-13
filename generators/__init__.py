"""Synthetic time series generators sharing one interface (see base.py)."""

from .base import Generator, Series
from .classical import Classical
from .kernel_synth import KernelSynth
from .tsi import TSI

REGISTRY: dict[str, type[Generator]] = {g.name: g for g in (KernelSynth, Classical, TSI)}

__all__ = ["Generator", "Series", "KernelSynth", "Classical", "TSI", "REGISTRY"]
