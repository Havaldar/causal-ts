"""Synthetic time series generators sharing one interface (see base.py)."""

from .base import Generator, Series
from .kernel_synth import KernelSynth
from .mar import MAR

REGISTRY: dict[str, type[Generator]] = {g.name: g for g in (KernelSynth, MAR)}

__all__ = ["Generator", "Series", "KernelSynth", "MAR", "REGISTRY"]
