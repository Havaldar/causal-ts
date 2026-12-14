"""Synthetic time series generators sharing one interface (see base.py)."""

from .attractors import Attractors
from .base import Generator, Series
from .categorical import Categorical
from .classical import Classical
from .event_pulses import EventPulses
from .kernel_synth import KernelSynth
from .tsi import TSI

REGISTRY: dict[str, type[Generator]] = {g.name: g for g in (KernelSynth, Classical, TSI, Categorical, EventPulses,
                                                                  Attractors)}

__all__ = ["Generator", "Series", "KernelSynth", "Classical", "TSI", "Categorical", "EventPulses", "Attractors", "REGISTRY"]
