"""Plot Attractors: random samples, every system at its textbook settings, and one system driven
harder and harder by a TSI series.

    python examples/attractors.py [out_dir]   # writes attractors*.png (default: examples/)
"""

import dataclasses
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from generators import Attractors
from generators.attractors import NAMES, SYSTEMS, AttractorModel, Forcing, Settled
from generators.attractors import systems as S

gen = Attractors()
out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
out.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(6, 3, figsize=(18, 15))
for ax, s in zip(axes.flat, gen.generate_many(18, 1024, seed=11)):
    ax.plot(s.values, lw=0.8)
    ax.set_title(repr(s.params), fontsize=8)
fig.tight_layout()
fig.savefig(out / "attractors.png", dpi=100)


def textbook(name, samples_per_cycle=60.0):
    """The system at its usual settings, its first coordinate read out."""
    s = SYSTEMS[S.INDEX[name]]
    raw = AttractorModel(name, s.defaults, (1.0,) + (0.0,) * (s.observed - 1), 1.0, 0.0, None,
                         Settled(s.start, 0.0, 1.0, 1.0, 1.0))
    model = gen.settle(raw)
    dt = model.settled.period / samples_per_cycle
    if name == "mackey_glass":
        h = s.defaults[3] / S.HISTORY
        dt = max(1, round(dt / h)) * h
    return dataclasses.replace(model, dt=dt)


fig, axes = plt.subplots(5, 3, figsize=(18, 12))
for ax, name in zip(axes.flat, NAMES):
    ax.plot(gen.generate_from(textbook(name), 1200, 0).values, lw=0.8)
    ax.set_title(f"{name}: textbook settings, x0, 60 samples per cycle", fontsize=9, loc="left")
fig.tight_layout()
fig.savefig(out / "attractors_systems.png", dpi=100)

model = textbook("van_der_pol", 40)
drive = gen.forcing.sample_params(np.random.default_rng(4))
strengths = (0.0, 0.3, 1.0, 3.0, 10.0)
fig, axes = plt.subplots(len(strengths), 1, figsize=(14, 1.9 * len(strengths)), sharex=True)
for ax, strength in zip(axes, strengths):
    gain = strength * model.settled.scale / model.settled.period
    m = dataclasses.replace(model, forcing=Forcing(0, gain, drive))
    ax.plot(gen.generate_from(m, 1500, 2).values, lw=0.9)
    ax.set_title(f"van_der_pol, position pushed by a TSI series at strength {strength}", fontsize=9, loc="left")
fig.tight_layout()
fig.savefig(out / "attractors_forcing.png", dpi=100)
