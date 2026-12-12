"""Plot a grid of KernelSynth samples, and one kernel drawn at several lengths.

    python examples/kernel_synth.py   # writes examples/kernel_synth*.png
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from generators.kernel_synth import KernelSynth, sample_gp

OUT = Path(__file__).parent
gen, rng = KernelSynth(), np.random.default_rng(7)

fig, axes = plt.subplots(4, 2, figsize=(14, 11))
for ax, s in zip(axes.flat, gen.generate(8, 1024, seed=7)):
    ax.plot(s.values, lw=0.8)
    ax.set_title(repr(s.params), fontsize=7, wrap=True)
fig.tight_layout()
fig.savefig(OUT / "kernel_synth.png", dpi=110)

# Same kernel, different lengths: shorter series look like prefixes of longer ones.
kernel = gen.sample_kernel(np.random.default_rng(1))
fig, axes = plt.subplots(3, 1, figsize=(14, 7), sharey=True)
for ax, n in zip(axes, (256, 1024, 4096)):
    ax.plot(sample_gp(kernel, n, rng), lw=0.8)
    ax.axvline(256, color="k", ls=":", lw=0.8)
    ax.set_title(f"length={n}", fontsize=9)
fig.suptitle(repr(kernel), fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "kernel_synth_lengths.png", dpi=110)

t = time.perf_counter()
gen.generate(1000, 2048, seed=0)
print(f"1000 series of length 2048: {time.perf_counter() - t:.2f}s")
