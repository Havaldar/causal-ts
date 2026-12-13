"""Plot a grid of TSI samples.

    python examples/tsi.py   # writes examples/tsi.png
"""

from pathlib import Path

import matplotlib.pyplot as plt

from generators import TSI

fig, axes = plt.subplots(6, 3, figsize=(18, 15))
for ax, s in zip(axes.flat, TSI().generate_many(18, 1024, seed=7)):
    ax.plot(s.values, lw=0.8)
    ax.set_title(repr(s.params), fontsize=8)
fig.tight_layout()
fig.savefig(Path(__file__).parent / "tsi.png", dpi=100)
