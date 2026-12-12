"""Plot a grid of MAR samples.

    python examples/mar.py   # writes examples/mar.png
"""

from pathlib import Path

import matplotlib.pyplot as plt

from generators import MAR

fig, axes = plt.subplots(6, 2, figsize=(14, 15))
for ax, s in zip(axes.flat, MAR().generate_many(12, 1024, seed=7)):
    ax.plot(s.values, lw=0.8)
    ax.set_title(repr(s.params), fontsize=8)
fig.tight_layout()
fig.savefig(Path(__file__).parent / "mar.png", dpi=110)
