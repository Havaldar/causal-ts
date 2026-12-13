"""Plot 18 MAR samples.

    python examples/mar.py   # writes examples/mar.png
"""

from pathlib import Path

import matplotlib.pyplot as plt

from generators import MAR

fig, axes = plt.subplots(6, 3, figsize=(18, 17))
for ax, s in zip(axes.flat, MAR().generate_many(18, 1024, seed=7)):
    ax.plot(s.values, lw=0.8)
    ax.set_title(repr(s.params), fontsize=7)
fig.tight_layout()
fig.savefig(Path(__file__).parent / "mar.png", dpi=100)
