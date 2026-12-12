"""Plot MAR samples: four each of stationary, cumulatively summed, and exponentiated.

    python examples/mar.py   # writes examples/mar.png
"""

from pathlib import Path

import matplotlib.pyplot as plt

from generators import MAR

KINDS = ("none", "cumsum", "exp_cumsum")
fig, axes = plt.subplots(4, 3, figsize=(18, 12))
for col, kind in enumerate(KINDS):
    gen = MAR({"integration": {kind: 1.0}})
    for row, s in enumerate(gen.generate_many(4, 1024, seed=7)):
        ax = axes[row, col]
        ax.plot(s.values, lw=0.8)
        ax.set_title(repr(s.params), fontsize=7)
fig.tight_layout()
fig.savefig(Path(__file__).parent / "mar.png", dpi=100)
