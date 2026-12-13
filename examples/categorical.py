"""Plot categorical samples: each one's states (with their labels) over the numeric series they drive.

    python examples/categorical.py [out.png]   # writes examples/categorical.png by default
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from generators import Categorical

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "categorical.png"
gen = Categorical()
rows, cols = 4, 3
fig = plt.figure(figsize=(21, 17))
grid = fig.add_gridspec(rows * 2, cols, height_ratios=[1, 1.6] * rows, hspace=0.45, wspace=0.18)
for i, s in enumerate(gen.generate_many(rows * cols, 2000, seed=11)):
    r, c = divmod(i, cols)
    top, bottom = fig.add_subplot(grid[2 * r, c]), fig.add_subplot(grid[2 * r + 1, c])
    k, colors = s.params.n_states, plt.cm.tab10(np.arange(s.params.n_states) % 10)
    top.step(np.arange(len(s.states)), s.states, where="post", lw=0.8, color="0.3")
    top.set_yticks(range(k), s.params.labels, fontsize=7)
    top.set_title(repr(s.params), fontsize=8)
    top.set_xticks([])
    bottom.plot(s.values, lw=0.6, color="0.15")
    lo, hi = s.values.min(), s.values.max()
    for j in range(k):
        bottom.fill_between(np.arange(len(s.states)), lo, hi, where=s.states == j, step="post", color=colors[j], alpha=0.25, lw=0)
fig.savefig(out, dpi=90, bbox_inches="tight")
