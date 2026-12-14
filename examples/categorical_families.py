"""One page per transition-matrix family: three series drawn from it, each with its matrix.

The first series on a page is exact (the family's matrix as drawn, geometric dwells, no extras);
the other two run at the dwell prior's time scale with the extras on (drift, pushes, seasons,
feedback, events), which move the weights over time but keep the family's zeros. The exact
series' heatmap is its whole matrix (staying on the diagonal) and its plot shows the first 300
steps, as exact chains can move every step; the others' heatmaps are where the chain goes when
it leaves, before the extras move it.

    python examples/categorical_families.py [out_dir]   # writes examples/categorical_families/<family>.png
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from generators import Categorical
from generators.categorical import FAMILIES, SCHEMAS

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "categorical_families"
out.mkdir(parents=True, exist_ok=True)


def generator(name, exact):
    family = FAMILIES[name]
    table = "ordered_families" if family.ordered else "unordered_families"
    schemas = tuple(s for s in SCHEMAS if s.ordered == family.ordered)  # names that fit the order or its lack
    return Categorical(prior={table: {name: 1.0}, "generic_ordered": float(family.ordered), "exact_prob": float(exact)},
                       schemas=schemas)


def matrix(p):
    """Where to go, scaled by the chance of leaving; staying on the diagonal."""
    stay = np.where(np.asarray(p.moves.weights).sum(axis=1) > 0, 1 - 1 / np.asarray(p.dwell.means), 1.0)
    return p.moves.matrix() * (1 - stay)[:, None] + np.diag(stay)


for name in FAMILIES:
    fig = plt.figure(figsize=(18, 11))
    grid = fig.add_gridspec(6, 2, width_ratios=[1, 4], height_ratios=[1, 1.4] * 3, hspace=0.5, wspace=0.12)
    for row, (exact, seed) in enumerate([(True, 1), (False, 2), (False, 3)]):
        s = generator(name, exact).generate(300 if exact else 2000, seed)
        p, k = s.params, s.params.n_states
        heat = fig.add_subplot(grid[2 * row:2 * row + 2, 0])
        heat.imshow(matrix(p) if exact else p.moves.matrix(), cmap="Greys", vmin=0, vmax=1)
        heat.set_xticks(range(k), p.labels, fontsize=6, rotation=90)
        heat.set_yticks(range(k), p.labels, fontsize=6)
        heat.set_title("exact: the whole matrix" if exact else "with extras: where it goes on leaving", fontsize=9)
        top, bottom = fig.add_subplot(grid[2 * row, 1]), fig.add_subplot(grid[2 * row + 1, 1])
        colors = plt.cm.tab10(np.arange(k) % 10)
        top.step(np.arange(len(s.states)), s.states, where="post", lw=0.8, color="0.3")
        top.set_yticks(range(k), p.labels, fontsize=6)
        top.set_xticks([])
        top.set_title(repr(p), fontsize=8)
        bottom.plot(s.values, lw=0.6, color="0.15")
        lo, hi = s.values.min(), s.values.max()
        for j in range(k):
            bottom.fill_between(np.arange(len(s.states)), lo, hi, where=s.states == j, step="post", color=colors[j], alpha=0.25, lw=0)
    fig.suptitle(f"Matrix family: {name}", fontsize=13)
    fig.savefig(out / f"{name}.png", dpi=80, bbox_inches="tight")
    plt.close(fig)
