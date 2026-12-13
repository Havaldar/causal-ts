"""Plot series with jumps: Classical with Poisson and with Hawkes jumps, and TSI with jumps.

    python examples/jumps.py   # writes examples/jumps.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from generators import TSI, Classical
from generators.base import streams
from generators.shocks import HawkesJumps, PoissonJumps


def first(gen, kind, count, jumps_of):
    """The first ``count`` sampled series (seeds (7, i)) whose jump model is ``kind``."""
    out, i = [], 0
    while len(out) < count:
        if isinstance(jumps_of(gen.sample_params(streams((7, i))[0])), kind):
            out.append(gen.generate(1024, (7, i)))
        i += 1
    return out


rows = [("Classical, Poisson jumps", first(Classical(), PoissonJumps, 4, lambda p: p.jumps)),
        ("Classical, Hawkes jumps", first(Classical(), HawkesJumps, 4, lambda p: p.jumps)),
        ("TSI, Poisson jumps", first(TSI(), PoissonJumps, 4, lambda p: p.irregular.jumps)),
        ("TSI, Hawkes jumps", first(TSI(), HawkesJumps, 4, lambda p: p.irregular.jumps))]
fig, axes = plt.subplots(len(rows), 4, figsize=(20, 13))
for (label, series), row in zip(rows, axes):
    for ax, s in zip(row, series):
        ax.plot(s.values, lw=0.7)
        j = s.params.jumps if hasattr(s.params, "jumps") else s.params.irregular.jumps
        rate = j.rate if isinstance(j, PoissonJumps) else j.mean_rate()
        extra = "" if isinstance(j, PoissonJumps) else f", branching {j.branching:.2f}, half-life {np.log(2) / j.decay:.0f}"
        ax.set_title(f"{label}: rate {rate:.4f}/step{extra}, size {j.scale:.1f} sd, up {j.up:.2f}", fontsize=7.5)
        ax.tick_params(labelsize=6)
fig.tight_layout()
fig.savefig(Path(__file__).parent / "jumps.png", dpi=90)
