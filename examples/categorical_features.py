"""One hand-built categorical series per feature: states (with labels) over the numeric series.

    python examples/categorical_features.py [out.png]   # writes examples/categorical_features.png by default
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from generators import Categorical
from generators.categorical import (
    SCHEMAS,
    CategoricalModel,
    Drift,
    Dwell,
    Effect,
    Link,
    Momentum,
    Moves,
    Numeric,
    Season,
)
from generators.categorical import families as F
from generators.shocks import GARCH, HawkesJumps
from generators.tsi import Fourier

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "categorical_features.png"
schema = {s.domain: s for s in SCHEMAS}


def effects(domain, size=1.0, half_life=5.0):
    s = schema[domain]
    return tuple(Effect(size * a, b, half_life) for a, b in zip(s.level, s.noise))


def Ordinal(up, down, pull=0.0, home=0.0):
    """Monotone moves with these increments up and down."""
    return Moves("monotone", tuple(map(tuple, F._moves(F.ordinal(np.asarray(up), np.asarray(down))))), pull, home)


def Nominal(costs):
    return Moves("nominal", tuple(map(tuple, F._moves(-np.asarray(costs, float)))))


def costs(k, c=1.0):
    return tuple(tuple(0.0 if i == j else c for j in range(k)) for i in range(k))


rating = schema["credit_rating"].labels
cases = [
    ("Ordered, its own profile each way, drifting: downgrades can skip notches, upgrades rarely do",
     CategoricalModel(rating, Ordinal((0.3, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8), (0.6, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0), 1.2, 2.5),
                      Dwell("geometric", (120.0,) * 8), Numeric(effects("credit_rating")), "credit_rating", "meaningful",
                      Drift(1.0, 300.0))),
    ("Heavy-tailed dwell (Lomax): machines run long and fault briefly",
     CategoricalModel(schema["machine_status"].labels, Nominal(((0, 0.5, 1.0, 3.0), (0.3, 0, 2.0, 1.0), (0.2, 3.0, 0, 1.5), (0.2, 1.0, 5.0, 0))),
                      Dwell("lomax", (300.0, 60.0, 8.0, 25.0), 1.5), Numeric(effects("machine_status")), "machine_status", "meaningful")),
    ("Seasonal transitions: market sessions follow a 390-step day",
     CategoricalModel(schema["market_session"].labels, Nominal(costs(5, 2.0)), Dwell("geometric", (20.0,) * 5),
                      Numeric(effects("market_session"), volatility=GARCH(0.1, 0.85)), "market_session", "meaningful",
                      seasons=(Season(Fourier(390.0, (1.0,), (0.0,)), attraction=tuple(4 * np.cos(2 * np.pi * np.arange(5) / 5))),
                               Season(Fourier(390.0, (0.0,), (1.0,)), attraction=tuple(4 * np.sin(2 * np.pi * np.arange(5) / 5)))))),
    ("Momentum: one downgrade makes the next likelier",
     CategoricalModel(rating, Ordinal((1.0,) * 7, (1.0,) * 7, 0.8, 2.0), Dwell("geometric", (150.0,) * 8),
                      Numeric(effects("credit_rating")), "credit_rating", "meaningful", momentum=Momentum(2.5, 40.0))),
    ("Feedback: a strong economy lifts the cycle, which lifts the economy",
     CategoricalModel(schema["business_cycle"].labels, Ordinal((0.8,) * 3, (0.8,) * 3), Dwell("weibull", (150.0,) * 4, 0.7),
                      Numeric(tuple(Effect(a, 1.0, 20.0) for a in (-2.5, -0.8, 0.8, 2.5)), ar=0.5), "business_cycle", "meaningful",
                      feedback=Link(1.5))),
    ("Events: clustered (Hawkes) crashes send volatility into crisis",
     CategoricalModel(schema["volatility_regime"].labels, Ordinal((1.0,) * 3, (1.0,) * 3, 1.0, 1.0), Dwell("lomax", (200.0, 200.0, 40.0, 20.0), 2.0),
                      Numeric(effects("volatility_regime"), jumps=HawkesJumps(0.002, 0.7, 0.1, 6.0, up=0.15)),
                      "volatility_regime", "meaningful", events=Link(-2.0, 3.0))),
]

gen = Categorical()
fig = plt.figure(figsize=(20, 16))
grid = fig.add_gridspec(len(cases) // 2 * 2, 2, height_ratios=[1, 1.5] * (len(cases) // 2), hspace=0.5, wspace=0.15)
for i, (title, params) in enumerate(cases):
    s = gen.generate_from(params, 3000, seed=i)
    r, c = divmod(i, 2)
    top, bottom = fig.add_subplot(grid[2 * r, c]), fig.add_subplot(grid[2 * r + 1, c])
    k, colors = params.n_states, plt.cm.tab10(np.arange(params.n_states) % 10)
    top.step(np.arange(len(s.states)), s.states, where="post", lw=0.9, color="0.3")
    top.set_yticks(range(k), params.labels, fontsize=7)
    top.set_title(title, fontsize=10)
    top.set_xticks([])
    bottom.plot(s.values, lw=0.6, color="0.15")
    lo, hi = s.values.min(), s.values.max()
    for j in range(k):
        bottom.fill_between(np.arange(len(s.states)), lo, hi, where=s.states == j, step="post", color=colors[j], alpha=0.25, lw=0)
fig.savefig(out, dpi=85, bbox_inches="tight")
