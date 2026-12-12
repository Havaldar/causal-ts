"""Random search over a box of knobs, then shrinking local refinement; shared by the fit scripts."""

from __future__ import annotations

from multiprocessing import Pool

import numpy as np


def draw(rng, space, centre=None, scale=1.0):
    """Log-uniform on the box, or a log-normal step of ``scale * 0.3`` around ``centre`` (clipped to the box)."""
    if centre is None:
        return {k: float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) for k, (lo, hi) in space.items()}
    return {k: float(np.clip(centre[k] * np.exp(scale * 0.3 * rng.standard_normal()), lo, hi)) for k, (lo, hi) in space.items()}


def search(evaluate, space, start, n_random, n_local, seed=0, keep=1):
    """``evaluate(knobs) -> ((loss, ...), knobs)``. Returns the ``keep`` best (result, knobs) pairs seen."""
    rng, seen = np.random.default_rng(seed), []
    with Pool() as pool:
        seen.append(evaluate(start))
        print(f"start: loss={seen[0][0][0]:.4f}", flush=True)
        seen += pool.map(evaluate, [draw(rng, space) for _ in range(n_random)])
        for rnd, scale in enumerate((1.0, 0.6, 0.35)):  # shrinking local refinement around the incumbent
            best = min(seen, key=lambda r: r[0][0])
            seen += pool.map(evaluate, [draw(rng, space, best[1], scale) for _ in range(n_local)])
            print(f"round {rnd}: loss={min(r[0][0] for r in seen):.4f}", flush=True)
    return sorted(seen, key=lambda r: r[0][0])[:keep]


def nice(x: float, probability: bool = False) -> float:
    """A rounded, readable value: probabilities to the nearest 0.05, everything else to 2 significant figures."""
    if probability:
        return float(np.clip(round(x * 20) / 20, 0.0, 1.0))
    return float(f"{x:.2g}")
