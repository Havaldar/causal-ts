"""Real fev training data vs a generator, on the tasks a stationary GP can model.

    python -m evaluation.compare kernel_synth [--plot]
"""

import collections
import sys
from pathlib import Path

import numpy as np

from generators import REGISTRY

from .features import features, report
from .fev import load
from .score import SEASON_ACF, Target


def main(name, plot=False):
    gen = REGISTRY[name]()
    data, w = load()
    target = Target(data, w)
    real = [features(d["y"]) for d in data]
    rng = np.random.default_rng(0)
    synth = [features(gen.sample(len(d["y"]), rng).values) for d in data]
    report(real, synth, w)
    for label, fs, wt in (("real", real, w), ("synth", synth, np.ones(len(synth)))):
        top = collections.Counter()
        for f, wi in zip(fs, wt):
            if f["season_acf"] > SEASON_ACF:
                top[f["period"]] += wi / wt.sum()
        print(f"{label:5s} seasonal share {sum(top.values()):.2f}; top periods", [(p, round(v, 3)) for p, v in top.most_common(8)])
    mean, sd, _ = target.score(gen)
    print(f"held-out loss {mean:.4f} +- {sd:.4f}")
    if plot:
        _plot(gen, data, w, rng, Path(__file__).parent / f"real_vs_{name}.png")


def _plot(gen, data, w, rng, path):
    """Real series (left) next to a synthetic one of the same length (right)."""
    import matplotlib.pyplot as plt

    picks = np.random.default_rng(3).choice(len(data), 10, replace=False, p=w / w.sum())
    fig, axes = plt.subplots(10, 2, figsize=(16, 20))
    for (left, right), i in zip(axes, picks):
        y = data[i]["y"][-512:]
        s = gen.sample(len(y), rng)
        for ax, v, title in ((left, y, data[i]["task"]), (right, s.values, repr(s.params))):
            ax.plot((v - v.mean()) / v.std(), lw=0.7)
            ax.set_title(title, fontsize=7)
            ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    print("wrote", path)


if __name__ == "__main__":
    main(sys.argv[1], "--plot" in sys.argv)
