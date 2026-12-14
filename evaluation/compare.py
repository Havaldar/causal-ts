"""Real data vs a generator: feature quantiles, seasonal periods, held-out loss, a plot.

    python -m evaluation.compare kernel_synth [--plot]        # fev tasks a stationary GP can model
    python -m evaluation.compare classical --corpus econ [--plot]   # stationary economic series

The econ corpus holds series already made stationary (growth rates, returns), so Classical is
compared there as its noise model alone (generators.classical.STATIONARY).
"""

import collections
import textwrap
import sys
from pathlib import Path

import numpy as np

from generators import REGISTRY
from generators.classical import STATIONARY

from . import econ, fev
from .features import features, report
from .score import ECON_ATOMS, ECON_KEYS, SEASON_ACF, Target

CORPORA = {"fev": (fev.load, {}), "econ": (econ.load, {"keys": ECON_KEYS, "atoms": ECON_ATOMS})}


def main(name, corpus="fev", plot=False):
    gen = REGISTRY[name](STATIONARY) if (name, corpus) == ("classical", "econ") else REGISTRY[name]()
    load, target_args = CORPORA[corpus]
    data, w = load()
    target = Target(data, w, **target_args)
    real = [features(d["y"]) for d in data]
    synth = [features(gen.generate(len(d["y"]), (0, i)).values) for i, d in enumerate(data)]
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
        _plot(gen, data, w, Path(__file__).parent / f"real_{corpus}_vs_{name}.png")


def _plot(gen, data, w, path):
    """Real series (left) next to a synthetic one of the same length (right)."""
    import matplotlib.pyplot as plt

    picks = np.random.default_rng(3).choice(len(data), 10, replace=False, p=w / w.sum())
    fig, axes = plt.subplots(10, 2, figsize=(16, 20))
    for (left, right), i in zip(axes, picks):
        y = data[i]["y"][-512:]
        s = gen.generate(len(y), (1, int(i)))
        for ax, v, title in ((left, y, data[i]["task"]), (right, s.values, repr(s.params))):
            ax.plot((v - v.mean()) / v.std(), lw=0.7)
            ax.set_title(textwrap.shorten(title, 190), fontsize=7)
            ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    print("wrote", path)


if __name__ == "__main__":
    args = sys.argv[1:]
    corpus = args[args.index("--corpus") + 1] if "--corpus" in args else "fev"
    main(args[0], corpus, "--plot" in args)
