"""Before and after pictures of every augmentation step (the missingness causes have their own,
examples/missingness.py): one figure per step (three series, each
with settings chosen to be visible) and an overview of all steps.

    python examples/augmentations.py [out_dir]     # default examples/augmentations/ (the overview is
                                                   # kept in the repo as examples/augmentations.png)
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from generators import REGISTRY
from generators.augment import Augmented, AugmentedParams, Bound, STEPS
from generators.augment import missingness as M
from generators.augment import steps as S
from generators.base import streams

N = 400

# step name -> [(generator, seed, settings, caption)]
CASES = {
    "spikes": [("classical", 1, S.SpikeSettings(0.02, 6.0, 0.5), "rate 0.02, 6 sd"),
               ("tsi", 4, S.SpikeSettings(0.01, 8.0, 0.9), "rate 0.01, 8 sd, mostly up"),
               ("kernel_synth", 2, S.SpikeSettings(0.03, 4.0, 0.2), "rate 0.03, 4 sd, mostly down")],
    "flip": [("tsi", 3, S.FlipSettings("level"), "mirror around the trend"),
             ("classical", 2, S.FlipSettings("level"), "mirror around the mean"),
             ("kernel_synth", 5, S.FlipSettings("zero"), "sign flip")],
    "clip": [("kernel_synth", 1, S.ClipSettings(lower=Bound("absolute", 0.0)), "hard floor at 0"),
             ("classical", 3, S.ClipSettings(upper=Bound("reference", 0.8, softness=0.3)), "soft ceiling at mean + 0.8 sd"),
             ("tsi", 6, S.ClipSettings(lower=Bound("quantile", 0.25, window=64),
                                       upper=Bound("quantile", 0.85, window=64)), "running quantiles 0.25 / 0.85, 64 steps")],
    "quantize": [("kernel_synth", 2, S.QuantizeSettings(1.0, False), "round to 1 sd"),
                 ("tsi", 8, S.QuantizeSettings(0.3, False), "round to 0.3 sd"),
                 ("kernel_synth", 7, S.QuantizeSettings(1.0, True), "random rounding to 1 sd")],
    "reverse": [("tsi", 3, S.ReverseSettings(), "reversed"), ("classical", 4, S.ReverseSettings(), "reversed"),
                ("categorical", 2, S.ReverseSettings(), "reversed")],
    "mix": [("kernel_synth", 1, S.MixSettings((0.5, 0.5), (11,), ("classical",)), "half with a Classical series"),
            ("tsi", 2, S.MixSettings((0.6, 0.4), (12,), ("",)), "0.6 / 0.4 with another TSI"),
            ("classical", 3, S.MixSettings((0.4, 0.3, 0.3), (13, 14), ("kernel_synth", "tsi")), "three series")],
    "stretch": [("tsi", 3, S.StretchSettings(3.0), "x3 slower"), ("classical", 1, S.StretchSettings(2.0), "x2 slower"),
                ("kernel_synth", 4, S.StretchSettings(0.4), "x2.5 faster")],
    "aggregate": [("kernel_synth", 2, S.AggregateSettings(6, "mean"), "means of 6"),
                  ("classical", 5, S.AggregateSettings(4, "sum"), "sums of 4"),
                  ("tsi", 9, S.AggregateSettings(12, "sum"), "sums of 12")],
    "warp": [("classical", 3, S.WarpSettings("boxcox", 0.8, lam=0.0), "exp"),
             ("classical", 2, S.WarpSettings("boxcox", 0.7, lam=0.5), "inverse Box-Cox, lambda 0.5"),
             ("kernel_synth", 1, S.WarpSettings("sinh_arcsinh", 1.0, tail=1.8, skew=0.8), "sinh-arcsinh, heavy right tail")],
    "stuck": [("classical", 1, S.StuckSettings(0.01, 25.0), "rate 0.01, ~25 steps"),
              ("tsi", 2, S.StuckSettings(0.005, 50.0), "rate 0.005, ~50 steps"),
              ("kernel_synth", 3, S.StuckSettings(0.02, 8.0), "rate 0.02, ~8 steps")],
    "dropout": [("tsi", 4, S.DropoutSettings(0.01, 10.0), "to 0, ~10 steps"),
                ("classical", 2, S.DropoutSettings(0.02, 3.0), "to 0, ~3 steps"),
                ("categorical", 5, S.DropoutSettings(0.005, 30.0), "to 0, ~30 steps")],
    "missing": [("classical", 1, M.MissingSettings(100, 15.0), "gaps ~15 steps (shaded)"),
                ("tsi", 6, M.MissingSettings(50, 5.0, "lomax", 1.3), "gaps ~5 steps, heavy-tailed"),
                ("kernel_synth", 2, M.MissingSettings(200, 40.0), "gaps ~40 steps")],
    "level_shift": [("classical", 3, S.LevelShiftSettings(0.008, 3.0, "add"), "add, 3 sd"),
                    ("kernel_synth", 1, S.LevelShiftSettings(0.01, 2.0, "add"), "add, 2 sd"),
                    ("tsi", 2, S.LevelShiftSettings(0.008, 0.3, "multiply"), "multiply, log size 0.3")],
    "smooth": [("classical", 1, S.SmoothSettings("mean", window=8), "mean of 8"),
               ("kernel_synth", 6, S.SmoothSettings("lag", half_life=5.0), "lag, half-life 5"),
               ("tsi", 2, S.SmoothSettings("lag", half_life=2.0), "lag, half-life 2")],
}


def augmented(step_name, gen_name, seed, settings):
    gen = REGISTRY[gen_name]()
    aug = Augmented(gen, [STEPS[step_name]()])
    return aug.generate_from(AugmentedParams(gen.sample_params(streams(seed)[0]), (settings,)), N, seed)


def draw(ax, s, caption, gen_name):
    """Before: the series as the generator makes it at this length (for a stretch or aggregate,
    the same series at N steps rather than the step's longer or shorter input, so both cover
    the same number of steps). After: blue, with missing stretches shaded."""
    before = REGISTRY[gen_name]().generate_from(s.params.base, N, s.seed).values
    ax.plot(np.arange(N), before, color="0.65", lw=0.9, label="before")
    ax.plot(np.arange(N), s.masked(), color="C0", lw=1.0, label="after")
    for a, b in S._runs(~s.observed):
        ax.axvspan(a - 0.5, b - 0.5, color="C3", alpha=0.15, lw=0)
    ax.set_title(f"{gen_name}: {caption}", fontsize=9)
    ax.tick_params(labelsize=7)


def main(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_all, axes_all = plt.subplots(len(CASES), 1, figsize=(10, 2.0 * len(CASES)), constrained_layout=True)
    for row, (step_name, cases) in enumerate(CASES.items()):
        fig, axes = plt.subplots(len(cases), 1, figsize=(10, 2.4 * len(cases)), constrained_layout=True)
        for ax, (gen_name, seed, settings, caption) in zip(axes, cases):
            s = augmented(step_name, gen_name, seed, settings)
            draw(ax, s, caption, gen_name)
            if ax is axes[0]:
                ax.legend(fontsize=7, loc="upper right")
        fig.suptitle(f"{step_name}: before (grey) and after (blue)", fontsize=11)
        fig.savefig(out_dir / f"{step_name}.png", dpi=110)
        plt.close(fig)
        gen_name, seed, settings, caption = cases[0]
        draw(axes_all[row], augmented(step_name, gen_name, seed, settings), f"{step_name} ({caption})", gen_name)
    fig_all.suptitle("Augmentation steps: before (grey) and after (blue); missing stretches shaded", fontsize=12)
    fig_all.savefig(out_dir / "all_steps.png", dpi=90)
    plt.close(fig_all)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "augmentations")
