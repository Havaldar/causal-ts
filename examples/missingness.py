"""Pictures of each missingness cause (generators/augment/missingness.py): two series per cause,
gaps shaded, and a few series with causes drawn from the Missingness prior.

    python examples/missingness.py [out_dir]     # default examples/missingness/ (the overview is
                                                 # kept in the repo as examples/missingness.png)
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from generators import REGISTRY, Categorical
from generators.augment import MISSINGNESS, Augmented, AugmentedParams, Context, Window
from generators.augment import missingness as M
from generators.augment.steps import _runs
from generators.base import streams

N = 600
CHAIN = Categorical().sample_params(np.random.default_rng(32))  # a machine: running, idle, fault, maintenance

# cause -> [(generator, seed, settings, caption)]
CASES = {
    "random_missing": [("tsi", 3, M.RandomMissingSettings(0.05), "5% of points, at random"),
                       ("classical", 2, M.RandomMissingSettings(0.3), "30% of points, at random")],
    "missing": [("classical", 1, M.MissingSettings(150, 10), "two-state chain, geometric gaps ~10 steps"),
                ("tsi", 6, M.MissingSettings(80, 8, "lomax", 1.3, max_gap=120),
                 "Lomax gaps ~8 steps (mostly short, the odd long one), cut at 120")],
    "scheduled": [("tsi", 4, M.ScheduleSettings("nights_and_weekends_hourly", (Window(24, 8, 2), Window(168, 48, 2))),
                   "hourly: nights and weekends"),
                  ("classical", 5, M.ScheduleSettings("every_k", (Window(4, 1),)), "every 4th step")],
    "state_gaps": [("categorical", 29, M.StateGapSettings("lowest", 1, 1.0, CHAIN, 0, own=True),
                    "network status: missing while offline (its own states, strip below)"),
                   ("tsi", 2, M.StateGapSettings("lowest", 2, 1.0, CHAIN, 7),
                    "a machine's fault and maintenance states (a chain of its own, strip below)")],
    "value_gaps": [("classical", 3, M.ValueGapSettings("above", 0.7), "above mean + 0.7 sd: out of range"),
                   ("tsi", 8, M.ValueGapSettings("below", -0.3, prob=0.9, softness=0.3),
                    "small values unrecorded, soft (below trend - 0.3 sd)")],
    "late_start": [("tsi", 1, M.LateStartSettings(220), "history starts at step 220"),
                   ("kernel_synth", 2, M.LateStartSettings(60), "history starts at step 60")],
    "reporting_rate": [("tsi", 5, M.ReportingSettings(7, 1, 300, 3, "mean"), "weekly means, then daily from step 300"),
                       ("classical", 4, M.ReportingSettings(1, 5, 250), "every step, then every 5th from step 250")],
}


def augmented(step_name, gen_name, seed, settings):
    gen = REGISTRY[gen_name]()
    aug = Augmented(gen, [MISSINGNESS[step_name]()])
    return aug.generate_from(AugmentedParams(gen.sample_params(streams(seed)[0]), (settings,)), N, seed)


def chain_states(s, settings):
    """The states behind state gaps, and which of them are gaps."""
    step = M.StateGaps()
    states, model = step.states(settings, N, Context(None, s.seed, N, s.base))
    return states, M.gap_states(model, settings.rule, settings.count)


def draw(ax, s, caption, gen_name, settings=None):
    t = np.arange(N)
    ax.plot(t, s.base.values[:N], color="0.75", lw=0.8, label="before")
    ax.plot(t, s.masked(), color="C0", lw=1.0, label="observed")
    lonely = s.observed & ~np.r_[False, s.observed[:-1]] & ~np.r_[s.observed[1:], False]
    ax.plot(t[lonely], s.values[lonely], ".", color="C0", ms=3)
    for a, b in _runs(~s.observed):
        ax.axvspan(a - 0.5, b - 0.5, color="C3", alpha=0.15, lw=0)
    if isinstance(settings, M.StateGapSettings):
        states, gaps = chain_states(s, settings)
        lo, hi = ax.get_ylim()
        h = 0.07 * (hi - lo)
        ax.broken_barh([(a - 0.5, 1) for a in range(N)], (lo - 1.4 * h, h), color=[
            "C3" if g else plt.cm.Greys(0.25 + 0.5 * st / max(states.max(), 1)) for st, g in zip(states, np.isin(states, gaps))])
        ax.set_ylim(lo - 1.6 * h, hi)
    ax.set_title(f"{gen_name}: {caption}", fontsize=9)
    ax.tick_params(labelsize=7)


def main(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = len(CASES) + 1
    fig_all, axes_all = plt.subplots(rows, 2, figsize=(15, 2.1 * rows), constrained_layout=True)
    for row, (name, cases) in enumerate(CASES.items()):
        fig, axes = plt.subplots(len(cases), 1, figsize=(11, 2.5 * len(cases)), constrained_layout=True)
        for i, (gen_name, seed, settings, caption) in enumerate(cases):
            s = augmented(name, gen_name, seed, settings)
            draw(axes[i], s, caption, gen_name, settings)
            draw(axes_all[row, i], s, f"{name}: {caption}", gen_name, settings)
        axes[0].legend(fontsize=7, loc="upper right")
        fig.suptitle(f"{name}: before (grey), observed (blue), gaps shaded", fontsize=11)
        fig.savefig(out_dir / f"{name}.png", dpi=110)
        plt.close(fig)

    # Causes drawn from the Missingness prior, several per series.
    step = M.Missingness({"on": {"value_gaps": 0.3, "state_gaps": 0.2, "scheduled": 0.3, "missing": 0.6,
                                 "random_missing": 0.4, "reporting_rate": 0.2, "late_start": 0.3}})
    fig, axes = plt.subplots(4, 1, figsize=(11, 10), constrained_layout=True)
    picks = iter([("classical", 11), ("tsi", 14), ("categorical", 3), ("kernel_synth", 21)])
    for k, ax in enumerate(axes):
        gen_name, seed = next(picks)
        aug = Augmented(REGISTRY[gen_name](), [step])
        s = aug.generate(N, seed)
        parts = ", ".join(type(p).__name__.replace("Settings", "") for p in s.params.steps[0].parts) or "none"
        draw(ax, s, f"Missingness prior: {parts}", gen_name)
        if k < 2:
            draw(axes_all[-1, k], s, f"Missingness prior: {parts}", gen_name)
    fig.suptitle("Several causes per series, drawn from the Missingness prior", fontsize=11)
    fig.savefig(out_dir / "combined.png", dpi=110)
    plt.close(fig)
    fig_all.suptitle("Missingness causes: before (grey), observed (blue), gaps shaded", fontsize=12)
    fig_all.savefig(out_dir / "all_causes.png", dpi=85)
    plt.close(fig_all)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "missingness")
