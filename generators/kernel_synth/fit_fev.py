"""Fit KernelSynth's grammar probabilities and prior ranges to fev by random search.

    python -m generators.kernel_synth.fit_fev [n_random] [n_local]

Minimises evaluation.score's loss against the fev tasks a stationary GP can model, then
scores the winner held-out (fresh seeds, more draws: the search loss is noisy and the
winner's is optimistic). Writes best_fit.json; copy the result into PRIOR / GRAMMAR by hand.
"""

import json
import sys
from pathlib import Path

import numpy as np

from evaluation.features import features, stationary
from evaluation.fev import load
from evaluation.score import ATOMS, Target
from evaluation.search import search

from .generator import GRAMMAR, PRIOR, KernelSynth

AMP_SPREAD = 3  # each amplitude range is (c / 3, 3c): one knob per component, a decade wide
N_SEARCH = 600  # task-balanced draws per candidate: stable quantiles at ~1 s per candidate

# Knobs, searched log-uniformly on (lo, hi). w_* are unnormalised production weights.
SPACE = {
    "p_more": (0.2, 0.85),
    "w_trend": (0.02, 1), "w_seas": (0.02, 1), "w_irr": (0.02, 1), "w_wiggle": (0.02, 1), "w_matern": (0.02, 1),
    "seasonal_amp": (0.05, 2), "wiggle_amp": (0.02, 2), "matern_amp": (0.02, 2), "noise_amp": (0.002, 1),
    "periodic_ls_lo": (0.2, 1.2), "periodic_ls_hi": (0.9, 3),
    "trend_ls_lo": (10, 300), "envelope_ls_lo": (20, 2000),
    "calendar_prob": (0.3, 1.0), "period_jitter": (0.001, 0.05),
    "matern_nu_lo": (0.5, 2.0), "matern_nu_width": (0.2, 2.0), "matern_ls_hi": (5, 500),
}

data, weights = load()
TARGET = Target(data, weights)
# Calendar weights = how often each period is the dominant season in the data (floor so none vanish).
CALENDAR = {a: round(max(float(h), 0.005), 3) for a, h in zip(ATOMS, TARGET.hist)}
LENGTHS = TARGET.lengths(N_SEARCH, seed=0)


def amp(c):
    return (c / AMP_SPREAD, c * AMP_SPREAD)


def build(t) -> KernelSynth:
    """The generator a knob setting stands for."""
    prior = {
        "seasonal_amp": amp(t["seasonal_amp"]), "wiggle_amp": amp(t["wiggle_amp"]),
        "matern_amp": amp(t["matern_amp"]), "noise_amp": amp(t["noise_amp"]),
        "periodic_ls": (t["periodic_ls_lo"], max(t["periodic_ls_hi"], t["periodic_ls_lo"])),
        "trend_ls": (t["trend_ls_lo"], PRIOR["trend_ls"][1]),
        "envelope_ls": (t["envelope_ls_lo"], 10 * t["envelope_ls_lo"]),  # a decade, like the amplitudes
        "calendar_prob": t["calendar_prob"], "period_jitter": t["period_jitter"], "calendar_periods": CALENDAR,
        "matern_nu": (t["matern_nu_lo"], t["matern_nu_lo"] + t["matern_nu_width"]),
        "matern_ls": (1, t["matern_ls_hi"]),
    }
    grammar = {
        "Sum": [("Term", 1 - t["p_more"]), ("Term + Sum", t["p_more"])],
        "Term": [("Trend", t["w_trend"]), ("Seasonal", t["w_seas"]), ("Irregular", t["w_irr"])],
        "Irregular": [("Wiggle", t["w_wiggle"]), ("Matern", t["w_matern"])],
    }
    return KernelSynth(prior=prior, grammar=grammar)


def current():
    """The knobs that reproduce the shipped PRIOR / GRAMMAR (warm start)."""
    term, irr = dict(GRAMMAR["Term"]), dict(GRAMMAR["Irregular"])
    centre = {k: float(np.sqrt(np.prod(PRIOR[k]))) for k in ("seasonal_amp", "wiggle_amp", "matern_amp", "noise_amp")}
    t = {"p_more": dict(GRAMMAR["Sum"])["Term + Sum"], "w_trend": term["Trend"], "w_seas": term["Seasonal"],
         "w_irr": term["Irregular"], "w_wiggle": irr["Wiggle"], "w_matern": irr["Matern"], **centre,
         "periodic_ls_lo": PRIOR["periodic_ls"][0], "periodic_ls_hi": PRIOR["periodic_ls"][1],
         "trend_ls_lo": PRIOR["trend_ls"][0], "envelope_ls_lo": PRIOR["envelope_ls"][0],
         "calendar_prob": PRIOR["calendar_prob"], "period_jitter": PRIOR["period_jitter"],
         "matern_nu_lo": PRIOR["matern_nu"][0], "matern_nu_width": PRIOR["matern_nu"][1] - PRIOR["matern_nu"][0],
         "matern_ls_hi": PRIOR["matern_ls"][1]}
    return {k: float(np.clip(t[k], *SPACE[k])) for k in SPACE}


def evaluate(t):
    gen = build(t)  # common random numbers: every candidate uses seeds (1, i), so they differ only by knobs
    return TARGET.loss([features(stationary(gen.generate(n, (1, i)))) for i, n in enumerate(LENGTHS)]), t


if __name__ == "__main__":
    n_random, n_local = (int(a) for a in sys.argv[1:3]) if len(sys.argv) > 2 else (120, 40)
    (loss, best), = search(evaluate, SPACE, current(), n_random, n_local)
    mean, sd, med = TARGET.score(build(best))
    print(f"held-out loss {mean:.4f} +- {sd:.4f}; synthetic medians {med}")
    json.dump({"search_loss": loss, "held_out": [mean, sd], "knobs": best, "calendar_periods": CALENDAR},
              open(Path(__file__).parent / "best_fit.json", "w"), indent=1)
