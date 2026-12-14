"""Fit the Classical generator's prior to stationary economic and financial series (evaluation/econ.py).

    python -m generators.classical.fit_econ [n_random] [n_local]

Fits the noise model only: every candidate runs with STATIONARY (one stationary regime, the
identity map), since the corpus holds stationary transformed series.

Searches a dozen and a half interpretable knobs (probabilities and range ends) to minimise
evaluation.score's loss with the econ features (shape, volatility clustering, tail weight).
The five best are re-scored held-out (fresh seeds, more draws: the search loss is noisy and
the winner's optimistic), the best of those is rounded to readable values, and the rounded
prior is scored too, so it is clear what the rounding cost. Writes best_fit.json.
"""

import json
import sys
from pathlib import Path

import numpy as np

from evaluation.econ import load
from evaluation.features import features
from evaluation.score import ECON_ATOMS, ECON_KEYS, Target
from evaluation.search import nice, search

from .generator import PRIOR, STATIONARY, Classical

N_SEARCH = 600  # task-balanced draws per candidate: stable quantiles at ~1 s per candidate

# Knob: (lo, hi), searched log-uniformly. "p_" knobs are probabilities.
SPACE = {
    "core_persistence": (0.2, 0.95), "p_core_positive": (0.5, 1.0),
    "intercept_scale": (0.01, 2.0), "noise_spread": (1.2, 20.0), "weights_concentration": (0.2, 5.0),
    "p_shared_ar": (0.02, 1.0), "shared_pacf": (0.3, 0.95),
    "p_seasonal": (0.01, 0.8), "seasonal_coef_lo": (0.1, 0.8),
    "p_clustered": (0.05, 1.0), "vol_persistence_lo": (0.5, 0.97),
    "p_heavy": (0.05, 1.0), "t_df_lo": (2.2, 6.0),
    "p_independent": (0.05, 1.0), "p_segments": (0.05, 1.0), "p_softmax": (0.05, 1.0),
}
PROBABILITY = {k for k in SPACE if k.startswith("p_")}

data, weights = load()
TARGET = Target(data, weights, ECON_KEYS, ECON_ATOMS)
# Seasonal periods: how often each is the dominant season in the data (floor so none vanish).
CALENDAR = {a: round(max(float(h), 0.005), 3) for a, h in zip(ECON_ATOMS, TARGET.hist)}
LENGTHS = TARGET.lengths(N_SEARCH, seed=0)


def prior(t) -> dict:
    """The Classical prior a knob setting stands for."""
    mixing = {"independent": t["p_independent"], "segments": t["p_segments"], "softmax": t["p_softmax"]}
    clustered = t["p_clustered"] / 5  # the five clustering models are hard to tell apart by these features: equal shares
    return {
        **STATIONARY,
        "core_persistence": (0.0, t["core_persistence"]), "core_positive": t["p_core_positive"],
        "intercept_scale": t["intercept_scale"],
        "noise_scale": (1 / np.sqrt(t["noise_spread"]), np.sqrt(t["noise_spread"])),
        "weights_concentration": t["weights_concentration"],
        "shared_ar_prob": t["p_shared_ar"], "pacf_max": t["shared_pacf"],
        "seasonal_prob": t["p_seasonal"], "calendar_periods": CALENDAR,
        "seasonal_coef": (t["seasonal_coef_lo"], min(0.95, t["seasonal_coef_lo"] + 0.3)),
        "volatility": {"constant": 1 - t["p_clustered"], **{k: clustered for k in ("arch", "garch", "gjr", "tgarch", "sv")}},
        "garch_persistence": (t["vol_persistence_lo"], 0.99), "sv_phi": (t["vol_persistence_lo"], 0.99),
        "innovations": {"normal": 1 - t["p_heavy"], "t": t["p_heavy"] / 2, "laplace": t["p_heavy"] / 2},
        "t_df": (t["t_df_lo"], max(10.0, t["t_df_lo"] + 1)),
        "mixing": mixing,
    }


def current():
    """Knobs reproducing the shipped prior as closely as the knob space allows (warm start)."""
    p = PRIOR
    t = {"core_persistence": p["core_persistence"][1], "p_core_positive": p["core_positive"],
         "intercept_scale": p["intercept_scale"], "noise_spread": p["noise_scale"][1] / p["noise_scale"][0],
         "weights_concentration": p["weights_concentration"], "p_shared_ar": p["shared_ar_prob"], "shared_pacf": p["pacf_max"],
         "p_seasonal": p["seasonal_prob"], "seasonal_coef_lo": p["seasonal_coef"][0],
         "p_clustered": 1 - p["volatility"]["constant"] / sum(p["volatility"].values()),
         "vol_persistence_lo": p["garch_persistence"][0],
         "p_heavy": 1 - p["innovations"]["normal"] / sum(p["innovations"].values()), "t_df_lo": p["t_df"][0],
         "p_independent": p["mixing"]["independent"], "p_segments": p["mixing"]["segments"], "p_softmax": p["mixing"]["softmax"]}
    return {k: float(np.clip(v, *SPACE[k])) for k, v in t.items()}


def evaluate(t):
    gen = Classical(prior(t))  # common random numbers: every candidate uses seeds (1, i)
    return TARGET.loss([features(gen.generate(n, (1, i)).values) for i, n in enumerate(LENGTHS)]), t


if __name__ == "__main__":
    n_random, n_local = (int(a) for a in sys.argv[1:3]) if len(sys.argv) > 2 else (200, 60)
    top = search(evaluate, SPACE, current(), n_random, n_local, keep=5)
    held = [(TARGET.score(Classical(prior(t))), t) for _, t in top]
    (mean, sd, _), best = min(held, key=lambda r: r[0][0])
    rounded = {k: nice(v, k in PROBABILITY) for k, v in best.items()}
    r_mean, r_sd, med = TARGET.score(Classical(prior(rounded)))
    print("held-out of the top 5:", [round(h[0][0], 4) for h in held])
    print(f"best {mean:.4f} +- {sd:.4f}; rounded {r_mean:.4f} +- {r_sd:.4f}")
    print("synthetic medians", {k: round(v, 2) for k, v in med.items()})
    print("real medians     ", {k: round(float(TARGET.q[k][9]), 2) for k in ECON_KEYS})
    json.dump({"held_out": [mean, sd], "rounded_held_out": [r_mean, r_sd], "knobs": best, "rounded": rounded,
               "calendar_periods": CALENDAR}, open(Path(__file__).parent / "best_fit.json", "w"), indent=1)
