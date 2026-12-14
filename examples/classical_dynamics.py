"""Plot what Classical's dynamics add: one model per feature, three paths each, then a page of
samples from the prior.

    python examples/classical_dynamics.py [out_dir]   # writes classical_dynamics.png and
                                                      # classical_dynamics_samples.png
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt

from generators import Classical
from generators.categorical import Dwell
from generators.classical import ClassicalModel, Component, Dynamics, Fractional, Observation, Regime, Slope
from generators.tsi.components import Fourier, RBFSpline

NOISE = ClassicalModel((Component(1.0, 0.0, 1.0, (0.3,)),))  # AR(1) noise, mean 0, sd about 1
FEATURES = {
    "mean reverting (kappa = 1: today's Classical)": Dynamics(NOISE, 0.0, 1.0),
    "slow reversion (kappa = 0.005)": Dynamics(NOISE, 0.0, 1.0, (Regime(0.005),)),
    "random walk (kappa = 0)": Dynamics(NOISE, 0.0, 1.0, (Regime(0.0),)),
    "reverting to a trend and season": Dynamics(NOISE, 0.0, 1.0, (Regime(0.05),), trend=RBFSpline(400.0, 0.02, 3, 25.0),
                                                seasonals=(Fourier(96.0, (4.0, 1.0), (0.0, 1.0)),)),
    "local linear trend (wandering slope)": Dynamics(NOISE, 0.0, 1.0, (Regime(0.0),), slope=Slope(0.01, 0.002)),
    "three regimes (calm walk, jumpy, reverting high)": Dynamics(
        NOISE, 0.0, 1.0, (Regime(0.0, 0.5), Regime(1.0, 4.0, -3.0), Regime(0.05, 1.0, 8.0)),
        Dwell("lomax", (400.0, 100.0, 300.0), 2.0)),
    "geometric (exp map, price-like)": Dynamics(NOISE, 0.0, 1.0, (Regime(0.0),), observation=Observation("exp", 0.02, size=100.0)),
    "logistic map (a share in (0, 1))": Dynamics(NOISE, 0.0, 1.0, (Regime(0.002),), observation=Observation("logistic", 0.15, noise=0.2)),
    "fractional noise, Hurst 0.9": Dynamics(Fractional(0.9), 0.0, 1.0),
}


def main(out=Path(__file__).parent):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    gen = Classical()
    fig, axes = plt.subplots(3, 3, figsize=(18, 11))
    for ax, (title, model) in zip(axes.flat, FEATURES.items()):
        for seed in range(3):
            ax.plot(gen.generate_from(model, 2048, seed).values, lw=0.7)
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "classical_dynamics.png", dpi=90)

    fig, axes = plt.subplots(6, 4, figsize=(20, 16))
    for ax, s in zip(axes.flat, gen.generate_many(24, 2048, seed=11)):
        ax.plot(s.values, lw=0.7)
        d = s.params
        kind = "fractional" if isinstance(d.noise, Fractional) else "MAR"
        kappas = ", ".join(f"{r.reversion:.3g}" for r in d.regimes)
        ax.set_title(f"{kind}, kappa {kappas}, {d.observation.map}" + (", slope" if d.slope.sd else ""), fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "classical_dynamics_samples.png", dpi=80)


if __name__ == "__main__":
    main(*sys.argv[1:])
