"""Plot EventPulses: random samples, and one row each for the pulse shapes, the event timings and
the amplitude factors.

    python examples/event_pulses.py [out_dir]   # writes event_pulses*.png (default: examples/)
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt

from generators import EventPulses
from generators.event_pulses import Amplitude, EventPulsesModel, Pulse, Timing, Train

gen = EventPulses()
out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
out.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(6, 3, figsize=(18, 15))
for ax, s in zip(axes.flat, gen.generate_many(18, 1024, seed=11)):
    ax.plot(s.values, lw=0.8)
    ax.set_title(repr(s.params), fontsize=8)
fig.tight_layout()
fig.savefig(out / "event_pulses.png", dpi=100)


def grid(name, rows, length=400):
    """One panel per (title, model)."""
    fig, axes = plt.subplots(len(rows), 1, figsize=(14, 1.9 * len(rows)), sharex=True)
    for ax, (title, model) in zip(axes, rows):
        ax.plot(gen.generate_from(model, length, 1).values, lw=0.9)
        ax.set_title(title, fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(out / name, dpi=100)


def one(timing, pulse, amplitude=Amplitude(1.0)):
    return EventPulsesModel((Train(timing, pulse, amplitude),))


every40 = Timing("periodic", 40.0, phase=10.0)
grid("event_pulses_shapes.png", [
    ("spike", one(every40, Pulse("spike"))),
    ("box, width 12 +-40%", one(every40, Pulse("box", 12.0, 0.4))),
    ("triangle, width 16", one(every40, Pulse("triangle", 16.0))),
    ("decay, time constant 8, rise 0.1 of it", one(every40, Pulse("decay", 8.0, 0.0, 0.1))),
    ("bump, width 4", one(every40, Pulse("bump", 4.0))),
    ("sawtooth", one(Timing("renewal", 40.0, gap_shape=3.0), Pulse("sawtooth"))),
    ("step, signs mixed", one(Timing("poisson", 25.0), Pulse("step"), Amplitude(1.0, up=0.5))),
])

spike = Pulse("decay", 2.0, 0.0, 0.3)
grid("event_pulses_timings.png", [
    ("periodic, period 20, jitter 0.1", one(Timing("periodic", 20.0, jitter=0.1), spike)),
    ("periodic, 4 ticks a beat, fill 0.3 (a rhythm)", one(Timing("periodic", 12.0, subdivisions=4, fill=0.3), spike)),
    ("poisson, mean gap 20", one(Timing("poisson", 20.0), spike)),
    ("hawkes, mean gap 20, branching 0.8 (bursts)", one(Timing("hawkes", 20.0, branching=0.8, half_life=6.0), spike)),
    ("renewal, gamma gaps of shape 0.4 (lumpy demand)", one(Timing("renewal", 20.0, gap_shape=0.4), Pulse("spike"))),
    ("renewal, weibull gaps of shape 4 (near regular)", one(Timing("renewal", 20.0, gap_law="weibull", gap_shape=4.0), spike)),
    ("two trains: a beat and its off-beat", EventPulsesModel((
        Train(Timing("periodic", 40.0), spike, Amplitude(1.0)),
        Train(Timing("periodic", 40.0, phase=20.0), spike, Amplitude(0.5, up=0.0))))),
], length=600)

grid("event_pulses_amplitudes.png", [
    ("constant", one(Timing("periodic", 15.0), Pulse("spike"))),
    ("iid log-normal, spread 0.6", one(Timing("periodic", 15.0), Pulse("spike"), Amplitude(1.0, kind="iid", spread=0.6))),
    ("AR(1) over events, 0.95", one(Timing("periodic", 15.0), Pulse("spike"), Amplitude(1.0, kind="ar", spread=0.6, ar=0.95))),
    ("trend, up e^1.5 over 600 steps", one(Timing("periodic", 15.0), Pulse("spike"), Amplitude(1.0, kind="trend", spread=1.5, period=600.0))),
    ("cycle, period 300", one(Timing("periodic", 15.0), Pulse("spike"), Amplitude(1.0, kind="cycle", spread=0.8, period=300.0))),
    ("signs mixed, P(up) 0.7", one(Timing("periodic", 15.0), Pulse("spike"), Amplitude(1.0, up=0.7))),
], length=1200)
