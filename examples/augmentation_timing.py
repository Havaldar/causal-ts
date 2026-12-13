"""How long each augmentation step takes on its own (median and slowest over 12 settings drawn
from its prior, on a Classical series), and what a list of steps adds to a generator's call.

    python examples/augmentation_timing.py
"""

import time

import numpy as np

from generators import REGISTRY, Classical
from generators.augment import STEPS, TRANSFORMS, Augmented, Context, initial_track
from generators.augment.core import noise_streams
from generators.base import streams


def per_step(n, reps=12):
    gen = Classical()
    params = gen.sample_params(streams(0)[0])
    x = gen.generate_from(params, 25 * n, 0).values  # enough input for any aggregate block
    out = {}
    for name, cls in STEPS.items():
        step, times = cls(), []
        for r in range(reps):
            settings = step.sample_params(np.random.default_rng(r))
            track = initial_track(gen, params, x[:step.input_length(settings, n)])
            t = time.perf_counter()
            step.apply(settings, track, noise_streams(r, 1)[0], Context(gen, r, n))
            times.append(time.perf_counter() - t)
        out[name] = (np.median(times) * 1e3, max(times) * 1e3)
    return out


def chain(names, sizes=((2048, 60), (100_000, 5))):
    steps = [STEPS[k]() for k in names]
    for name, cls in REGISTRY.items():
        gen = cls()
        aug = Augmented(gen, steps)
        for n, reps in sizes:
            aug.generate(n, 0), gen.generate(n, 0)
            base, both = [], []
            for s in range(reps):
                t = time.perf_counter(); gen.generate(n, s); base.append(time.perf_counter() - t)
                t = time.perf_counter(); aug.generate(n, s); both.append(time.perf_counter() - t)
            b, a = np.median(base) * 1e3, np.median(both) * 1e3
            print(f"{name:12s} n={n:6d}: alone {b:7.2f} ms, with the steps {a:7.2f} ms")


if __name__ == "__main__":
    per_step(64, 2)  # compile the numba parts
    res = {n: per_step(n) for n in (2048, 100_000)}
    print(f"{'step':14s} {'2048 med':>9s} {'max':>7s} {'100k med':>9s} {'max':>7s}   (ms)")
    for k in STEPS:
        (a, b), (c, d) = res[2048][k], res[100_000][k]
        print(f"{k:14s} {a:9.3f} {b:7.3f} {c:9.2f} {d:7.2f}")
    names = [k for k in TRANSFORMS if k not in ("mix", "stretch", "aggregate")]
    print(f"\nA generator alone and with {len(names)} steps ({', '.join(names)}):")
    chain(names)
