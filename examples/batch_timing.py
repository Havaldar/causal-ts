"""How fast BatchSampler makes training batches: each generator on its own, all of them mixed, with
one thread and with all of them, and with one process per core (each single-threaded), which is
how a training loop's data workers would run it.

    python examples/batch_timing.py [batch_size] [length]
"""

import multiprocessing as mp
import os
import sys
import time

import numpy as np

from generators import REGISTRY
from generators.augment import Clip, LevelShift, Missingness, Spikes, Stuck
from generators.batch import BatchSampler, Source


def timed(sampler, reps=5):
    sampler.sample(0)  # compiles (or loads the compiled code) once
    times = []
    for i in range(reps):
        t = time.perf_counter()
        sampler.sample((1, i))
        times.append(time.perf_counter() - t)
    return float(np.median(times))


def mixed(batch_size, length, threads, steps=()):
    return BatchSampler({k: Source(c(), steps=steps) for k, c in sorted(REGISTRY.items())}, batch_size, length, threads)


TWO = (Spikes(), Missingness())
FIVE = (Spikes(), LevelShift(), Stuck(), Clip(), Missingness())


def worker(args):
    batch_size, length, reps, steps = args
    return 1 / timed(mixed(batch_size, length, 1, steps), reps)


def main(batch_size=512, length=8192):
    cores = os.cpu_count()
    print(f"{batch_size} x {length}, {cores} cores\n")
    for threads in (1, cores):
        print(f"{threads} thread(s)")
        for name, cls in sorted(REGISTRY.items()):
            t = timed(BatchSampler({name: cls()}, batch_size, length, threads), 3)
            print(f"  {name:13s} {t * 1e3:7.0f} ms per batch of only {name}")
        t = timed(mixed(batch_size, length, threads))
        print(f"  {'mixed':13s} {t * 1e3:7.0f} ms per batch ({1 / t:.1f} batches/s)")
        for label, steps in (("+ 2 steps", TWO), ("+ 5 steps", FIVE)):
            t = timed(mixed(batch_size, length, threads, steps), 3)
            print(f"  {label:13s} {t * 1e3:7.0f} ms per batch ({1 / t:.1f} batches/s), with "
                  + ", ".join(s.name for s in steps) + " on every row")
        print()
    with mp.get_context("spawn").Pool(cores) as pool:
        for label, steps in (("no steps", ()), ("+ 2 steps", TWO), ("+ 5 steps", FIVE)):
            rates = pool.map(worker, [(batch_size, length, 6, steps)] * cores)
            print(f"{cores} processes, 1 thread each, {label}: {sum(rates):.1f} batches/s in all")


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
