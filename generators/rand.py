"""Random numbers inside compiled loops: one independent stream per series.

Batched generation runs one compiled loop per series, in parallel. Each series gets a 64-bit
key, and its stream is SplitMix64 started from that key (Steele, Lea & Flood 2014: a counter
passed through a strong mixer; it passes BigCrush). So a series' draws depend on its key alone,
not on the batch it is in, its place in the batch or the number of threads, and a loop that
draws in time order keeps prefixes exact (step t's draws don't depend on the length).

A stream is a one-element uint64 array, updated in place:

    st = stream(key)            # or stream(key, salt) for a second, independent stream
    u = uniform(st)             # [0, 1)
    z = normal(st)              # ziggurat (Marsaglia & Tsang 2000), about 3x numba's own

``keys(seed, n)`` gives the keys of a batch: key i doesn't depend on n.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

GOLDEN = np.uint64(0x9E3779B97F4A7C15)


@njit(inline="always")
def _mix(z):
    """SplitMix64's finaliser: a bijection of 64-bit words that scrambles every bit."""
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@njit(inline="always")
def stream(key, salt=0):
    """A new stream from a key; different salts give independent streams of the same key."""
    st = np.empty(1, np.uint64)
    st[0] = _mix(np.uint64(key) + np.uint64(salt + 1) * GOLDEN)
    return st


@njit(inline="always")
def bits(st):
    st[0] += GOLDEN
    return _mix(st[0])


@njit(inline="always")
def uniform(st):
    """Uniform on [0, 1), 53 bits."""
    return (bits(st) >> np.uint64(11)) * (1.0 / 9007199254740992.0)


# Ziggurat tables: 128 layers of equal area under exp(-x^2 / 2).
_R = 3.442619855899
_V = 9.91256303526217e-3


def _tables():
    x = np.zeros(129)
    x[0], x[1] = _V / math.exp(-_R * _R / 2), _R
    for i in range(2, 128):
        x[i] = math.sqrt(-2 * math.log(_V / x[i - 1] + math.exp(-x[i - 1] ** 2 / 2)))
    return x, np.exp(-x * x / 2)


_ZX, _ZF = _tables()


@njit(inline="always")
def normal(st):
    """Standard normal. Most draws take one 64-bit word: 7 bits pick a layer and the sign, the
    rest the position; points outside a layer's inner box are accepted against the density."""
    while True:
        b = bits(st)
        i = int(b & np.uint64(127))
        sign = 1.0 if (b >> np.uint64(7)) & np.uint64(1) else -1.0
        x = (b >> np.uint64(11)) * (1.0 / 9007199254740992.0) * _ZX[i]
        if x < _ZX[i + 1]:
            return sign * x
        if i == 0:  # the tail beyond R
            while True:
                a = -math.log(1.0 - uniform(st)) / _R
                if -2.0 * math.log(1.0 - uniform(st)) > a * a:
                    return sign * (_R + a)
        if _ZF[i + 1] + uniform(st) * (_ZF[i] - _ZF[i + 1]) < math.exp(-0.5 * x * x):
            return sign * x


@njit(inline="always")
def exponential(st):
    return -math.log(1.0 - uniform(st))


@njit
def gamma(st, shape):
    """Gamma(shape, 1) (Marsaglia & Tsang 2000; shape < 1 by the boost U^(1/shape))."""
    boost = 1.0
    if shape < 1.0:
        boost = uniform(st) ** (1.0 / shape)
        shape += 1.0
    d = shape - 1.0 / 3.0
    c = 1.0 / math.sqrt(9.0 * d)
    while True:
        z = normal(st)
        v = 1.0 + c * z
        if v <= 0:
            continue
        v = v * v * v
        u = uniform(st)
        if u < 1.0 - 0.0331 * z**4:  # the squeeze: accepts most draws without the logs below
            return d * v * boost
        if math.log(u + 1e-300) < 0.5 * z * z + d - d * v + d * math.log(v):
            return d * v * boost


@njit(inline="always")
def log_uniform(st, lo, hi):
    return math.exp(math.log(lo) + uniform(st) * (math.log(hi) - math.log(lo)))


# Unit-variance innovations, by code: the order of shocks.INNOVATIONS.
NORMAL, STUDENT_T, LAPLACE = 0, 1, 2


@njit(inline="always")
def innovation(st, kind, df):
    """A unit-variance draw: normal, Student t with df > 2, or Laplace."""
    if kind == STUDENT_T:
        return normal(st) * math.sqrt((df - 2.0) / (2.0 * gamma(st, df / 2.0)))
    if kind == LAPLACE:
        return (1.0 if uniform(st) < 0.5 else -1.0) * exponential(st) / math.sqrt(2.0)
    return normal(st)


@njit(cache=True)
def uniforms(key, salt, n):
    """The first n uniforms of stream(key, salt), as an array."""
    st = stream(key, salt)
    out = np.empty(n)
    for t in range(n):
        out[t] = uniform(st)
    return out


@njit(cache=True)
def child(key, salt):
    """A new key, independent of ``key`` and of its other children: for a stream of streams."""
    return stream(key, salt)[0]


def keys(seed, n: int) -> np.ndarray:
    """n stream keys from a seed (an int or a tuple of ints); key i is the same for any n >= i + 1."""
    return np.random.SeedSequence(seed).generate_state(n, np.uint64) if n else np.zeros(0, np.uint64)


def key(rng: np.random.Generator) -> np.uint64:
    """One key drawn from a numpy generator."""
    return np.uint64(rng.integers(0, 2**64, dtype=np.uint64))
