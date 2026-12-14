"""Batched params and paths (each generator's table.py) and training batches (generators/batch.py)."""

import numpy as np
import pytest
from scipy.stats import ks_2samp

from generators import REGISTRY, Classical, Generator, KernelSynth, rand
from generators.augment import (STEPS, AugmentedParams, Clip, Context, Dropout, LevelShift, Missingness, Spikes,
                                StateGaps, Stuck, Track, initial_track)
from generators.augment.core import Noise
from generators.base import streams
from generators.batch import BatchSampler, Source, _input_lengths, _noise
from generators.table import Rows


@pytest.fixture(params=sorted(REGISTRY))
def gen(request) -> Generator:
    return REGISTRY[request.param]()


def test_table_rows_are_valid_models(gen):
    table = gen.sample_table(60, np.random.default_rng(0))
    assert len(table) == 60
    for i in range(len(table)):
        s = gen.generate_from(table.row(i), 64, i)
        assert np.all(np.isfinite(s.values))
    idx = np.array([5, 0, 59])
    assert [table.take(idx).row(j) for j in range(3)] == [table.row(i) for i in idx]


def test_table_matches_sample_params(gen):
    """The vectorised sampler draws from the same prior as sample_params: compare the spread the
    models imply (their reference scale)."""
    n = 400
    table = gen.sample_table(n, np.random.default_rng(1))
    batched = gen.reference_table(table, np.ones(n, np.int64))[1]
    single = [gen.reference(gen.sample_params(streams(i)[0]), 1)[1][0] for i in range(n)]
    assert ks_2samp(np.log(batched), np.log(single)).pvalue > 1e-3


def test_table_paths(gen):
    n, L = 12, 300
    table, keys = gen.sample_table(n, np.random.default_rng(2)), rand.keys(2, n)
    flat = gen.simulate_table(table, np.full(n, L), keys)
    assert flat.shape == (n * L,) and np.all(np.isfinite(flat))
    x = flat.reshape(n, L)
    assert np.array_equal(x, gen.simulate_table(table, np.full(n, L), keys).reshape(n, L))
    # a row's path depends only on its model and its key, not on the rest of the batch
    for i in (0, 7):
        alone = gen.simulate_table(table.take(np.array([i])), [L], keys[i:i + 1])
        assert np.allclose(alone, x[i], rtol=1e-12, atol=1e-12)
    # the reference is the per-series one
    level, scale = gen.reference_table(table, np.full(n, L))
    for i in (0, 7):
        ref = gen.reference(table.row(i), L)
        assert np.allclose(level[i * L:(i + 1) * L], ref[0]) and np.allclose(scale[i * L:(i + 1) * L], ref[1])


def test_table_prefixes(gen):
    if isinstance(gen, KernelSynth):
        pytest.skip("KernelSynth draws the whole path at once (circulant embedding): no exact prefixes")
    n = 8
    table, keys = gen.sample_table(n, np.random.default_rng(3)), rand.keys(3, n)
    long = gen.simulate_table(table, np.full(n, 500), keys).reshape(n, 500)
    short = gen.simulate_table(table, np.full(n, 120), keys).reshape(n, 120)
    assert np.allclose(long[:, :120], short, rtol=1e-12, atol=1e-12)


def _sampler(**kw):
    return BatchSampler({name: cls() for name, cls in sorted(REGISTRY.items())}, **{"batch_size": 50, "length": 200, **kw})


def test_batch_shape_mix_and_reproducibility():
    sampler = _sampler()
    a, b = sampler.sample(7), sampler.sample(7)
    assert a.values.shape == a.observed.shape == (50, 200) and np.all(np.isfinite(a.values)) and a.observed.all()
    assert np.array_equal(a.values, b.values) and np.array_equal(a.source, b.source)
    assert not np.array_equal(a.values, sampler.sample(8).values)
    counts = np.bincount(a.source, minlength=len(REGISTRY))
    assert counts.sum() == 50 and np.all(counts >= 50 // len(REGISTRY))  # floor(50 / k) each, the rest at random
    assert len(set(a.source[:12])) > 1  # shuffled, not in blocks


def test_batch_rows_are_their_models_simulated():
    batch = _sampler().sample(9)
    for i in range(0, 50, 7):
        gen = REGISTRY[batch.names[batch.source[i]]]()
        if isinstance(gen, KernelSynth):
            continue  # its table type is its own; covered by test_table_paths
        row = gen.simulate_table(Rows((batch.params(i),)), [200], batch.keys[i:i + 1])
        assert np.allclose(row, batch.values[i], rtol=1e-12, atol=1e-12)


def test_batch_prefixes_and_lengths():
    sources = {"classical": Classical(), "categorical": REGISTRY["categorical"]()}
    long = BatchSampler(sources, 20, 400).sample(4)
    short = BatchSampler(sources, 20, 150).sample(4)
    assert np.array_equal(long.source, short.source)
    assert np.allclose(long.values[:, :150], short.values, rtol=1e-12, atol=1e-12)


def test_weights():
    sampler = BatchSampler({"a": Source(Classical(), 3.0), "b": Source(Classical(), 1.0)}, 100, 50)
    counts = np.bincount(sampler.sample(0).source)
    assert counts.tolist() == [75, 25]
    with pytest.raises(ValueError):
        BatchSampler({"a": Source(Classical(), 0.0)}, 10, 10)


def test_steps_and_params_on_demand():
    sampler = BatchSampler({"classical": Source(Classical(), steps=(Spikes(), Missingness()))}, 30, 300)
    batch = sampler.sample(1)
    assert not batch.observed.all() and np.all(np.isfinite(batch.values))
    p = batch.params(0)
    assert isinstance(p, AugmentedParams) and len(p.steps) == 2
    assert np.all(np.isfinite(Classical().generate_from(p.base, 50, 0).values))


def test_generator_without_tables():
    class Walk(Generator):
        name = "walk"

        def sample_params(self, rng):
            return float(rng.uniform(0.5, 2.0))

        def simulate(self, params, length, rng):
            return np.cumsum(params * rng.standard_normal(length))

    batch = BatchSampler({"walk": Walk(), "classical": Classical()}, 10, 64).sample(0)
    assert np.all(np.isfinite(batch.values))
    assert isinstance(batch.params(int(np.flatnonzero(batch.source == 0)[0])), float)


# Augmentation steps in batches

def test_noise_streams():
    a, b = Noise(5).random(1000), Noise(5).random(400)
    assert np.array_equal(a[:400], b)  # prefixes
    r = Noise(5)
    assert not np.array_equal(r.random(100), r.random(100))  # a stream per call
    assert np.isclose(a.mean(), 0.5, atol=0.05) and a.min() >= 0 and a.max() < 1
    assert len({c.key for c in Noise(5).spawn(4)} | {Noise(5).key}) == 5


@pytest.mark.parametrize("rate", [0.0, 0.003, 0.05, 0.6, 1.0])
def test_noise_events(rate):
    n = 200_000
    hits, u = Noise(9).events(n, rate)
    expected = n * rate
    assert abs(len(hits) - expected) <= 5 * np.sqrt(expected * (1 - rate)) + 1e-9
    assert np.all(np.diff(hits) > 0) and np.all((hits >= 0) & (hits < n))
    short_hits, short_u = Noise(9).events(50_000, rate)  # the first steps' events don't depend on n
    assert np.array_equal(short_hits, hits[hits < 50_000]) and np.array_equal(short_u, u[hits < 50_000])
    if 0 < rate < 1:
        from scipy.stats import kstest
        assert kstest(u, "uniform").pvalue > 1e-3
        gaps = np.diff(hits)  # geometric: P(gap = k) = (1 - rate)^(k - 1) rate
        assert np.isclose(gaps.mean(), 1 / rate, rtol=0.1)


def _rows(step, n=10, length=300, seed=0):
    """Settings, tracks and contexts for n rows of categorical series (so StateGaps can use their own states)."""
    gen = REGISTRY["categorical"]()
    settings = step.sample_rows(n, np.random.default_rng(seed))
    tracks, contexts = [], []
    for i, p in enumerate(settings):
        base = gen.generate(step.input_length(p, length), (seed, i))
        tracks.append(initial_track(gen, base.params, base.values))
        contexts.append(Context(gen, (seed, i), length, base))
    return settings, tracks, contexts


@pytest.mark.parametrize("name", sorted(STEPS))
def test_apply_rows_matches_apply(name):
    """A step over many rows at once gives each row what it gives that row alone."""
    step = STEPS[name]()
    settings, tracks, contexts = _rows(step)
    together = step.apply_rows(settings, tracks, [Noise(i) for i in range(len(tracks))], contexts)
    for i, (p, t, c) in enumerate(zip(settings, tracks, contexts)):
        alone = step.apply(p, t, Noise(i), c)
        for a, b in zip((alone.values, alone.observed, alone.level, alone.scale),
                        (together[i].values, together[i].observed, together[i].level, together[i].scale)):
            assert np.array_equal(a, b)


def test_sample_rows_follow_the_prior():
    step = Missingness()
    rows = step.sample_rows(4000, np.random.default_rng(1))
    for cause in step.parts:
        share = np.mean([any(isinstance(p, cause.param_types[0]) for p in r.parts) for r in rows])
        q = step.prior["on"][cause.name]
        assert abs(share - q) < 5 * np.sqrt(q * (1 - q) / len(rows)), cause.name
    gaps = StateGaps()
    together = gaps.sample_rows(1500, np.random.default_rng(2))
    rng = np.random.default_rng(3)
    alone = [gaps.sample_params(rng) for _ in range(1500)]
    for field in ("count", "prob"):
        assert ks_2samp([getattr(p, field) for p in together], [getattr(p, field) for p in alone]).pvalue > 1e-3
    assert ks_2samp([p.chain.n_states for p in together], [p.chain.n_states for p in alone]).pvalue > 1e-3
    for rule in gaps.prior["rules"]:
        a, b = np.mean([p.rule == rule for p in together]), np.mean([p.rule == rule for p in alone])
        assert abs(a - b) < 0.06


STEP_LIST = (Spikes(), LevelShift(), Stuck(), Dropout(), Clip(), Missingness())


def test_batch_steps_match_one_row_at_a_time():
    """Each row of a batch with steps is its model's path put through its steps alone."""
    sources = {k: Source(REGISTRY[k](), steps=STEP_LIST) for k in ("classical", "categorical", "tsi")}
    batch = BatchSampler(sources, 24, 300).sample(3)
    for i in range(24):
        gen, p, key = REGISTRY[batch.names[batch.source[i]]](), batch.params(i), batch.keys[i]
        lengths = _input_lengths(STEP_LIST, p.steps, 300)
        values, (level, scale) = gen.simulate_with_reference(Rows((p.base,)), [lengths[0]], batch.keys[i:i + 1])
        track = Track(values, np.ones(lengths[0], bool), level, scale)
        for step, s, r, m in zip(STEP_LIST, p.steps, _noise(key, len(STEP_LIST)), lengths[1:]):
            track = step.apply(s, track, r, Context(gen, int(key), m))
        np.testing.assert_allclose(track.values, batch.values[i], rtol=1e-12, atol=1e-12, err_msg=batch.names[batch.source[i]])
        assert np.array_equal(track.observed, batch.observed[i])


def test_batch_steps_keep_prefixes():
    sources = {k: Source(REGISTRY[k](), steps=STEP_LIST) for k in ("classical", "categorical")}
    long, short = BatchSampler(sources, 40, 500).sample(5), BatchSampler(sources, 40, 150).sample(5)
    assert not short.observed.all()
    assert np.allclose(long.values[:, :150], short.values, rtol=1e-12, atol=1e-12)
    assert np.array_equal(long.observed[:, :150], short.observed)
