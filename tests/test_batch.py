"""Batched params and paths (each generator's table.py) and training batches (generators/batch.py)."""

import numpy as np
import pytest
from scipy.stats import ks_2samp

from generators import REGISTRY, Classical, Generator, KernelSynth, rand
from generators.augment import AugmentedParams, Missingness, Spikes
from generators.base import streams
from generators.batch import BatchSampler, Source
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
    counts = np.bincount(a.source, minlength=4)
    assert counts.sum() == 50 and np.all(counts >= 12)  # floor(50 / 4) each, the rest at random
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
