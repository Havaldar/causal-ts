"""The contract every registered generator must keep (see generators/base.py)."""

import numpy as np
import pytest

from generators import REGISTRY, Generator, Series


@pytest.fixture(params=sorted(REGISTRY))
def gen(request) -> Generator:
    return REGISTRY[request.param]()


def test_sample_contract(gen):
    rng = np.random.default_rng(0)
    for n in (1, 2, 17, 500):
        s = gen.sample(n, rng)
        assert isinstance(s, Series) and s.values.shape == (n,) and s.values.dtype == np.float64
        assert np.all(np.isfinite(s.values))


def test_seed_reproduces(gen):
    a, b = gen.generate(5, (50, 200), seed=3), gen.generate(5, (50, 200), seed=3)
    assert all(np.array_equal(x.values, y.values) for x, y in zip(a, b))


def test_series_depend_only_on_seed_and_index(gen):
    short, long = gen.generate(3, 100, seed=4), gen.generate(8, 100, seed=4)
    assert all(np.array_equal(x.values, y.values) for x, y in zip(short, long))
    assert not np.array_equal(long[0].values, long[1].values)


def test_frame(gen):
    df = gen.generate_frame(3, (20, 40), seed=0, freq="h")
    assert list(df.columns) == ["unique_id", "ds", "y"] and df["unique_id"].nunique() == 3
    assert (df.groupby("unique_id")["ds"].diff().dropna() == np.timedelta64(1, "h")).all()


def test_contract_violation_is_caught():
    class Short(Generator):
        def sample(self, length, rng):
            return Series(np.zeros(length - 1))

    with pytest.raises(ValueError):
        Short().generate(1, 10, seed=0)
