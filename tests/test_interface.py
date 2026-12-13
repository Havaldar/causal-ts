"""The contract every registered generator must keep (see generators/base.py)."""

import json

import numpy as np
import pytest

from generators import REGISTRY, Generator
from generators.base import streams


@pytest.fixture(params=sorted(REGISTRY))
def gen(request) -> Generator:
    return REGISTRY[request.param]()


def test_shape_and_finite(gen):
    for n in (1, 2, 17, 500):
        s = gen.generate(n, seed=n)
        assert s.values.shape == (n,) and s.values.dtype == np.float64 and np.all(np.isfinite(s.values))


def test_seed_reproduces(gen):
    a, b = gen.generate(300, seed=3), gen.generate(300, seed=3)
    assert np.array_equal(a.values, b.values) and a.params == b.params
    assert not np.array_equal(a.values, gen.generate(300, seed=4).values)


def test_params_do_not_depend_on_length(gen):
    assert gen.generate(50, seed=5).params == gen.generate(5000, seed=5).params


def test_generate_is_generate_from_sampled_params(gen):
    params = gen.sample_params(streams((9, 1))[0])
    assert np.array_equal(gen.generate(200, (9, 1)).values, gen.generate_from(params, 200, (9, 1)).values)


def test_params_round_trip_through_json(gen):
    s = gen.generate(200, seed=6)
    params = gen.params_from_dict(json.loads(json.dumps(gen.params_to_dict(s.params))))
    assert params == s.params
    assert np.array_equal(gen.generate_from(params, 200, seed=6).values, s.values)


def test_schema_covers_every_param_type(gen):
    schema = gen.param_schema()
    assert set(schema) == set(gen.param_types) and all(len(fields) >= 1 for fields in schema.values())


def test_generate_many(gen):
    short, long = gen.generate_many(3, (50, 200), seed=4), gen.generate_many(6, (50, 200), seed=4)
    assert all(np.array_equal(x.values, y.values) for x, y in zip(short, long))
    assert np.array_equal(long[2].values, gen.generate(len(long[2].values), (4, 2)).values)


def test_frame(gen):
    df = gen.generate_frame(3, (20, 40), seed=0, freq="h")
    assert list(df.columns)[:3] == ["unique_id", "ds", "y"] and df["unique_id"].nunique() == 3
    assert (df.groupby("unique_id")["ds"].diff().dropna() == np.timedelta64(1, "h")).all()


def test_contract_violation_is_caught():
    class Short(Generator):
        def sample_params(self, rng):
            return None

        def simulate(self, params, length, rng):
            return np.zeros(length - 1)

    with pytest.raises(ValueError):
        Short().generate(10, seed=0)
