import numpy as np

import pytest

from generators.mar import MAR, Component, MARModel, is_stationary, pacf_to_ar, second_order_radius


def test_pacf_gives_stationary_ar():
    rng = np.random.default_rng(0)
    for _ in range(200):
        phi = pacf_to_ar(rng.uniform(-0.99, 0.99, rng.integers(1, 12)))
        assert np.abs(np.roots(np.r_[1.0, -phi][::-1])).min() > 1  # roots of 1 - sum phi_i z^i outside the unit circle


def test_second_order_radius_matches_kronecker():
    rng = np.random.default_rng(1)
    for _ in range(20):
        k, p = 3, int(rng.integers(1, 5))
        coefs, w = rng.uniform(-1.2, 1.2, (k, p)), rng.dirichlet(np.ones(k))
        comp = [np.vstack([c, np.eye(p)[:-1]]) for c in coefs]
        exact = np.abs(np.linalg.eigvals(sum(wi * np.kron(a, a) for wi, a in zip(w, comp)))).max()
        assert np.isclose(second_order_radius(w, coefs, iters=3000, tol=1e-12), exact, rtol=1e-3)


MODEL = MARModel((Component(0.7, 1.0, 0.5, (0.6, -0.2)), Component(0.3, -2.0, 1.5, (0.3,))))


def test_stationary_mean():
    mean = (0.7 * 1.0 - 0.3 * 2.0) / (1 - 0.7 * 0.4 - 0.3 * 0.3)
    x = np.stack([MAR().generate_from(MODEL, 8, seed=i).values for i in range(4000)])
    assert np.abs(x.mean(0) - mean).max() < 0.1


def test_prefix_is_exact():
    gen = MAR()
    for seed in range(5):
        long = gen.generate(1000, seed)
        assert np.array_equal(gen.generate(37, seed).values, long.values[:37])


def test_seasonal_factor_expands():
    c = Component(1.0, 0.0, 1.0, (0.5,), seasonal_period=4, seasonal_coef=0.8)
    assert np.allclose(c.coefs(), [0.5, 0, 0, 0.8, -0.4])  # (1 - 0.5B)(1 - 0.8B^4)


def test_rejects_nonstationary_params():
    with pytest.raises(ValueError):
        MAR().generate_from(MARModel((Component(1.0, 0.0, 1.0, (1.1,)),)), 10, seed=0)


def test_sampled_models_are_second_order_stationary():
    gen, rng = MAR(), np.random.default_rng(3)
    for _ in range(100):
        assert is_stationary(gen.sample_params(rng))
