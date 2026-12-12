import numpy as np
import pytest

from generators.base import streams
from generators.mar import (ARCH, GARCH, GJR, MAR, TGARCH, Component, Constant, Independent, MARModel, Segments,
                            Softmax, StochVol, is_stationary, moments, pacf_to_ar, variance_ratio)
from generators.mar.ar import stack
from generators.mar.generator import abs_moment, innovations

MODEL = MARModel((Component(0.7, 1.0, 0.5, (0.6, -0.2)), Component(0.3, -2.0, 1.5, (0.3,))))
VOLS = [Constant(), ARCH((0.3, 0.2)), GARCH(0.1, 0.85), GJR(0.05, 0.15, 0.8), TGARCH(0.03, 0.12, 0.85), StochVol(0.95, 0.3)]


def test_pacf_gives_stationary_ar():
    rng = np.random.default_rng(0)
    for _ in range(200):
        phi = pacf_to_ar(rng.uniform(-0.99, 0.99, rng.integers(1, 12)))
        assert np.abs(np.roots(np.r_[1.0, -phi][::-1])).min() > 1  # roots of 1 - sum phi_i z^i outside the unit circle


def test_variance_ratio_is_exact_stability_test():
    """Finite iff the second-moment map's spectral radius (from the Kronecker form) is < 1."""
    rng = np.random.default_rng(1)
    for _ in range(300):
        k, p = 3, int(rng.integers(1, 5))
        coefs, w = rng.uniform(-1.3, 1.3, (k, p)), rng.dirichlet(np.ones(k))
        comp = [np.vstack([c, np.eye(p)[:-1]]) for c in coefs]
        rho = np.abs(np.linalg.eigvals(sum(wi * np.kron(a, a) for wi, a in zip(w, comp)))).max()
        if abs(rho - 1) > 1e-6:
            assert (rho < 1) == np.isfinite(variance_ratio(w, coefs))


@pytest.mark.parametrize("volatility", VOLS, ids=lambda v: type(v).__name__)
@pytest.mark.parametrize("innovation", ["normal", "t", "laplace"])
def test_volatility_has_unit_variance(volatility, innovation):
    model = MARModel(MODEL.components, volatility=volatility, innovation=innovation, t_df=6.0)
    rng = np.random.default_rng(2)
    z = innovations(rng, model, 400_000)
    e = volatility.scales(z, rng, abs_moment(innovation, 6.0)) * z
    assert abs(np.mean(e**2) - 1) < 0.05


@pytest.mark.parametrize("volatility", VOLS, ids=lambda v: type(v).__name__)
def test_analytic_moments_match_simulation(volatility):
    model = MARModel(MODEL.components, volatility=volatility)
    mean, var = moments(*stack(model.components))
    x = MAR().generate_from(model, 300_000, seed=3).values
    assert abs(x.mean() - mean) < 0.05 and abs(x.var() / var - 1) < 0.05


def test_abs_moment():
    rng = np.random.default_rng(4)
    for innovation in ("normal", "t", "laplace"):
        model = MARModel(MODEL.components, innovation=innovation, t_df=5.0)
        assert abs(np.abs(innovations(rng, model, 1_000_000)).mean() - abs_moment(innovation, 5.0)) < 0.005


@pytest.mark.parametrize("mixing", [Independent(), Segments(50.0, 0.2), Softmax(((2.0, 0.0), (-2.0, 1.0)))],
                         ids=lambda m: type(m).__name__)
@pytest.mark.parametrize("volatility", [Constant(), GJR(0.05, 0.15, 0.8), StochVol(0.95, 0.3)], ids=lambda v: type(v).__name__)
def test_prefix_is_exact(mixing, volatility):
    gen, model = MAR(), MARModel(MODEL.components, mixing, volatility)
    long = gen.generate_from(model, 1000, seed=5).values
    assert np.array_equal(gen.generate_from(model, 37, seed=5).values, long[:37])


def test_segments_are_contiguous_mixes():
    seg, w = Segments(100.0, 0.05), np.array([0.5, 0.5])
    r = seg.regimes(w, np.array([[0.5], [-0.5]]), np.random.default_rng(6).random(20_000), np.random.default_rng(7))
    assert np.mean(r[1:] == r[:-1]) > 0.85  # near-pure segments; an independent draw would give 0.5


def test_softmax_regime_follows_the_state():
    """With a sharp gate, the low-intercept regime is active after a high value and vice versa."""
    comps = (Component(0.5, 2.0, 0.5, (0.5,)), Component(0.5, -2.0, 0.5, (0.5,)))
    model = MARModel(comps, Softmax(((-6.0,), (6.0,))))
    y = MAR().generate_from(model, 20_000, seed=8).values
    mean = moments(*stack(comps))[0]
    above = y[:-1] > mean
    assert (y[1:][above] - 0.5 * y[:-1][above]).mean() < -1 and (y[1:][~above] - 0.5 * y[:-1][~above]).mean() > 1


def test_seasonal_factor_expands():
    c = Component(1.0, 0.0, 1.0, (0.5,), seasonal_period=4, seasonal_coef=0.8)
    assert np.allclose(c.coefs(), [0.5, 0, 0, 0.8, -0.4])  # (1 - 0.5B)(1 - 0.8B^4)


@pytest.mark.parametrize("model", [
    MARModel((Component(1.0, 0.0, 1.0, (1.1,)),)),
    MARModel(MODEL.components, volatility=GARCH(0.3, 0.75)),
    MARModel(MODEL.components, volatility=TGARCH(0.5, 0.5, 0.9)),
    MARModel(MODEL.components, Softmax(((1.0,),))),  # one gate row for two components
    MARModel(MODEL.components, innovation="t", t_df=2.0),
], ids=["explosive_ar", "garch", "tgarch", "gate_shape", "t_df"])
def test_rejects_bad_params(model):
    with pytest.raises(ValueError):
        MAR().generate_from(model, 10, seed=0)


def test_sampled_models_are_usable():
    gen = MAR()
    for i in range(100):
        assert is_stationary(gen.sample_params(streams((9, i))[0]))
