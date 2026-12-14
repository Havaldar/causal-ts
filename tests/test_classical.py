import numpy as np
import pytest

from generators.base import streams
from generators.classical import (STATIONARY, ARCH, GARCH, GJR, TGARCH, Classical, ClassicalModel, Component, Constant,
                                  Independent, Segments, Softmax, StochVol, is_valid, pacf_to_ar)
from generators.shocks import abs_moment, innovations

CORE = (Component(0.7, 1.0, 0.5, (0.6, -0.2)), Component(0.3, -2.0, 1.5, (0.3,)))
VOLS = [Constant(), ARCH((0.3, 0.2)), GARCH(0.1, 0.85), GJR(0.05, 0.15, 0.8), TGARCH(0.03, 0.12, 0.85), StochVol(0.95, 0.3)]


def test_pacf_gives_stationary_ar():
    rng = np.random.default_rng(0)
    for _ in range(200):
        phi = pacf_to_ar(rng.uniform(-0.99, 0.99, rng.integers(1, 12)))
        assert np.abs(np.roots(np.r_[1.0, -phi][::-1])).min() > 1  # roots of 1 - sum phi_i z^i outside the unit circle


@pytest.mark.parametrize("volatility", VOLS, ids=lambda v: type(v).__name__)
@pytest.mark.parametrize("innovation", ["normal", "t", "laplace"])
def test_volatility_has_unit_variance(volatility, innovation):
    model = ClassicalModel(CORE, volatility=volatility, innovation=innovation, t_df=6.0)
    rng = np.random.default_rng(2)
    z = innovations(rng, model.innovation, model.t_df, 400_000)
    e = volatility.scales(z, rng, abs_moment(innovation, 6.0)) * z
    assert abs(np.mean(e**2) - 1) < 0.05


def test_abs_moment():
    rng = np.random.default_rng(4)
    for innovation in ("normal", "t", "laplace"):
        model = ClassicalModel(CORE, innovation=innovation, t_df=5.0)
        assert abs(np.abs(innovations(rng, model.innovation, model.t_df, 1_000_000)).mean() - abs_moment(innovation, 5.0)) < 0.005


@pytest.mark.parametrize("volatility", [Constant(), GARCH(0.1, 0.85), StochVol(0.95, 0.3)], ids=lambda v: type(v).__name__)
@pytest.mark.parametrize("shared,period,phi_s", [((), 0, 0.0), ((1.2, -0.5), 0, 0.0), ((), 12, 0.8), ((0.5,), 7, 0.6)],
                         ids=["core", "shared_ar", "seasonal", "both"])
def test_analytic_moments_match_simulation(volatility, shared, period, phi_s):
    model = ClassicalModel(CORE, volatility=volatility, shared_ar=shared, seasonal_period=period, seasonal_coef=phi_s)
    mean, var = model.moments()
    x = Classical().generate_from(model, 400_000, seed=3).values
    assert abs(x.mean() - mean) < 0.05 * np.sqrt(var) and abs(x.var() / var - 1) < 0.06


@pytest.mark.parametrize("shared", [(), (0.5,)], ids=["white", "ar1"])
def test_seasonal_factor_starts_stationary(shared):
    """The first values of a series already have the stationary variance: no slow seasonal warm-up."""
    model = ClassicalModel((Component(1.0, 0.0, 1.0),), shared_ar=shared, seasonal_period=24, seasonal_coef=0.9)
    x = np.stack([Classical().generate_from(model, 48, seed=i).values for i in range(4000)])
    assert np.abs(x.var(0) / model.moments()[1] - 1).max() < 0.15


def test_any_gate_is_stable():
    """Core equations with sum |phi| close to 1 and opposite signs, switched by sharp adversarial gates."""
    comps = (Component(0.5, 0.0, 1.0, (0.97,)), Component(0.5, 0.0, 1.0, (-0.97,)))
    for gate in [((8.0, 0.0), (-8.0, 0.0)), ((-8.0, 0.0), (8.0, 0.0)), ((0.0, 8.0), (0.0, -8.0)), ((8.0, -8.0), (-8.0, 8.0))]:
        y = Classical().generate_from(ClassicalModel(comps, Softmax(gate)), 200_000, seed=1).values
        assert np.abs(y).max() < 40  # 1 / (1 - 0.97) = 33 is the pathwise bound per unit of noise; noise is O(4)


def test_sampled_series_stay_bounded():
    """Sampled noise models stay near their mean, in units of their exact standard deviation."""
    gen = Classical(STATIONARY)
    for i in range(400):
        s = gen.generate(2048, (7, i))
        mean, var = s.params.noise.moments()
        assert np.abs(s.values - mean).max() < 100 * np.sqrt(var)


@pytest.mark.parametrize("mixing", [Independent(), Segments(50.0, 0.2), Softmax(((2.0, 0.0), (-2.0, 1.0)))],
                         ids=lambda m: type(m).__name__)
@pytest.mark.parametrize("volatility", [Constant(), GJR(0.05, 0.15, 0.8), StochVol(0.95, 0.3)], ids=lambda v: type(v).__name__)
def test_prefix_is_exact(mixing, volatility):
    gen = Classical()
    model = ClassicalModel(CORE, mixing, volatility, shared_ar=(0.5,), seasonal_period=7, seasonal_coef=0.5)
    long = gen.generate_from(model, 1000, seed=5).values
    assert np.array_equal(gen.generate_from(model, 37, seed=5).values, long[:37])


def test_segments_are_contiguous_mixes():
    r = Segments(100.0, 0.05).regimes(np.array([0.5, 0.5]), np.random.default_rng(6).random(20_000), np.random.default_rng(7))
    assert np.mean(r[1:] == r[:-1]) > 0.85  # near-pure segments; an independent draw would give 0.5


def test_softmax_regime_follows_the_state():
    """With a sharp gate, the low-intercept regime is active after a high value and vice versa."""
    comps = (Component(0.5, 2.0, 0.5, (0.5,)), Component(0.5, -2.0, 0.5, (0.5,)))
    model = ClassicalModel(comps, Softmax(((-6.0,), (6.0,))))
    y = Classical().generate_from(model, 20_000, seed=8).values
    above = y[:-1] > model.moments()[0]
    assert (y[1:][above] - 0.5 * y[:-1][above]).mean() < -1 and (y[1:][~above] - 0.5 * y[:-1][~above]).mean() > 1


@pytest.mark.parametrize("model", [
    ClassicalModel((Component(1.0, 0.0, 1.0, (0.6, -0.5)),)),
    ClassicalModel(CORE, shared_ar=(1.1,)),
    ClassicalModel(CORE, seasonal_period=12, seasonal_coef=1.0),
    ClassicalModel(CORE, volatility=GARCH(0.3, 0.75)),
    ClassicalModel(CORE, volatility=TGARCH(0.5, 0.5, 0.9)),
    ClassicalModel(CORE, Softmax(((1.0,),))),
    ClassicalModel(CORE, innovation="t", t_df=2.0),
], ids=["core_not_contracting", "shared_ar", "seasonal", "garch", "tgarch", "gate_shape", "t_df"])
def test_rejects_bad_params(model):
    with pytest.raises(ValueError):
        Classical().generate_from(model, 10, seed=0)


def test_sampled_models_are_valid():
    gen = Classical()
    for i in range(300):
        assert is_valid(gen.sample_params(streams((9, i))[0]))
