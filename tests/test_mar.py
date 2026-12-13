import numpy as np
import pytest

from generators.base import streams
from generators.mar import (ARCH, GARCH, GJR, MAR, TGARCH, Component, Constant, Independent, MARModel, Segments,
                            Softmax, StochVol, is_valid, pacf_to_ar)
from generators.mar.generator import REGIME_DRIFT_MAX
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
    model = MARModel(CORE, volatility=volatility, innovation=innovation, t_df=6.0)
    rng = np.random.default_rng(2)
    z = innovations(rng, model.innovation, model.t_df, 400_000)
    e = volatility.scales(z, rng, abs_moment(innovation, 6.0)) * z
    assert abs(np.mean(e**2) - 1) < 0.05


def test_abs_moment():
    rng = np.random.default_rng(4)
    for innovation in ("normal", "t", "laplace"):
        model = MARModel(CORE, innovation=innovation, t_df=5.0)
        assert abs(np.abs(innovations(rng, model.innovation, model.t_df, 1_000_000)).mean() - abs_moment(innovation, 5.0)) < 0.005


@pytest.mark.parametrize("volatility", [Constant(), GARCH(0.1, 0.85), StochVol(0.95, 0.3)], ids=lambda v: type(v).__name__)
@pytest.mark.parametrize("shared,period,phi_s", [((), 0, 0.0), ((1.2, -0.5), 0, 0.0), ((), 12, 0.8), ((0.5,), 7, 0.6)],
                         ids=["core", "shared_ar", "seasonal", "both"])
def test_analytic_moments_match_simulation(volatility, shared, period, phi_s):
    model = MARModel(CORE, volatility=volatility, shared_ar=shared, seasonal_period=period, seasonal_coef=phi_s)
    mean, var = model.moments()
    x = MAR().generate_from(model, 400_000, seed=3).values
    assert abs(x.mean() - mean) < 0.05 * np.sqrt(var) and abs(x.var() / var - 1) < 0.06


@pytest.mark.parametrize("shared", [(), (0.5,)], ids=["white", "ar1"])
def test_seasonal_factor_starts_stationary(shared):
    """The first values of a series already have the stationary variance: no slow seasonal warm-up."""
    model = MARModel((Component(1.0, 0.0, 1.0),), shared_ar=shared, seasonal_period=24, seasonal_coef=0.9)
    x = np.stack([MAR().generate_from(model, 48, seed=i).values for i in range(4000)])
    assert np.abs(x.var(0) / model.moments()[1] - 1).max() < 0.15


def test_any_gate_is_stable():
    """Core equations with sum |phi| close to 1 and opposite signs, switched by sharp adversarial gates."""
    comps = (Component(0.5, 0.0, 1.0, (0.97,)), Component(0.5, 0.0, 1.0, (-0.97,)))
    for gate in [((8.0, 0.0), (-8.0, 0.0)), ((-8.0, 0.0), (8.0, 0.0)), ((0.0, 8.0), (0.0, -8.0)), ((8.0, -8.0), (-8.0, 8.0))]:
        y = MAR().generate_from(MARModel(comps, Softmax(gate)), 200_000, seed=1).values
        assert np.abs(y).max() < 40  # 1 / (1 - 0.97) = 33 is the pathwise bound per unit of noise; noise is O(4)


def test_sampled_series_stay_bounded():
    """Stationary series stay near their mean; integrated ones have bounded increments
    (in standard deviations of y, plus the drift)."""
    gen = MAR()
    for i in range(400):
        s = gen.generate(2048, (7, i))
        m = s.params
        if m.integration == "none":
            mean, var = m.moments()
            assert np.abs(s.values - mean).max() < 100 * np.sqrt(var)
        else:
            step = m.stationary(s.values) / (m.log_vol if m.integration == "exp_cumsum" else 1)
            assert np.abs(step).max() < 100 / np.sqrt(1 - m.growth_ar)


def test_exponentiated_series_stay_finite_and_positive():
    """The trend is bounded (|d| <= 0.1 and regime drift <= 0.2 sd, log_vol <= 0.02: at most
    0.006 of log level a step), so at 100k steps the log level stays below exp's overflow at 709."""
    gen = MAR({"integration": {"exp_cumsum": 1.0}, "growth_ar_prob": 0.5})
    for i in range(200):
        x = gen.generate(100_000, (10, i)).values
        assert x.min() > 0 and np.abs(np.log(x)).max() < 709


@pytest.mark.parametrize("mixing", [Independent(), Segments(50.0, 0.2), Softmax(((2.0, 0.0), (-2.0, 1.0)))],
                         ids=lambda m: type(m).__name__)
@pytest.mark.parametrize("volatility", [Constant(), GJR(0.05, 0.15, 0.8), StochVol(0.95, 0.3)], ids=lambda v: type(v).__name__)
@pytest.mark.parametrize("integration", ["none", "cumsum", "exp_cumsum"])
def test_prefix_is_exact(mixing, volatility, integration):
    gen = MAR()
    model = MARModel(CORE, mixing, volatility, shared_ar=(0.5,), seasonal_period=7, seasonal_coef=0.5,
                     integration=integration, drift=0.05, log_vol=0.01, growth_ar=0.0 if integration == "none" else 0.8)
    long = gen.generate_from(model, 1000, seed=5).values
    assert np.array_equal(gen.generate_from(model, 37, seed=5).values, long[:37])


@pytest.mark.parametrize("mixing", [Independent(), Segments(50.0, 0.2), Softmax(((2.0, 0.0), (-2.0, 1.0)))],
                         ids=lambda m: type(m).__name__)
def test_integration_wraps_the_stationary_series(mixing):
    """Undoing the integration gives back the stationary series in sd units, with the regime
    means' contribution capped and the drift added."""
    gen = MAR()
    base = MARModel(CORE, mixing, GJR(0.05, 0.15, 0.8), shared_ar=(0.5,))
    for integration, scale in (("cumsum", 1.0), ("exp_cumsum", 0.01)):
        model = MARModel(CORE, mixing, GJR(0.05, 0.15, 0.8), shared_ar=(0.5,), integration=integration,
                         drift=0.05, log_vol=0.01)
        steps = model.stationary(gen.generate_from(model, 20_000, seed=3).values) / scale
        y = gen.generate_from(base, 20_000, seed=3).values
        assert np.corrcoef(steps, y[1:])[0, 1] > 0.5  # the same path
        assert np.abs(steps.mean() - 0.05) < REGIME_DRIFT_MAX and 0.3 < steps.std() < 1.5  # sd units of y


def test_segments_are_contiguous_mixes():
    r = Segments(100.0, 0.05).regimes(np.array([0.5, 0.5]), np.random.default_rng(6).random(20_000), np.random.default_rng(7))
    assert np.mean(r[1:] == r[:-1]) > 0.85  # near-pure segments; an independent draw would give 0.5


def test_softmax_regime_follows_the_state():
    """With a sharp gate, the low-intercept regime is active after a high value and vice versa."""
    comps = (Component(0.5, 2.0, 0.5, (0.5,)), Component(0.5, -2.0, 0.5, (0.5,)))
    model = MARModel(comps, Softmax(((-6.0,), (6.0,))))
    y = MAR().generate_from(model, 20_000, seed=8).values
    above = y[:-1] > model.moments()[0]
    assert (y[1:][above] - 0.5 * y[:-1][above]).mean() < -1 and (y[1:][~above] - 0.5 * y[:-1][~above]).mean() > 1


@pytest.mark.parametrize("model", [
    MARModel((Component(1.0, 0.0, 1.0, (0.6, -0.5)),)),
    MARModel(CORE, shared_ar=(1.1,)),
    MARModel(CORE, seasonal_period=12, seasonal_coef=1.0),
    MARModel(CORE, volatility=GARCH(0.3, 0.75)),
    MARModel(CORE, volatility=TGARCH(0.5, 0.5, 0.9)),
    MARModel(CORE, Softmax(((1.0,),))),
    MARModel(CORE, innovation="t", t_df=2.0),
    MARModel(CORE, integration="twice"),
    MARModel(CORE, integration="exp_cumsum", log_vol=0.0),
    MARModel(CORE, integration="cumsum", growth_ar=1.0),
], ids=["core_not_contracting", "shared_ar", "seasonal", "garch", "tgarch", "gate_shape", "t_df", "integration",
        "log_vol", "growth_ar"])
def test_rejects_bad_params(model):
    with pytest.raises(ValueError):
        MAR().generate_from(model, 10, seed=0)


def test_sampled_models_are_valid():
    gen = MAR()
    for i in range(300):
        assert is_valid(gen.sample_params(streams((9, i))[0]))
