import numpy as np
import pytest

from generators.shocks import GARCH, StochVol
from generators.tsi import TSI, Damped, Exponential, Flat, Harmonic, Irregular, Linear, Logistic, Piecewise, TSIModel

T = np.arange(5000, dtype=float)
TRENDS = [Flat(), Linear(0.01), Exponential(2.0, 0.002), Exponential(2.0, -0.002), Logistic(5.0, 300.0, 40.0),
          Piecewise((100.0, 400.0), (0.02, -0.01, 0.005)), Damped(-3.0, 200.0)]


@pytest.mark.parametrize("trend", TRENDS, ids=lambda t: type(t).__name__)
def test_trends_start_at_zero_and_respect_their_slope_bound(trend):
    y = trend(T)
    assert y[0] == pytest.approx(0, abs=1e-12)
    assert np.abs(np.diff(y)).max() <= trend.max_slope() + 1e-9 or np.isinf(trend.max_slope())


def test_trend_shapes():
    assert Logistic(5.0, 300.0, 40.0)(np.array([1e6]))[0] == pytest.approx(5 - 5 / (1 + np.exp(300 / 40)))
    assert Damped(-3.0, 200.0)(np.array([1e5]))[0] == pytest.approx(-3)
    pw = Piecewise((100.0, 400.0), (0.02, -0.01, 0.005))
    assert np.allclose(np.diff(pw(T))[[50, 200, 1000]], [0.02, -0.01, 0.005])  # continuous, one slope per piece


def test_harmonic_period_and_envelope():
    h = Harmonic(24.0, 2.0, 0.3, overtones=True)
    assert np.allclose(h(T[:-24]), h(T[24:]))
    m = Harmonic(10.0, 1.0, 0.0, mod_depth=0.5, mod_cycles=20.0)
    assert 1.4 < np.abs(m(T)).max() <= 1.5  # amplitude swings by +-50% over 20 cycles (steps miss the exact peak)


@pytest.mark.parametrize("irregular", [Irregular(2.0), Irregular(2.0, "t", 5.0, ar=0.9),
                                       Irregular(2.0, "laplace", volatility=GARCH(0.1, 0.85), ar=0.5),
                                       Irregular(2.0, volatility=StochVol(0.95, 0.3))], ids=str)
def test_irregular_has_its_sd(irregular):
    e = irregular(400_000, np.random.default_rng(0))
    assert e.std() == pytest.approx(2.0, rel=0.05) and abs(e.mean()) < 0.05
    assert np.corrcoef(e[:-1], e[1:])[0, 1] == pytest.approx(irregular.ar, abs=0.02)


@pytest.mark.parametrize("trend", TRENDS, ids=lambda t: type(t).__name__)
@pytest.mark.parametrize("log_amplitude", [0.0, 0.002])
def test_prefix_is_exact(trend, log_amplitude):
    if log_amplitude and isinstance(trend, Exponential) and trend.rate > 0:
        return
    model = TSIModel(trend, (Harmonic(7.0, 1.0, 0.0, True, 0.4, 10.0),), Irregular(0.5, "t", 4.0, GARCH(0.1, 0.8), 0.6),
                     2.0, 3.0, log_amplitude)
    long = TSI().generate_from(model, 3000, seed=1).values
    assert np.array_equal(TSI().generate_from(model, 77, seed=1).values, long[:77])


def test_multiplicative_is_positive_and_proportional():
    """In logs a multiplicative series is additive, so its seasonal swing scales with the level."""
    model = TSIModel(Linear(0.002), (Harmonic(12.0, 1.0, 0.0),), Irregular(0.0), scale=5.0, log_amplitude=0.1)
    y = TSI().generate_from(model, 2400, seed=0).values
    assert y.min() > 0 and np.allclose(np.log(y / 5.0), 0.1 * (0.002 * np.arange(2400) + np.sin(2 * np.pi * np.arange(2400) / 12)))


def test_sampled_series_stay_finite_at_100k_steps():
    gen = TSI()
    for i in range(300):
        assert np.isfinite(gen.generate(100_000, (6, i)).values).all()


@pytest.mark.parametrize("model", [
    TSIModel(Exponential(1.0, 0.01)),
    TSIModel(Piecewise((5.0,), (1.0,))),
    TSIModel(Piecewise((5.0, 2.0), (1.0, 0.0, 1.0))),
    TSIModel(Logistic(1.0, 0.0, 0.0)),
    TSIModel(harmonics=(Harmonic(12.0, 1.0, 0.0, mod_depth=1.0, mod_cycles=5.0),)),
    TSIModel(irregular=Irregular(1.0, ar=1.0)),
    TSIModel(irregular=Irregular(1.0, "t", 2.0)),
    TSIModel(scale=0.0),
    TSIModel(Linear(1.0), log_amplitude=0.1),
], ids=["exp_rate", "piecewise_count", "piecewise_order", "logistic_width", "mod_depth", "ar", "t_df", "scale",
        "log_trend"])
def test_rejects_bad_params(model):
    with pytest.raises(ValueError):
        TSI().generate_from(model, 10, seed=0)


def test_sampled_models_are_valid():
    from generators.base import streams
    gen = TSI()
    for i in range(500):
        gen.sample_params(streams((9, i))[0]).check()
