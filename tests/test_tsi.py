import numpy as np
import pytest

from generators.base import streams
from generators.shocks import GARCH, StochVol
from generators.tsi import TSI, Flat, Fourier, Irregular, RBFSpline, Spline, TSIModel

T = np.arange(5000, dtype=float)
KNOTS = ((100.0, 400.0, 1200.0), (0.02, -0.01, 0.005, -0.003))
TRENDS = [Flat(), Spline((), (0.01,)), Spline(*KNOTS), RBFSpline((), (0.01,), 50.0), RBFSpline(*KNOTS, 60.0)]


@pytest.mark.parametrize("trend", TRENDS, ids=repr)
def test_trends_start_at_zero_and_respect_their_slope_bound(trend):
    y = trend(T)
    assert y[0] == pytest.approx(0, abs=1e-12)
    assert np.abs(np.diff(y)).max() <= trend.max_slope() + 1e-9


def test_one_knot_is_a_line():
    assert np.allclose(Spline((), (0.01,))(T), 0.01 * T) and np.allclose(RBFSpline((), (0.01,), 50.0)(T), 0.01 * T)


def test_spline_has_one_slope_per_segment_and_keeps_the_last():
    d = np.diff(Spline(*KNOTS)(T))
    assert np.allclose(d[[50, 200, 800, 1300, 4900]], [0.02, -0.01, 0.005, -0.003, -0.003])


def test_rbf_spline_is_the_smoothed_spline():
    """Away from the knots it runs parallel to the spline, with the same slopes; near them it eases."""
    sp, rbf = Spline(*KNOTS), RBFSpline(*KNOTS, 60.0)
    gap = sp(T) - rbf(T)
    assert np.allclose(np.diff(rbf(T))[[700, 4900]], [0.005, -0.003])
    assert np.allclose(gap[700], gap[3000]) and np.allclose(gap[3000], gap[4999])
    assert np.abs(np.diff(np.diff(rbf(T)))).max() < 0.03 / 60  # no kinks: the slope changes over ~width


def test_rbf_spline_is_exact_far_from_its_knots():
    """The closed form doesn't underflow when knots are far apart relative to the width."""
    rbf = RBFSpline((1e4, 5e4), (0.01, -0.02, 0.0), 10.0)
    y = rbf(np.array([0.0, 9e3, 3e4, 1e5]))
    assert np.allclose(y, [0.0, 90.0, 100.0 - 0.02 * 2e4, 100.0 - 0.02 * 4e4]) and np.isfinite(y).all()


def test_fourier_is_periodic_with_zero_mean_and_its_amplitude():
    f = Fourier(24.0, (1.0, 0.3, -0.2), (0.2, -0.5, 0.1))
    y = f(T)
    assert np.allclose(y[:-24], y[24:]) and abs(y[:24].mean()) < 1e-12
    assert y[:24].std() * np.sqrt(2) == pytest.approx(f.amplitude)
    assert np.allclose(Fourier(12.0, (0.0,), (2.0,))(T), 2.0 * np.sin(2 * np.pi * T / 12))


def test_sampled_seasonals_have_their_amplitude_harmonics_and_period():
    gen = TSI()
    centres = np.array(gen.prior["periods"])
    for i in range(200):
        model = gen.sample_params(streams((5, i))[0])
        for s in model.seasonals:
            assert len(s.cos) == max(1, min(10, int(s.period // 2)))
            assert 0.2 - 1e-9 <= s.amplitude <= 3.0 + 1e-9
            assert np.abs(np.log(s.period / centres)).min() < 0.5  # near some calendar period
            assert not np.isclose(s.period, centres).any()  # but never exactly on it


def test_knot_count_is_log_uniform_and_gaps_are_in_steps():
    gen = TSI()
    counts = []
    for i in range(3000):
        trend = gen.sample_params(streams((7, i))[0]).trend
        if not isinstance(trend, Flat):
            counts.append(len(trend.slopes))
            assert len(trend.times) == len(trend.slopes) - 1
            gaps = np.diff((0.0, *trend.times))
            assert gaps.size == 0 or gaps.max() <= 3 * gaps.min() + 1e-9  # U(0.5, 1.5) G: no bunching
    counts = np.array(counts)
    assert counts.min() == 1 and 50 < counts.max() <= 100
    assert np.mean(counts == 1) == pytest.approx(np.log(2) / np.log(101), abs=0.03)  # ~15% straight lines


@pytest.mark.parametrize("irregular", [Irregular(2.0), Irregular(2.0, "t", 5.0, ar=0.9),
                                       Irregular(2.0, "laplace", volatility=GARCH(0.1, 0.85), ar=0.5),
                                       Irregular(2.0, volatility=StochVol(0.95, 0.3))], ids=str)
def test_irregular_has_its_sd(irregular):
    e = irregular(400_000, np.random.default_rng(0))
    assert e.std() == pytest.approx(2.0, rel=0.05) and abs(e.mean()) < 0.05
    assert np.corrcoef(e[:-1], e[1:])[0, 1] == pytest.approx(irregular.ar, abs=0.02)


@pytest.mark.parametrize("trend", TRENDS, ids=repr)
@pytest.mark.parametrize("log_amplitude", [0.0, 0.002])
def test_prefix_is_exact(trend, log_amplitude):
    model = TSIModel(trend, (Fourier(7.3, (1.0, 0.2, 0.1), (0.0, -0.4, 0.05)),), Irregular(0.5, "t", 4.0, GARCH(0.1, 0.8), 0.6),
                     2.0, 3.0, log_amplitude)
    long = TSI().generate_from(model, 3000, seed=1).values
    assert np.array_equal(TSI().generate_from(model, 77, seed=1).values, long[:77])


def test_sampled_prefixes_are_exact():
    gen = TSI()
    for i in range(50):
        long = gen.generate(5000, (8, i)).values
        assert np.array_equal(gen.generate(333, (8, i)).values, long[:333])


def test_multiplicative_is_positive_and_proportional():
    """In logs a multiplicative series is additive, so its seasonal swing scales with the level."""
    model = TSIModel(Spline((), (0.002,)), (Fourier(12.0, (0.0,), (1.0,)),), Irregular(0.0), scale=5.0, log_amplitude=0.1)
    y = TSI().generate_from(model, 2400, seed=0).values
    t = np.arange(2400)
    assert y.min() > 0 and np.allclose(np.log(y / 5.0), 0.1 * (0.002 * t + np.sin(2 * np.pi * t / 12)))


def test_sampled_series_stay_finite_at_100k_steps():
    gen = TSI()
    for i in range(300):
        assert np.isfinite(gen.generate(100_000, (6, i)).values).all()


@pytest.mark.parametrize("model", [
    TSIModel(Spline((5.0,), (1.0,))),
    TSIModel(Spline((5.0, 2.0), (1.0, 0.0, 1.0))),
    TSIModel(Spline((0.0,), (1.0, 0.0))),
    TSIModel(RBFSpline((5.0,), (1.0, 0.0), 0.0)),
    TSIModel(seasonals=(Fourier(0.0, (1.0,), (0.0,)),)),
    TSIModel(seasonals=(Fourier(12.0, (1.0, 2.0), (0.0,)),)),
    TSIModel(irregular=Irregular(1.0, ar=1.0)),
    TSIModel(irregular=Irregular(1.0, "t", 2.0)),
    TSIModel(scale=0.0),
    TSIModel(Spline((100.0,), (0.0, 1.0)), log_amplitude=0.1),
], ids=["spline_count", "spline_order", "knot_at_zero", "rbf_width", "period", "fourier_count", "ar", "t_df",
        "scale", "log_trend"])
def test_rejects_bad_params(model):
    with pytest.raises(ValueError):
        TSI().generate_from(model, 10, seed=0)


def test_sampled_models_are_valid():
    gen = TSI()
    for i in range(500):
        gen.sample_params(streams((9, i))[0]).check()
