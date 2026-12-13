import numpy as np
import pytest

from generators.base import streams
from generators.shocks import GARCH, StochVol
from generators.tsi import TSI, Flat, Fourier, Irregular, RBFSpline, Spline, TSIModel

T = np.arange(5000, dtype=float)
TRENDS = [Flat(), Spline(300.0, 0.01, 3), Spline(4.0, 0.02, 4, 0.2), RBFSpline(300.0, 0.01, 90.0, 3),
          RBFSpline(4.0, 0.02, 1.5, 4)]


@pytest.mark.parametrize("trend", TRENDS, ids=repr)
def test_trends_start_at_zero_and_respect_their_slope_bound(trend):
    y = trend(T)
    assert y[0] == pytest.approx(0, abs=1e-12)
    assert np.abs(np.diff(y)).max() <= trend.max_slope() + 1e-9


def test_knots_cover_the_whole_series_evenly():
    for gap in (2.0, 37.0, 900.0):
        times, slopes = Spline(gap, 0.01, 5).knots(100_000)
        gaps = np.diff(times)
        assert times[0] == 0 and times[-1] > 100_000 and len(slopes) == len(times)
        assert gaps.min() >= 0.5 * gap - 1e-9 and gaps.max() <= 1.5 * gap + 1e-9  # never bunched up
        assert gaps.mean() == pytest.approx(gap, rel=0.1)


def test_knots_do_not_depend_on_how_far_they_are_drawn():
    spline = Spline(3.0, 0.01, 6)
    short, long = spline.knots(100), spline.knots(50_000)
    assert np.array_equal(short[0], long[0][:len(short[0])]) and np.array_equal(short[1], long[1][:len(short[1])])


def test_spline_has_its_knots_slopes():
    spline = Spline(300.0, 0.01, 3)
    times, slopes = spline.knots(5000)
    d = np.diff(spline(T))
    for j, (a, b) in enumerate(zip(times, times[1:])):
        i = int(np.ceil(a))  # the step from i to i + 1 lies wholly between knots j and j + 1
        if i + 1 <= min(b, 4999):
            assert d[i] == pytest.approx(slopes[j])
    assert np.abs(spline.knots(10**6)[1]).max() <= spline.max_slope()


def test_slopes_do_not_grow_with_short_gaps():
    """The slopes' spread is slope_sd whatever the gap, so frequent knots wiggle rather than steepen."""
    for gap in (1.0, 1000.0):
        assert Spline(gap, 0.01, 8).knots(2_000_000)[1].std() == pytest.approx(0.01, rel=0.05)


def test_rbf_spline_is_the_smoothed_spline():
    """Away from the knots it runs parallel to the spline, with the same slopes; near them it eases."""
    sp, rbf = Spline(300.0, 0.01, 3), RBFSpline(300.0, 0.01, 20.0, 3)
    times, slopes = sp.knots(5000)
    gap = sp(T) - rbf(T)
    mids = [int((a + b) / 2) for a, b in zip(times, times[1:]) if b < 5000 and b - a > 250]
    assert np.allclose(gap[mids], gap[mids[0]], atol=1e-9)
    assert np.allclose(np.diff(rbf(T))[mids], slopes[[np.searchsorted(times, m, side="right") - 1 for m in mids]])
    assert np.abs(np.diff(np.diff(rbf(T)))).max() < 2 * sp.max_slope() / 20  # no kinks: the slope changes over ~width


def test_rbf_spline_is_exact_at_any_t():
    """Each point is computed on its own, so evaluating far out or in pieces gives the same values."""
    rbf = RBFSpline(40.0, 0.01, 15.0, 9)
    t = np.arange(20_000, dtype=float)
    assert np.array_equal(rbf(t)[[17, 9_999, 19_999]], rbf(np.array([17.0, 9_999.0, 19_999.0])))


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


def test_sampled_knot_gaps_run_from_1_to_1024_steps():
    gen = TSI()
    gaps = [m.trend.gap_mean for m in (gen.sample_params(streams((7, i))[0]) for i in range(2000))
            if not isinstance(m.trend, Flat)]
    assert 1 <= min(gaps) < 2 and 600 < max(gaps) <= 1024
    assert np.mean(np.array(gaps) < 32) == pytest.approx(0.5, abs=0.05)  # 1024 / LogU(1, 1024): log-uniform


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
    trend = Spline(50.0, 0.002, 2)
    model = TSIModel(trend, (Fourier(12.0, (0.0,), (1.0,)),), Irregular(0.0), scale=5.0, log_amplitude=0.1)
    y = TSI().generate_from(model, 2400, seed=0).values
    t = np.arange(2400, dtype=float)
    assert y.min() > 0 and np.allclose(np.log(y / 5.0), 0.1 * (trend(t) + np.sin(2 * np.pi * t / 12)))


def test_sampled_series_stay_finite_at_100k_steps():
    gen = TSI()
    for i in range(300):
        assert np.isfinite(gen.generate(100_000, (6, i)).values).all()


@pytest.mark.parametrize("model", [
    TSIModel(Spline(0.0, 0.01, 1)),
    TSIModel(Spline(10.0, -0.01, 1)),
    TSIModel(Spline(10.0, 0.01, 1, 1.0)),
    TSIModel(RBFSpline(10.0, 0.01, 0.0, 1)),
    TSIModel(seasonals=(Fourier(0.0, (1.0,), (0.0,)),)),
    TSIModel(seasonals=(Fourier(12.0, (1.0, 2.0), (0.0,)),)),
    TSIModel(irregular=Irregular(1.0, ar=1.0)),
    TSIModel(irregular=Irregular(1.0, "t", 2.0)),
    TSIModel(scale=0.0),
    TSIModel(Spline(100.0, 1.0, 1), log_amplitude=0.1),
], ids=["gap_mean", "slope_sd", "gap_spread", "rbf_width", "period", "fourier_count", "ar", "t_df",
        "scale", "log_trend"])
def test_rejects_bad_params(model):
    with pytest.raises(ValueError):
        TSI().generate_from(model, 10, seed=0)


def test_sampled_models_are_valid():
    gen = TSI()
    for i in range(500):
        gen.sample_params(streams((9, i))[0]).check()
