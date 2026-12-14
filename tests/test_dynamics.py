"""Classical's stochastic dynamics: the latent level, its regimes, target, slope, maps and noise."""

import json

import numpy as np
import pytest

from generators import rand
from generators.base import streams
from generators.categorical import Dwell
from generators.classical import (STATIONARY, Classical, ClassicalModel, Component, Dynamics, Fractional, Observation,
                                  Regime, Slope, is_valid)
from generators.classical import dynamics as D
from generators.classical import table as T
from generators.tsi.components import Fourier, RBFSpline

WHITE = ClassicalModel((Component(1.0, 0.0, 1.0),))  # unit normal noise, mean 0
GEN = Classical()


def ensemble(model, n_rows, length, seed=0):
    """n_rows paths of one model, each from its own key: (n_rows, length)."""
    table = D.DynamicsTable.from_rows([model] * n_rows)
    return GEN.simulate_table(table, [length] * n_rows, rand.keys(seed, n_rows)).reshape(n_rows, length)


def white(**kw) -> Dynamics:
    return Dynamics(WHITE, 0.0, 1.0, **kw)


# Today's model stays reachable

def test_stationary_prior_is_the_noise_model_alone():
    gen = Classical(STATIONARY)
    for i in range(30):
        s = gen.generate(500, (4, i))
        key = rand.key(streams((4, i))[1])
        noise = T.simulate(T.ClassicalTable.from_rows([s.params.noise]), [500], [key], gen.prior)
        np.testing.assert_allclose(s.values, noise, rtol=1e-12, atol=1e-12)
    table = gen.sample_table(64, np.random.default_rng(1))
    keys = rand.keys(2, 64)
    np.testing.assert_allclose(gen.simulate_table(table, [300] * 64, keys), T.simulate(table.core, [300] * 64, keys, gen.prior),
                               rtol=1e-12, atol=1e-12)


def test_a_bare_noise_model_runs_as_itself():
    model = ClassicalModel((Component(1.0, 0.5, 2.0, (0.6,)),))
    y = GEN.generate_from(model, 200_000, 3).values
    mean, var = model.moments()
    assert y.mean() == pytest.approx(mean, abs=0.05) and y.var() == pytest.approx(var, rel=0.03)


# The recursion

def test_random_walk_variance_grows_linearly():
    x = ensemble(white(regimes=(Regime(0.0),)), 3000, 400)
    age = Classical().prior["start_age"]
    assert x[:, 0].var() == pytest.approx(age + 1, rel=0.08)
    assert x[:, -1].var() == pytest.approx(age + 400, rel=0.08)
    assert np.abs(x.mean(axis=0)).max() < 4 * np.sqrt((age + 400) / 3000)


def test_reverting_level_is_an_ar1():
    """kappa = 0.1, noise scale 2, offset 1.5: mean 1.5, variance 4 / (kappa (2 - kappa)), lag-1 correlation 0.9."""
    y = GEN.generate_from(white(regimes=(Regime(0.1, 2.0, 1.5),)), 400_000, 1).values
    assert y.mean() == pytest.approx(1.5, abs=0.15)
    assert y.var() == pytest.approx(4 / (0.1 * 1.9), rel=0.05)
    assert np.corrcoef(y[:-1], y[1:])[0, 1] == pytest.approx(0.9, abs=0.01)


def test_level_and_scale_set_the_units():
    a = GEN.generate_from(white(regimes=(Regime(0.05),)), 1000, 2).values
    b = GEN.generate_from(Dynamics(WHITE, 10.0, 3.0, (Regime(0.05),)), 1000, 2).values
    np.testing.assert_allclose(b, 10 + 3 * a, rtol=1e-12)


def test_damped_slope_moves_the_level_smoothly():
    """With no noise to speak of, a slope that wanders makes a smooth path: second differences
    are the slope's own steps."""
    model = Dynamics(WHITE, 0.0, 1.0, (Regime(0.0, 1e-9),), slope=Slope(0.01, 0.001))
    y = GEN.generate_from(model, 5000, 3).values
    assert np.std(np.diff(y, 2)) == pytest.approx(0.01, rel=0.05)
    assert np.std(np.diff(y)) > 10 * np.std(np.diff(y, 2))


def test_target_follows_trend_and_season():
    """With kappa = 1 and almost no noise, the series is the target: level + scale (T + S)."""
    trend, season = RBFSpline(200.0, 0.01, 123, 30.0), Fourier(24.0, (1.0, 0.3), (0.5, 0.0))
    model = Dynamics(WHITE, 5.0, 2.0, (Regime(1.0, 1e-9),), trend=trend, seasonals=(season,))
    t = np.arange(3000.0)
    np.testing.assert_allclose(GEN.generate_from(model, 3000, 0).values, 5 + 2 * (trend(t) + season(t)), atol=1e-6)


def test_regimes_share_time_by_mean_dwell():
    """Two stationary regimes 20 sds apart: the share of time in the upper one is its share of the
    mean dwells, for each dwell law."""
    for dwell in (Dwell("geometric", (100.0, 300.0)), Dwell("weibull", (100.0, 300.0), 0.6), Dwell("lomax", (100.0, 300.0), 2.5)):
        model = white(regimes=(Regime(1.0, 1.0, -10.0), Regime(1.0, 1.0, 10.0)), dwell=dwell)
        y = GEN.generate_from(model, 400_000, 5).values
        assert (y > 0).mean() == pytest.approx(0.75, abs=0.05), dwell.law
        runs = np.diff(np.flatnonzero(np.diff(y > 0)))
        assert np.median(runs) > 20  # regimes last, rather than flicker


def test_fractional_noise_has_unit_variance_and_long_memory():
    for h in (0.3, 0.8):
        y = GEN.generate_from(Dynamics(Fractional(h), 0.0, 1.0), 300_000, 7).values
        d = h - 0.5
        assert y.var() == pytest.approx(1.0, rel=0.05)
        assert np.corrcoef(y[:-1], y[1:])[0, 1] == pytest.approx(d / (1 - d), abs=0.02)
    y = GEN.generate_from(Dynamics(Fractional(0.9), 0.0, 1.0), 300_000, 7).values
    assert np.corrcoef(y[:-500], y[500:])[0, 1] > 0.05  # still correlated 500 steps apart


@pytest.mark.parametrize("map_", ["exp", "logistic", "softplus"])
def test_maps_are_monotone_functions_of_the_identity_path(map_):
    base = white(regimes=(Regime(0.01),), observation=Observation(noise=0.3))
    obs = Observation(map_, 0.2, 0.5, 3.0, 0.3)
    z = GEN.generate_from(base, 3000, 9).values
    y = GEN.generate_from(Dynamics(WHITE, 0.0, 1.0, base.regimes, observation=obs), 3000, 9).values
    expected = {"exp": 3 * np.exp(0.2 * z), "logistic": 1 / (1 + np.exp(-0.2 * (z - 0.5))),
                "softplus": 3 * np.log1p(np.exp(0.2 * (z - 0.5)))}[map_]
    np.testing.assert_allclose(y, expected, rtol=1e-9)


def test_exp_stays_finite_for_a_runaway_walk():
    model = white(regimes=(Regime(0.0, 50.0),), slope=Slope(1.0), observation=Observation("exp", 1.0))
    assert np.all(np.isfinite(GEN.generate_from(model, 100_000, 0).values))


# The contract

FEATURES = {
    "walk": white(regimes=(Regime(0.0),)),
    "regimes": Dynamics(ClassicalModel((Component(1.0, 0.3, 1.0, (0.5,)),)), 0.6, 1.2,
                        (Regime(0.02, 1.0, 1.0), Regime(1.0, 2.0, -1.0), Regime(0.0, 0.5, 0.0)), Dwell("lomax", (50.0, 80.0, 30.0), 1.8)),
    "target": white(regimes=(Regime(0.1),), trend=RBFSpline(100.0, 0.02, 7, 20.0), seasonals=(Fourier(7.0, (1.0,), (0.0,)),)),
    "slope": white(regimes=(Regime(0.0),), slope=Slope(0.01, 0.01), observation=Observation("exp", 0.01, noise=0.2)),
    "fractional": Dynamics(Fractional(0.85), 1.0, 2.0, (Regime(0.0),), observation=Observation("logistic", 0.1, 3.0)),
}


@pytest.mark.parametrize("model", FEATURES.values(), ids=FEATURES.keys())
def test_prefix_is_exact(model):
    long = GEN.generate_from(model, 9000, 5).values
    for n in (1, 37, 1000):
        np.testing.assert_allclose(GEN.generate_from(model, n, 5).values, long[:n], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("model", FEATURES.values(), ids=FEATURES.keys())
def test_reference_matches_the_ensemble(model):
    """The reference's level and scale against many paths of the model (white noise: exact for one
    regime; the regimes model uses its time-averaged regime and coloured noise, so only roughly)."""
    if isinstance(model.noise, Fractional) or len(model.regimes) > 1:
        pytest.skip("approximate there")
    x = ensemble(model, 4000, 1500)
    level, scale = GEN.reference(model, 1500)
    for t in (0, 100, 1499):
        if model.observation.map == "identity":
            assert x[:, t].mean() == pytest.approx(level[t], abs=0.1 * scale[t])
            assert x[:, t].std() == pytest.approx(scale[t], rel=0.08)
        else:  # through a map: the median sits at the level
            assert np.median(x[:, t]) == pytest.approx(level[t], rel=0.05)


def test_batch_rows_match_single_series():
    gen = Classical()
    table = gen.sample_table(40, np.random.default_rng(3))
    lengths, keys = np.arange(40) * 7 + 1, rand.keys(4, 40)
    batch = gen.simulate_table(table, lengths, keys)
    one_by_one = np.concatenate([gen.simulate_table(D.DynamicsTable.from_rows([table.row(i)]), [n], [k])
                                 for i, (n, k) in enumerate(zip(lengths, keys))])
    np.testing.assert_allclose(batch, one_by_one, rtol=1e-12, atol=1e-12)


def test_sampled_models_are_valid_finite_and_round_trip():
    gen = Classical()
    for i in range(150):
        s = gen.generate(4096, (9, i))
        assert is_valid(s.params) and np.all(np.isfinite(s.values))
        back = gen.params_from_dict(json.loads(json.dumps(gen.params_to_dict(s.params))))
        assert back == s.params


def test_prior_covers_every_kind():
    table = Classical().sample_table(4000, np.random.default_rng(0))
    assert set(np.unique(table.noise)) == {0, 1} and set(np.unique(table.map)) == {0, 1, 2, 3}
    assert set(np.unique(table.regimes)) == {1, 2, 3}
    used = np.arange(3) < table.regimes[:, None]
    k = table.reversion[used]
    assert (k == 1).mean() == pytest.approx(0.4, abs=0.03) and (k == 0).mean() == pytest.approx(0.25, abs=0.03)
    assert (table.slope_sd > 0).mean() == pytest.approx(0.15, abs=0.03)


@pytest.mark.parametrize("model", [
    white(regimes=(Regime(1.5),)), white(regimes=(Regime(0.5, 0.0),)), Dynamics(Fractional(1.0), 0.0, 1.0),
    Dynamics(WHITE, 0.0, 0.0), white(regimes=(Regime(), Regime())), white(observation=Observation("sqrt")),
    white(observation=Observation("exp", 0.0)), white(slope=Slope(-1.0)),
], ids=["reversion", "scale", "hurst", "units", "dwell", "map", "gain", "slope"])
def test_rejects_bad_params(model):
    assert not is_valid(model)
    with pytest.raises(ValueError):
        GEN.generate_from(model, 10, 0)
