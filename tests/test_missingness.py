"""Missingness steps (generators/augment/missingness.py): what each cause does. The contract every
step meets (shape, JSON, exact prefixes) is in test_augment.py, which runs over these too."""

import numpy as np
import pytest

from generators import TSI, Categorical, Classical
from generators.augment import (Augmented, AugmentedParams, LateStart, Missing, Missingness, RandomMissing,
                                ReportingRate, ScheduledGaps, StateGaps, ValueGaps, Window)
from generators.augment import missingness as M
from generators.base import streams


def run(gen, settings, n, seed=0, steps=None):
    aug = Augmented(gen, steps or [_step_for(s) for s in settings])
    base_params = gen.sample_params(streams(seed)[0])
    return aug.generate_from(AugmentedParams(base_params, tuple(settings)), n, seed)


def _step_for(settings):
    return next(cls() for cls in M.MISSINGNESS.values() if type(settings) in cls.param_types)


def runs(mask):
    """Lengths of the runs of True."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def test_gaps_leave_values_alone():
    for settings in (M.RandomMissingSettings(0.1), M.MissingSettings(50, 5), M.LateStartSettings(30),
                     M.ValueGapSettings("above", 0.5)):
        s = run(Classical(), [settings], 2000, seed=3)
        assert np.array_equal(s.values, s.base.values) and not s.observed.all()
        assert np.isnan(s.masked()[~s.observed]).all() and np.isfinite(s.masked()[s.observed]).all()


def test_random_missing_rate():
    s = run(TSI(), [M.RandomMissingSettings(0.07)], 50000, seed=1)
    assert 1 - s.observed.mean() == pytest.approx(0.07, abs=0.005)
    assert runs(~s.observed).mean() < 1.2  # isolated points, not stretches


def test_stretch_lengths_follow_the_dwell_means():
    s = run(Classical(), [M.MissingSettings(observed=200, missing=8)], 200000, seed=2)
    gaps, kept = runs(~s.observed), runs(s.observed)
    assert gaps.mean() == pytest.approx(8, rel=0.15) and kept.mean() == pytest.approx(200, rel=0.15)
    assert s.observed[0]  # starts observed


def test_lomax_gaps_are_mostly_short_with_a_long_tail():
    geo = runs(~run(Classical(), [M.MissingSettings(100, 10)], 400000, seed=4).observed)
    lomax = runs(~run(Classical(), [M.MissingSettings(100, 10, "lomax", 1.3)], 400000, seed=4).observed)
    assert np.median(lomax) < np.median(geo) and lomax.max() > 3 * geo.max()


def test_max_gap_cuts_gaps():
    s = run(Classical(), [M.MissingSettings(20, 30, "lomax", 1.2, max_gap=40)], 100000, seed=5)
    gaps = runs(~s.observed)
    assert gaps.max() <= 40 and np.sum(gaps == 40) > 5


def test_weekends_and_every_kth():
    weekends = M.ScheduleSettings("weekends_daily", (Window(7, 2, offset=3),))
    s = run(TSI(), [weekends], 700, seed=0)
    t = np.arange(700)
    np.testing.assert_array_equal(~s.observed, (t + 3) % 7 < 2)
    every = run(TSI(), [M.ScheduleSettings("every_k", (Window(5, 1),))], 100, seed=0)
    np.testing.assert_array_equal(~every.observed, t[:100] % 5 == 0)


def test_windows_add_up_and_skips_keep_whole_windows():
    both = M.ScheduleSettings("nights_and_weekends_hourly", (Window(24, 8), Window(168, 48, 0, skip=0.5)))
    s = run(TSI(), [both], 168 * 200, seed=1)
    gaps = ~s.observed
    t = np.arange(len(gaps))
    assert np.all(gaps[t % 24 < 8])  # nights always out
    weekend = (t % 168 >= 8) & (t % 168 < 48) & (t % 24 >= 8)  # weekend hours outside the nights
    per_week = gaps[weekend].reshape(200, -1)
    assert np.all(per_week.all(axis=1) | ~per_week.any(axis=1))  # a weekend is out whole or kept whole
    assert 0.3 < per_week.all(axis=1).mean() < 0.7


def test_scheduled_prior_makes_sense():
    step = ScheduledGaps()
    rng = np.random.default_rng(0)
    for _ in range(300):
        p = step.sample_params(rng)
        p.check()
        assert all(0 < w.length < w.period or w.period == w.length == 1 for w in p.windows) and p.windows


def test_state_gaps_follow_the_series_own_states():
    gen = Categorical()
    found = 0
    for seed in range(20):
        params = gen.sample_params(streams(seed)[0])
        p = M.StateGapSettings("lowest", 1, 1.0, params, 0, own=True)
        s = run(gen, [p], 3000, seed=seed)
        marked = M.gap_states(s.base.params, "lowest", 1)
        np.testing.assert_array_equal(~s.observed, np.isin(s.base.states, marked))
        level = np.array([e.level for e in s.base.params.numeric.effects])
        assert level[marked[0]] == level.min()
        found += (~s.observed).any()
    assert found > 10


def test_state_gaps_on_another_generator_run_their_own_chain():
    chain = Categorical().sample_params(np.random.default_rng(3))
    p = M.StateGapSettings("shortest", 2, 0.8, chain, seed=11, own=True)  # own is ignored: TSI has no states
    s = run(TSI(), [p], 5000, seed=0)
    states, _ = Categorical().simulate_paths(chain, 5000, np.random.default_rng(11), numeric=False)
    inside = np.isin(states, M.gap_states(chain, "shortest", 2))
    assert not np.any(~s.observed & ~inside)
    if inside.sum() > 200:
        assert (~s.observed[inside]).mean() == pytest.approx(0.8, abs=0.08)


def test_value_gaps_use_the_model_reference():
    gen = TSI()
    s = run(gen, [M.ValueGapSettings("above", 1.0)], 3000, seed=2)
    level, scale = gen.reference(s.params.base, 3000)
    np.testing.assert_array_equal(~s.observed, s.values > level + scale)
    low = run(gen, [M.ValueGapSettings("below", -0.5)], 3000, seed=2)
    np.testing.assert_array_equal(~low.observed, low.values < level - 0.5 * scale)


def test_soft_value_gaps_get_likelier_past_the_threshold():
    gen = Classical()
    s = run(gen, [M.ValueGapSettings("above", 0.0, prob=0.9, softness=0.5)], 100000, seed=6)
    level, scale = gen.reference(s.params.base, 1)
    z = (s.values - level[0]) / scale[0]
    share = [(~s.observed[(z > a) & (z <= a + 0.5)]).mean() for a in (-2, -1, 0, 1)]
    assert np.all(np.diff(share) > 0) and share[-1] < 0.9


def test_late_start():
    s = run(Classical(), [M.LateStartSettings(120)], 500, seed=0)
    assert not s.observed[:120].any() and s.observed[120:].all()
    assert not run(Classical(), [M.LateStartSettings(120)], 50, seed=0).observed.any()


def test_reporting_rate_turns_finer():
    p = M.ReportingSettings(before=7, after=1, change=100, offset=2)
    s = run(TSI(), [p], 300, seed=1)
    t = np.arange(300)
    np.testing.assert_array_equal(s.observed, np.where(t < 100, (t + 2) % 7 == 0, True))
    np.testing.assert_array_equal(s.values, s.base.values)
    coarser = run(TSI(), [M.ReportingSettings(1, 4, 50)], 300, seed=1)
    assert coarser.observed[:50].all() and coarser.observed[50:].mean() == pytest.approx(0.25, abs=0.01)


def test_reporting_means():
    s = run(TSI(), [M.ReportingSettings(4, 1, 1000, offset=1, how="mean")], 200, seed=2)
    x = s.base.values
    for t in np.flatnonzero(s.observed):
        assert s.values[t] == pytest.approx(x[max(0, t - 3):t + 1].mean())
    np.testing.assert_array_equal(s.values[~s.observed], x[~s.observed])


def test_missingness_combines_causes():
    step = Missingness()
    late, weekends = M.LateStartSettings(40), M.ScheduleSettings("weekends_daily", (Window(7, 2),))
    combined = run(Classical(), [M.MissingnessSettings((weekends, late))], 400, seed=0, steps=[step])
    a = run(Classical(), [late], 400, seed=0)
    b = run(Classical(), [weekends], 400, seed=0)
    np.testing.assert_array_equal(combined.observed, a.observed & b.observed)


def test_missingness_prior_turns_causes_on_independently():
    rng = np.random.default_rng(0)
    every = Missingness({"on": {m.name: 1.0 for m in M.MECHANISMS}})
    assert len(every.sample_params(rng).parts) == len(M.MECHANISMS)
    assert Missingness({"on": {}}).sample_params(rng).parts == ()
    counts = [len(Missingness().sample_params(np.random.default_rng(i)).parts) for i in range(300)]
    assert 0.6 < np.mean(counts) / sum(Missingness.PRIOR["on"].values()) < 1.4
    # The stretch cause's settings don't depend on which other causes are on.
    only = Missingness({"on": {"missing": 1.0}}).sample_params(np.random.default_rng(5)).parts
    with_more = Missingness({"on": {"missing": 1.0, "late_start": 1.0, "value_gaps": 1.0}}).sample_params(
        np.random.default_rng(5)).parts
    assert only[0] in with_more
    with pytest.raises(ValueError):
        Missingness({"on": {"nope": 1.0}})


def test_sub_priors_reach_the_causes():
    step = Missingness({"on": {"missing": 1.0}, "missing": {"observed": (10.0, 10.0), "missing": (2.0, 2.0)}})
    p = step.sample_params(np.random.default_rng(1)).parts[0]
    assert p.observed == pytest.approx(10.0) and p.missing == pytest.approx(2.0)


def test_categorical_with_state_gaps_and_full_missingness():
    for steps in ([StateGaps()], [Missingness()], [Missing(), RandomMissing(), ValueGaps(), LateStart(),
                                                    ReportingRate(), ScheduledGaps()]):
        aug = Augmented(Categorical(), steps)
        for seed in range(6):
            short, long = aug.generate(150, seed), aug.generate(900, seed)
            np.testing.assert_array_equal(short.observed, long.observed[:150])
            np.testing.assert_allclose(short.values, long.values[:150], rtol=1e-12, atol=1e-12)
