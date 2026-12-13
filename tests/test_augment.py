"""Augmentation steps (generators/augment): the contract for every step on every generator, and
what each step does."""

import json

import numpy as np
import pytest

from generators import REGISTRY, TSI, Classical, KernelSynth
from generators.augment import (STEPS, Aggregate, Augmented, AugmentedParams, Bound, Clip, Dropout, Flip, LevelShift,
                                Missing, Mix, Quantize, Reverse, Smooth, Spikes, Stretch, Stuck, Warp,
                                running_quantile, running_reference, schema)
from generators.augment import steps as S
from generators.base import streams

PREFIX_GENERATORS = ("classical", "tsi", "categorical")  # KernelSynth's FFT draw is prefix-consistent only in law


@pytest.fixture(params=sorted(STEPS))
def step(request):
    return STEPS[request.param]()


@pytest.fixture(params=sorted(REGISTRY))
def gen(request):
    return REGISTRY[request.param]()


def run(gen, settings, n, seed=0, steps=None):
    """The augmented series of ``gen``'s series ``seed`` with the given settings."""
    aug = Augmented(gen, steps or [_step_for(s) for s in settings])
    base_params = gen.sample_params(streams(seed)[0])
    return aug.generate_from(AugmentedParams(base_params, tuple(settings)), n, seed)


def _step_for(settings):
    return next(cls() for cls in STEPS.values() if type(settings) in cls.param_types)


# The contract, for every step on every generator

def test_shape_finite_and_reproducible(gen, step):
    aug = Augmented(gen, [step])
    for n in (1, 2, 17, 400):
        for seed in range(3):
            s = aug.generate(n, seed)
            assert s.values.shape == s.observed.shape == (n,) and np.all(np.isfinite(s.values))
            assert np.array_equal(s.values, aug.generate(n, seed).values)


def test_params_round_trip_through_json(gen, step):
    aug = Augmented(gen, [step])
    for seed in range(5):
        s = aug.generate(300, seed)
        params = aug.params_from_dict(json.loads(json.dumps(aug.params_to_dict(s.params))))
        assert params == s.params
        assert np.array_equal(aug.generate_from(params, 300, seed).values, s.values)


def test_prefixes_are_exact(step):
    if not step.prefix_exact:
        pytest.skip("not prefix-exact by design")
    for name in PREFIX_GENERATORS:
        aug = Augmented(REGISTRY[name](), [step])
        for seed in range(8):
            short, long = aug.generate(120, seed), aug.generate(700, seed)
            np.testing.assert_allclose(short.values, long.values[:120], rtol=1e-12, atol=1e-12)
            assert np.array_equal(short.observed, long.observed[:120])


def test_reverse_is_flagged_and_breaks_prefixes():
    assert [name for name, cls in STEPS.items() if not cls.prefix_exact] == ["reverse"]
    aug = Augmented(Classical(), [Reverse()])
    assert not np.allclose(aug.generate(100, 1).values, aug.generate(200, 1).values[:100])


def test_base_series_is_unchanged(gen):
    aug = Augmented(gen, [Spikes(), Clip(), Missing()])
    for seed in range(3):
        s = aug.generate(250, seed)
        plain = gen.generate(250, seed)
        assert np.array_equal(s.base.values, plain.values) and s.params.base == plain.params
        assert type(s.base) is type(plain)  # e.g. CategoricalSeries, with its states


def test_adding_a_step_keeps_earlier_settings_and_draws():
    one, two = Augmented(TSI(), [Spikes()]), Augmented(TSI(), [Spikes(), Flip({"around": {"zero": 1.0}})])
    for seed in range(5):
        a, b = one.generate(300, seed), two.generate(300, seed)
        assert a.params.steps[0] == b.params.steps[0]
        np.testing.assert_array_equal(b.values, -a.values)


def test_length_changing_steps_draw_enough_input():
    aug = Augmented(Classical(), [Aggregate(), Stretch(), Aggregate()])
    for seed in range(10):
        s = aug.generate(333, seed)
        assert len(s.values) == 333 and len(s.base.values) == aug.input_lengths(s.params, 333)[0]


def test_schema_and_frame():
    sc = schema([cls() for cls in STEPS.values()])
    assert {"SpikeSettings", "ClipSettings", "Bound", "MixSettings"} <= set(sc)
    df = Augmented(TSI(), [Missing({"rate": (0.05, 0.1)})]).generate_frame(3, 100, seed=0, freq="D")
    assert list(df.columns) == ["unique_id", "ds", "y", "observed"] and not df["observed"].all()


def test_unknown_prior_entry_is_refused():
    with pytest.raises(ValueError):
        Spikes({"rates": (0.1, 0.2)})


# What each step does

def test_spikes_are_one_step_outliers_in_reference_sds():
    s = run(Classical(), [S.SpikeSettings(0.05, 8.0, 1.0)], 30000, seed=2)
    d = s.values - s.base.values
    hits = d != 0
    assert 0.03 < hits.mean() < 0.07 and np.all(d[hits] > 0)
    _, sd = Classical().reference(s.params.base, 1)
    assert np.sqrt(np.mean(d[hits] ** 2)) == pytest.approx(8.0 * sd[0], rel=0.1)


def test_flip():
    gen = TSI()
    s = run(gen, [S.FlipSettings("level")], 500, seed=3)
    level, _ = gen.reference(s.params.base, 500)
    np.testing.assert_allclose(s.values, 2 * level - s.base.values)
    np.testing.assert_allclose(run(gen, [S.FlipSettings("zero")], 500, seed=3).values, -s.base.values)


def test_clip_hard_floor_at_zero_gives_exact_zeros():
    s = run(KernelSynth(), [S.ClipSettings(lower=Bound("absolute", 0.0))], 1000, seed=1)
    assert s.values.min() == 0.0 and np.mean(s.values == 0) > 0.2
    np.testing.assert_array_equal(s.values, np.maximum(s.base.values, 0))


def test_clip_soft_saturates_without_reaching():
    s = run(KernelSynth(), [S.ClipSettings(upper=Bound("reference", 0.5, softness=0.2))], 2000, seed=4)
    assert s.values.max() < 0.5 and np.all(s.values <= s.base.values)
    far = s.base.values < -1
    np.testing.assert_allclose(s.values[far], s.base.values[far], atol=1e-3)


def test_clip_running_quantile_is_causal():
    x = np.random.default_rng(0).standard_normal(500)
    q = running_quantile(x, 0.9, 50, 10)
    assert np.all(np.isnan(q[:9]))
    for t in (9, 30, 49, 50, 200, 499):
        assert q[t] == pytest.approx(np.quantile(x[max(0, t - 49):t + 1], 0.9))
    s = run(TSI(), [S.ClipSettings(upper=Bound("quantile", 0.9, window=50, min_count=10))], 500, seed=5)
    cap = running_quantile(s.base.values, 0.9, 50, 10)
    assert np.all(s.values[9:] <= cap[9:] + 1e-12) and np.array_equal(s.values[:9], s.base.values[:9])


def test_quantize_plain_and_random():
    gen = KernelSynth()
    s = run(gen, [S.QuantizeSettings(0.25, stochastic=False)], 1000, seed=0)
    step = 0.25 * gen.reference(s.params.base, 1)[1][0]
    np.testing.assert_allclose(s.values, np.round(s.base.values / step) * step)
    r = run(gen, [S.QuantizeSettings(1.0, stochastic=True)], 20000, seed=0)
    k = r.values / gen.reference(r.params.base, 1)[1][0]
    assert np.allclose(k, np.round(k)) and np.all(np.abs(k - r.base.values) < 1)
    assert abs(np.mean(r.values - r.base.values)) < 0.02  # unbiased on average


def test_reverse():
    s = run(Classical(), [S.ReverseSettings()], 300, seed=1)
    np.testing.assert_array_equal(s.values, s.base.values[::-1])


def test_mix():
    gen = Classical()
    same = run(gen, [S.MixSettings((1.0, 0.0), (123,), ("",))], 400, seed=2)
    np.testing.assert_allclose(same.values, same.base.values)
    blend = run(gen, [S.MixSettings((0.5, 0.5), (123,), ("",))], 400, seed=2)
    other = gen.generate(400, 123)
    lvl, sd = gen.reference(blend.params.base, 1)
    lvl2, sd2 = gen.reference(other.params, 1)
    a, a2 = np.hypot(lvl[0], sd[0]), np.hypot(lvl2[0], sd2[0])
    np.testing.assert_allclose(blend.values, 0.5 * blend.base.values + 0.5 * a / a2 * other.values)
    mixed = run(gen, [S.MixSettings((0.3, 0.3, 0.4), (1, 2), ("tsi", "kernel_synth"))], 400, seed=2)
    assert np.all(np.isfinite(mixed.values))


def test_stretch_and_aggregate():
    s = run(Classical(), [S.StretchSettings(2.0)], 101, seed=3)
    np.testing.assert_allclose(s.values[::2], s.base.values[:51])
    np.testing.assert_allclose(s.values[1::2], (s.base.values[:50] + s.base.values[1:51]) / 2)
    fast = run(Classical(), [S.StretchSettings(0.5)], 100, seed=3)
    np.testing.assert_allclose(fast.values, fast.base.values[:200:2])
    agg = run(Classical(), [S.AggregateSettings(4, "sum")], 50, seed=3)
    np.testing.assert_allclose(agg.values, agg.base.values.reshape(50, 4).sum(axis=1))
    mean = run(Classical(), [S.AggregateSettings(3, "mean")], 50, seed=3)
    np.testing.assert_allclose(mean.values, mean.base.values.reshape(50, 3).mean(axis=1))


def test_warp_is_monotone():
    for settings in (S.WarpSettings("boxcox", 0.8, lam=0.0), S.WarpSettings("boxcox", 0.5, lam=0.5),
                     S.WarpSettings("sinh_arcsinh", 1.0, tail=1.7, skew=0.6)):
        s = run(TSI(), [settings], 800, seed=6)
        order = np.argsort(s.base.values, kind="stable")
        assert np.all(np.diff(s.values[order]) >= -1e-9 * np.abs(s.values).max())
        if settings.kind == "boxcox":
            assert s.values.min() >= 0


def test_faults():
    stuck = run(Classical(), [S.StuckSettings(0.02, 20.0)], 3000, seed=1)
    changed = stuck.values != stuck.base.values
    assert 0.1 < changed.mean() < 0.6
    flat = np.diff(stuck.values) == 0
    assert flat.mean() > 0.1
    drop = run(Classical(), [S.DropoutSettings(0.01, 10.0)], 3000, seed=1)
    off = drop.values != drop.base.values
    assert np.all(drop.values[off] == 0) and drop.observed.all() and off.mean() > 0.02
    miss = run(Classical(), [S.MissingSettings(0.01, 10.0)], 3000, seed=1)
    assert np.array_equal(miss.values, miss.base.values) and 0.02 < 1 - miss.observed.mean() < 0.3
    assert np.isnan(miss.masked()[~miss.observed]).all()


def test_level_shift():
    s = run(Classical(), [S.LevelShiftSettings(0.01, 3.0, "add")], 2000, seed=4)
    d = s.values - s.base.values
    changes = np.count_nonzero(np.abs(np.diff(d)) > 1e-9 * np.abs(d).max())
    assert 5 < changes < 60  # piecewise constant: a step at each break, flat between
    m = run(TSI(), [S.LevelShiftSettings(0.01, 0.3, "multiply")], 2000, seed=4)
    ratio = m.values / m.base.values
    assert np.all(ratio > 0) and len(np.unique(np.round(ratio, 12))) > 5


def test_smooth():
    s = run(Classical(), [S.SmoothSettings("mean", window=5)], 300, seed=2)
    np.testing.assert_allclose(s.values[4:], np.convolve(s.base.values, np.ones(5) / 5, "valid"))
    np.testing.assert_allclose(s.values[:3], np.cumsum(s.base.values[:3]) / np.arange(1, 4))
    lag = run(Classical(), [S.SmoothSettings("lag", half_life=3.0)], 300, seed=2)
    a = 1 - 2 ** (-1 / 3)
    ref = [lag.base.values[0]]
    for x in lag.base.values[1:]:
        ref.append(ref[-1] + a * (x - ref[-1]))
    np.testing.assert_allclose(lag.values, ref)


# References

def test_references_match_long_series():
    for gen, n in ((KernelSynth(), 4000), (Classical(), 20000)):
        for seed in range(4):
            s = gen.generate(n, seed)
            level, scale = gen.reference(s.params, n)
            assert np.all(scale > 0)
            assert abs(s.values.mean() - level[0]) < 0.5 * scale[0]
            assert 0.4 < s.values.std() / scale[0] < 2.5


def test_tsi_reference_follows_trend_and_is_prefix_exact():
    gen = TSI()
    for seed in range(10):
        p = gen.sample_params(streams(seed)[0])
        l1, s1 = gen.reference(p, 300)
        l2, s2 = gen.reference(p, 1000)
        np.testing.assert_allclose(l1, l2[:300])
        np.testing.assert_allclose(s1, s2[:300])
        assert np.all(s1 > 0)


def test_running_reference_is_causal():
    x = np.random.default_rng(1).standard_normal(400) * 3 + 5
    m, s = running_reference(x, 100)
    m2, s2 = running_reference(x[:150], 100)
    np.testing.assert_allclose(m[:150], m2)
    np.testing.assert_allclose(s[:150], s2)
    assert m[399] == pytest.approx(x[300:].mean()) and s[399] == pytest.approx(x[300:].std())
