import numpy as np
import pytest

from generators import TSI, Classical
from generators.base import streams
from generators.classical import ClassicalModel, Component, GARCH
from generators.shocks import DEFAULTS, HawkesJumps, NoJumps, PoissonJumps, sample_jumps
from generators.tsi import Irregular, TSIModel

JUMPS = [PoissonJumps(0.02, 5.0), PoissonJumps(0.3, 2.0, 0.8, "t", 4.0),
         HawkesJumps(0.005, 0.8, 0.1, 4.0), HawkesJumps(0.01, 0.6, 0.5, 3.0, 0.2, "normal")]


@pytest.mark.parametrize("jumps", JUMPS, ids=repr)
def test_jump_moments_match_simulation(jumps):
    j = jumps(2_000_000, np.random.default_rng(1))
    mean, var = jumps.moments()
    assert abs(j.mean() - mean) < 0.05 * np.sqrt(var) and abs(j.var() / var - 1) < 0.06


def test_hawkes_count_variance():
    jumps = HawkesJumps(0.01, 0.7, 0.2, 1.0, 1.0, "normal")  # all sizes positive: count variance shows in J
    j = jumps(2_000_000, np.random.default_rng(2))
    assert j.mean() == pytest.approx(jumps.mean_rate() * np.sqrt(2 / np.pi), rel=0.05)
    assert jumps.count_variance() > 1.1 * jumps.mean_rate()  # overdispersed, unlike Poisson
    assert j.var() == pytest.approx(jumps.moments()[1], rel=0.06)


def test_hawkes_jumps_cluster_and_poisson_jumps_do_not():
    """Steps with a jump are followed by more jumps under Hawkes, at the base rate under Poisson."""
    def after_a_jump(jumps):
        hit = jumps(1_000_000, np.random.default_rng(3)) != 0
        return hit[1:][hit[:-1]].mean() / hit.mean()

    assert after_a_jump(HawkesJumps(0.002, 0.8, 0.1, 3.0)) > 5
    assert after_a_jump(PoissonJumps(0.01, 3.0)) == pytest.approx(1, abs=0.15)


@pytest.mark.parametrize("jumps", JUMPS, ids=repr)
def test_jumps_prefix_is_exact(jumps):
    rng = lambda: np.random.default_rng(4)
    assert np.array_equal(jumps(37, rng()), jumps(5000, rng())[:37])


@pytest.mark.parametrize("jumps", JUMPS[:3], ids=repr)
def test_generators_with_jumps_prefix_is_exact(jumps):
    classical = ClassicalModel((Component(1.0, 0.0, 1.0, (0.5,)),), volatility=GARCH(0.1, 0.85), jumps=jumps)
    tsi = TSIModel(irregular=Irregular(0.5, ar=0.6, jumps=jumps))
    for gen, model in ((Classical(), classical), (TSI(), tsi)):
        assert np.array_equal(gen.generate_from(model, 37, seed=5).values, gen.generate_from(model, 3000, seed=5).values[:37])


@pytest.mark.parametrize("jumps", [PoissonJumps(0.05, 4.0, 0.7), HawkesJumps(0.01, 0.7, 0.2, 4.0)], ids=repr)
def test_classical_moments_with_jumps(jumps):
    """Poisson jumps, and Hawkes jumps with symmetric signs, are white noise: moments stay exact."""
    model = ClassicalModel((Component(0.7, 1.0, 0.5, (0.6, -0.2)), Component(0.3, -2.0, 1.5, (0.3,))),
                           shared_ar=(0.5,), jumps=jumps)
    mean, var = model.moments()
    x = Classical().generate_from(model, 1_000_000, seed=3).values
    assert abs(x.mean() - mean) < 0.05 * np.sqrt(var) and abs(x.var() / var - 1) < 0.06


def test_classical_jump_is_a_spike_that_dies_away():
    """Jumps enter like shocks: the series leaps, then returns at the AR's rate (no lasting shift)."""
    model = ClassicalModel((Component(1.0, 0.0, 1e-6, (0.9,)),), jumps=PoissonJumps(0.001, 1e8, 1.0, "normal"))
    y = Classical().generate_from(model, 20_000, seed=6).values
    t = int(np.flatnonzero(y > 1)[0])
    assert y[t - 1] < 1e-3 and np.allclose(y[t:t + 30] / y[t], 0.9 ** np.arange(30), atol=1e-6)


def test_tsi_jump_is_a_one_step_outlier():
    model = TSIModel(irregular=Irregular(1e-9, ar=0.9, jumps=PoissonJumps(0.01, 1e9, 1.0, "normal")))
    y = TSI().generate_from(model, 20_000, seed=7).values
    big = np.abs(y) > 1e-3
    assert 100 < big.sum() < 300 and np.mean(big[1:][big[:-1]]) < 0.05  # outliers don't linger


def test_sampled_jump_models():
    rng = np.random.default_rng(8)
    draws = [sample_jumps(rng, DEFAULTS) for _ in range(3000)]
    for j in draws:
        j.check()
    kinds = [type(j) for j in draws]
    for kind, share in ((NoJumps, 0.6), (PoissonJumps, 0.2), (HawkesJumps, 0.2)):
        assert kinds.count(kind) / len(kinds) == pytest.approx(share, abs=0.03)


@pytest.mark.parametrize("gen", [Classical(), TSI()], ids=lambda g: g.name)
def test_sampled_series_with_jumps_stay_finite_to_100k(gen):
    seen = 0
    for i in range(200):
        params = gen.sample_params(streams((11, i))[0])
        jumps = getattr(params.noise, "jumps", NoJumps()) if isinstance(gen, Classical) else params.irregular.jumps
        if not isinstance(jumps, NoJumps):
            seen += 1
            assert np.all(np.isfinite(gen.generate_from(params, 100_000, (11, i)).values))
            if seen == 12:
                break
    assert seen == 12


@pytest.mark.parametrize("jumps", [
    PoissonJumps(1.5, 1.0), PoissonJumps(-0.1, 1.0), PoissonJumps(0.1, -1.0), PoissonJumps(0.1, 1.0, 1.2),
    PoissonJumps(0.1, 1.0, 0.5, "t", 2.0), PoissonJumps(0.1, 1.0, 0.5, "cauchy"),
    HawkesJumps(0.01, 1.0, 0.1, 1.0), HawkesJumps(0.01, 0.5, 0.0, 1.0), HawkesJumps(0.6, 0.5, 0.1, 1.0),
], ids=repr)
def test_rejects_bad_jumps(jumps):
    with pytest.raises(ValueError):
        Classical().generate_from(ClassicalModel((Component(1.0, 0.0, 1.0),), jumps=jumps), 10, seed=0)
    with pytest.raises(ValueError):
        TSI().generate_from(TSIModel(irregular=Irregular(1.0, jumps=jumps)), 10, seed=0)
