import dataclasses

import numpy as np
import pytest

from generators import Categorical
from generators.base import streams
from generators.categorical import (SCHEMAS, CategoricalModel, Drift, Dwell, Effect, Link, Momentum, Nominal,
                                    Numeric, Ordinal, Season)
from generators.categorical.generator import _cap, _ordinal_logw, _weights
from generators.shocks import HawkesJumps, PoissonJumps
from generators.tsi import Fourier

GEN = Categorical()


def model(k=4, ordered=True, law="geometric", mean=20.0, shape=1.0, numeric=None, **kw):
    moves = Ordinal((0.5,) * (k - 1), (0.5,) * (k - 1)) if ordered else Nominal(tuple(
        tuple(0.0 if i == j else 1.0 for j in range(k)) for i in range(k)))
    numeric = numeric or Numeric(tuple(Effect(float(j), 0.5, 2.0) for j in range(k)))
    return CategoricalModel(tuple(f"s{j}" for j in range(k)), moves, Dwell(law, (mean,) * k, shape), numeric, **kw)


def transitions(states, k):
    """Empirical one-step transition matrix."""
    counts = np.zeros((k, k))
    np.add.at(counts, (states[:-1], states[1:]), 1)
    return counts / counts.sum(1, keepdims=True)


def moves(states):
    """(from, to, step) of every change of state."""
    i = np.flatnonzero(np.diff(states)) + 1
    return states[i - 1], states[i], i


def dwells(states):
    edges = np.flatnonzero(np.diff(states)) + 1
    return np.diff(edges)  # complete stays only


# The distance rule, exactly, for any increments and any push.

def test_ordinal_weights_never_increase_with_distance_on_either_side():
    rng = np.random.default_rng(0)
    for _ in range(2000):
        k = int(rng.integers(2, 9))
        s, x = int(rng.integers(k)), float(rng.uniform(-6, 6))
        up, down = rng.exponential(1, k - 1) * (rng.random(k - 1) < 0.8), rng.exponential(1, k - 1)
        logw, w = np.empty(k), np.empty(k)
        _ordinal_logw(s, x, up, down, logw)
        _weights(s, logw, w)
        h = _cap(float(rng.random()), w)
        p = h * w / w.sum()
        p[s] = 1 - h
        assert np.all(np.diff(p[s:]) <= 1e-12) and np.all(np.diff(p[:s + 1]) >= -1e-12)
        assert p.sum() == pytest.approx(1) and np.all(np.isfinite(p))


def test_ordered_chains_follow_the_distance_rule_with_every_extra_on():
    up, down = (0.2, 1.5, 0.1, 2.0, 0.3), (0.4, 0.05, 1.0, 0.6, 0.2)
    p = model(6, law="lomax", mean=8.0, shape=1.5, drift=Drift(1.0, 50.0), momentum=Momentum(1.0, 20.0),
              seasons=(Season(Fourier(50.0, (1.0,), (0.0,)), push=1.5, mobility=1.0),),
              feedback=Link(0.8, 0.5), events=Link(1.5, 2.0),
              numeric=Numeric(tuple(Effect(j - 2.5, 1.0, 3.0) for j in range(6)), jumps=PoissonJumps(0.02, 4.0)))
    p = dataclasses.replace(p, moves=Ordinal(up, down, pull=1.0, home=2.5))
    states = GEN.generate_from(p, 300_000, 1).states
    # Pooled over time the rule still holds (a mixture of monotone rows is monotone).
    for i, row in enumerate(transitions(states, 6)):
        assert np.all(np.diff(row[i:]) <= 0.002) and np.all(np.diff(row[:i + 1]) >= -0.002)


def test_up_and_down_have_their_own_profiles():
    """Cheap long moves up, dear ones down: the chain jumps further up than down."""
    p = dataclasses.replace(model(6), moves=Ordinal((0.5, 0.01, 0.01, 0.01, 0.01), (0.5, 5.0, 5.0, 5.0, 5.0), 1.5, 2.5))
    frm, to, _ = moves(GEN.generate_from(p, 100_000, 2).states)
    d = to - frm
    assert d[d > 0].mean() > 1.5 > 1.25 > -d[d < 0].mean()


# Dwell times.

@pytest.mark.parametrize("law, shape", [("geometric", 1.0), ("weibull", 0.6), ("lomax", 2.5)])
def test_dwell_means(law, shape):
    """With two states (nowhere else to go) a stay lasts its law's mean, about."""
    p = model(2, ordered=False, law=law, mean=30.0, shape=shape)
    d = dwells(GEN.generate_from(p, 400_000, 3).states)
    assert d.mean() == pytest.approx(30.5, rel=0.12)


def test_heavy_tailed_dwells_have_long_stays():
    geo = dwells(GEN.generate_from(model(2, ordered=False, mean=20.0), 400_000, 4).states)
    lomax = dwells(GEN.generate_from(model(2, ordered=False, law="lomax", mean=20.0, shape=1.5), 400_000, 4).states)
    assert np.quantile(lomax, 0.999) > 3 * np.quantile(geo, 0.999)
    assert np.median(lomax) < np.median(geo)  # and more short ones


def test_states_last_as_long_as_their_own_law_says():
    p = dataclasses.replace(model(2, ordered=False), dwell=Dwell("geometric", (5.0, 100.0)))
    st = GEN.generate_from(p, 300_000, 5).states
    edges = np.flatnonzero(np.diff(st)) + 1
    lengths, which = np.diff(edges), st[edges[:-1]]
    assert lengths[which == 0].mean() == pytest.approx(5, rel=0.1)
    assert lengths[which == 1].mean() == pytest.approx(100, rel=0.1)


# Drift, season, momentum, feedback, events.

def test_drift_changes_the_matrix_over_time():
    def spread(drift):
        st = GEN.generate_from(model(4, mean=10.0, drift=drift), 200_000, 6).states
        rate = np.add.reduceat((np.diff(st) != 0).astype(float), np.arange(0, len(st) - 1, 2000)) / 2000
        return rate.std()

    assert spread(Drift(1.0, 300.0)) > 3 * spread(Drift())


def test_seasonal_transitions_follow_the_cycle():
    period = 100.0
    p = model(3, ordered=False, mean=5.0, seasons=(Season(Fourier(period, (1.0,), (0.0,)), attraction=(3.0, 0.0, -3.0)),))
    st = GEN.generate_from(p, 100_000, 7).states
    phase = np.cos(2 * np.pi * np.arange(len(st)) / period)
    assert (st[phase > 0.7] == 0).mean() > 0.6 and (st[phase < -0.7] == 2).mean() > 0.6


def test_ordered_momentum_makes_moves_run_on():
    def same_direction(strength):
        frm, to, _ = moves(GEN.generate_from(model(6, mean=10.0, momentum=Momentum(strength, 20.0)), 200_000, 8).states)
        sign = np.sign(to - frm)
        return (sign[1:] == sign[:-1]).mean()

    assert same_direction(2.0) > same_direction(0.0) + 0.1


def test_unordered_habit_repeats_the_last_move_out():
    def repeat(strength):
        frm, to, _ = moves(GEN.generate_from(model(5, ordered=False, mean=5.0, momentum=Momentum(strength)), 100_000, 9).states)
        last, hits = {}, []
        for a, b in zip(frm, to):
            if a in last:
                hits.append(last[a] == b)
            last[a] = b
        return np.mean(hits)

    assert repeat(0.0) == pytest.approx(0.25, abs=0.03) and repeat(3.0) > 0.7


def test_feedback_from_the_numeric_series_pushes_the_states():
    """Effects at zero and plain noise, so the last deviation is the noise: a high value sends
    the chain up when push > 0 and down when push < 0."""
    numeric = Numeric((Effect(0.0),) * 5)
    up_share = {}
    for push in (2.0, -2.0):
        s = GEN.generate_from(model(5, mean=4.0, numeric=numeric, feedback=Link(push)), 200_000, 10)
        frm, to, i = moves(s.states)
        f = s.values[i - 1]
        up_share[push] = ((to > frm)[f > 1]).mean(), ((to > frm)[f < -1]).mean()
    assert up_share[2.0][0] > 0.8 > 0.2 > up_share[2.0][1]
    assert up_share[-2.0][0] < 0.2 < 0.8 < up_share[-2.0][1]


def test_the_states_drive_the_numeric_series():
    numeric = Numeric(tuple(Effect(5.0 * j, 0.1, 0.01) for j in range(3)), level=1.0, scale=2.0)  # reached at once
    s = GEN.generate_from(model(3, numeric=numeric), 5000, 11)
    assert np.allclose(s.values, 2.0 * (1.0 + 5.0 * s.states), atol=2.0 * 0.6)


def test_jumps_trigger_switches_and_their_sign_sets_the_direction():
    jumps = PoissonJumps(0.01, 10.0, up=0.5)
    numeric = Numeric((Effect(0.0, 0.01),) * 5, jumps=jumps)  # the values are the jumps, nearly
    s = GEN.generate_from(model(5, mean=200.0, numeric=numeric, events=Link(3.0, 6.0)), 300_000, 12)
    after = np.flatnonzero(np.abs(s.values[:-1]) > 3) + 1
    switched = s.states[after] != s.states[after - 1]
    assert switched.mean() > 20 * (np.diff(s.states) != 0).mean()
    inner = switched & (s.states[after - 1] > 0) & (s.states[after - 1] < 4)  # room to move either way
    direction = np.sign(s.states[after] - s.states[after - 1])[inner]
    assert (direction == np.sign(s.values[after - 1])[inner]).mean() > 0.9


def test_hawkes_events_cluster_the_switches():
    def burstiness(jumps):
        numeric = Numeric((Effect(0.0, 0.01),) * 3, jumps=jumps)
        p = model(3, ordered=False, mean=5000.0, numeric=numeric, events=Link(0.0, 15.0))
        gaps = np.diff(np.flatnonzero(np.diff(GEN.generate_from(p, 400_000, 13).states)))
        return np.std(gaps) / np.mean(gaps)

    hawkes = HawkesJumps(0.001, 0.8, np.log(2) / 10, 8.0)
    assert burstiness(hawkes) > 1.3 * burstiness(PoissonJumps(hawkes.mean_rate(), 8.0))


# Labels.

def test_ordered_schemas_effects_follow_their_order():
    for s in SCHEMAS:
        if s.ordered:
            d = np.diff(s.level)
            assert np.all(d > 0) or np.all(d < 0), s.domain


def test_sampled_labels_and_effects():
    seen = set()
    for seed in range(400):
        p = GEN.generate(10, seed).params
        seen.add(p.naming)
        level = [e.level for e in p.numeric.effects]
        if p.domain != "generic":
            schema = next(s for s in SCHEMAS if s.domain == p.domain)
            if p.naming == "meaningful":
                assert p.labels == schema.labels
            if p.naming == "shuffled":
                assert sorted(p.labels) == sorted(schema.labels) and all(a != b for a, b in zip(p.labels, schema.labels))
            if schema.ordered:
                assert np.all(np.sign(np.diff(level)) == np.sign(schema.level[-1] - schema.level[0]))
            assert p.ordered == schema.ordered
        if p.naming == "neutral":
            assert sorted(p.labels) == [chr(65 + i) for i in range(p.n_states)]
    assert seen == {"meaningful", "neutral", "shuffled"}


def test_labels_and_frame():
    s = GEN.generate(300, 14)
    assert list(s.labels) == [s.params.labels[i] for i in s.states]
    df = GEN.generate_frame(3, (50, 80), seed=0)
    assert list(df.columns) == ["unique_id", "ds", "y", "state", "label"]
    one = GEN.generate_many(3, (50, 80), seed=0)[1]
    rows = df[df.unique_id == 1]
    assert np.array_equal(rows.state, one.states) and np.array_equal(rows.y, one.values)


# Contract details beyond the shared interface tests.

def test_states_are_a_prefix_of_a_longer_series():
    for seed in range(30):
        short, long = GEN.generate(300, seed), GEN.generate(3000, seed)
        assert np.array_equal(short.states, long.states[:300]) and np.array_equal(short.values, long.values[:300])


def test_finite_for_long_series():
    for seed in range(40):
        s = GEN.generate(100_000, seed)
        assert np.all(np.isfinite(s.values)) and s.states.min() >= 0 and s.states.max() < s.params.n_states


def test_every_state_is_reachable_when_unordered():
    for seed in range(60):
        p = GEN.sample_params(streams(seed)[0])
        if not p.ordered:
            costs = np.asarray(p.moves.costs)
            assert all(np.sort(row[np.arange(len(row)) != i])[0] <= 3.0 for i, row in enumerate(costs))


@pytest.mark.parametrize("bad", [
    lambda p: dataclasses.replace(p, moves=Ordinal((0.5, -0.1, 0.5), (0.5,) * 3)),
    lambda p: dataclasses.replace(p, moves=Ordinal((0.5,) * 2, (0.5,) * 3)),
    lambda p: dataclasses.replace(p, labels=("a", "a", "b", "c")),
    lambda p: dataclasses.replace(p, dwell=Dwell("lomax", (10.0,) * 4, 0.9)),
    lambda p: dataclasses.replace(p, dwell=Dwell("geometric", (0.5,) * 4)),
    lambda p: dataclasses.replace(p, feedback=Link(0.0, 0.0, (1.0, 0.0, 0.0, -1.0))),  # attraction is for unordered states
    lambda p: dataclasses.replace(p, numeric=Numeric((Effect(0.0),) * 3)),
])
def test_check_rejects_bad_models(bad):
    with pytest.raises(ValueError):
        bad(model()).check()


def test_states_alone_match_the_full_path():
    gen = Categorical()
    for i in range(30):
        p = gen.sample_params(np.random.default_rng(i))
        states, y = gen.simulate_paths(p, 2000, np.random.default_rng(3))
        alone, none = gen.simulate_paths(p, 2000, np.random.default_rng(3), numeric=False)
        assert np.array_equal(states, alone) and none is None
