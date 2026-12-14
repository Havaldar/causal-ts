"""EventPulses (generators/event_pulses): event times, pulse shapes, amplitudes and the reference.
The interface and batch contracts are checked for every generator in test_interface.py and
test_batch.py."""

import numpy as np
import pytest

from generators import EventPulses
from generators.augment import Missingness, Spikes
from generators.batch import BatchSampler, Source
from generators.event_pulses import Amplitude, EventPulsesModel, Pulse, Timing, Train
from generators.event_pulses.table import EventPulsesTable

GEN = EventPulses()


def series(*trains, length=2000, seed=0, baseline=None, scale=1.0):
    return GEN.generate_from(EventPulsesModel(tuple(trains), baseline, scale), length, seed).values


def spikes(timing, **amp):
    """One unit spike per event: the series counts events per step."""
    return Train(timing, Pulse("spike"), Amplitude(1.0, **amp))


def test_table_rows_round_trip():
    table = GEN.sample_table(200, np.random.default_rng(0))
    rows = table.rows()
    again = EventPulsesTable.from_rows(rows)
    assert again.rows() == rows
    assert {t.timing.kind for r in rows for t in r.trains} == {"periodic", "poisson", "hawkes", "renewal"}
    assert {t.pulse.kind for r in rows for t in r.trains} == {"spike", "box", "triangle", "decay", "bump", "sawtooth", "step"}


@pytest.mark.parametrize("timing", [Timing("poisson", 8.0), Timing("hawkes", 8.0, branching=0.7, half_life=10.0),
                                    Timing("renewal", 8.0, gap_law="gamma", gap_shape=0.5),
                                    Timing("renewal", 8.0, gap_law="weibull", gap_shape=2.0),
                                    Timing("periodic", 8.0, subdivisions=4, fill=0.4, jitter=0.1, phase=3.0)])
def test_mean_rate_is_one_over_the_mean_gap(timing):
    x = series(spikes(timing), length=200_000, seed=1)
    assert set(np.unique(x)) <= set(range(20)) and abs(x.mean() * 8.0 - 1) < 0.08


def test_periodic_without_jitter_is_a_metronome():
    x = series(spikes(Timing("periodic", 10.0, phase=3.0)), length=100)
    assert np.flatnonzero(x).tolist() == list(range(3, 100, 10)) and x.max() == 1
    # two ticks a beat, the second always firing: every 5 steps
    x = series(spikes(Timing("periodic", 5.0, subdivisions=2, fill=1.0, phase=0.0)), length=100)
    assert np.flatnonzero(x).tolist() == list(range(0, 100, 5))


def gaps(x):
    """Steps between events (one spike per event)."""
    return np.diff(np.flatnonzero(x))


def test_hawkes_comes_in_bursts_and_renewal_shape_sets_regularity():
    poisson = series(spikes(Timing("poisson", 20.0)), length=200_000, seed=2)
    hawkes = series(spikes(Timing("hawkes", 20.0, branching=0.8, half_life=5.0)), length=200_000, seed=2)
    window = lambda x: x.reshape(-1, 200).sum(axis=1)
    assert window(hawkes).var() / window(hawkes).mean() > 3 * window(poisson).var() / window(poisson).mean()
    cv = lambda law, shape: (lambda g: g.std() / g.mean())(gaps(series(
        spikes(Timing("renewal", 50.0, gap_law=law, gap_shape=shape)), length=200_000, seed=3)))
    assert cv("gamma", 0.4) > 1.3 and cv("gamma", 4.0) < 0.6 and cv("weibull", 3.0) < 0.5


def at(timing_phase=5.0, length=60, gap=40.0, **pulse):
    """One pulse every 40 steps from step 5, of size 1."""
    return series(Train(Timing("periodic", gap, phase=timing_phase), Pulse(**pulse), Amplitude(1.0)), length=length)


def test_pulse_shapes():
    box = at(kind="box", width=4.0)
    assert np.flatnonzero(box).tolist() == [5, 6, 7, 8, 45, 46, 47, 48] and set(box[box > 0]) == {1.0}
    tri = at(kind="triangle", width=4.0)
    assert np.allclose(tri[5:10], [0, 0.5, 1, 0.5, 0])
    decay = at(kind="decay", width=5.0, attack=0.2)
    assert np.all(np.diff(decay[:5]) < 0) and decay[0] < 0.01  # the tail of the pulse at step -35
    assert abs(decay.max() - 1) < 0.05 and 5 < np.argmax(decay) < 10
    assert np.all(np.diff(decay[10:44]) < 0)  # decaying until the next pulse
    bump = at(kind="bump", width=3.0)
    assert bump[5] == 1 and np.allclose(bump[4], bump[6]) and np.allclose(bump[2], np.exp(-0.5))
    saw = at(kind="sawtooth", gap=10.0)
    assert np.allclose(saw[5:16], [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 0]) and np.allclose(saw[:5], [.5, .6, .7, .8, .9])
    step = at(kind="step", gap=10.0)
    assert step.tolist() == [0] * 5 + [1] * 10 + [2] * 10 + [3] * 10 + [4] * 10 + [5] * 10 + [6] * 5


def test_spread_widths_and_negative_amplitudes():
    x = series(Train(Timing("poisson", 30.0), Pulse("box", 10.0, 0.5), Amplitude(2.0, up=0.0)), length=20_000)
    assert x.max() == 0 and x.min() <= -2
    runs = np.diff(np.flatnonzero(np.diff((x < 0).astype(int)))).astype(float)
    assert 5 <= np.median(runs) <= 15


def event_sizes(amplitude, length=100_000, seed=4):
    return series(Train(Timing("periodic", 10.0), Pulse("spike"), amplitude), length=length, seed=seed)[::10]


def test_amplitude_factors():
    assert np.all(event_sizes(Amplitude(2.0)) == 2)
    iid = event_sizes(Amplitude(1.0, kind="iid", spread=0.5))
    assert abs(iid.mean() - 1) < 0.02 and abs(np.log(iid).std() - 0.5) < 0.02
    lag1 = lambda a: np.corrcoef(np.log(a[:-1]), np.log(a[1:]))[0, 1]
    assert abs(lag1(iid)) < 0.05 and lag1(event_sizes(Amplitude(1.0, kind="ar", spread=0.5, ar=0.9))) > 0.85
    trend = event_sizes(Amplitude(1.0, kind="trend", spread=1.5, period=10_000.0), length=1_000_000)
    assert trend[0] == 1 and np.all(np.diff(trend) >= 0) and np.exp(1.5) * 0.99 < trend[-1] <= np.exp(1.5)
    cycle = event_sizes(Amplitude(1.0, kind="cycle", spread=0.5, period=1000.0))
    assert np.allclose(cycle[:200], cycle[100:300]) and np.allclose(cycle.max(), np.exp(0.5), rtol=1e-3)
    mixed = event_sizes(Amplitude(1.0, up=0.3))
    assert abs((mixed > 0).mean() - 0.3) < 0.02


@pytest.mark.parametrize("pulse", [Pulse("spike"), Pulse("box", 6.0), Pulse("triangle", 6.0), Pulse("decay", 6.0, attack=0.1),
                                   Pulse("bump", 3.0), Pulse("sawtooth")])
def test_reference_is_the_pulses_mean_and_sd(pulse):
    """Campbell's theorem, exact for Poisson times."""
    train = Train(Timing("poisson", 20.0), pulse, Amplitude(1.5, up=0.8, kind="iid", spread=0.3))
    model = EventPulsesModel((train,), None, 2.0)
    x = GEN.generate_from(model, 400_000, 5).values
    level, scale = GEN.reference(model, 10)
    assert np.allclose(level, level[0]) and np.allclose(scale, scale[0])
    assert abs(x.mean() / level[0] - 1) < 0.05 and abs(x.std() / scale[0] - 1) < (0.08 if pulse.kind == "sawtooth" else 0.05)


def test_steps_wander_and_their_reference_grows():
    train = Train(Timing("poisson", 10.0), Pulse("step"), Amplitude(1.0, up=0.5))
    model = EventPulsesModel((train,), None, 1.0)
    level, scale = GEN.reference(model, 1000)
    assert np.allclose(level, 0) and np.allclose(scale, np.sqrt(np.arange(1, 1001) / 10))
    ends = np.array([GEN.generate_from(model, 1000, s).values[-1] for s in range(400)])
    assert abs(ends.std() / scale[-1] - 1) < 0.15


def test_baseline_is_tsi_and_adds_its_reference():
    rng = np.random.default_rng(6)
    base = GEN.baseline.sample_params(rng)
    train = Train(Timing("poisson", 50.0), Pulse("spike"), Amplitude(3.0))
    with_base = GEN.generate_from(EventPulsesModel((train,), base, 2.0), 3000, 7).values
    alone = GEN.generate_from(EventPulsesModel((train,), None, 2.0), 3000, 7).values
    tsi = GEN.baseline.simulate(base, 3000, np.random.default_rng(0))  # another path, same model
    assert not np.allclose(with_base, alone) and np.std(with_base - alone) < 3 * np.std(tsi)
    level, scale = GEN.reference(EventPulsesModel((train,), base, 2.0), 3000)
    base_level, base_scale = GEN.baseline.reference(base, 3000)
    assert np.allclose(level, 2 * (base_level + 3 / 50)) and np.all(scale > 2 * base_scale)


def test_prefixes_with_pulses_reaching_back_and_forward():
    """Bumps reach before their event and decays and sawtooths carry over from before t = 0."""
    for pulse in (Pulse("bump", 30.0, 0.4), Pulse("decay", 30.0, 0.3, 0.1), Pulse("sawtooth")):
        for timing in (Timing("periodic", 40.0, 3, 0.5, 0.1, 7.0), Timing("hawkes", 40.0, branching=0.6, half_life=8.0),
                       Timing("renewal", 40.0, gap_law="weibull", gap_shape=0.7)):
            train = Train(timing, pulse, Amplitude(1.0, 0.5, "ar", 0.4, 0.8))
            long, short = series(train, length=3000, seed=8), series(train, length=137, seed=8)
            assert np.allclose(long[:137], short, rtol=1e-12, atol=1e-12)
            assert abs(long[0]) > 0 or pulse.kind != "sawtooth"  # a ramp is under way at t = 0


def test_in_a_batch_with_steps():
    sampler = BatchSampler({"event_pulses": Source(EventPulses(), steps=(Spikes(), Missingness()))}, 64, 512)
    batch = sampler.sample(3)
    assert np.all(np.isfinite(batch.values)) and isinstance(batch.params(0).base, EventPulsesModel)
    assert not batch.observed.all()
