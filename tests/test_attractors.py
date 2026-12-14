"""Attractors (generators/attractors): settling, the readout and its reference, sample steps and
forcing. The interface and batch contracts are checked for every generator in test_interface.py
and test_batch.py."""

import dataclasses

import numpy as np
import pytest

from generators import Attractors
from generators.attractors import NAMES, SYSTEMS, AttractorModel, Forcing
from generators.attractors import systems as S
from generators.attractors.table import AttractorTable

GEN = Attractors()


def textbook(name, cycles_per_sample=1 / 50, noise=0.0):
    """The system at its usual settings, one coordinate read out, settled."""
    s = SYSTEMS[S.INDEX[name]]
    readout = (1.0,) + (0.0,) * (s.observed - 1)
    raw = AttractorModel(name, s.defaults, readout, 1.0, noise, None, _unsettled(s))
    model = GEN.settle(raw)
    dt = model.settled.period * cycles_per_sample
    if name == "mackey_glass":
        h = s.defaults[3] / S.HISTORY
        dt = max(1, round(dt / h)) * h
    return dataclasses.replace(model, dt=dt)


def _unsettled(s):
    from generators.attractors import Settled

    return Settled(s.start, 0.0, 1.0, 1.0, 1.0)


@pytest.mark.parametrize("name", NAMES)
def test_every_system_settles_at_its_textbook_settings_and_matches_its_reference(name):
    model = textbook(name)
    x = GEN.generate_from(model, 50 * 40, 0).values  # about 40 cycles
    level, scale = model.settled.level, model.settled.scale
    assert np.all(np.isfinite(x)) and scale > 0
    assert abs(x.mean() - level) < 0.5 * scale and 0.6 < x.std() / scale < 1.6


def test_van_der_pol_period():
    """At mu = 2 the cycle takes 7.63 time units."""
    assert textbook("van_der_pol").settled.period == pytest.approx(7.63, rel=0.02)


def test_fixed_points_and_escapes_are_refused():
    model = textbook("lorenz")
    with pytest.raises(ValueError, match="doesn't settle"):  # rho 10: the rolls stop
        GEN.settle(dataclasses.replace(model, coefficients=(10.0, 10.0, 8 / 3)))
    with pytest.raises(ValueError, match="doesn't settle"):  # damped Van der Pol: a fixed point
        GEN.settle(dataclasses.replace(textbook("van_der_pol"), coefficients=(-0.5,)))


def test_series_start_on_the_attractor():
    """No transient: the first quarter looks like the rest."""
    for name in ("lorenz", "hindmarsh_rose", "mackey_glass"):
        x = GEN.generate_from(textbook(name), 4000, 1).values
        a, b = x[:1000], x[1000:]
        assert abs(a.mean() - b.mean()) < 0.5 * b.std() and 0.5 < a.std() / b.std() < 2


def test_sample_steps_and_noise_follow_the_prior():
    table = GEN.sample_table(600, np.random.default_rng(0))
    per_cycle = table.period / table.dt
    assert per_cycle.min() > 9 and per_cycle.max() < 2100
    assert np.all((table.noise / table.scale > 0.0009) & (table.noise / table.scale < 0.21))
    assert set(np.unique(table.system)) == set(range(len(SYSTEMS)))
    mg = table.system == S.MG
    grid = table.coefficients[mg, 3] / S.HISTORY
    assert np.allclose(table.dt[mg] / grid, np.round(table.dt[mg] / grid))
    forced = np.array([f is not None for f in table.forcing])
    assert 0.1 < forced.mean() < 0.3 and np.all(table.gain[forced] > 0) and np.all(table.gain[~forced] == 0)


def test_mixed_readouts_weigh_coordinates_by_their_spread():
    table = GEN.sample_table(300, np.random.default_rng(1))
    mixed = (table.readout != 0).sum(axis=1) > 1
    assert 0.35 < mixed.mean() < 0.65
    # no coordinate's readout is swamped: weights are N(0, 1) / sd, normalised
    for i in np.flatnonzero(mixed)[:20]:
        x = GEN.generate_from(dataclasses.replace(table.row(i), forcing=None, noise=0.0), 2000, i).values
        assert np.isfinite(x).all() and x.std() > 0


def test_forcing_drives_one_rate():
    model = textbook("van_der_pol")
    forcing_model = GEN.forcing.sample_params(np.random.default_rng(2))
    off = GEN.generate_from(dataclasses.replace(model, forcing=Forcing(0, 0.0, forcing_model)), 2000, 3).values
    free = GEN.generate_from(model, 2000, 3).values
    assert np.allclose(off, free, rtol=1e-12, atol=1e-12)  # no gain, no effect
    gain = 2 * model.settled.scale / model.settled.period
    on = GEN.generate_from(dataclasses.replace(model, forcing=Forcing(1, gain, forcing_model)), 2000, 3).values
    assert np.all(np.isfinite(on)) and not np.allclose(on, free)
    with pytest.raises(ValueError, match="observed"):
        GEN.generate_from(dataclasses.replace(model, forcing=Forcing(2, gain, forcing_model)), 10, 0)


def test_noise_is_in_readout_sds():
    model = textbook("rossler")
    clean = GEN.generate_from(model, 3000, 4).values
    noisy = GEN.generate_from(dataclasses.replace(model, noise=0.1 * model.settled.scale), 3000, 4).values
    assert np.std(noisy - clean) / model.settled.scale == pytest.approx(0.1, rel=0.1)


def test_table_rows_round_trip():
    table = GEN.sample_table(100, np.random.default_rng(5))
    rows = table.rows()
    assert AttractorTable.from_rows(rows).rows() == rows


def test_wrong_shapes_are_caught():
    model = textbook("lorenz")
    with pytest.raises(ValueError, match="takes 3 coefficients"):
        GEN.generate_from(dataclasses.replace(model, coefficients=(10.0, 28.0)), 10, 0)
    with pytest.raises(ValueError, match="unknown system"):
        GEN.generate_from(dataclasses.replace(model, system="lorentz"), 10, 0)
