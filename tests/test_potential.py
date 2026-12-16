import os

import numpy as np
import pytest
from autode.atoms import Atom

import mlptrain as mlt
from mlptrain.potentials import _base
from mlptrain.utils import work_in_tmp_dir

from .conftest import TestPotential


def _h2(r=0.74, energy=None):
    config = mlt.Configuration(
        atoms=[Atom('H', 0.0, 0.0, 0.0), Atom('H', r, 0.0, 0.0)]
    )
    config.energy.true = energy
    return config


def _h2_set(*bond_lengths, energy=-1.0):
    return mlt.ConfigurationSet(*[_h2(r, energy) for r in bond_lengths])


@pytest.fixture
def mlp(h2):
    return TestPotential('test', mlt.System(h2, box=None))


# --------------------------------------------------------------------------
# train()
# --------------------------------------------------------------------------


def test_train_uses_given_configurations(mlp, monkeypatch):
    trained = []
    monkeypatch.setattr(mlp, '_train', lambda: trained.append(mlp.n_train))

    mlp.train(_h2_set(0.7, 0.8))

    assert trained == [2]


def test_train_without_data_raises(mlp):
    with pytest.raises(RuntimeError, match='had no training configurations'):
        mlp.train()


def test_train_with_undefined_energy_raises(mlp):
    with pytest.raises(RuntimeError, match='an energy was undefined'):
        mlp.train(mlt.ConfigurationSet(_h2(energy=None)))


def test_train_requires_atomic_energies(mlp, monkeypatch):
    monkeypatch.setattr(
        TestPotential, 'requires_atomic_energies', property(lambda s: True)
    )

    with pytest.raises(RuntimeError, match='required atomic energies'):
        mlp.train(_h2_set(0.74))


# --------------------------------------------------------------------------
# predict(), training data and bookkeeping
# --------------------------------------------------------------------------


def test_predict_sets_energies_and_forces(mlp):
    configs = _h2_set(0.9, 1.0)
    single = _h2(1.1)

    mlp.predict(configs, single)

    # harmonic test potential: E = (r - 1)^2
    energies = [c.energy.predicted for c in (*configs, single)]
    assert energies == pytest.approx([0.01, 0.0, 0.01])
    assert single.forces.predicted.shape == (2, 3)


def test_predict_rejects_other_types(mlp):
    with pytest.raises(TypeError, match='Cannot predict'):
        mlp.predict([_h2()])


def test_training_data_setter(mlp):
    mlp.training_data = _h2_set(0.7, 0.8)
    assert mlp.n_train == 2

    mlp.training_data = None
    assert mlp.n_train == 0

    with pytest.raises(ValueError, match='Cannot set the training data'):
        mlp.training_data = [_h2()]


def test_n_eval_and_copy(mlp):
    mlp.training_data = _h2_set(0.7, 0.8)
    for config in mlp.training_data:
        config.n_ref_evals = 2

    copied = mlp.copy()
    copied.training_data[0].n_ref_evals = 5

    assert mlp.n_eval == 4
    assert copied.n_eval == 7


# --------------------------------------------------------------------------
# Active learning entry points
# --------------------------------------------------------------------------


@work_in_tmp_dir()
def test_al_train_saves_training_data(mlp, monkeypatch):
    calls = []

    def _al_train(mlp, method_name, **kwargs):
        calls.append((method_name, kwargs))
        mlp.training_data = _h2_set(0.7, 0.8)

    monkeypatch.setattr(_base, 'al_train', _al_train)

    mlp.al_train('xtb', max_active_iters=2)

    assert calls == [('xtb', {'max_active_iters': 2})]
    assert os.path.exists('test_al.npz') and os.path.exists('test_al.xyz')


@pytest.mark.science
def test_al_train_then_bias_targets_sampling_minimum(mlp, monkeypatch):
    """A dip in the coordinate histogram gets a harmonic bias at its centre,
    started from the training frame closest to it."""
    # many samples near 0 and 1, few around 0.5: a minimum in between
    values = np.concatenate(
        [np.full(20, 0.05), [0.45, 0.6], np.full(20, 0.95)]
    )
    calls = []

    def _al_train(method_name, **kwargs):
        calls.append(kwargs)
        mlp.training_data = _h2_set(*(1.0 + values))

    monkeypatch.setattr(mlp, 'al_train', _al_train)

    def coordinate(configs):
        return np.array([float(c.distance(0, 1)) for c in configs]) - 1.0

    mlp.al_train_then_bias('xtb', coordinate, max_active_iters=1)

    assert len(calls) >= 2
    biased = calls[1]
    assert 0.3 < biased['bias'].ref < 0.7
    closest = float(biased['init_configs'][0].distance(0, 1)) - 1.0
    assert closest == pytest.approx(
        values[np.argmin(np.abs(values - biased['bias'].ref))]
    )


# --------------------------------------------------------------------------
# set_atomic_energies()
# --------------------------------------------------------------------------


def _fake_atom_energies(monkeypatch, energies):
    def _sp(self, method, **kwargs):
        self.energy.true = energies.get(self.atoms[0].label)

    monkeypatch.setattr(mlt.Configuration, 'single_point', _sp)


def test_set_atomic_energies(monkeypatch, h2o):
    _fake_atom_energies(monkeypatch, {'H': -13.0, 'O': -2000.0})
    mlp = TestPotential('test', mlt.System(h2o, box=None))

    mlp.set_atomic_energies('xtb')

    assert mlp.atomic_energies == {'H': -13.0, 'O': -2000.0}


@pytest.mark.science
def test_set_atomic_energies_estimates_failed_hydrogen(monkeypatch, mlp):
    _fake_atom_energies(monkeypatch, {})

    mlp.set_atomic_energies('xtb')

    assert mlp.atomic_energies == {'H': pytest.approx(-13.6056995)}


def test_set_atomic_energies_raises_for_other_elements(monkeypatch, h2o):
    _fake_atom_energies(monkeypatch, {'H': -13.0})
    mlp = TestPotential('test', mlt.System(h2o, box=None))

    with pytest.raises(
        RuntimeError, match='Failed to calculate an energy for O'
    ):
        mlp.set_atomic_energies('xtb')
