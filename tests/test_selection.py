import os

import pytest
from autode.atoms import Atom

import mlptrain as mlt
import mlptrain.descriptor
import mlptrain.training.selection
from mlptrain.descriptor import SoapDescriptor
from mlptrain.training.selection import (
    AbsDiffE,
    AtomicEnvSimilarity,
)

here = os.path.abspath(os.path.dirname(__file__))


def _similar_methane():
    atoms = [
        Atom('C', -0.83511, 2.41296, 0.00000),
        Atom('H', 0.24737, 2.41296, 0.00000),
        Atom('H', -1.19178, 2.07309, 0.94983),
        Atom('H', -1.19178, 1.76033, -0.76926),
        Atom('H', -1.28016, 3.36760, -0.18057),
    ]

    return mlt.Configuration(atoms=atoms)


def _distorted_methane():
    atoms = [
        Atom('C', -0.83511, 2.41296, 0.00000),
        Atom('H', 0.34723, 2.42545, 0.00000),
        Atom('H', -1.19178, 2.07309, 0.94983),
        Atom('H', -1.50592, -0.01979, -0.76926),
        Atom('H', -1.28016, 3.36760, -0.18057),
    ]

    return mlt.Configuration(atoms=atoms)


def test_selection_on_structures(test_potential):
    configs = mlt.ConfigurationSet()

    file_path = os.path.join(here, 'data', 'methane.xyz')
    configs.load_xyz(filename=file_path, charge=0, mult=1, box=None)

    SoapDescriptor1 = mlt.descriptor.SoapDescriptor(
        average='outer', r_cut=6.0, n_max=8, l_max=8
    )
    SoapDescriptor2 = mlt.descriptor.SoapDescriptor(
        average='inner', r_cut=5.0, n_max=6, l_max=6
    )

    selector1 = AtomicEnvSimilarity(descriptor=SoapDescriptor1, threshold=0.9)
    selector2 = AtomicEnvSimilarity(descriptor=SoapDescriptor2, threshold=0.9)

    mlp = test_potential()
    mlp.training_data = configs

    selector1(configuration=_similar_methane(), mlp=mlp)
    selector2(configuration=_similar_methane(), mlp=mlp)

    assert not selector1.select
    assert not selector2.select

    selector1(configuration=_distorted_methane(), mlp=mlp)
    selector2(configuration=_distorted_methane(), mlp=mlp)

    assert selector1.select
    assert selector2.select


def test_outlier_identifier():
    configs = mlt.ConfigurationSet()

    file_path = os.path.join(here, 'data', 'methane.xyz')
    configs.load_xyz(filename=file_path, charge=0, mult=1, box=None)

    descriptor = SoapDescriptor(average='outer', r_cut=6.0, n_max=8, l_max=8)

    # Similar configuration should not be an outlier
    result1 = mlt.training.selection._outlier_identifier(
        configuration=_similar_methane(),
        configurations=configs,
        descriptor=descriptor,
        dim_reduction=False,
        n_neighbors=len(configs),
    )
    assert result1 == 1

    # Distorted configuration should be an outlier
    result2 = mlt.training.selection._outlier_identifier(
        configuration=_distorted_methane(),
        configurations=configs,
        descriptor=descriptor,
        dim_reduction=False,
        n_neighbors=len(configs),
    )
    assert result2 == -1


# --------------------------------------------------------------------------
# AbsDiffE
# --------------------------------------------------------------------------


def _with_energies(true, predicted):
    config = _similar_methane()
    config.energy.true = true
    config.energy.predicted = predicted
    return config


def test_abs_diff_e_evaluates_mlp_then_reference(monkeypatch, test_potential):
    calls = []

    def _sp(self, method, **kwargs):
        calls.append((method, kwargs))
        if method == 'xtb':
            self.energy.true = 0.0
        else:
            self.energy.predicted = 0.0

    monkeypatch.setattr(mlt.Configuration, 'single_point', _sp)
    mlp = test_potential()

    AbsDiffE()(
        _with_energies(None, None),
        mlp,
        method_name='xtb',
        n_cores=4,
        keep_output_files=True,
        idx=3,
    )

    assert calls == [
        (mlp, {}),
        (
            'xtb',
            {
                'n_cores': 4,
                'keep_output_files': True,
                'output_name': 'xtb_energy_selector_3',
            },
        ),
    ]


def test_abs_diff_e_requires_method_name():
    with pytest.raises(ValueError, match='requires a method name'):
        AbsDiffE()(_with_energies(0.0, 0.0), mlp=None)


# --------------------------------------------------------------------------
# AtomicEnvSimilarity / AtomicEnvDistance
# --------------------------------------------------------------------------


@pytest.mark.parametrize('threshold', [0.05, 1.0])
def test_atomic_env_similarity_threshold_range(threshold):
    with pytest.raises(ValueError, match='threshold outside'):
        AtomicEnvSimilarity(descriptor=None, threshold=threshold)


def test_atomic_env_similarity_selects_with_no_training_data(test_potential):
    selector = AtomicEnvSimilarity(descriptor=None)

    selector(_similar_methane(), test_potential())

    assert selector.select


def test_outlier_identifier_requires_representation():
    with pytest.raises(ValueError, match='compute_representation'):
        mlt.training.selection._outlier_identifier(
            _similar_methane(), mlt.ConfigurationSet(), descriptor=object()
        )
