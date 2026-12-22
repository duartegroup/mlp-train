import os

import numpy as np
import pytest
from autode.atoms import Atom

from mlptrain.configurations import Configuration, ConfigurationSet
from mlptrain.configurations.plotting import (
    _choose_grid,
    error_force_histogram_per_elements,
    error_histogram,
    error_histogram_index,
    parity_plot,
)
from mlptrain.utils import work_in_tmp_dir


@work_in_tmp_dir()
def test_parity_plot():
    config_set = ConfigurationSet(allow_duplicates=True)

    for i in range(1000):
        config = Configuration(atoms=[Atom('H'), Atom('C'), Atom('C')])

        # energies
        config.energy.true = 0.0 + (1.0 * i)
        config.energy.predicted = 1.0 + (1.0 * i)

        # forces
        config.forces.true = np.random.uniform(1, 100, 3).reshape(1, 3)
        config.forces.predicted = np.random.uniform(1, 100, 3).reshape(1, 3)

        config_set.append(config)

    # simply check there are no issues running this code
    parity_plot(config_set)


def _water_set(n=20, outlier=5):
    """Water configs with small errors, except one large energy and force
    error on configuration `outlier`."""
    rng = np.random.default_rng(0)
    config_set = ConfigurationSet(allow_duplicates=True)

    for i in range(n):
        config = Configuration(
            atoms=[
                Atom('O'),
                Atom('H', 1.0, 0.0, 0.0),
                Atom('H', 0.0, 1.0, 0.0),
            ]
        )
        config.energy.true = -10.0 + 0.01 * i
        config.energy.predicted = config.energy.true + rng.normal(0, 1e-3)
        config.forces.true = rng.normal(0, 1, (3, 3))
        config.forces.predicted = config.forces.true + rng.normal(
            0, 1e-3, (3, 3)
        )

        if i == outlier:
            config.energy.predicted += 1.0
            config.forces.predicted[1] += 10.0

        config_set.append(config)

    return config_set


def _n_xyz_frames(filename):
    with open(filename) as f:
        return sum(1 for line in f if line.strip() == '3')


@work_in_tmp_dir()
def test_error_histogram_writes_outliers():
    error_histogram(_water_set(), file_name='hist')

    assert os.path.exists('hist.pdf')
    assert _n_xyz_frames('structure_3_mad_en_error.xyz') == 1
    assert _n_xyz_frames('structure_5_mad_f_error.xyz') == 1


@work_in_tmp_dir()
def test_error_histogram_index_selects_atoms():
    # the outlier force is on atom 1, so only selecting atom 0 hides it
    error_histogram_index(_water_set(), index=[0, 0], file_name='idx')

    assert os.path.exists('idx.pdf')
    # no outliers, so no structures file is written
    assert not os.path.exists('structure_5_mad_f_error.xyz')


@work_in_tmp_dir()
def test_error_force_histogram_per_elements():
    error_force_histogram_per_elements(_water_set(), file_name='elements')

    assert os.path.exists('elements.pdf')


def test_error_force_histogram_per_elements_requires_forces():
    config_set = _water_set(n=2)
    config_set[0].forces.predicted = None

    with pytest.raises(ValueError, match='mising forces'):
        error_force_histogram_per_elements(config_set)


@pytest.mark.parametrize(
    'n, expected',
    [(1, (1, 1)), (3, (1, 3)), (4, (2, 2)), (5, (2, 3)), (7, (3, 3))],
)
def test_choose_grid(n, expected):
    nrows, ncols = _choose_grid(n)

    assert (nrows, ncols) == expected
    assert nrows * ncols >= n


def test_choose_grid_rejects_zero():
    with pytest.raises(ValueError):
        _choose_grid(0)
