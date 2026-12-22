import os

import numpy as np
import pytest
from ase import units as ase_units

from mlptrain.utils import (
    convert_ase_energy,
    convert_ase_time,
    unique_name,
    work_in_dir,
    work_in_tmp_dir,
)


@pytest.mark.parametrize(
    'units, per_fs', [('fs', 1.0), ('ps', 1e-3), ('ns', 1e-6)]
)
def test_convert_ase_time(units, per_fs):
    times = np.array([1.0, 2.0]) * ase_units.fs  # 1 and 2 fs in ASE units

    assert convert_ase_time(times, units) == pytest.approx(
        [per_fs, 2 * per_fs]
    )


@pytest.mark.science
@pytest.mark.parametrize(
    'units, per_ev',
    [('eV', 1.0), ('kcal mol-1', 23.0605), ('kJ mol-1', 96.4853)],
)
def test_convert_ase_energy(units, per_ev):
    assert convert_ase_energy(2.0, units) == pytest.approx(
        2 * per_ev, rel=1e-5
    )


@pytest.mark.parametrize(
    'convert, units', [(convert_ase_time, 'hours'), (convert_ase_energy, 'Ha')]
)
def test_convert_unknown_units_raises(convert, units):
    with pytest.raises(ValueError, match='Unknown'):
        convert(1.0, units)


@work_in_tmp_dir()
def test_unique_name():
    assert unique_name('out.txt') == 'out.txt'

    open('out.txt', 'w').close()
    open('bck0_out.txt', 'w').close()
    assert unique_name('out.txt') == 'bck1_out.txt'

    os.mkdir('sub')
    assert unique_name('out.txt', path='sub') == 'out.txt'


@work_in_tmp_dir()
def test_work_in_dir_returns_to_start():
    os.mkdir('inner')
    start = os.getcwd()

    @work_in_dir('inner')
    def _where():
        return os.getcwd()

    assert _where() == os.path.join(start, 'inner')
    assert os.getcwd() == start
