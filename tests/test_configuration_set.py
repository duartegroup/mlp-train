import logging
import os

import numpy as np
import pytest
from autode.atoms import Atom

from mlptrain.box import Box
from mlptrain.configurations import Configuration, ConfigurationSet
from mlptrain.utils import work_in_tmp_dir

here = os.path.abspath(os.path.dirname(__file__))

# Shared by the tests below
_PARTIAL_FORCES_WARNING = 'predicted forces'


@pytest.fixture
@work_in_tmp_dir()
def config_set_xyz_with_energies_forces():
    configs = ConfigurationSet()

    with open('tmp.xyz', 'w') as xyz_file:
        print(
            '3',
            'Lattice="20.000000 0.000000 0.000000 0.000000 20.000000 0.000000 0.000000 0.000000 20.000000" '
            'energy=-11580.70167936 Properties=species:S:1:pos:R:3:forces:R:3',
            'C   0.00000   0.00000   0.00000   -1.00000   -1.00000   -1.00000',
            'O   1.00000   1.00000   1.00000   -2.00000    2.00000   -2.00000',
            'H   2.00000   2.00000   2.00000    3.00000   -3.00000   -3.00000',
            '2',
            'Lattice="18.000000 0.000000 0.000000 0.000000 18.000000 0.000000 0.000000 0.000000 18.000000" '
            'energy=-11581.02323085 Properties=species:S:1:pos:R:3:forces:R:3',
            'C   0.00000   0.00000   0.00000    0.00000    0.00000    0.00000',
            'O   1.00000   1.00000  1.00000   -1.00000    1.00000    1.00000',
            sep='\n',
            file=xyz_file,
        )

    configs.load_xyz(
        'tmp.xyz', charge=0, mult=1, load_energies=True, load_forces=True
    )

    expected_values = {
        'energies': [-11580.70167936, -11581.02323085],
        'num_atoms': [3, 2],
        'box_sizes': [(20, 20, 20), (18, 18, 18)],
        'coords': np.array(
            [
                np.array(
                    [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]],
                    dtype=float,
                ),
                np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=float),
            ],
            dtype=object,
        ),
        'forces': np.array(
            [
                np.array(
                    [[-1.0, -1.0, -1.0], [-2.0, 2.0, -2.0], [3.0, -3.0, -3.0]],
                    dtype=float,
                ),
                np.array([[0.0, 0.0, 0.0], [-1.0, 1.0, 1.0]], dtype=float),
            ],
            dtype=object,
        ),
    }

    return configs, expected_values


def test_addition_unsupported(mlp_caplog):
    mlp_caplog.set_level(logging.INFO, logger='mlptrain')
    configs = ConfigurationSet()

    with pytest.raises(TypeError, match='unsupported operand type'):
        configs + 1
    with pytest.raises(TypeError, match='unsupported operand type'):
        1 + configs  # ty: ignore[unsupported-operator]
    with pytest.raises(TypeError, match='unsupported operand type'):
        configs + None

    # Same for in-place addition (__iadd__ method)
    with pytest.raises(TypeError, match='unsupported operand type'):
        configs += 1
    with pytest.raises(TypeError, match='unsupported operand type'):
        configs += None


def test_append_nonconfig_fails():
    configs = ConfigurationSet()

    # Trying to append anything else beyond Configuration must raise
    with pytest.raises(TypeError, match='Cannot append value.*'):
        configs.append(None)  # ty: ignore[invalid-argument-type]

    with pytest.raises(TypeError, match='Cannot append value.*'):
        configs.append(1)  # ty: ignore[invalid-argument-type]

    assert len(configs) == 0


def test_config_addition(mlp_caplog):
    mlp_caplog.set_level(logging.INFO, logger='mlptrain')
    configs = ConfigurationSet()
    config = Configuration()

    assert len(configs) == 0

    configs = configs + config
    assert len(configs) == 1

    # By default, identical configs are not added
    configs = configs + config
    assert len(configs) == 1

    assert len(mlp_caplog.records) == 1
    assert (
        mlp_caplog.records[0].message
        == 'Not appending configuration to set - already present'
    )

    configs.append(config)
    assert len(configs) == 1

    assert len(mlp_caplog.records) == 2
    for record in mlp_caplog.records:
        assert (
            record.message
            == 'Not appending configuration to set - already present'
        )


def test_config_addition_with_duplicates(mlp_caplog):
    mlp_caplog.set_level(logging.INFO, logger='mlptrain')

    config = Configuration()
    configs_with_duplicates = ConfigurationSet(allow_duplicates=True)

    configs_with_duplicates = configs_with_duplicates + config + config
    configs_with_duplicates.append(config)

    assert len(configs_with_duplicates) == 3
    assert len(mlp_caplog.records) == 0


def test_two_config_sets_addition():
    config = Configuration()
    configs1 = ConfigurationSet(config)
    configs2 = ConfigurationSet(config, allow_duplicates=True)

    # Duplicates should be filtered out for configs1
    assert len(configs1 + configs2) == 1
    assert len(configs1) == 1
    assert len(configs2) == 1

    # Duplicates should be allowed for configs2
    configs2 + configs1
    assert len(configs2) == 1
    assert len(configs1) == 1

    configs2 = configs2 + configs1
    assert len(configs2) == 2
    assert len(configs1) == 1


def test_in_place_addition():
    config = Configuration()
    configs1 = ConfigurationSet(config)
    configs2 = ConfigurationSet(config, allow_duplicates=True)

    # Duplicates should be filtered out for configs1
    configs1 += configs2
    assert len(configs1) == 1
    assert len(configs2) == 1

    # Duplicates should be allowed for configs2
    configs2 += configs1
    assert len(configs2) == 2
    assert len(configs1) == 1

    # Addition of single configuration is also supported
    configs1 += config
    configs2 += config
    assert len(configs1) == 1
    assert len(configs2) == 3


def test_extend():
    config = Configuration()
    configs1 = ConfigurationSet(config)
    configs2 = ConfigurationSet(config, allow_duplicates=True)

    # Duplicates should be filtered out for configs1
    configs1.extend(configs2)
    assert len(configs1) == 1
    assert len(configs2) == 1

    # Duplicates should be allowed for configs2
    configs2.extend(configs1)
    assert len(configs2) == 2
    assert len(configs1) == 1


def test_extend_accepts_iterables():
    config = Configuration()
    configs = ConfigurationSet(allow_duplicates=True)

    configs.extend([config, config])
    assert len(configs) == 2

    configs.extend((config, config))
    assert len(configs) == 4

    # If the list contains a member that is not Configuration,
    # we should raise.
    with pytest.raises(TypeError, match='Cannot append value 1 of type'):
        configs.extend([config, 1])  # ty: ignore[invalid-argument-type]

    with pytest.raises(TypeError, match='Cannot append value None of type'):
        configs.extend((config, None))  # ty: ignore[invalid-argument-type]


def test_addition_expression():
    """Make sure addition expression does not modify operands

    Here is the actual behaviour for list type:

    >>> a = [1]
    >>> a + [2]
    [1, 2]
    >>> a
    [1]

    Notice that the original list `a` is not modified.
    """
    config = Configuration()
    config_set = ConfigurationSet(allow_duplicates=True)

    config_set + config
    assert len(config_set) == 0

    config_set + config_set
    assert len(config_set) == 0


def test_extend_with_itself():
    """This is a regression test to ensure that
    when adding (extending) ConfigurationSet to itself
    does not enter infinite loop"""
    config = Configuration()
    config_set = ConfigurationSet(config, allow_duplicates=True)

    config_set + config_set
    config_set.extend(config_set)

    config_set.extend(iter(config_set))


@work_in_tmp_dir()
def test_configurations_print(config_set_xyz_with_energies_forces):
    """Regression test for https://github.com/duartegroup/mlp-train/issues/223"""
    # Test that printing (converting to str) empty set works
    configs = ConfigurationSet()
    assert str(configs)

    # Print a config without energies and forces
    configs.append(Configuration(atoms=[Atom('Xe')]))
    assert str(configs)

    # Test printing of bigger ConfigurationSet with energies and forces
    configs, _ = config_set_xyz_with_energies_forces
    assert str(configs)


@work_in_tmp_dir()
def test_configurations_save():
    configs = ConfigurationSet()

    # Configuration sets should be constructable from nothing
    assert len(configs) == 0

    # Will not save blank configurations
    configs.save('tmp')
    assert not os.path.exists('tmp')

    configs.append(Configuration(atoms=[Atom('H')]))
    configs.save('tmp.npz')

    assert os.path.exists('tmp.npz')


@work_in_tmp_dir()
def test_configurations_save_true_forces_without_predicted_is_quiet(
    mlp_caplog,
):
    mlp_caplog.set_level(logging.WARNING, logger='mlptrain')
    config = Configuration(atoms=[Atom('H')])
    config.energy.true = -1.0
    config.forces.true = np.ones(shape=(1, 3))

    ConfigurationSet(config).save('tmp.npz')

    assert not any(
        _PARTIAL_FORCES_WARNING in record.message
        for record in mlp_caplog.records
    )

    loaded_config = ConfigurationSet('tmp.npz')[0]
    assert loaded_config.forces.true is not None
    assert loaded_config.forces.predicted is None


@work_in_tmp_dir()
def test_configurations_save_partially_predicted_forces_warns(mlp_caplog):
    mlp_caplog.set_level(logging.WARNING, logger='mlptrain')
    config1 = Configuration(atoms=[Atom('H')])
    config1.energy.true = -1.0
    config1.forces.true = np.ones(shape=(1, 3))
    config1.forces.predicted = 1.1 * np.ones(shape=(1, 3))

    config2 = Configuration(atoms=[Atom('He', 1.0, 0.0, 0.0)])
    config2.energy.true = -2.0
    config2.forces.true = 2.0 * np.ones(shape=(1, 3))

    ConfigurationSet(config1, config2).save('tmp.npz')

    assert (
        sum(
            _PARTIAL_FORCES_WARNING in record.message
            for record in mlp_caplog.records
        )
        == 1
    )

    loaded_configs = ConfigurationSet('tmp.npz')
    assert all(config.forces.predicted is None for config in loaded_configs)


@work_in_tmp_dir()
def test_configurations_load_default():
    configs = ConfigurationSet(Configuration(atoms=[Atom('H')]))
    assert len(configs) == 1

    configs.save('tmp.npz')

    new_configs = ConfigurationSet('tmp.npz')

    assert len(new_configs) == 1
    config = new_configs[0]
    assert config.box is None
    assert config.mult == 1
    assert config.charge == 0
    assert config.energy.true == config.energy.predicted is None


@work_in_tmp_dir()
def test_configurations_load_alt_attrs():
    configs = ConfigurationSet(
        Configuration(
            atoms=[Atom('H')], charge=-1, mult=3, box=Box([1.0, 1.0, 1.0])
        )
    )
    configs.save('tmp.npz')
    new_configs = ConfigurationSet('tmp.npz')
    config = new_configs[0]

    assert not config.box.has_zero_volume
    assert config.mult == 3
    assert config.charge == -1
    assert config.energy.true == config.energy.predicted is None


@work_in_tmp_dir()
def test_configurations_load_with_energies_forces():
    config = Configuration(atoms=[Atom('H')])
    config.energy.true = -1.0
    config.energy.predicted = -0.9

    config.forces.true = 1.1 * np.ones(shape=(1, 3))
    config.forces.predicted = 1.105 * np.ones(shape=(1, 3))

    ConfigurationSet(config).save('tmp.npz')
    loaded_config = ConfigurationSet('tmp.npz')[0]

    assert loaded_config.energy.true is not None
    assert loaded_config.energy.predicted is not None
    assert loaded_config.forces.true is not None
    assert loaded_config.forces.predicted is not None

    for attr in ('energy', 'forces'):
        for kind in ('predicted', 'true'):
            assert np.allclose(
                getattr(getattr(loaded_config, attr), kind),
                getattr(getattr(config, attr), kind),
            )


@work_in_tmp_dir()
def test_configurations_load_with_energies_forces_diff_sizes(
    h2o_configuration,
):
    """Test ability of mlptrain to load dataset containing structures of different sizes. The energies and forces are artifical."""

    config1 = Configuration(atoms=[Atom('H')])
    config1.energy.true = -1.0
    config1.energy.predicted = -0.9

    config1.forces.true = 1.1 * np.ones(shape=(1, 3))
    config1.forces.predicted = 1.105 * np.ones(shape=(1, 3))

    config2 = h2o_configuration
    config2.energy.true = -3.0
    config2.energy.predicted = -2.8

    config2.forces.true = 1.5 * np.ones(shape=(3, 3))
    config2.forces.predicted = 1.502 * np.ones(shape=(3, 3))

    ConfigurationSet(config1, config2).save('tmp.npz')
    loaded_configs = ConfigurationSet('tmp.npz')

    for config in loaded_configs:
        assert config.energy.true is not None
        assert config.energy.predicted is not None
        assert config.forces.true is not None
        assert config.forces.predicted is not None

    loaded_conf = loaded_configs[0]
    assert np.allclose(loaded_conf.energy.true, config1.energy.true)
    assert np.allclose(loaded_conf.energy.predicted, config1.energy.predicted)
    assert np.allclose(loaded_conf.forces.true, config1.forces.true)
    assert np.allclose(loaded_conf.forces.predicted, config1.forces.predicted)


@work_in_tmp_dir()
def test_configurations_load_xyz():
    configs = ConfigurationSet()

    with open('tmp.xyz', 'w') as xyz_file:
        print(
            '1',
            'title line',
            'H   0.0   0.0   0.0',
            '1',
            'title line',
            'H   1.0   0.0   0.0',
            sep='\n',
            file=xyz_file,
        )

    configs.load_xyz('tmp.xyz', charge=0, mult=2)

    assert len(configs) == 2
    for config in configs:
        assert config.charge == 0
        assert config.mult == 2


@work_in_tmp_dir()
def test_configurations_load_xyz_without_forces():
    with open('tmp.xyz', 'w') as xyz_file:
        print(
            '1', 'title line', 'H   0.0   0.0   0.0', sep='\n', file=xyz_file
        )

    configs = ConfigurationSet()

    with pytest.raises(
        ValueError, match='Could not read forces from columns 5-7'
    ):
        configs.load_xyz('tmp.xyz', charge=0, mult=1, load_forces=True)


def test_configurations_load_numpy_compatibility():
    """Test compatibility of mlp-train and npz files created with old version of numpy/autodE.

    The file was created with autode==1.1.3, numpy==1.23.5 and mlptrain commit fc51272.
    This commit is the parent from the Plumed integration commit 6a0298c.
    """

    file_path = os.path.join(here, 'data', 'water_01_preplumed.npz')
    data = ConfigurationSet(file_path)
    assert len(data) == 2
    assert data[0].n_atoms != data[1].n_atoms
    for config in data:
        assert config.box.volume == 1000000.0
        assert config.charge == 0
        assert config.mult == 1
        assert config.energy.true is not None
        assert config.forces.true is not None
        assert config.coordinates is not None


@work_in_tmp_dir()
def test_configurations_load_xyz_with_energies_forces(
    config_set_xyz_with_energies_forces,
):
    # get config set from xyz
    configs, exp_vals = config_set_xyz_with_energies_forces

    assert len(configs) == 2

    # check loading properties line for each config
    for i in range(2):
        config = configs[i]
        assert config.box == Box(exp_vals['box_sizes'][i])
        assert config.charge == 0
        assert config.mult == 1
        assert len(config.atoms) == exp_vals['num_atoms'][i]
        assert config.energy.true == exp_vals['energies'][i]
        assert np.allclose(config.coordinates, exp_vals['coords'][i])
        assert np.allclose(config.forces.true, exp_vals['forces'][i])

    # same tests but for config set properties
    assert all(
        config_energy == exp_vals['energies'][i]
        for i, config_energy in enumerate(configs.true_energies)
    )
    assert all(
        np.allclose(config_coords, exp_vals['coords'][i])
        for i, config_coords in enumerate(configs._coordinates)
    )
    assert all(
        np.allclose(config_forces, exp_vals['forces'][i])
        for i, config_forces in enumerate(configs.true_forces)
    )


@work_in_tmp_dir()
def test_configurations_load_xyz_and_save_npz(
    config_set_xyz_with_energies_forces,
):
    # get config set from xyz
    configs, exp_vals = config_set_xyz_with_energies_forces

    # check saving and loading npz
    configs.save('tmp.npz')
    loaded_configs = ConfigurationSet('tmp.npz')

    # same tests but for config set properties
    assert all(
        config_energy == exp_vals['energies'][i]
        for i, config_energy in enumerate(loaded_configs.true_energies)
    )
    assert all(
        np.allclose(config_coords, exp_vals['coords'][i])
        for i, config_coords in enumerate(loaded_configs._coordinates)
    )
    assert loaded_configs.true_forces is not None
    assert all(
        np.allclose(config_forces, exp_vals['forces'][i])
        for i, config_forces in enumerate(loaded_configs.true_forces)
    )


# --------------------------------------------------------------------------
# Energy-based selection and filtering
# --------------------------------------------------------------------------


def _h_config(x, true=None, bias=None, inherited=None, time=None):
    config = Configuration(atoms=[Atom('H', x, 0.0, 0.0)])
    config.energy.true = true
    config.energy.bias = bias
    config.energy.inherited_bias = inherited
    config.time = time
    return config


def _xs(configs):
    return [float(c.atoms[0].coord[0]) for c in configs]


@pytest.mark.parametrize(
    'prop',
    [
        'lowest_energy',
        'lowest_biased_energy',
        'lowest_inherited_biased_energy',
    ],
)
def test_lowest_energy_of_empty_set_raises(prop):
    with pytest.raises(ValueError, match='empty set'):
        getattr(ConfigurationSet(), prop)


def test_lowest_energies_treat_none_as_missing():
    configs = ConfigurationSet()
    # each definition of "lowest" has a different winner
    configs.append(_h_config(0.0, true=None, bias=-99.0, inherited=-99.0))
    configs.append(_h_config(1.0, true=-1.0, bias=-5.0, inherited=None))
    configs.append(_h_config(2.0, true=-2.0, bias=None, inherited=None))
    configs.append(_h_config(3.0, true=0.0, bias=None, inherited=-9.0))

    assert _xs([configs.lowest_energy]) == [2.0]
    assert _xs([configs.lowest_biased_energy]) == [1.0]
    assert _xs([configs.lowest_inherited_biased_energy]) == [3.0]


def test_remove_none_and_above_e():
    configs = ConfigurationSet()
    for x, e in ((0.0, -5.0), (1.0, None), (2.0, -4.5), (3.0, -1.0)):
        configs.append(_h_config(x, true=e))

    assert configs.has_a_none_energy
    configs.remove_none_energy()
    assert not configs.has_a_none_energy
    assert _xs(configs) == [0.0, 2.0, 3.0]

    configs.remove_above_e(1.0)  # relative to the minimum (-5)
    assert _xs(configs) == [0.0, 2.0]


def test_t_min(mlp_caplog):
    configs = ConfigurationSet()
    for x, t in ((0.0, 5.0), (1.0, None), (2.0, 3.0), (3.0, 4.0)):
        configs.append(_h_config(x, time=t))

    assert configs.t_min(-2) == 3.0
    assert configs.t_min(0) == 0.0  # undefined time counts as zero
    assert configs.t_min(10) == 0.0
    assert any('Insufficient data' in m for m in mlp_caplog.messages)


def test_construct_from_unsupported_argument_raises():
    with pytest.raises(ValueError, match='Cannot create configurations'):
        ConfigurationSet('not_a_dataset.txt')


def test_plumed_coordinates():
    configs = ConfigurationSet()
    configs.append(_h_config(0.0))
    configs.append(_h_config(1.0))
    assert configs.plumed_coordinates is None

    configs[0].plumed_coordinates = np.array([1.0, 2.0])
    coords = configs.plumed_coordinates
    assert coords is not None
    assert coords.shape == (2, 2)
    assert np.isnan(coords[1].astype(float)).all()


def test_plumed_coordinates_with_inconsistent_cvs(mlp_caplog):
    configs = ConfigurationSet()
    configs.append(_h_config(0.0))
    configs.append(_h_config(1.0))
    configs[0].plumed_coordinates = np.array([1.0])
    configs[1].plumed_coordinates = np.array([1.0, 2.0])

    assert configs.plumed_coordinates is None
    assert any('Number of CVs differ' in m for m in mlp_caplog.messages)


# --------------------------------------------------------------------------
# xyz output
# --------------------------------------------------------------------------


@work_in_tmp_dir()
def test_save_xyz_of_empty_set_logs_error(mlp_caplog):
    ConfigurationSet().save_xyz('empty.xyz')

    assert not os.path.exists('empty.xyz')
    assert 'Failed to save empty.xyz. Had no configurations' in (
        mlp_caplog.messages
    )


@work_in_tmp_dir()
def test_save_xyz_defaults_to_true_energies(mlp_caplog):
    configs = ConfigurationSet()
    configs.append(_h_config(0.0, true=-1.5))

    configs.save_xyz('out.xyz')

    with open('out.xyz') as f:
        assert 'energy=-1.5' in f.read()
    assert any(
        'save_xyz method called without defining' in m
        for m in mlp_caplog.messages
    )


# --------------------------------------------------------------------------
# ORCA output parsing
# --------------------------------------------------------------------------


ORCA_H2_OUTPUT = """\
                                 * O   R   C   A *

 Total Charge           Charge          ....    0
 Multiplicity           Mult            ....    1

---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  H      0.000000    0.000000    0.000000
  H      0.000000    0.000000    0.740000

-------------------------   --------------------
FINAL SINGLE POINT ENERGY        -1.169750000000
-------------------------   --------------------

------------------
CARTESIAN GRADIENT
------------------

   1   H   :    0.000000000    0.000000000   -0.010000000
   2   H   :    0.000000000    0.000000000    0.010000000

Difference to translation invariance:
           :   0.0000000000    0.0000000000    0.0000000000

                             ****ORCA TERMINATED NORMALLY****
"""


@pytest.mark.science
@work_in_tmp_dir()
def test_from_orca_files(mlp_caplog):
    """Normal outputs are parsed (Ha -> eV, gradient -> force) and failed
    ones skipped."""
    with open('good.out', 'w') as f:
        f.write(ORCA_H2_OUTPUT)
    with open('failed.out', 'w') as f:
        f.write(ORCA_H2_OUTPUT.replace('ORCA TERMINATED NORMALLY', 'ABORTING'))

    configs = ConfigurationSet.from_orca_files(['good.out', 'failed.out'])

    assert len(configs) == 1
    config = configs[0]
    assert (config.charge, config.mult, config.n_atoms) == (0, 1, 2)
    assert float(config.energy.true) == pytest.approx(
        -1.16975 * 27.2114, rel=1e-5
    )
    # force = -gradient; 0.01 Ha/bohr = 0.5142 eV/Å
    assert np.asarray(config.forces.true[0]) == pytest.approx(
        [0, 0, 0.514221], rel=1e-4
    )
    assert np.asarray(config.forces.true[1]) == pytest.approx(
        [0, 0, -0.514221], rel=1e-4
    )
    assert any('1 ORCA files had errors' in m for m in mlp_caplog.messages)


@work_in_tmp_dir()
@pytest.mark.parametrize(
    'missing, match',
    [
        ('FINAL SINGLE POINT ENERGY', 'Single point energy not found'),
        ('CARTESIAN GRADIENT', 'Gradients not found'),
    ],
)
def test_from_orca_file_missing_sections(missing, match):
    with open('calc.out', 'w') as f:
        f.write(ORCA_H2_OUTPUT.replace(missing, 'SOMETHING ELSE'))

    with pytest.raises(ValueError, match=match):
        Configuration.from_orca_file('calc.out')


@work_in_tmp_dir()
def test_from_orca_file_without_energy_or_forces():
    with open('calc.out', 'w') as f:
        f.write(ORCA_H2_OUTPUT)

    config = Configuration.from_orca_file(
        'calc.out', load_energy=False, load_forces=False
    )

    assert config.energy.true is None
    assert config.forces.true is None


# --------------------------------------------------------------------------
# Reference calculations and comparisons (real xtb)
# --------------------------------------------------------------------------


def _h2_set(*bond_lengths):
    configs = ConfigurationSet()
    for r in bond_lengths:
        configs.append(
            Configuration(
                atoms=[Atom('H', 0.0, 0.0, 0.0), Atom('H', r, 0.0, 0.0)]
            )
        )
    return configs


@pytest.mark.science
@work_in_tmp_dir()
@pytest.mark.parametrize('n_cores_pp', [0, 1])
def test_single_point_xtb_in_parallel(n_cores_pp):
    """Runs real xtb through the process pool; the stretched bond is higher."""
    configs = _h2_set(0.74, 1.2)

    configs.single_point('xtb', n_cores_pp=n_cores_pp, keep_output_files=False)

    e_eq, e_stretched = configs.true_energies
    assert e_eq is not None and e_stretched is not None
    assert e_stretched > e_eq
    assert configs.true_forces.shape == (2, 2, 3)


@work_in_tmp_dir()
def test_compare_mlp_with_existing_reference(test_potential, monkeypatch):
    """compare() predicts with the MLP, reuses defined true energies, then
    saves an npz and a parity plot."""
    plots = []
    monkeypatch.setattr(
        'mlptrain.configurations.plotting.parity_plot',
        lambda configs, file_name: plots.append(file_name),
    )
    configs = _h2_set(0.74, 1.0)
    for config in configs:
        config.energy.true = -1.0
        config.forces.true = np.zeros((2, 3))

    configs.compare(test_potential('harmonic'), 'xtb')

    assert plots == ['harmonic_xtb']
    assert os.path.exists('harmonic_xtb.npz')
    assert all(e is not None for e in configs.predicted_energies)

    with pytest.raises(RuntimeError, match='already exists'):
        configs.compare(test_potential('harmonic'), 'xtb')


@pytest.mark.parametrize(
    'args, error, match',
    [
        (('xtb', 'orca'), NotImplementedError, 'single reference method'),
        ((1.0,), TypeError, 'Invalid argument type'),
    ],
)
@work_in_tmp_dir()
def test_compare_rejects_invalid_arguments(args, error, match):
    with pytest.raises(error, match=match):
        _h2_set(0.74).compare(*args)


@work_in_tmp_dir()
def test_compare_rejects_partially_labelled_data():
    configs = _h2_set(0.74, 1.0)
    configs[0].energy.true = -1.0

    with pytest.raises(ValueError, match='mix of labelled'):
        configs.compare('xtb')
