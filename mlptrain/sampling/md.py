from __future__ import annotations

import os
import shutil
import time
from collections.abc import Sequence
from copy import deepcopy
from typing import TYPE_CHECKING, Any

import ase
import ase.io
import autode as ade
import numpy as np
from ase import units as ase_units
from ase.io.trajectory import Trajectory as ASETrajectory
from ase.md.langevin import Langevin
from ase.md.nptberendsen import NPTBerendsen
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.md.verlet import VelocityVerlet
from numpy.random import RandomState

import mlptrain
from mlptrain.box import Box
from mlptrain.config import Config
from mlptrain.configurations import Configuration, Trajectory
from mlptrain.log import logger
from mlptrain.sampling.plumed import (
    PlumedBias,
    PlumedCalculator,
    get_colvar_filename,
    plumed_setup,
)
from mlptrain.utils import work_in_tmp_dir

if TYPE_CHECKING:
    from ase.io.trajectory import TrajectoryWriter

    from mlptrain.potentials import MLPotential


class DynamicsTimeout(Exception):
    """
    Dynamics timeout cancels MD when overrun. By default, it applies only to
    active learning. Standard MD simulations are not affected.
    """


def run_with_timeout(fn, *args, fn_timeout=0, **kwargs) -> tuple[Any, bool]:
    """
    Run a callable with a best-effort signal-based timeout.

    Uses Unix SIGALRM to interrupt *fn* after *fn_timeout* seconds. A
    *fn_timeout* of 0 (the default) runs *fn* with no timeout at all.
    This is lightweight (no child processes) and works in any context
    (daemon workers, Pool workers, standalone processes).

    Note: SIGALRM can be masked or consumed by C-extension code
    (e.g. PLUMED, PyTorch).  If that happens the signal will not
    fire and the function will run to completion.  The caller (or
    parent process) should maintain a hard-kill safety net via
    ``Config.process_timeout`` for robustness.

    Returns:
        (result, finished_in_time: bool)
    """
    import signal

    if not fn_timeout:
        return fn(*args, **kwargs), True

    class _TimeoutException(Exception):
        pass

    def _handle_timeout(signum, frame):
        raise _TimeoutException()

    old_handler = None
    try:
        old_handler = signal.signal(signal.SIGALRM, _handle_timeout)
        signal.setitimer(signal.ITIMER_REAL, fn_timeout)
    except Exception as e:  # noqa: BLE001
        # signal module unavailable or handler setup failed;
        # run without an inner timeout — the parent process
        # enforces the hard-kill via Config.process_timeout
        logger.warning(
            f'Failed to set signal-based timeout ({e})\n'
            'running without dynamics_timeout.'
        )
        if old_handler is not None:
            signal.signal(signal.SIGALRM, old_handler)

        return fn(*args, **kwargs), True

    try:
        return fn(*args, **kwargs), True
    except _TimeoutException:
        logger.warning(
            f'Trajectory cancelled due to running over '
            f'maximum timeout, {fn_timeout} s'
        )
        return None, False
    finally:
        # Always cancel the timer and restore the previous handler
        try:
            signal.setitimer(signal.ITIMER_REAL, 0)
        finally:
            signal.signal(signal.SIGALRM, old_handler)


def run_mlp_md(
    configuration: mlptrain.Configuration,
    mlp: MLPotential,
    temp: float,
    dt: float,
    interval: int,
    pressure: float | None = None,
    compress: float | None = None,
    init_temp: float | None = None,
    fbond_energy: dict | None = None,
    bbond_energy: dict | None = None,
    bias: mlptrain.Bias | mlptrain.PlumedBias | None = None,
    restart_files: list[str] | None = None,
    copied_substrings: Sequence[str] | None = None,
    kept_substrings: Sequence[str] | None = None,
    friction: float = 0.02,
    seed: int | None = None,
    **kwargs,
) -> mlptrain.Trajectory:
    """
    Run molecular dynamics on a system using a MLP to predict energies and
    forces and ASE to drive dynamics. The function is executed in a temporary
    directory. Note that NPT simulations are currently only implemented in
    production runs and not in active learning.

    directory. Note that NPT simulations are currently only implemented in
    production runs and not in active learning.


    ---------------------------------------------------------------------------
    Arguments:

        configuration: Configuration from which the simulation is started
                       (if restart is False)

        mlp: Machine learnt potential

        temp: Temperature in K to initialise velocities and to run
              NVT MD, if temp=0 then will run NVE

        init_temp: (float | None) Initial temperature to initialise momenta
                   with. If None then will be set to temp

        dt: (float) Time-step in fs

        interval: (int) Interval between saving the geometry

        pressure: pressure in bar to run Berendsen NPT MD, temperature
              and pressure must also be specified in order to run NPT dynamics.

        compress: compressibility in bar^-1 to run Berendsen NPT MD,
              temperature and pressure must also be specified in order to
              run NPT dynamics.

        bbond_energy: (dict | None) Additional energy to add to a breaking
                         bond. e.g. bbond_energy={(0, 1), 0.1} Adds 0.1 eV
                         to the 'bond' between atoms 0 and 1 as velocities
                         shared between the atoms in the breaking bond direction

        fbond_energy: (dict | None) As bbond_energy but in the direction to
                         form a bond

        bias: (mlptrain.Bias | mlptrain.PlumedBias) mlp-train constrain
              to use in the dynamics

        restart_files: List of files which are needed for restarting the
                       simulation

        kept_substrings: List of substrings with which files are copied back
                         from the temporary directory
                         e.g. '.json', 'trajectory_1.traj'

        copied_substrings: List of substrings with which files are copied
                           to the temporary directory. Files required for MLPs
                           are added to the list automatically

        friction: (float) Friction coefficient (in inverse ASE time units)
                  used by the Langevin thermostat for NVT dynamics

        seed: (int | None) Seed for the random number generator used to
              initialise velocities (Maxwell-Boltzmann distribution) and
              for the Langevin thermostat. If None, the dynamics are derived
              from OS entropy and non-reproducible between runs
    ---------------
    Keyword Arguments:

        {fs, ps, ns}: Simulation time in some units

        {save_fs, save_ps, save_ns}: Trajectory saving interval in some units

        constraints: (List) List of ASE constraints to use in the dynamics
                            e.g. [ase.constraints.Hookean(a1, a2, k, rt)]

        write_plumed_setup: (bool) If True saves the PLUMED input file as
                            plumed_setup.dat

        dynamics_timeout: (float) Wall time in s after which the dynamics
                          are cancelled and DynamicsTimeout is raised.
                          Default 0,
                          no timeout. Active learning passes
                          Config.dynamics_timeout

    Returns:

        (mlptrain.Trajectory):

    Raises:

        (DynamicsTimeout): if dynamics_timeout is set and exceeded
    """

    restart = restart_files is not None

    if copied_substrings is None:
        copied_substrings = []
    if kept_substrings is None:
        kept_substrings = []

    copied_substrings_list = list(copied_substrings)
    kept_substrings_list = list(kept_substrings)

    copied_substrings_list.extend(['.xml', '.json', '.pth', '.model'])

    if kwargs.get('keep_al_trajs') is True:
        kept_substrings_list.extend(['.traj'])

    if restart:
        logger.info('Restarting MLP MD')

        if not isinstance(restart_files, list):
            raise TypeError('Restart files must be a list')

        for file in restart_files:
            if not isinstance(file, str):
                raise TypeError(
                    'Restart files must be a list of strings '
                    'specifying filenames'
                )

        if not any(file.endswith('.traj') for file in restart_files):
            raise ValueError(
                'Restaring a simulation requires a .traj file '
                'from the previous simulation'
            )

        copied_substrings_list.extend(restart_files)
        kept_substrings_list.extend(restart_files)

    start_time = time.perf_counter()

    decorator = work_in_tmp_dir(
        copied_substrings=copied_substrings_list,
        kept_substrings=kept_substrings_list,
    )

    _run_mlp_md_decorated = decorator(_run_mlp_md)

    traj = _run_mlp_md_decorated(
        configuration=configuration,
        mlp=mlp,
        temp=temp,
        dt=dt,
        interval=interval,
        pressure=pressure,
        compress=compress,
        init_temp=init_temp,
        fbond_energy=fbond_energy,
        bbond_energy=bbond_energy,
        bias=bias,
        restart_files=restart_files,
        friction=friction,
        seed=seed,
        **kwargs,
    )

    delta_time = time.perf_counter() - start_time
    _log_sim_time(delta_time)

    return traj


def _log_sim_time(delta_time: float) -> None:
    """Log total simulation time in a nice format"""
    if delta_time < 60:
        logger.info(f'MLP MD simulation completed in {delta_time:02.2f} s.')
        return

    days, remainder = divmod(delta_time, 3600 * 24)
    hours, remainder = divmod(remainder, 3600)
    minutes, seconds = divmod(remainder, 60)

    if int(days) == 1:
        days_str = '1 day '
    elif days > 1:
        days_str = f'{int(days)} days '
    else:
        days_str = ''

    logger.info(
        f'MLP MD simulation completed in {days_str}{int(hours):02d} h {int(minutes):02d} min {seconds:.2f} s.'
    )


def _run_mlp_md(
    configuration: mlptrain.Configuration,
    mlp: MLPotential,
    temp: float,
    dt: float,
    interval: int,
    pressure: float | None = None,
    compress: float | None = None,
    init_temp: float | None = None,
    fbond_energy: dict | None = None,
    bbond_energy: dict | None = None,
    bias: mlptrain.Bias | mlptrain.PlumedBias | None = None,
    restart_files: list[str] | None = None,
    friction: float = 0.02,
    seed: int | None = None,
    **kwargs,
) -> mlptrain.Trajectory:
    """
    Run molecular dynamics on a system using a MLP to predict energies and
    forces and ASE to drive dynamics
    """

    restart = restart_files is not None
    rng = RandomState(seed)

    n_cores = (
        kwargs['n_cores'] if 'n_cores' in kwargs else min(Config.n_cores, 8)
    )

    os.environ['OMP_NUM_THREADS'] = str(n_cores)
    logger.info(f'Using {n_cores} core(s) for MLP MD')

    # Transform dt from fs into ASE time units (for dynamics only)
    dt_ase = dt * ase_units.fs
    n_steps = _n_simulation_steps(dt=dt, kwargs=kwargs)

    if restart and n_steps % interval != 0:
        raise NotImplementedError(
            'Current implementation requires the number '
            'of steps to be divisible by the interval '
            'if the simulation is restarted'
        )

    if mlp.requires_non_zero_box_size and configuration.box is None:
        logger.warning('Assuming vaccum simulation. Box size = 1000 nm^3')
        configuration.box = Box([100, 100, 100])

    ase_atoms = configuration.ase_atoms
    traj_name = _get_traj_name(restart_files=restart_files, **kwargs)

    _set_momenta_and_geometry(
        ase_atoms=ase_atoms,
        temp=init_temp if init_temp is not None else temp,
        bbond_energy=bbond_energy,
        fbond_energy=fbond_energy,
        restart=restart,
        traj_name=traj_name,
        rng=rng,
    )

    ase_traj = _initialise_traj(
        ase_atoms=ase_atoms,
        restart=restart,
        traj_name=traj_name,
    )

    # If MD is restarted, energies of frames from the previous trajectory
    # are not loaded. Setting them to None
    energies = [None for _ in range(len(ase_traj))]
    biased_energies = deepcopy(energies)
    bias_energies = deepcopy(energies)

    n_previous_steps = interval * len(ase_traj)
    _attach_calculator_and_constraints(
        ase_atoms=ase_atoms,
        mlp=mlp,
        bias=bias,
        temp=temp,
        interval=interval,
        dt_ase=dt_ase,
        restart=restart,
        n_previous_steps=n_previous_steps,
        **kwargs,
    )

    finished_in_time = _run_dynamics(
        ase_atoms=ase_atoms,
        ase_traj=ase_traj,
        traj_name=traj_name,
        interval=interval,
        temp=temp,
        pressure=pressure,
        compress=compress,
        dt=dt,
        dt_ase=dt_ase,
        n_steps=n_steps,
        energies=energies,
        biased_energies=biased_energies,
        friction=friction,
        rng=rng,
        **kwargs,
    )
    if not finished_in_time:
        raise DynamicsTimeout('MD exceeded dynamics_timeout')

    # Duplicate frames removed only if PLUMED bias is initialised not from file
    if restart and isinstance(bias, PlumedBias) and not bias.from_file:
        _remove_colvar_duplicate_frames(bias=bias, **kwargs)

    traj = _convert_ase_traj(traj_name=traj_name, bias=bias, **kwargs)

    for energy, biased_energy in zip(energies, biased_energies):
        if energy is not None and biased_energy is not None:
            bias_energy = biased_energy - energy
            bias_energies.append(bias_energy)

    for i, (frame, energy, bias_energy) in enumerate(
        zip(traj, energies, bias_energies)
    ):
        frame.update_attr_from(configuration)
        frame.energy.predicted = energy
        frame.energy.bias = bias_energy
        frame.time = dt * interval * i

    return traj


def _attach_calculator_and_constraints(
    ase_atoms: ase.atoms.Atoms,
    mlp: MLPotential,
    bias: mlptrain.Bias | mlptrain.PlumedBias | None,
    temp: float,
    interval: int,
    dt_ase: float,
    restart: bool,
    n_previous_steps: int,
    **kwargs,
) -> None:
    """
    Set up the calculator and attach it to the ase_atoms together with bias
    and constraints
    """

    if isinstance(bias, PlumedBias):
        logger.info('Using PLUMED bias for MLP MD')

        setup = plumed_setup(bias=bias, temp=temp, interval=interval, **kwargs)
        bias.write_cv_files()

        plumed_calc = PlumedCalculator(
            calc=mlp.ase_calculator,
            input=setup,
            timestep=dt_ase,
            atoms=ase_atoms,
            kT=temp * ase_units.kB,
            restart=restart,
        )

        if restart:
            plumed_calc.istep = n_previous_steps

        ase_atoms.calc = plumed_calc

    else:
        ase_atoms.calc = mlp.ase_calculator

    if 'constraints' in kwargs and kwargs['constraints'] is not None:
        constraints = deepcopy(kwargs['constraints'])
    else:
        constraints = []

    if bias is not None:
        constraints.append(bias)

    ase_atoms.set_constraint(constraints)


def _run_dynamics(
    ase_atoms: ase.atoms.Atoms,
    ase_traj: TrajectoryWriter,
    traj_name: str,
    interval: int,
    temp: float,
    dt: float,
    dt_ase: float,
    n_steps: int,
    energies: list,
    biased_energies: list,
    pressure: float | None = None,
    compress: float | None = None,
    friction: float = 0.02,
    rng: RandomState | None = None,
    dynamics_timeout: float = 0,
    **kwargs,
) -> bool:
    """Initialise dynamics object and run dynamics"""
    from ase.constraints import FixCom

    if pressure is not None and compress is not None and temp > 0:
        # Run NPT dynamics if pressure and compressibility are specified
        pressure_au = pressure * ase_units.bar
        compress_au = compress / ase_units.bar
        dyn = NPTBerendsen(
            ase_atoms,
            dt_ase,
            temperature_K=temp,
            pressure_au=pressure_au,
            compressibility_au=compress_au,
        )
        logger.info(
            f'Initialising NPT Berendsen dynamics at {pressure} bar and {temp} K'
        )
    elif temp > 0:  # Default Langevin NVT
        logger.info(f'Initialising NVT Langevin dynamics at {temp} K')
        ase_atoms.constraints.append(FixCom())
        dyn = Langevin(
            ase_atoms,
            dt_ase,
            temperature_K=temp,
            friction=friction,
            fixcm=False,
            rng=rng,
        )
    else:  # Otherwise NVE
        dyn = VelocityVerlet(ase_atoms, dt_ase)
        logger.info('Initialising NVE dynamics')

    def append_unbiased_energy():
        energies.append(ase_atoms.calc.get_potential_energy(ase_atoms))

    def append_biased_energy():
        biased_energies.append(ase_atoms.get_potential_energy())

    def save_trajectory():
        _save_trajectory(ase_traj, traj_name, **kwargs)

    dyn.attach(append_unbiased_energy, interval=interval)
    dyn.attach(append_biased_energy, interval=interval)
    dyn.attach(ase_traj.write, interval=interval)

    if any(key in kwargs for key in ['save_fs', 'save_ps', 'save_ns']):
        dyn.attach(save_trajectory, interval=_traj_saving_interval(dt, kwargs))

    logger.info(f'Running {n_steps:.0f} steps with a timestep of {dt} fs')
    # Run the dynamics but cease after a specified time limit, if one is set
    # NOTE: this is not a perfect solution, some kind of periodic divergence
    # check would be better
    _, finished_in_time = run_with_timeout(
        dyn.run, steps=n_steps, fn_timeout=dynamics_timeout
    )

    if isinstance(ase_atoms.calc, PlumedCalculator):
        # The calling process waits until PLUMED process has finished
        ase_atoms.calc.plumed.finalize()

    return finished_in_time


def _save_trajectory(
    ase_traj: TrajectoryWriter, traj_name: str, **kwargs
) -> None:
    """
    Save the trajectory with a unique name based on the current simulation
    time
    """

    # Prevents initial trajectory save at time == 0
    if len(ase_traj) == 1:
        return

    specified_key = None
    for key in ['save_ns', 'save_fs', 'save_ps']:
        if key in kwargs:
            specified_key = key
            break

    if specified_key is None:
        raise ValueError(
            'Could not determine time units for saving the trajectory'
        )

    traj_basename = traj_name[:-5]
    time_units = specified_key.split('_')[-1]
    saving_interval = kwargs[specified_key]

    time = saving_interval
    while os.path.exists(f'{traj_basename}_{time}{time_units}.traj'):
        time += saving_interval

    shutil.copyfile(
        src=traj_name, dst=f'{traj_basename}_{time}{time_units}.traj'
    )

    return


def _get_traj_name(restart_files: list[str] | None = None, **kwargs) -> str:
    """
    Return the name of the trajectory which is going to be created
    (or on to which the new frames will be appended in the case of restart)
    """

    if restart_files is None:
        if 'idx' in kwargs:
            traj_name = f'trajectory_{kwargs["idx"]}.traj'
        else:
            traj_name = 'trajectory.traj'

        return traj_name

    else:
        for filename in restart_files:
            if filename.endswith('.traj'):
                return filename

    raise ValueError('Could not determine trajectory file name')


def _convert_ase_traj(
    traj_name: str,
    bias: mlptrain.Bias | mlptrain.PlumedBias | None,
    **kwargs,
) -> mlptrain.Trajectory:
    """Convert an ASE trajectory into an mlptrain Trajectory"""

    ase_traj = ASETrajectory(traj_name, 'r')
    mlt_traj = Trajectory()

    # Iterate through each frame (set of atoms) in the trajectory
    for atoms in ase_traj:
        config = Configuration()
        config.atoms = [ade.Atom(label) for label in atoms.symbols]

        cell = atoms.cell[:]
        config.box = Box([cell[0][0], cell[1][1], cell[2][2]])

        # Set the atom_pair_list of every atom in the configuration
        for i, position in enumerate(atoms.get_positions()):
            config.atoms[i].coord = position  # ty: ignore[not-subscriptable]

        mlt_traj.append(config)

    if isinstance(bias, PlumedBias) and not bias.from_file:
        _attach_plumed_coordinates(mlt_traj, bias, **kwargs)

    return mlt_traj


def _attach_plumed_coordinates(
    mlt_traj: mlptrain.Trajectory, bias: mlptrain.PlumedBias, **kwargs
) -> None:
    """
    Attach PLUMED collective variable values to configurations in the
    trajectory if all colvar files have been printed
    """

    colvar_filenames = [get_colvar_filename(cv, **kwargs) for cv in bias.cvs]

    if all(os.path.exists(fname) for fname in colvar_filenames):
        for config in mlt_traj:
            config.plumed_coordinates = np.zeros(bias.n_cvs)

        for i, cv in enumerate(bias.cvs):
            colvar_fname = colvar_filenames[i]
            cv_values = np.loadtxt(colvar_fname, usecols=1)

            for j, config in enumerate(mlt_traj):
                config.plumed_coordinates[i] = cv_values[j]


def _set_momenta_and_geometry(
    ase_atoms: ase.atoms.Atoms,
    temp: float,
    bbond_energy: dict | None,
    fbond_energy: dict | None,
    restart: bool,
    traj_name: str,
    rng: RandomState,
) -> None:
    """Set the initial momenta and geometry of the starting configuration"""

    if not restart:
        if temp > 0:
            logger.info(f'Initialising initial velocities for {temp} K')

            MaxwellBoltzmannDistribution(
                ase_atoms, temperature_K=temp, rng=rng
            )
        else:
            # Set the momenta to zero
            ase_atoms.arrays['momenta'] = np.zeros((len(ase_atoms), 3))

        def add_momenta(idx, vector, energy):
            masses = ase_atoms.get_masses()
            ase_atoms.arrays['momenta'][idx] = (
                np.sqrt(masses[idx] * energy) * vector
            )

        coords = ase_atoms.positions
        if bbond_energy is not None:
            logger.info('Adding breaking bond momenta')

            for atom_idxs, energy in bbond_energy.items():
                i, j = atom_idxs
                logger.info(f'Adding {energy} eV to break bond: {i}-{j}')

                #    vec
                #   <---   i--j         where i and j are two atoms
                #
                vec = coords[i] - coords[j]
                vec /= np.linalg.norm(vec)  # normalise

                add_momenta(idx=i, vector=vec, energy=energy)
                add_momenta(idx=j, vector=-vec, energy=energy)

        if fbond_energy is not None:
            for atom_idxs, energy in fbond_energy.items():
                i, j = atom_idxs
                logger.info(f'Adding {energy} eV to form bond: {i}-{j}')

                #    vec
                #   --->   i--j         where i and j are two atoms
                #
                vec = coords[j] - coords[i]
                vec /= np.linalg.norm(vec)  # normalise

                add_momenta(idx=i, vector=vec, energy=energy)
                add_momenta(idx=j, vector=-vec, energy=energy)

    else:
        logger.info(
            'Initialising starting geometry and momenta from the '
            'last configuration'
        )

        last_configuration = ase.io.read(traj_name)

        # Make sure we've only read a single structure, not multiple of them!
        assert isinstance(last_configuration, ase.Atoms), (
            'more than one configuration in file {traj_name}!'
        )

        ase_atoms.set_positions(last_configuration.get_positions())
        ase_atoms.set_momenta(last_configuration.get_momenta())


def _initialise_traj(
    ase_atoms: ase.atoms.Atoms,
    restart: bool,
    traj_name: str,
    remove_last: bool = True,
) -> TrajectoryWriter:
    """Initialise ASE trajectory object"""

    if not restart:
        traj = ASETrajectory(traj_name, 'w', ase_atoms)

    else:
        previous_traj = ASETrajectory(traj_name, 'r', ase_atoms)

        if remove_last:
            # Remove the last frame to avoid duplicate frames
            previous_atoms = previous_traj[:-1]
        else:
            previous_atoms = previous_traj

        os.remove(traj_name)

        traj = ASETrajectory(traj_name, 'w', ase_atoms)
        for atoms in previous_atoms:
            traj.write(atoms)

    return traj


def _n_simulation_steps(dt: float, kwargs: dict) -> int:
    """
    Calculate the number of simulation steps from a set of keyword
    arguments e.g. kwargs = {'fs': 100}

    ---------------------------------------------------------------------------
    Arguments:
        dt: Timestep in fs

    Returns:
        (int): Number of simulation steps to perform
    """
    if dt < 0.09 or dt > 5:
        logger.warning('Unexpectedly small or large timestep - is it in fs?')

    if 'ps' in kwargs:
        time_fs = 1e3 * kwargs['ps']

    elif 'fs' in kwargs:
        time_fs = kwargs['fs']

    elif 'ns' in kwargs:
        time_fs = 1e6 * kwargs['ns']

    else:
        raise ValueError('Simulation time not found')

    n_steps = max(int(time_fs / dt), 1)  # Run at least one step

    return n_steps


def _traj_saving_interval(dt: float, kwargs: dict) -> int:
    """Calculate the interval at which a trajectory is saved"""

    if 'save_ps' in kwargs:
        time_fs = 1e3 * kwargs['save_ps']

    elif 'save_fs' in kwargs:
        time_fs = kwargs['save_fs']

    elif 'save_ns' in kwargs:
        time_fs = 1e6 * kwargs['save_ns']

    else:
        raise ValueError('Saving time not found')

    saving_interval = max(int(time_fs / dt), 1)

    return saving_interval


def _remove_colvar_duplicate_frames(
    bias: mlptrain.PlumedBias, **kwargs
) -> None:
    """
    Remove duplicate frames from generated colvar files when using PLUMED
    bias
    """

    colvar_filenames = [get_colvar_filename(cv, **kwargs) for cv in bias.cvs]

    for filename in colvar_filenames:
        with open(filename, 'r') as f:
            lines = f.readlines()

        duplicate_index = None
        for i, line in enumerate(lines):
            if line.startswith('#!') and i != 0:
                # First frame before redundant header is a duplicate
                duplicate_index = i - 1
                break

        if duplicate_index is None:
            raise TypeError(f'Duplicate frame in {filename} was not found')

        lines.pop(duplicate_index)

        with open(filename, 'w') as f:
            for line in lines:
                f.write(line)
