import json
import os
import subprocess
import sys
from pathlib import Path
from queue import Queue
from types import SimpleNamespace

import numpy as np
import pytest
from autode.atoms import Atom

from mlptrain.box import Box
from mlptrain.config import Config
from mlptrain.configurations import Configuration, ConfigurationSet, Trajectory
from mlptrain.sampling.md import DynamicsTimeout
from mlptrain.training import active
from mlptrain.training.selection import AbsDiffE, SelectionMethod
from mlptrain.utils import work_in_tmp_dir

from .conftest import TestPotential


def _config(x: float, energy: float | None = -1.0) -> Configuration:
    """Build a small, serialisable configuration for active-learning tests."""
    config = Configuration(atoms=[Atom('H', x, 0.0, 0.0)])
    config.energy.true = energy
    return config


# --------------------------------------------------------------------------
# Fake process plumbing
# --------------------------------------------------------------------------


class _FakeProcess:
    """Synchronous stand-in for multiprocessing.Process.

    Keeps the unit tests deterministic while still exercising the parent
    polling loop's expected process API: ``start()``, ``is_alive()``,
    ``join()``, ``terminate()``, ``kill()``, ``pid``, and ``exitcode``.

    ``hang=True`` starts a worker that never finishes, and ``stubborn=True``
    additionally makes it ignore ``terminate()`` so the SIGKILL escalation
    path is reached. The real spawn path is covered separately by
    ``test_add_active_configs_spawn_integration``.
    """

    _next_pid = 1000

    def __init__(self, target, args, hang=False, stubborn=False):
        self._target = target
        self._args = args
        self._hang = hang
        self._stubborn = stubborn
        self.pid = _FakeProcess._next_pid
        self.exitcode = None
        self.calls = []
        self._alive = False
        _FakeProcess._next_pid += 1

    def start(self):
        self._alive = True

        if self._hang:
            return

        try:
            self._target(*self._args)
        finally:
            self.exitcode = 0
            self._alive = False

    def is_alive(self):
        return self._alive

    def join(self, timeout=None):
        return None

    def terminate(self):
        self.calls.append('terminate')

        if self._stubborn:
            return

        self.exitcode = -15
        self._alive = False

    def kill(self):
        self.calls.append('kill')
        self.exitcode = -9
        self._alive = False


class _FakeContext:
    """Small replacement for ``mp.get_context('spawn')`` in unit tests."""

    def __init__(self, hang=False, stubborn=False):
        self.hang = hang
        self.stubborn = stubborn
        self.processes = []

    def Queue(self):
        return Queue()

    def Process(self, target, args):
        process = _FakeProcess(
            target=target, args=args, hang=self.hang, stubborn=self.stubborn
        )
        self.processes.append(process)
        return process


class _FakeClock:
    """Stand-in for the ``time`` module with a fast-forwarding clock.

    Used to reach the poll loop's hard duration cap without waiting hours.
    """

    def __init__(self, step):
        self._t = 0.0
        self._step = step

    def monotonic(self):
        self._t += self._step
        return self._t

    def sleep(self, _):
        return None


def _install_fake_context(monkeypatch, hang=False, stubborn=False):
    ctx = _FakeContext(hang=hang, stubborn=stubborn)
    monkeypatch.setattr(active.mp, 'get_context', lambda method: ctx)
    return ctx


def _run_add_active_configs(mlp, n_configs, **kwargs):
    kwargs.setdefault('method_name', 'mock')
    kwargs.setdefault('iteration', 0)
    kwargs.setdefault('inherit_metad_bias', False)
    kwargs.setdefault('bias_start_iter', 0)
    kwargs.setdefault('max_time', 1.0)

    return active._add_active_configs(
        mlp,
        init_config=_config(99.0),
        selection_method=AbsDiffE(),
        n_configs=n_configs,
        **kwargs,
    )


# --------------------------------------------------------------------------
# _gen_active_config_worker
# --------------------------------------------------------------------------


def test_worker_puts_result_on_queue(monkeypatch):
    """A successful worker reports (idx, 'ok', config, None)."""

    returned = _config(1.0)
    monkeypatch.setattr(
        active, '_gen_active_config', lambda *args, **kwargs: returned
    )

    result_queue = Queue()
    active._gen_active_config_worker(
        result_queue,
        3,
        _config(0.0),
        mlp=None,  # ty: ignore[invalid-argument-type]
        selector=AbsDiffE(),
        n_cores=1,
        kwargs={'max_time': 1.0, 'method_name': 'mock'},
    )

    idx, status, config, err = result_queue.get_nowait()
    assert (idx, status, err) == (3, 'ok', None)
    assert config == returned


def test_worker_reports_exceptions_instead_of_raising(monkeypatch):
    """An exception inside the worker must not escape the entrypoint.

    The parent has no traceback across the process boundary, so the worker
    serialises the error onto the queue and exits cleanly instead.
    """

    def _boom(*args, **kwargs):
        raise RuntimeError('selection blew up')

    monkeypatch.setattr(active, '_gen_active_config', _boom)

    result_queue = Queue()
    active._gen_active_config_worker(
        result_queue,
        0,
        _config(0.0),
        mlp=None,  # ty: ignore[invalid-argument-type]
        selector=AbsDiffE(),
        n_cores=1,
        kwargs={'max_time': 1.0, 'method_name': 'mock'},
    )

    idx, status, config, err = result_queue.get_nowait()
    assert (idx, status, config) == (0, 'error', None)
    assert 'selection blew up' in err


# --------------------------------------------------------------------------
# _add_active_configs parent poll loop
# --------------------------------------------------------------------------


@work_in_tmp_dir()
def test_add_active_configs_collects_all_results(
    mlp_caplog, monkeypatch, test_potential
):
    """Happy path: every worker returns a configuration and all are kept."""

    results = {idx: _config(float(idx)) for idx in range(3)}
    monkeypatch.setattr(
        active,
        '_gen_active_config',
        lambda *args, **kwargs: results[kwargs['idx']],
    )
    _install_fake_context(monkeypatch)
    monkeypatch.setattr(Config, 'n_cores', 3)
    monkeypatch.setattr(Config, 'process_timeout', 30)

    mlp = test_potential()

    _run_add_active_configs(mlp, n_configs=3)

    assert mlp.n_train == 3
    assert (
        'Computing mock reference for 3 new configurations'
        in mlp_caplog.messages
    )
    assert os.path.exists('datasets/dataset_after_iter_0.npz')


@work_in_tmp_dir()
def test_add_active_configs_none_is_not_a_failure(
    mlp_caplog, monkeypatch, test_potential
):
    """A worker returning None selected nothing; that is not a failure."""

    results = {0: _config(0.0), 1: None, 2: _config(2.0)}
    monkeypatch.setattr(
        active,
        '_gen_active_config',
        lambda *args, **kwargs: results[kwargs['idx']],
    )
    _install_fake_context(monkeypatch)
    monkeypatch.setattr(Config, 'n_cores', 3)
    monkeypatch.setattr(Config, 'process_timeout', 30)

    mlp = test_potential()

    _run_add_active_configs(mlp, n_configs=3)

    assert mlp.n_train == 2
    assert not any('failed' in message for message in mlp_caplog.messages)
    assert (
        'Computing mock reference for 2 new configurations'
        in mlp_caplog.messages
    )


@work_in_tmp_dir()
def test_add_active_configs_all_none_does_not_raise(
    mlp_caplog, monkeypatch, test_potential
):
    """No worker selecting a configuration is valid: AL carries on."""

    monkeypatch.setattr(
        active, '_gen_active_config', lambda *args, **kwargs: None
    )
    _install_fake_context(monkeypatch)
    monkeypatch.setattr(Config, 'n_cores', 2)
    monkeypatch.setattr(Config, 'process_timeout', 30)

    mlp = test_potential()

    _run_add_active_configs(mlp, n_configs=2)

    assert mlp.n_train == 0
    assert not any('failed' in message for message in mlp_caplog.messages)


@work_in_tmp_dir()
def test_add_active_configs_survives_worker_exception(
    mlp_caplog, monkeypatch, test_potential
):
    """An exception drained off the queue is logged, not re-raised."""

    def _gen(*args, **kwargs):
        if kwargs['idx'] == 0:
            raise ValueError('bad frame')

        return _config(float(kwargs['idx']))

    monkeypatch.setattr(active, '_gen_active_config', _gen)
    _install_fake_context(monkeypatch)
    monkeypatch.setattr(Config, 'n_cores', 2)
    monkeypatch.setattr(Config, 'process_timeout', 30)

    mlp = test_potential()

    _run_add_active_configs(mlp, n_configs=2)

    assert mlp.n_train == 1
    assert any('bad frame' in message for message in mlp_caplog.messages)
    assert (
        '1/2 active learning workers failed or timed out'
        in mlp_caplog.messages
    )


@work_in_tmp_dir()
def test_add_active_configs_kills_timed_out_worker(
    mlp_caplog, monkeypatch, test_potential
):
    """A wedged worker is SIGTERMed, then SIGKILLed if it ignores SIGTERM."""

    monkeypatch.setattr(
        active, '_gen_active_config', lambda *args, **kwargs: _config(0.0)
    )
    ctx = _install_fake_context(monkeypatch, hang=True, stubborn=True)
    monkeypatch.setattr(Config, 'n_cores', 1)
    monkeypatch.setattr(Config, 'process_timeout', 0.3)

    mlp = test_potential()

    with pytest.raises(
        RuntimeError, match='All active learning workers failed or timed out'
    ):
        _run_add_active_configs(mlp, n_configs=1)

    assert ctx.processes[0].calls == ['terminate', 'kill']
    assert mlp.n_train == 0
    assert any(
        'Timeout error when trying to generate an active configuration idx=0'
        in message
        for message in mlp_caplog.messages
    )


@work_in_tmp_dir()
def test_add_active_configs_hard_caps_poll_loop(
    mlp_caplog, monkeypatch, test_potential
):
    """The poll loop force-kills workers even when process_timeout is None."""

    monkeypatch.setattr(
        active, '_gen_active_config', lambda *args, **kwargs: _config(0.0)
    )
    ctx = _install_fake_context(monkeypatch, hang=True)
    monkeypatch.setattr(active, 'time', _FakeClock(step=1000.0))
    monkeypatch.setattr(Config, 'n_cores', 1)
    monkeypatch.setattr(Config, 'process_timeout', None)

    mlp = test_potential()

    with pytest.raises(
        RuntimeError, match='All active learning workers failed or timed out'
    ):
        _run_add_active_configs(mlp, n_configs=1)

    assert ctx.processes[0].calls == ['kill']
    assert mlp.n_train == 0
    assert any(
        'Worker poll loop exceeded max duration' in message
        for message in mlp_caplog.messages
    )


@work_in_tmp_dir()
def test_add_active_configs_skips_missing_trajectory(
    mlp_caplog, monkeypatch, test_potential
):
    """keep_al_trajs must not raise when a timed-out worker wrote no .traj."""

    monkeypatch.setattr(
        active, '_gen_active_config', lambda *args, **kwargs: _config(0.0)
    )
    _install_fake_context(monkeypatch)
    monkeypatch.setattr(Config, 'n_cores', 1)
    monkeypatch.setattr(Config, 'process_timeout', 30)

    mlp = test_potential()

    _run_add_active_configs(mlp, n_configs=1, keep_al_trajs=True)

    assert (
        'Trajectory file not found for idx=0; skipping save'
        in mlp_caplog.messages
    )


# --------------------------------------------------------------------------
# train() handling of al_starting_configs
# --------------------------------------------------------------------------


def _config_set(*xs: float, energy: float = -1.0) -> ConfigurationSet:
    configs = ConfigurationSet()
    for x in xs:
        configs.append(_config(x, energy=energy))
    return configs


def _x_positions(configs) -> list[float]:
    return [float(config.atoms[0].coord[0]) for config in configs]


@pytest.fixture
def train_mlp(monkeypatch, test_potential):
    """TestPotential with training and atomic energies stubbed out."""
    mlp = test_potential()
    monkeypatch.setattr(mlp, 'train', lambda *args, **kwargs: None)
    monkeypatch.setattr(
        mlp, 'set_atomic_energies', lambda *args, **kwargs: None
    )
    return mlp


@pytest.fixture
def add_active_configs_spy(monkeypatch):
    """Replace _add_active_configs, recording the starting configuration(s)
    passed for each iteration. Optionally appends a low-energy configuration
    to the training data so that, without fix_init_config, the next iteration
    would start from it instead."""

    calls = []

    def _spy(mlp, init_config, selection_method, n_configs, **kwargs):
        calls.append(
            {
                'init_config': init_config,
                'n_configs': n_configs,
                'iteration': kwargs['iteration'],
            }
        )
        mlp.training_data.append(_config(50.0 + len(calls), energy=-100.0))

    monkeypatch.setattr(active, '_add_active_configs', _spy)
    return calls


def _run_train(mlp, **kwargs):
    kwargs.setdefault('method_name', 'mock')
    kwargs.setdefault('max_active_iters', 1)
    kwargs.setdefault('n_configs_iter', 2)
    return active.train(mlp, **kwargs)


@work_in_tmp_dir()
def test_train_al_starting_configs_wrong_length_raises(
    train_mlp, add_active_configs_spy
):
    with pytest.raises(ValueError, match='must equal n_configs_iter'):
        _run_train(
            train_mlp,
            n_configs_iter=3,
            al_starting_configs=_config_set(0.0, 1.0),
        )

    assert add_active_configs_spy == []
    assert train_mlp.n_train == 0


@work_in_tmp_dir()
def test_train_al_starting_configs_incompatible_with_restart(
    train_mlp, add_active_configs_spy
):
    with pytest.raises(
        NotImplementedError, match='not compatible with restart'
    ):
        _run_train(
            train_mlp,
            restart_iter=0,
            al_starting_configs=_config_set(0.0, 1.0),
        )

    assert add_active_configs_spy == []


@work_in_tmp_dir()
def test_train_al_starting_configs_used_as_training_set(
    mlp_caplog, train_mlp, add_active_configs_spy
):
    """Without init_configs, al_starting_configs seed the training data
    and are passed as-is as the per-worker starting configurations."""

    al_starting_configs = _config_set(0.0, 1.0)

    _run_train(train_mlp, al_starting_configs=al_starting_configs)

    assert (
        'Setting initial training set from `al_starting_configs`'
        in mlp_caplog.messages
    )
    # 2 starting configs + 1 appended by the spy
    assert _x_positions(train_mlp.training_data)[:2] == [0.0, 1.0]
    assert train_mlp.n_train == 3

    assert len(add_active_configs_spy) == 1
    init_config = add_active_configs_spy[0]['init_config']
    assert isinstance(init_config, ConfigurationSet)
    assert _x_positions(init_config) == [0.0, 1.0]
    assert add_active_configs_spy[0]['n_configs'] == 2


@work_in_tmp_dir()
def test_train_al_starting_configs_merged_with_init_configs(
    train_mlp, add_active_configs_spy
):
    """With init_configs, al_starting_configs are appended to the training
    set, but AL starts from al_starting_configs, not init_configs[0]."""

    _run_train(
        train_mlp,
        init_configs=_config_set(10.0, 11.0, 12.0),
        al_starting_configs=_config_set(0.0, 1.0),
    )

    assert _x_positions(train_mlp.training_data)[:5] == [
        10.0,
        11.0,
        12.0,
        0.0,
        1.0,
    ]

    init_config = add_active_configs_spy[0]['init_config']
    assert isinstance(init_config, ConfigurationSet)
    assert _x_positions(init_config) == [0.0, 1.0]


@work_in_tmp_dir()
def test_train_al_starting_configs_enforces_fix_init_config(
    mlp_caplog, train_mlp, add_active_configs_spy
):
    """fix_init_config is switched on, so every iteration restarts from
    al_starting_configs even when a lower energy configuration was added."""

    _run_train(
        train_mlp,
        max_active_iters=2,
        fix_init_config=False,
        al_starting_configs=_config_set(0.0, 1.0),
    )

    assert any(
        '`fix_init_config` must be set to True' in message
        for message in mlp_caplog.messages
    )
    assert [call['iteration'] for call in add_active_configs_spy] == [0, 1]
    for call in add_active_configs_spy:
        assert _x_positions(call['init_config']) == [0.0, 1.0]


@work_in_tmp_dir()
def test_train_without_al_starting_configs_starts_from_first_init_config(
    train_mlp, add_active_configs_spy
):
    """By default, a single Configuration is used as the starting point."""

    _run_train(
        train_mlp,
        fix_init_config=True,
        init_configs=_config_set(10.0, 11.0, 12.0),
    )

    init_config = add_active_configs_spy[0]['init_config']
    assert isinstance(init_config, Configuration)
    assert _x_positions([init_config]) == [10.0]


@work_in_tmp_dir()
def test_train_al_starting_configs_computes_missing_reference(
    monkeypatch, train_mlp, add_active_configs_spy
):
    """Starting configs without true energies are evaluated with the
    reference method before being added to the training set."""

    al_starting_configs = _config_set(0.0, 1.0)
    for config in al_starting_configs:
        config.energy.true = None

    single_point_calls = []

    def _single_point(self, method, **kwargs):
        single_point_calls.append(method)
        for config in self:
            config.energy.true = -2.0

    monkeypatch.setattr(ConfigurationSet, 'single_point', _single_point)

    _run_train(train_mlp, al_starting_configs=al_starting_configs)

    assert single_point_calls == ['mock']
    assert all(
        config.energy.true is not None for config in train_mlp.training_data
    )


@work_in_tmp_dir()
def test_train_al_starting_configs_each_worker_gets_own_config(
    monkeypatch, train_mlp
):
    """End-to-end through _add_active_configs: worker idx starts its MD
    from al_starting_configs[idx]."""

    started_from = {}

    def _gen(config, *args, **kwargs):
        started_from[kwargs['idx']] = float(config.atoms[0].coord[0])
        return _config(100.0 + kwargs['idx'])

    monkeypatch.setattr(active, '_gen_active_config', _gen)
    _install_fake_context(monkeypatch)
    monkeypatch.setattr(Config, 'n_cores', 2)
    monkeypatch.setattr(Config, 'process_timeout', 30)

    _run_train(train_mlp, al_starting_configs=_config_set(0.0, 1.0))

    assert started_from == {0: 0.0, 1: 1.0}
    assert train_mlp.n_train == 4


# --------------------------------------------------------------------------
# HILLS validation and bias inheritance
# --------------------------------------------------------------------------


HILLS_HEADER = [
    '#! FIELDS time cv1 sigma_cv1 height biasf\n',
    '#! SET multivariate false\n',
    '#! SET kerneltype stretched-gaussian\n',
]


def _write_hills(fname, data_lines):
    """Write a minimal PLUMED-style HILLS file (height is column index 3)."""
    with open(fname, 'w') as hills_file:
        hills_file.writelines(HILLS_HEADER)
        hills_file.writelines(f'{line}\n' for line in data_lines)


@pytest.mark.parametrize(
    'fields, expected',
    [
        (['1.0', '0.5', '0.05', '0.2', '3'], True),
        (['1.0', '-0.5', '5e-2', '2E-1', '3'], True),
        (['1.0', '0.5', '0.05', 'nan', '3'], False),
        (['1.0', '0.5', '0.05', 'inf', '3'], False),
        (['1.0', '0.5', '0.05', '-inf', '3'], False),
        (['1.0', '0.5', '0.05', 'height', '3'], False),
        ([], True),
    ],
)
def test_is_valid_hills_line(fields, expected):
    assert active._is_valid_hills_line(fields) is expected


def test_is_valid_hills_line_checks_column_count():
    fields = ['1.0', '0.5', '0.05', '0.2', '3']

    assert active._is_valid_hills_line(fields, expected_ncols=5) is True
    assert active._is_valid_hills_line(fields, expected_ncols=4) is False


@work_in_tmp_dir()
def test_generate_inheritable_metad_bias_skips_missing_and_empty(
    mlp_caplog, monkeypatch
):
    """Missing or header-only HILLS files are dropped, the rest still used.

    Before this branch a single missing file silently disabled bias
    inheritance for the whole iteration.
    """

    calls = {}

    def _spy(n_configs, hills_files, iteration, bias_start_iter):
        calls['n_configs'] = n_configs
        calls['hills_files'] = hills_files

    monkeypatch.setattr(active, '_generate_inheritable_metad_bias_hills', _spy)

    # idx 0 has data, idx 1 is header-only, idx 2 was never written
    _write_hills('HILLS_1_0.dat', ['   1.0   0.5   0.05   0.2   3'])
    _write_hills('HILLS_1_1.dat', [])

    active._generate_inheritable_metad_bias(
        n_configs=3, kwargs={'iteration': 1, 'bias_start_iter': 0}
    )

    assert calls == {'n_configs': 1, 'hills_files': ['HILLS_1_0.dat']}
    assert any(
        'Missing HILLS files detected' in message
        and 'HILLS_1_2.dat' in message
        for message in mlp_caplog.messages
    )
    assert any(
        'Empty HILLS files detected' in message and 'HILLS_1_1.dat' in message
        for message in mlp_caplog.messages
    )


@work_in_tmp_dir()
def test_generate_inheritable_metad_bias_gives_up_when_all_empty(
    mlp_caplog, monkeypatch
):
    """With no usable HILLS data the delegate is not called at all."""

    def _should_not_run(*args, **kwargs):
        raise AssertionError('should not generate bias from empty HILLS')

    monkeypatch.setattr(
        active, '_generate_inheritable_metad_bias_hills', _should_not_run
    )

    _write_hills('HILLS_1_0.dat', [])

    active._generate_inheritable_metad_bias(
        n_configs=1, kwargs={'iteration': 1, 'bias_start_iter': 0}
    )

    assert (
        'No non-empty HILLS files were found for generating '
        'inheritable metadynamics bias' in mlp_caplog.messages
    )


@work_in_tmp_dir()
def test_generate_inheritable_metad_bias_hills_filters_bad_lines(mlp_caplog):
    """Truncated and NaN gaussians are dropped; heights are averaged."""

    _write_hills(
        'HILLS_1_0.dat',
        [
            '   1.0   0.5   0.05   0.2   3',
            '   2.0   0.6   0.05   0.2   3',
            # PLUMED sometimes fails to flush the final line
            '   3.0   0.7',
        ],
    )
    _write_hills(
        'HILLS_1_1.dat',
        [
            '   1.0   0.8   0.05   0.2   3',
            # A diverged trajectory poisons the height with NaN
            '   2.0   0.9   0.05   nan   3',
            '   3.0   1.0   0.05   0.2   3',
        ],
    )

    active._generate_inheritable_metad_bias_hills(
        n_configs=2,
        hills_files=['HILLS_1_0.dat', 'HILLS_1_1.dat'],
        iteration=1,
        bias_start_iter=1,
    )

    with open('HILLS_1.dat', 'r') as f:
        lines = [line for line in f if not line.startswith('#!')]

    # 2 valid from file 0 (truncated line popped) + 2 from file 1 (NaN skipped)
    assert len(lines) == 4

    heights = [float(line.split()[3]) for line in lines]
    assert heights == pytest.approx([0.1, 0.1, 0.1, 0.1])

    assert any(
        'Truncated last line detected in HILLS_1_0.dat' in message
        for message in mlp_caplog.messages
    )
    assert any(
        'Skipped 1 invalid/NaN line(s) in HILLS_1_1.dat' in message
        for message in mlp_caplog.messages
    )

    assert not os.path.exists('HILLS_1_0.dat')
    assert os.path.exists('accumulated_bias/bias_after_iter_1.dat')


# --------------------------------------------------------------------------
# plumed sum_hills failure handling
# --------------------------------------------------------------------------


def _stub_bias():
    """Minimal duck-typed PlumedBias for _generate_grid_from_hills."""
    cv = SimpleNamespace(name='cv1')

    return SimpleNamespace(
        cvs=[cv], metad_cvs=[cv], width=[0.05], n_metad_cvs=1
    )


def _stub_configurations():
    return SimpleNamespace(plumed_coordinates=np.array([[0.5], [1.5]]))


class _StubPopen:
    """Stand-in for subprocess.Popen that fakes a `plumed sum_hills` run."""

    def __init__(self, returncode, grid_content=None):
        self.returncode = returncode
        self.grid_content = grid_content

    def __call__(self, args):
        if self.grid_content is not None:
            outfile = args[args.index('--outfile') + 1]
            with open(outfile, 'w') as f:
                f.write(self.grid_content)

        return SimpleNamespace(wait=lambda: self.returncode)


@work_in_tmp_dir()
@pytest.mark.parametrize(
    'returncode, grid_content, expected',
    [
        # plumed crashed on corrupt HILLS data
        (1, None, False),
        # plumed exited cleanly but wrote nothing usable
        (0, None, False),
        (0, '', False),
        (0, '0.5 -1.0\n1.5 -2.0\n', True),
    ],
)
def test_generate_grid_from_hills_return_value(
    monkeypatch, returncode, grid_content, expected
):
    monkeypatch.setattr(active, 'Popen', _StubPopen(returncode, grid_content))

    result = active._generate_grid_from_hills(
        configurations=_stub_configurations(), iteration=1, bias=_stub_bias()
    )

    assert result is expected


@work_in_tmp_dir()
def test_attach_inherited_bias_falls_back_to_zero(mlp_caplog, monkeypatch):
    """A failed grid generation degrades to zero bias, it does not raise.

    Previously ``np.loadtxt`` was called unconditionally and blew up on the
    missing/empty grid file, taking the whole AL iteration with it.
    """

    monkeypatch.setattr(
        active, '_generate_grid_from_hills', lambda **kwargs: False
    )

    with open('HILLS_0.dat', 'w') as f:
        f.write('#! FIELDS time cv1 sigma_cv1 height biasf\n')

    configurations = ConfigurationSet()
    for x in (0.0, 1.0):
        configurations.append(_config(x, energy=-1.0 - x))

    active._attach_inherited_bias_energies(
        configurations=configurations,
        iteration=1,
        bias_start_iter=0,
        bias=_stub_bias(),
    )

    assert all(config.energy.inherited_bias == 0 for config in configurations)
    assert any(
        'Falling back to zero inherited bias' in message
        for message in mlp_caplog.messages
    )


# --------------------------------------------------------------------------
# Real multiprocessing
# --------------------------------------------------------------------------


@pytest.mark.integration
def test_add_active_configs_spawn_integration(tmp_path):
    """Exercise _add_active_configs with real multiprocessing spawn.

    Unit tests can fake most behavior, but they cannot catch spawn-specific
    issues such as pickling the process target, queue communication across
    processes, or child-process imports. The driver lives in
    tests/integration_scripts/spawn_active.py so that ruff and ty analyse it
    like any other module; it patches the worker target to a cheap top-level
    function and lets the production _add_active_configs create real workers.
    """

    here = Path(__file__).resolve().parent
    script = here / 'integration_scripts' / 'spawn_active.py'
    assert script.exists(), script

    repo_root = here.parent
    env = os.environ.copy()

    # The subprocess runs from tmp_path so its generated datasets do not touch
    # the repository. Add the repo to PYTHONPATH so it imports the checkout
    # under test rather than requiring an installed wheel.
    env['PYTHONPATH'] = (
        f'{repo_root}{os.pathsep}{env["PYTHONPATH"]}'
        if env.get('PYTHONPATH')
        else str(repo_root)
    )

    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )

    assert result.returncode == 0, result.stderr

    # The subprocess prints a small JSON summary once the real parent process
    # has drained both child results and saved the per-iteration dataset.
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload == {
        'n_train': 2,
        'dataset_path': 'datasets/dataset_after_iter_0.npz',
    }
    assert (tmp_path / payload['dataset_path']).exists()


def test_gen_active_config_propagates_dynamics_timeout(
    monkeypatch, test_potential
):
    """A DynamicsTimeout is a failure, not a 'nothing selected' None."""

    def _timeout(*args, **kwargs):
        raise DynamicsTimeout('MD exceeded dynamics_timeout')

    monkeypatch.setattr(active, 'run_mlp_md', _timeout)

    with pytest.raises(DynamicsTimeout):
        active._gen_active_config(
            _config(0.0),
            mlp=test_potential('1D'),
            selector=AbsDiffE(),
            n_cores=1,
            max_time=100,
            method_name='orca',
            keep_output_files=False,
            inherit_metad_bias=False,
            iteration=0,
            bias_start_iter=0,
            md_program='ase',
        )


# --------------------------------------------------------------------------
# _gen_active_config: selection, backtracking and recursion
# --------------------------------------------------------------------------


class _ScriptedSelector(SelectionMethod):
    """Selector whose verdicts are read off a script, one per evaluation.

    Each answer is 'select', 'too_large' or 'no'. Records every frame it was
    asked about so tests can check which frames were (back)tracked through.
    """

    def __init__(self, *answers, check=False, n_backtrack=4):
        super().__init__()
        self._answers = list(answers)
        self._state = None
        self._check = check
        self._n_backtrack = n_backtrack
        self.seen = []
        self.calls = []

    def __call__(self, configuration, mlp, **kwargs):
        self.seen.append(float(configuration.atoms[0].coord[0]))
        self.calls.append({'mlp': mlp, **kwargs})
        self._state = self._answers.pop(0)

    @property
    def select(self):
        return self._state == 'select'

    @property
    def too_large(self):
        return self._state == 'too_large'

    @property
    def n_backtrack(self):
        return self._n_backtrack

    @property
    def check(self):
        return self._check


def _fake_md(monkeypatch, n_frames=4, energy=-1.0, target='run_mlp_md'):
    """Replace MD with a trajectory of frames at x = 0, 1, ..., n_frames-1.

    Returns a list that records (config, kwargs) for every MD call.
    """
    calls = []

    def _md(config, mlp, **kwargs):
        calls.append((config, {'mlp': mlp, **kwargs}))
        traj = Trajectory()
        for i in range(n_frames):
            frame = _config(float(i), energy=energy)
            frame.energy.true = energy
            frame.time = float(i)
            traj.append(frame)
        return traj

    monkeypatch.setattr(active, target, _md)
    return calls


def _gen(selector, **kwargs):
    kwargs.setdefault('mlp', None)
    kwargs.setdefault('n_cores', 1)
    kwargs.setdefault('max_time', 100.0)
    kwargs.setdefault('method_name', 'mock')
    kwargs.setdefault('keep_output_files', False)
    kwargs.setdefault('inherit_metad_bias', False)
    kwargs.setdefault('iteration', 0)
    kwargs.setdefault('bias_start_iter', 0)
    kwargs.setdefault('md_program', 'ase')
    kwargs.setdefault('idx', 0)
    return active._gen_active_config(
        kwargs.pop('config', _config(-1.0)), selector=selector, **kwargs
    )


def _x(config):
    return float(config.atoms[0].coord[0])


def test_gen_active_config_selects_final_frame(monkeypatch):
    calls = _fake_md(monkeypatch)
    selector = _ScriptedSelector('select')

    frame = _gen(selector)

    assert _x(frame) == 3.0
    assert selector.seen == [3.0]
    assert len(calls) == 1
    assert calls[0][1]['fs'] == 2


@pytest.mark.parametrize(
    'md_program, target',
    [('ase', 'run_mlp_md'), ('OpenMM', 'run_mlp_md_openmm')],
)
@pytest.mark.parametrize('extra_time, fs', [(0.0, 2.0), (38.0, 40.0)])
def test_gen_active_config_md_and_selector_arguments(
    monkeypatch, test_potential, md_program, target, extra_time, fs
):
    """Pin exactly what is passed to MD and to the selector."""
    calls = _fake_md(monkeypatch, target=target)
    monkeypatch.setattr(active.mlptrain.potentials, 'MACE', TestPotential)
    monkeypatch.setattr(Config, 'dynamics_timeout', 123.0)
    mlp = test_potential()
    start = _config(-1.0)
    selector = _ScriptedSelector('select')

    frame = _gen(
        selector,
        config=start,
        mlp=mlp,
        md_program=md_program,
        method_name='orca',
        n_cores=3,
        keep_output_files=True,
        idx=2,
        temp=300.0,
        init_active_temp=100.0,
        curr_time=5.0,  # MD has already run, so init_active_temp is unused
        extra_time=extra_time,
    )

    config, kwargs = calls[0]
    assert config is start
    assert kwargs['mlp'] is mlp
    assert kwargs['temp'] == 300.0
    assert kwargs['fs'] == fs
    assert kwargs['n_cores'] == 1
    if md_program == 'ase':
        assert kwargs['dynamics_timeout'] == 123.0
    else:
        assert 'dynamics_timeout' not in kwargs

    assert selector.calls == [
        {
            'mlp': mlp,
            'method_name': 'orca',
            'n_cores': 3,
            'keep_output_files': True,
            'idx': 2,
        }
    ]
    assert frame.box == Box([100, 100, 100])
    assert frame.time == pytest.approx(5.0 + 3.0)  # t0 shifted by curr_time


def test_gen_active_config_check_backtracks_to_first_selected(monkeypatch):
    """With check=True the earliest frame still selected is returned."""
    _fake_md(monkeypatch)
    # final frame selected, then walk back 3 -> 2 -> 1: frame 1 isn't selected
    selector = _ScriptedSelector(
        'select', 'select', 'select', 'no', check=True
    )

    frame = _gen(selector)

    assert selector.seen == [3.0, 3.0, 2.0, 1.0]
    assert _x(frame) == 2.0


def test_gen_active_config_too_large_backtracks(monkeypatch):
    """A too-large error walks back until a frame is selectable."""
    _fake_md(monkeypatch, energy=None)
    sp_calls = []

    def _sp(self, method, **kwargs):
        sp_calls.append(kwargs['output_name'])
        self.energy.true = -5.0

    monkeypatch.setattr(Configuration, 'single_point', _sp)
    selector = _ScriptedSelector('too_large', 'too_large', 'select')

    frame = _gen(selector, iteration=2, idx=1)

    assert selector.seen == [3.0, 3.0, 2.0]
    assert _x(frame) == 2.0
    assert frame.energy.true == -5.0
    assert sp_calls == ['mock_iter_2_1']


def test_gen_active_config_too_large_gives_up(monkeypatch, mlp_caplog):
    _fake_md(monkeypatch)
    selector = _ScriptedSelector('too_large', 'no', 'no', 'no', 'no')

    assert _gen(selector) is None
    assert 'Failed to backtrack to a suitable configuration' in (
        mlp_caplog.messages
    )


def test_gen_active_config_selected_frame_gets_reference(monkeypatch):
    """A selected frame without a true energy is evaluated before returning."""
    _fake_md(monkeypatch, energy=None)
    monkeypatch.setattr(
        Configuration,
        'single_point',
        lambda self, method, **kwargs: setattr(self.energy, 'true', -2.0),
    )

    frame = _gen(_ScriptedSelector('select'))

    assert frame.energy.true == -2.0


def test_gen_active_config_recurses_until_max_time(monkeypatch, mlp_caplog):
    """Unselected runs extend MD by 2 + n**3 fs until max_time is exceeded."""
    calls = _fake_md(monkeypatch)
    selector = _ScriptedSelector('no', 'no', 'no')

    result = _gen(
        selector,
        max_time=12.0,
        extra_time=5.0,
        temp=300.0,
        init_active_temp=100.0,
    )

    assert result is None
    # extra time only applies to the first call: 2+5, then 2+1, then 2+8
    assert [kwargs['fs'] for _, kwargs in calls] == [7.0, 3.0, 10.0]
    # init_active_temp only applies before any MD has been run
    assert [kwargs['temp'] for _, kwargs in calls] == [100.0, 300.0, 300.0]
    assert any(
        'Reached the maximum time 12.0 fs' in message
        for message in mlp_caplog.messages
    )


def test_gen_active_config_pbc_sets_box(monkeypatch):
    calls = _fake_md(monkeypatch)

    _gen(_ScriptedSelector('select'), pbc=True, box_size=[5, 6, 7])

    assert calls[0][0].box == Box([5, 6, 7])


@work_in_tmp_dir()
@pytest.mark.parametrize(
    'method_name, suffix', [('orca', 'out'), ('g16', 'log')]
)
@pytest.mark.parametrize(
    'answers',
    [('select',), ('too_large', 'select')],
    ids=['final', 'backtrack'],
)
def test_gen_active_config_moves_energy_selector_output(
    monkeypatch, method_name, suffix, answers
):
    """AbsDiffE QM outputs for a selected frame are kept in QM_outputs/."""
    _fake_md(monkeypatch)
    monkeypatch.setattr(active, 'AbsDiffE', _ScriptedSelector)
    os.makedirs('QM_outputs')
    Path(f'{method_name}_energy_selector_0.{suffix}').touch()

    _gen(_ScriptedSelector(*answers), method_name=method_name, iteration=3)

    assert os.listdir('QM_outputs') == [f'{method_name}_iter_3_0.{suffix}']
    assert not os.path.exists(f'{method_name}_energy_selector_0.{suffix}')


@work_in_tmp_dir()
@pytest.mark.parametrize('file_exists', [True, False])
def test_gen_active_config_removes_unselected_energy_selector_output(
    monkeypatch, file_exists
):
    _fake_md(monkeypatch)
    monkeypatch.setattr(active, 'AbsDiffE', _ScriptedSelector)
    if file_exists:
        Path('orca_energy_selector_0.out').touch()

    assert (
        _gen(_ScriptedSelector('no'), method_name='orca', max_time=1.0) is None
    )
    assert not os.path.exists('orca_energy_selector_0.out')


def test_gen_active_config_openmm_requires_mace(test_potential):
    with pytest.raises(AssertionError, match='only available with MACE'):
        _gen(
            _ScriptedSelector('select'),
            mlp=test_potential(),
            md_program='OpenMM',
        )


@work_in_tmp_dir()
def test_gen_active_config_inherits_metad_bias(monkeypatch):
    """From the bias start iteration, MD is told to keep its HILLS file."""
    calls = _fake_md(monkeypatch)

    _gen(
        _ScriptedSelector('select'),
        inherit_metad_bias=True,
        iteration=1,
        bias_start_iter=1,
        idx=2,
    )

    assert calls[0][1]['kept_substrings'] == ['HILLS_1_2.dat']


# --------------------------------------------------------------------------
# Initial training data and restarts
# --------------------------------------------------------------------------


def _fake_reference(monkeypatch):
    """Make ConfigurationSet.single_point assign energies without any QM."""
    calls = []

    def _sp(self, method, **kwargs):
        calls.append(kwargs)
        for config in self:
            config.energy.true = -1.0

    monkeypatch.setattr(ConfigurationSet, 'single_point', _sp)
    return calls


def test_gen_and_set_init_training_configs_skips_when_enough(
    monkeypatch, test_potential, mlp_caplog
):
    mlp = test_potential()
    mlp.training_data = _config_set(0.0, 1.0)

    active._gen_and_set_init_training_configs(
        mlp, method_name='mock', num=2, keep_output_files=False
    )

    assert mlp.n_train == 2
    assert 'MLP had sufficient training data' in mlp_caplog.messages


def test_gen_and_set_init_training_configs_generates(
    monkeypatch, test_potential, h2o
):
    """Random configurations are generated, retried on failure and evaluated."""
    n_calls = {'n': 0}

    def _flaky(min_dist, with_intra=False):
        n_calls['n'] += 1
        if n_calls['n'] % 2:
            raise RuntimeError('could not place molecules')
        return _config(float(n_calls['n']), energy=None)

    # Only the atoms (for vdW radii) and the random generator are used
    system = SimpleNamespace(atoms=h2o.atoms, random_configuration=_flaky)
    sp_calls = _fake_reference(monkeypatch)
    mlp = test_potential(system=system)

    active._gen_and_set_init_training_configs(
        mlp, method_name='mock', num=3, keep_output_files=False
    )

    assert mlp.n_train == 3
    assert all(
        config.box == Box([100, 100, 100]) for config in mlp.training_data
    )
    assert all(config.energy.true == -1.0 for config in mlp.training_data)
    assert sp_calls == [{'output_name': 'initial', 'keep_output_files': False}]


def test_set_init_training_configs_rejects_empty(test_potential):
    with pytest.raises(ValueError, match='size 0'):
        active._set_init_training_configs(
            test_potential(), ConfigurationSet(), 'mock', False
        )


@work_in_tmp_dir()
@pytest.mark.parametrize('inherit', [False, True])
def test_initialise_restart(test_potential, inherit):
    os.makedirs('datasets')
    _config_set(0.0, 1.0).save('datasets/dataset_after_iter_2.npz')
    if inherit:
        os.makedirs('accumulated_bias')
        _write_hills('accumulated_bias/bias_after_iter_2.dat', [])

    mlp = test_potential()
    mlp.training_data = _config_set(9.0)
    active._initialise_restart(mlp, restart_iter=2, inherit_metad_bias=inherit)

    # the saved dataset is added to, not swapped for, existing data
    assert _x_positions(mlp.training_data) == [9.0, 0.0, 1.0]
    assert os.path.exists('HILLS_2.dat') is inherit


@work_in_tmp_dir()
def test_initialise_restart_missing_hills_raises(test_potential):
    os.makedirs('datasets')
    _config_set(0.0).save('datasets/dataset_after_iter_0.npz')

    with pytest.raises(FileNotFoundError, match='iteration 0 not found'):
        active._initialise_restart(
            test_potential(), restart_iter=0, inherit_metad_bias=True
        )


# --------------------------------------------------------------------------
# Bias helpers
# --------------------------------------------------------------------------


def _distance_bias():
    import mlptrain as mlt

    return mlt.PlumedBias(cvs=mlt.PlumedAverageCV('cv1', [(0, 1)]))


def _metad_bias(height=None):
    bias = _distance_bias()
    bias.initialise_for_metad_al(width=0.05, height=height)
    return bias


@pytest.mark.integration
@work_in_tmp_dir()
def test_attach_plumed_coords_to_init_configs():
    """Runs the real `plumed driver` and reads back the CV values."""
    configs = ConfigurationSet()
    for d in (0.8, 1.3):
        configs.append(
            Configuration(
                atoms=[Atom('H', 0.0, 0.0, 0.0), Atom('H', d, 0.0, 0.0)]
            )
        )

    active._attach_plumed_coords_to_init_configs(configs, _distance_bias())

    coords = [float(c.plumed_coordinates[0]) for c in configs]
    assert coords == pytest.approx([0.8, 1.3], abs=1e-4)
    assert not [f for f in os.listdir('.') if f.endswith(('.xyz', '.dat'))]


@pytest.mark.science
def test_check_bias_sets_default_metad_height():
    bias = _metad_bias()
    assert bias.height == 0

    active._check_bias(bias, temp=300.0, inherit_metad_bias=False)

    assert bias.height == pytest.approx(5 * active.ase_units.kB * 300.0)


def test_check_bias_keeps_explicit_height():
    bias = _metad_bias(height=0.1)
    active._check_bias(bias, temp=300.0, inherit_metad_bias=True)
    assert bias.height == 0.1


def test_check_bias_inheritance_needs_plumed_bias():
    with pytest.raises(TypeError, match='only be inherited'):
        active._check_bias(None, temp=300.0, inherit_metad_bias=True)


def test_check_bias_inheritance_rejects_bias_from_file(monkeypatch):
    bias = _distance_bias()
    monkeypatch.setattr(type(bias), 'from_file', property(lambda self: True))

    with pytest.raises(ValueError, match='from a file'):
        active._check_bias(bias, temp=300.0, inherit_metad_bias=True)


def test_remove_bias_potential():
    bias = _metad_bias(height=0.1)

    stripped = active._remove_bias_potential(bias)

    assert stripped is bias
    assert stripped.height is None and stripped.cvs is not None
    assert active._remove_bias_potential(None) is None


@work_in_tmp_dir()
def test_modify_kwargs_for_metad_bias_inheritance():
    first = active._modify_kwargs_for_metad_bias_inheritance(
        {'iteration': 1, 'bias_start_iter': 1, 'idx': 0}
    )
    assert first['kept_substrings'] == ['HILLS_1_0.dat']
    assert 'load_metad_bias' not in first

    Path('HILLS_1.dat').write_text('previous bias')
    later = active._modify_kwargs_for_metad_bias_inheritance(
        {'iteration': 2, 'bias_start_iter': 1, 'idx': 3}
    )
    assert later['load_metad_bias'] is True
    assert later['copied_substrings'] == ['HILLS_2_3.dat']
    assert Path('HILLS_2_3.dat').read_text() == 'previous bias'


def _biased_training_data():
    """x=0: lowest true E, x=1: lowest true+bias, x=2: lowest true+inherited."""
    configs = _config_set(0.0, 1.0, 2.0)
    for config, e, bias, inherited in zip(
        configs, (-3.0, -2.0, -1.0), (0.0, -5.0, 0.0), (0.0, 0.0, -9.0)
    ):
        config.energy.true = e
        config.energy.bias = bias
        config.energy.inherited_bias = inherited
    return configs


@pytest.mark.science
@pytest.mark.parametrize(
    'fix, bias, inherit, iteration, expected',
    [
        (True, 'bias', True, 5, 'init'),
        (False, None, False, 0, 0.0),
        (False, 'bias', False, 0, 1.0),
        (False, 'bias', True, 0, 1.0),  # before bias_start_iter
        (False, 'bias', True, 1, 2.0),
    ],
)
def test_update_init_config(
    monkeypatch, test_potential, fix, bias, inherit, iteration, expected
):
    attach_calls = []
    monkeypatch.setattr(
        active,
        '_attach_inherited_bias_energies',
        lambda **kwargs: attach_calls.append(kwargs),
    )
    mlp = test_potential()
    mlp.training_data = _biased_training_data()
    init_config = _config(42.0)
    bias = _metad_bias() if bias else None

    result = active._update_init_config(
        init_config,
        mlp,
        fix_init_config=fix,
        bias=bias,
        inherit_metad_bias=inherit,
        bias_start_iter=1,
        iteration=iteration,
    )

    if expected == 'init':
        assert result is init_config
    else:
        assert _x(result) == expected

    if expected == 2.0:  # inherited bias energies were (re)computed
        assert attach_calls == [
            {
                'configurations': mlp.training_data,
                'iteration': iteration,
                'bias_start_iter': 1,
                'bias': bias,
            }
        ]
        assert attach_calls[0]['configurations'] is mlp.training_data
    else:
        assert attach_calls == []


@work_in_tmp_dir()
def test_remove_last_inherited_metad_bias_file():
    Path('HILLS_2.dat').touch()
    Path('HILLS_3.dat').touch()

    active._remove_last_inherited_metad_bias_file(max_active_iters=5)

    assert sorted(os.listdir('.')) == ['HILLS_3.dat']


# --------------------------------------------------------------------------
# _add_active_configs branches
# --------------------------------------------------------------------------


def test_add_active_configs_rejects_uneven_core_count(
    monkeypatch, test_potential
):
    monkeypatch.setattr(Config, 'n_cores', 3)

    with pytest.raises(NotImplementedError, match='n\\*2 cores'):
        _run_add_active_configs(test_potential(), n_configs=2)


def test_add_active_configs_rejects_wrong_number_of_starts(
    monkeypatch, test_potential
):
    _install_fake_context(monkeypatch)
    monkeypatch.setattr(Config, 'n_cores', 1)

    with pytest.raises(ValueError, match='Number of initial configurations'):
        active._add_active_configs(
            test_potential(),
            init_config=_config_set(0.0, 1.0),
            selection_method=AbsDiffE(),
            n_configs=3,
            iteration=0,
            bias_start_iter=0,
        )


@work_in_tmp_dir()
def test_add_active_configs_strips_bias_before_start_iter(
    monkeypatch, test_potential
):
    seen = []

    def _gen(*args, **kwargs):
        seen.append(kwargs['bias'])
        return _config(0.0)

    monkeypatch.setattr(active, '_gen_active_config', _gen)
    _install_fake_context(monkeypatch)
    monkeypatch.setattr(Config, 'n_cores', 1)

    _run_add_active_configs(
        test_potential(), n_configs=1, bias=_metad_bias(0.1), bias_start_iter=1
    )

    assert seen[0].height is None
    assert seen[0].cvs is not None


@work_in_tmp_dir()
def test_add_active_configs_computes_reference_and_inherits_bias(
    monkeypatch, test_potential
):
    """New configs without a true energy are evaluated, and HILLS merged."""
    monkeypatch.setattr(
        active,
        '_gen_active_config',
        lambda *args, **kwargs: _config(float(kwargs['idx']), energy=None),
    )
    _install_fake_context(monkeypatch)
    monkeypatch.setattr(Config, 'n_cores', 2)
    sp_calls = []

    def _sp(self, method, **kwargs):
        sp_calls.append(method)
        self.energy.true = -3.0

    monkeypatch.setattr(Configuration, 'single_point', _sp)
    inherit_calls = []
    monkeypatch.setattr(
        active,
        '_generate_inheritable_metad_bias',
        lambda n_configs, kwargs: inherit_calls.append(n_configs),
    )

    mlp = test_potential()
    _run_add_active_configs(
        mlp, n_configs=2, inherit_metad_bias=True, keep_output_files=False
    )

    assert sp_calls == ['mock', 'mock']
    assert [c.energy.true for c in mlp.training_data] == [-3.0, -3.0]
    assert inherit_calls == [2]


@work_in_tmp_dir()
def test_add_active_configs_keeps_trajectories_as_xyz(
    monkeypatch, test_potential
):
    from ase import Atoms
    from ase.io import write as ase_write

    monkeypatch.setattr(
        active, '_gen_active_config', lambda *args, **kwargs: _config(0.0)
    )
    _install_fake_context(monkeypatch)
    monkeypatch.setattr(Config, 'n_cores', 1)
    os.makedirs('al_trajectories')
    ase_write(
        'trajectory_0.traj',
        [Atoms('H2', positions=[[0, 0, 0], [0, 0, d]]) for d in (0.7, 0.8)],
    )

    _run_add_active_configs(
        test_potential(), n_configs=1, keep_al_trajs=True, iteration=4
    )

    assert not os.path.exists('trajectory_0.traj')
    xyz = Path('al_trajectories/traj_iter4_0.xyz').read_text().splitlines()
    # two frames of (n_atoms, comment, 2 atoms)
    assert len(xyz) == 8


# --------------------------------------------------------------------------
# train() set-up and loop control
# --------------------------------------------------------------------------


def _recording_add_active_configs(monkeypatch, new_configs):
    """Replace _add_active_configs, adding new_configs[i] on iteration i.

    An entry of None adds nothing, so the loop sees no new configurations.
    """
    calls = []

    def _add(mlp, init_config, selection_method, n_configs, **kwargs):
        calls.append(kwargs)
        new = new_configs[kwargs['iteration']]
        if new is not None:
            mlp.training_data.append(new)

    monkeypatch.setattr(active, '_add_active_configs', _add)
    return calls


@pytest.mark.parametrize(
    'kwargs, error, match',
    [
        ({'md_program': 'OpenMM'}, ValueError, 'only supports the use of'),
        ({'pbc': True}, ValueError, 'box_size cannot be None'),
    ],
)
def test_train_rejects_invalid_options(train_mlp, kwargs, error, match):
    with pytest.raises(error, match=match):
        _run_train(train_mlp, **kwargs)


def test_train_openmm_rejects_bias(monkeypatch, train_mlp):
    monkeypatch.setattr(active.mlptrain.potentials, 'MACE', TestPotential)

    with pytest.raises(NotImplementedError, match='OpenMM backend'):
        _run_train(train_mlp, md_program='openmm', constraints=[object()])


@work_in_tmp_dir()
def test_train_generates_init_configs_when_none_given(
    monkeypatch, train_mlp, h2
):
    """Without init_configs, random ones are made and AL starts from the
    system's own configuration."""
    import mlptrain as mlt

    train_mlp.system = mlt.System(h2, box=None)
    gen_calls = []

    def _gen_init(mlp, method_name, num, keep_output_files):
        gen_calls.append(num)
        mlp.training_data += _config_set(0.0, 1.0)

    monkeypatch.setattr(
        active, '_gen_and_set_init_training_configs', _gen_init
    )
    starts = []
    monkeypatch.setattr(
        active,
        '_add_active_configs',
        lambda mlp, init_config, *args, **kwargs: starts.append(init_config),
    )

    _run_train(
        train_mlp, n_init_configs=4, fix_init_config=True, keep_al_trajs=True
    )

    assert gen_calls == [4]
    assert starts[0].n_atoms == 2
    assert os.path.isdir('al_trajectories')


@work_in_tmp_dir()
def test_train_restart_skips_completed_iterations(monkeypatch, train_mlp):
    os.makedirs('datasets')
    _config_set(0.0, 1.0).save('datasets/dataset_after_iter_0.npz')
    calls = _recording_add_active_configs(
        monkeypatch, [None, _config(5.0), _config(6.0)]
    )

    _run_train(train_mlp, restart_iter=0, max_active_iters=3)

    assert [kwargs['iteration'] for kwargs in calls] == [1, 2]
    assert _x_positions(train_mlp.training_data) == [0.0, 1.0, 5.0, 6.0]


def test_train_stops_when_no_configs_found(monkeypatch, train_mlp, mlp_caplog):
    """Empty iterations before min_active_iters skip training, after it stop."""
    train_calls = []
    monkeypatch.setattr(
        train_mlp, 'train', lambda *a, **k: train_calls.append(1)
    )
    calls = _recording_add_active_configs(monkeypatch, [None, None, None])

    _run_train(
        train_mlp,
        init_configs=_config_set(0.0),
        max_active_iters=3,
        min_active_iters=1,
    )

    assert len(calls) == 2
    assert len(train_calls) == 1  # only the initial training
    assert 'No AL configurations found. Skipping training' in (
        mlp_caplog.messages
    )
    assert 'No AL configurations found' in mlp_caplog.messages


def test_train_filters_high_and_undefined_energies(monkeypatch, train_mlp):
    calls = _recording_add_active_configs(
        monkeypatch, [_config(1.0, energy=50.0), _config(2.0, energy=None)]
    )

    _run_train(
        train_mlp,
        init_configs=_config_set(0.0, energy=-1.0),
        max_active_iters=2,
        max_e_threshold=10.0,
    )

    assert len(calls) == 2
    assert _x_positions(train_mlp.training_data) == [0.0]


def test_train_sets_atomic_energies_when_required(monkeypatch, train_mlp):
    called = []
    monkeypatch.setattr(
        TestPotential, 'requires_atomic_energies', property(lambda self: True)
    )
    monkeypatch.setattr(
        train_mlp,
        'set_atomic_energies',
        lambda method_name: called.append(method_name),
    )
    _recording_add_active_configs(monkeypatch, [None])

    _run_train(train_mlp, init_configs=_config_set(0.0))

    assert called == ['mock']


@work_in_tmp_dir()
def test_train_with_metad_bias(monkeypatch, train_mlp):
    """A PlumedBias gets CVs attached, no extra MD time once biased, and the
    last inherited HILLS file is cleaned up."""
    attach_calls = []
    monkeypatch.setattr(
        active,
        '_attach_plumed_coords_to_init_configs',
        lambda init_configs, bias: attach_calls.append(len(init_configs)),
    )
    monkeypatch.setattr(
        active,
        '_update_init_config',
        lambda init_config, **kwargs: init_config,
    )
    calls = _recording_add_active_configs(
        monkeypatch, [_config(1.0), _config(2.0)]
    )
    Path('HILLS_0.dat').touch()

    _run_train(
        train_mlp,
        init_configs=_config_set(0.0),
        bias=_metad_bias(0.1),
        bias_start_iter=1,
        inherit_metad_bias=True,
        max_active_iters=2,
        n_configs_iter=1,
    )

    assert attach_calls == [1]
    assert [kwargs['extra_time'] for kwargs in calls][1] == 0
    assert not os.path.exists('HILLS_0.dat')


# --------------------------------------------------------------------------
# Inherited bias energies with real `plumed sum_hills`
# --------------------------------------------------------------------------


def _configs_at_cv(*values):
    configs = ConfigurationSet()
    for i, s in enumerate(values):
        config = _config(float(i))
        config.plumed_coordinates = np.array([s])
        configs.append(config)
    return configs


@work_in_tmp_dir()
def test_attach_inherited_bias_is_zero_on_first_biased_iter():
    configs = _configs_at_cv(1.0)

    active._attach_inherited_bias_energies(
        configs, iteration=1, bias_start_iter=1, bias=_metad_bias(0.1)
    )

    assert configs[0].energy.inherited_bias == 0


@work_in_tmp_dir()
def test_attach_inherited_bias_is_zero_for_empty_hills():
    Path('HILLS_1.dat').touch()
    configs = _configs_at_cv(1.0)

    active._attach_inherited_bias_energies(
        configs, iteration=2, bias_start_iter=0, bias=_metad_bias(0.1)
    )

    assert configs[0].energy.inherited_bias == 0


@pytest.mark.science
@pytest.mark.integration
@work_in_tmp_dir()
def test_attach_inherited_bias_energies_from_hills():
    """One gaussian of height h at s=1: the bias peaks there and is ~0 far away.

    Uses the real `plumed sum_hills`, so this also checks that the grid
    indexing in _attach_inherited_bias_energies matches PLUMED's grid layout.

    NOTE: sum_hills rescales a well-tempered bias by (biasf - 1) / biasf, so
    the inherited bias is 0.9 h here rather than the h felt during MD. This
    test pins the current behaviour.
    """
    sigma, height, biasf = 0.05, 0.2, 10
    _write_hills('HILLS_0.dat', [f'1.0   1.0   {sigma}   {height}   {biasf}'])
    configs = _configs_at_cv(0.5, 1.0, 1.5)

    active._attach_inherited_bias_energies(
        configs, iteration=1, bias_start_iter=0, bias=_metad_bias(0.1)
    )

    energies = [config.energy.inherited_bias for config in configs]
    # within one grid bin (sigma / 5) of the peak
    expected = height * (biasf - 1) / biasf
    assert energies[1] == pytest.approx(expected, rel=0.03)
    assert energies[0] == pytest.approx(0.0, abs=1e-6)
    assert energies[2] == pytest.approx(0.0, abs=1e-6)
    assert not os.path.exists('bias_grid_0.dat')
