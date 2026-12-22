from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from autode.atoms import Atom

from mlptrain.configurations import Configuration, ConfigurationSet, Trajectory
from mlptrain.loss import MAD, RMSE, TauCalculator
from mlptrain.loss import tau as tau_module

# The losses only touch the MLP when a prediction is missing
NO_MLP: Any = None


def _configs(deltas, predicted=0.0):
    """Configurations with E_true - E_predicted equal to each delta."""
    configs = ConfigurationSet()
    for i, delta in enumerate(deltas):
        config = Configuration(atoms=[Atom('H', float(i), 0.0, 0.0)])
        config.energy.predicted = predicted
        config.energy.true = None if delta is None else predicted + delta
        configs.append(config)
    return configs


# --------------------------------------------------------------------------
# RMSE / MAD
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    'loss, expected, name',
    [
        (RMSE(), np.sqrt((0.01 + 0.04 + 0.09) / 3), 'RMSE'),
        (MAD(), (0.1 + 0.2 + 0.3) / 3, 'MAD'),
    ],
)
def test_mean_error_value_and_bootstrap_error(loss, expected, name):
    value = loss(_configs([0.1, -0.2, 0.3]), mlp=NO_MLP)

    assert float(value) == pytest.approx(expected)
    assert value.error is not None and value.error > 0
    assert repr(value).startswith(f'{name}({float(value)!r}±')


def test_mean_error_computes_missing_energies(monkeypatch):
    """Missing true energies come from the reference method, missing
    predictions from the MLP."""
    configs = _configs([None, 0.5])
    configs[1].energy.predicted = None
    calls = []

    def _sp(self, method, **kwargs):
        calls.append(method)
        self.energy.true = 1.0

    monkeypatch.setattr(Configuration, 'single_point', _sp)
    mlp: Any = SimpleNamespace(
        predict=lambda config: setattr(config.energy, 'predicted', 0.0)
    )

    value = RMSE()(configs, mlp, method_name='xtb')

    assert calls == ['xtb']
    assert float(value) == pytest.approx(np.sqrt((1.0 + 0.25) / 2))


def test_mean_error_without_reference_raises():
    with pytest.raises(RuntimeError, match='true energy was not present'):
        RMSE()(_configs([None, 0.1]), mlp=NO_MLP)


def test_mean_error_rejects_unknown_kwargs():
    with pytest.raises(ValueError, match='Unknown keyword arguments'):
        RMSE()(_configs([0.1, 0.2]), mlp=NO_MLP, n_cores=4)


# --------------------------------------------------------------------------
# τ_acc
# --------------------------------------------------------------------------


@pytest.mark.science
def test_tau_calculator_validates_parameters():
    with pytest.raises(ValueError, match='more than a single timestep'):
        TauCalculator(time_interval=0.1, dt=0.5)

    assert TauCalculator(e_lower=0.2).e_t == pytest.approx(2.0)
    assert TauCalculator(e_lower=0.2, e_thresh=1.0).e_t == 1.0


@pytest.mark.parametrize(
    'n_configs, kwargs, match',
    [
        (1, {'method_name': 'xtb'}, 'Need > 1'),
        (2, {}, 'without a method'),
    ],
)
def test_tau_calculator_call_validation(n_configs, kwargs, match):
    with pytest.raises(ValueError, match=match):
        TauCalculator()(_configs([0.0] * n_configs), mlp=NO_MLP, **kwargs)


def _fake_tau_md(monkeypatch, errors_per_block, reference_fails=False):
    """MD returns one block of frames per call, whose |∆E| values come from
    errors_per_block. None means the reference calculation failed."""
    blocks = list(errors_per_block)

    def _md(config, mlp, **kwargs):
        return Trajectory(*_configs([0.0] * len(blocks[0])))

    def _sp(self, method_name):
        if reference_fails:
            raise ValueError('no reference')
        for frame, error in zip(self, blocks.pop(0)):
            frame.energy.true = None if error is None else error

    monkeypatch.setattr(tau_module, 'run_mlp_md', _md)
    monkeypatch.setattr(Trajectory, 'single_point', _sp)
    monkeypatch.setattr(tau_module.Config, 'n_cores', 1)


@pytest.mark.science
@pytest.mark.parametrize(
    'blocks, expected',
    [
        # only errors above e_lower=0.1 accumulate; e_thresh=1.0 is
        # exceeded at the 3rd frame (0.5 + 0.5 + 0.1 > 1.0)
        ([[0.6, 0.6, 0.2, 0.0]], 30.0),
        # within tolerance throughout: capped at max_time
        ([[0.05, 0.05], [0.1, 0.0], [0.0, 0.0]], 40.0),
        # a frame without a reference energy counts as infinite error
        ([[0.0, None]], 20.0),
    ],
)
def test_tau_single(monkeypatch, blocks, expected):
    _fake_tau_md(monkeypatch, blocks)
    calc = TauCalculator(
        e_lower=0.1, e_thresh=1.0, max_time=40, time_interval=10
    )

    tau = calc._calculate_single(
        _configs([0.0])[0], mlp=NO_MLP, method_name='x'
    )

    assert tau == expected


@pytest.mark.science
def test_tau_single_stops_when_reference_fails(monkeypatch, mlp_caplog):
    _fake_tau_md(monkeypatch, [[0.0]], reference_fails=True)
    calc = TauCalculator(max_time=40, time_interval=10)

    assert calc._calculate_single(_configs([0.0])[0], NO_MLP, 'x') == 0
    assert any(
        'τ_acc will be underestimated' in m for m in mlp_caplog.messages
    )


@pytest.mark.science
def test_tau_is_mean_with_standard_error(monkeypatch):
    taus = iter([10.0, 30.0])
    monkeypatch.setattr(
        TauCalculator, '_calculate_single', lambda self, *args: next(taus)
    )

    tau = TauCalculator()(_configs([0.0, 0.0]), mlp=NO_MLP, method_name='x')

    assert float(tau) == 20.0
    assert tau.error == pytest.approx(10.0)
    assert repr(tau) == 'τ_acc = 20.0±10.0'
