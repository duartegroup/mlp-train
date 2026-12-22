from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from autode.atoms import Atom

from mlptrain.configurations import Configuration, ConfigurationSet
from mlptrain.loss import MAD, RMSE, TauCalculator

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
