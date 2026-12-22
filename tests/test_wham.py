import os

import numpy as np
import pytest

from mlptrain.sampling.bias import Bias
from mlptrain.sampling.umbrella import UmbrellaSampling, _Window

from .data.utils import work_in_zipped_dir

here = os.path.dirname(os.path.abspath(__file__))

kj_to_ev = 0.0103642


def _initialised_us() -> UmbrellaSampling:
    us = UmbrellaSampling(
        zeta_func=lambda x: None,  # ty: ignore[invalid-argument-type]
        kappa=0.0,
    )

    us.temp = 300
    zeta_refs = np.linspace(1.8245, 3.1100, num=20)  # 20 windows

    for window_idx in range(20):
        with open(f'window_{window_idx + 1}.txt') as f:
            data_lines = f.readlines()

        # Ensure the data has the correct reference value for the hard
        # coded array
        assert np.isclose(
            zeta_refs[window_idx], float(data_lines[0].split()[1])
        )

        zeta_obs = [float(line.split()[1]) for line in data_lines[1:-1]]

        bias = Bias(
            zeta_func=None,  # ty: ignore[invalid-argument-type]
            kappa=float(data_lines[0].split()[2]),
            reference=zeta_refs[window_idx],
        )
        window = _Window(obs_zetas=np.array(zeta_obs), bias=bias)

        us.windows.append(window)

    return us


@work_in_zipped_dir(os.path.join(here, 'data/data.zip'))
def test_wham_is_close_to_ref():
    us = _initialised_us()
    zetas, free_energies = us.wham(n_bins=499)
    free_energies -= min(free_energies)

    with open('ref_wham.txt') as f:
        ref_zetas = np.array(
            [float(line.split()[0]) for line in f.readlines()[1:-1]]
        )

        f.seek(0)
        ref_free_energies = [
            float(line.split()[1]) * kj_to_ev for line in f.readlines()[1:-1]
        ]

    # Ensure every free energy value, at a particular zeta, is close to the
    # reference, to within ~0.5 kcal mol-1
    for zeta, free_energy in zip(zetas, free_energies):
        close_idx = np.argmin(np.abs(ref_zetas - zeta))
        assert np.isclose(free_energy, ref_free_energies[close_idx], atol=0.02)


@work_in_zipped_dir(os.path.join(here, 'data/data.zip'))
def test_wham_is_somewhat_independent_of_nbins():
    us = _initialised_us()
    _, free_energies_500bins = us.wham(n_bins=500)
    _, free_energies_1000bins = us.wham(n_bins=1000)

    assert np.allclose(
        free_energies_500bins,
        np.mean(
            free_energies_1000bins.reshape(-1, 2), axis=1
        ),  # block average
        atol=5e-2,
    )


@pytest.mark.science
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason='Umbrella integration spans ~15 eV on these windows vs ~0.7 eV '
    'from WHAM (which matches ref_wham.txt). Suspects: un-normalised '
    'gaussian weights and the p0=[1, 1, 1] fit giving negative widths.',
)
@work_in_zipped_dir(os.path.join(here, 'data/data.zip'))
def test_umbrella_integration_agrees_with_wham():
    """Two independent unbiasing methods on the same windows should give the
    same free energy profile, up to a constant."""
    us = _initialised_us()
    wham_zetas, wham_fes = us.wham(n_bins=199)

    us = _initialised_us()
    ui_zetas, ui_fes = us.umbrella_integration(n_bins=200)

    # compare on the UI grid, away from the poorly sampled ends
    wham_on_ui = np.interp(ui_zetas, wham_zetas, wham_fes)
    interior = slice(20, -20)
    delta = (ui_fes - wham_on_ui)[interior]
    delta -= delta.mean()

    assert os.path.exists('umbrella_free_energy.pdf')
    assert np.max(np.abs(delta)) < 0.05  # eV, ~1 kcal/mol
