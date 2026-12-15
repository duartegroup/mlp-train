"""Property-based tests: invariants that should hold for any input."""

import os
import tempfile

import numpy as np
from autode.atoms import Atom
from hypothesis import given, settings
from hypothesis import strategies as st

from mlptrain.box import Box
from mlptrain.configurations import Configuration, ConfigurationSet
from mlptrain.configurations.plotting import _choose_grid
from mlptrain.training import active

finite = st.floats(
    min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False
)


# --------------------------------------------------------------------------
# HILLS line validation
# --------------------------------------------------------------------------


@given(st.lists(finite, min_size=1, max_size=8))
def test_is_valid_hills_line_accepts_numeric_rows(values):
    fields = [repr(v) for v in values]

    assert active._is_valid_hills_line(fields, expected_ncols=len(fields))
    assert not active._is_valid_hills_line(
        fields, expected_ncols=len(fields) + 1
    )


@given(st.lists(finite, min_size=1, max_size=8), st.data())
def test_is_valid_hills_line_rejects_non_finite(values, data):
    fields = [repr(v) for v in values]
    idx = data.draw(st.integers(0, len(fields) - 1))
    fields[idx] = data.draw(st.sampled_from(['nan', 'inf', '-inf', 'NaN']))

    assert not active._is_valid_hills_line(fields)


# --------------------------------------------------------------------------
# Serialisation round trips
# --------------------------------------------------------------------------


@st.composite
def configurations(draw):
    n_atoms = draw(st.integers(1, 4))
    coords = draw(
        st.lists(
            st.tuples(finite, finite, finite),
            min_size=n_atoms,
            max_size=n_atoms,
        )
    )
    symbols = draw(
        st.lists(
            st.sampled_from(['H', 'C', 'O']),
            min_size=n_atoms,
            max_size=n_atoms,
        )
    )

    config = Configuration(
        atoms=[Atom(s, *xyz) for s, xyz in zip(symbols, coords)],
        charge=draw(st.integers(-2, 2)),
        mult=draw(st.integers(1, 3)),
        box=draw(
            st.none()
            | st.builds(lambda a: Box([a, a, a]), st.floats(1.0, 50.0))
        ),
    )
    config.energy.true = draw(st.none() | finite)
    config.energy.predicted = draw(st.none() | finite)
    return config


@settings(max_examples=50, deadline=None)
@given(st.lists(configurations(), min_size=1, max_size=4))
def test_npz_round_trip(configs):
    original = ConfigurationSet(*configs, allow_duplicates=True)

    with tempfile.TemporaryDirectory() as tmp:
        filename = os.path.join(tmp, 'set.npz')
        original.save(filename)
        loaded = ConfigurationSet(filename, allow_duplicates=True)

    assert len(loaded) == len(original)
    for a, b in zip(original, loaded):
        assert [atom.label for atom in a.atoms] == [
            atom.label for atom in b.atoms
        ]
        assert np.allclose(
            np.asarray(a.coordinates, dtype=float),
            np.asarray(b.coordinates, dtype=float),
        )
        assert (a.charge, a.mult) == (b.charge, b.mult)
        assert (a.box is None and b.box is None) or a.box == b.box
        assert a.energy.true == b.energy.true
        assert a.energy.predicted == b.energy.predicted


@settings(max_examples=50, deadline=None)
@given(configurations())
def test_xyz_round_trip(config):
    with tempfile.TemporaryDirectory() as tmp:
        filename = os.path.join(tmp, 'config.xyz')
        config.save_xyz(filename)
        loaded = Configuration()
        loaded.load_from_xyz(filename)

    assert loaded.atoms is not None and config.atoms is not None
    assert [a.label for a in loaded.atoms] == [a.label for a in config.atoms]
    assert np.allclose(
        np.asarray(loaded.coordinates, dtype=float),
        np.asarray(config.coordinates, dtype=float),
        atol=1e-5,
    )


# --------------------------------------------------------------------------
# Plot layout
# --------------------------------------------------------------------------


@given(st.integers(1, 200), st.integers(2, 6))
def test_choose_grid_fits_all_plots(n, max_cols):
    nrows, ncols = _choose_grid(n, max_cols=max_cols)

    assert ncols <= max_cols
    assert nrows * ncols >= n
    # no completely empty row
    assert nrows * ncols - n < ncols
