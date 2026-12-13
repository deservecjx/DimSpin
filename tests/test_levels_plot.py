"""Tests for the energy-level plot."""

import logging

import numpy as np
import pytest

from dimspin.Class_Spec import Spec
from dimspin.Class_Spin import Spin
from dimspin.Levels_Plot import plot_energy_levels

logging.disable(logging.WARNING)


def make_spin():
    spin = Spin(1/2, 0)
    spin.g = 2.0023
    return spin


def make_spec(method='High_Field_Method', sample='Crystal_Oneside'):
    spec = Spec()
    spec.method = method
    spec.sample = sample
    spec.mwfreq = 9800.0
    spec.fieldrange = [3400.0, 3600.0]
    spec.specpoints = 100
    spec.lw_lorentzian = 5.0
    spec.Bmod = 5.0
    spec.Temperature = 300.0
    return spec


def test_level_curves_without_resonances() -> None:
    plt = pytest.importorskip('matplotlib.pyplot')
    _, ax = plt.subplots()
    levels = plot_energy_levels(make_spin(), make_spec(), show_resonances=False,
                                npoints=200, ax=ax)
    assert isinstance(levels, np.ndarray)
    assert levels.shape == (2, 200)
    assert len(ax.lines) == 2
    assert len(ax.texts) == 0
    plt.close(ax.figure)


def test_show_false_returns_the_levels_without_drawing() -> None:
    plt = pytest.importorskip('matplotlib.pyplot')
    plt.close('all')
    levels = plot_energy_levels(make_spin(), make_spec(), npoints=150, show=False)
    assert isinstance(levels, np.ndarray)
    assert levels.shape == (2, 150)
    assert plt.get_fignums() == []


def test_returned_levels_are_sorted_energies_of_the_prepared_spin() -> None:
    levels = plot_energy_levels(make_spin(), make_spec(), npoints=5, show=False)
    assert np.all(np.diff(levels, axis=0) >= 0.0)


def test_every_level_is_returned_for_a_half_integer_spin() -> None:
    spin = Spin(3/2, 0)
    spin.g = 2.0
    levels = plot_energy_levels(spin, make_spec(), npoints=8, show=False)
    assert levels.shape == (4, 8)


@pytest.mark.parametrize('method', ['High_Field_Method', 'Adaptive_Grid_Method'])
def test_resonance_arrow_is_drawn(method) -> None:
    plt = pytest.importorskip('matplotlib.pyplot')
    _, ax = plt.subplots()
    plot_energy_levels(make_spin(), make_spec(method), npoints=200, ax=ax)
    assert len(ax.lines) == 2
    assert len(ax.texts) == 1
    plt.close(ax.figure)


def test_untruncated_transitions_can_be_shown() -> None:
    plt = pytest.importorskip('matplotlib.pyplot')
    _, ax = plt.subplots()
    plot_energy_levels(make_spin(), make_spec(), truncate=False, npoints=200, ax=ax)
    assert len(ax.texts) >= 1
    plt.close(ax.figure)


def test_rotation_sample_is_rejected() -> None:
    spec = make_spec(sample='Crystal_Rotation')
    with pytest.raises(ValueError):
        plot_energy_levels(make_spin(), spec)


def test_unknown_method_is_rejected() -> None:
    plt = pytest.importorskip('matplotlib.pyplot')
    with pytest.raises(ValueError):
        plot_energy_levels(make_spin(), make_spec(), method='Spline_Method')
    plt.close('all')
