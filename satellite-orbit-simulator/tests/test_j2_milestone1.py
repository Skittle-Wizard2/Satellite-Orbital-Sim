"""Milestone 1: independent J2 force/potential and invariant diagnostics."""

import numpy as np
import pytest

from tests.reference.j2 import (
    J2_EARTH,
    j2_acceleration,
    j2_potential,
    lz_angular_momentum,
    relative_energy_drift,
    relative_lz_drift,
    specific_mechanical_energy,
)


def test_j2_zero_recovers_point_mass_acceleration():
    position = np.array([7000.0, 1200.0, 800.0])
    mu = 398600.4418
    actual = j2_acceleration(position, j2=0.0)
    expected = -mu * position / np.linalg.norm(position)**3
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-12)


@pytest.mark.parametrize("step_km", [1e-2, 1e-3])
def test_j2_acceleration_is_negative_potential_gradient_numerically(step_km):
    position = np.array([7000.0, 1200.0, 800.0])

    numerical_gradient = np.empty(3)
    for axis in range(3):
        plus = position.copy()
        minus = position.copy()
        plus[axis] += step_km
        minus[axis] -= step_km
        numerical_gradient[axis] = (
            j2_potential(plus)-j2_potential(minus)
        )/(2.0*step_km)

    actual_acceleration = j2_acceleration(position)
    np.testing.assert_allclose(actual_acceleration,
                               -numerical_gradient,
                               rtol=1e-9,
                               atol=5e-12)


def test_j2_potential_and_acceleration_change_sign_asymmetrically_about_xy_plane():
    plus_z = np.array([7000.0, 1000.0, 800.0])
    minus_z = np.array([7000.0, 1000.0, -800.0])

    assert j2_potential(plus_z) == pytest.approx(j2_potential(minus_z), rel=1e-14)
    plus_acceleration = j2_acceleration(plus_z)
    minus_acceleration = j2_acceleration(minus_z)

    np.testing.assert_allclose(plus_acceleration[:2], minus_acceleration[:2], rtol=1e-13, atol=1e-12)
    assert plus_acceleration[2] == pytest.approx(-minus_acceleration[2], rel=1e-13, abs=1e-12)


def test_j2_acceleration_is_axisymmetric_under_azimuth_rotation():
    position = np.array([7000.0, 1000.0, 800.0])
    angle = np.deg2rad(37.0)
    rotation = np.array([
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle), np.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ])
    rotated_position = rotation @ position

    unrotated_acceleration = j2_acceleration(position)
    rotated_acceleration = j2_acceleration(rotated_position)

    np.testing.assert_allclose(rotated_acceleration,
                               rotation @ unrotated_acceleration,
                               rtol=2e-13,
                               atol=2e-12)


def test_j2_z_torque_is_zero_for_axisymmetry():
    position = np.array([7000.0, -1200.0, 900.0])
    acceleration = j2_acceleration(position)
    z_torque = position[0]*acceleration[1]-position[1]*acceleration[0]
    assert z_torque == pytest.approx(0.0, abs=2e-12)


def test_specific_energy_and_lz_match_formulas():
    state = np.array([7000.0, -1200.0, 900.0,
                      0.3, 7.2, 0.4])
    position = state[:3]
    velocity = state[3:]

    expected_potential = j2_potential(position)
    expected_energy = 0.5*np.dot(velocity,velocity)+expected_potential
    expected_lz = position[0]*velocity[1]-position[1]*velocity[0]

    assert specific_mechanical_energy(state) == pytest.approx(expected_energy, rel=1e-14)
    assert lz_angular_momentum(state) == pytest.approx(expected_lz, rel=1e-14)


def test_relative_diagnostics_use_separate_unit_appropriate_normalization():
    energy = np.array([-30.0, -30.0+1e-7, -30.0-2e-7])
    lz = np.array([50000.0, 50000.0+0.001, 50000.0-0.002])

    energy_drift = relative_energy_drift(energy)
    lz_absolute, lz_relative = relative_lz_drift(lz,
                                                 lz_floor_km2_s=1.0)

    assert energy_drift == pytest.approx(2e-7/30.0, rel=1e-10)
    assert lz_absolute == pytest.approx(0.002, rel=1e-12)
    assert lz_relative == pytest.approx(0.002/50000.0, rel=1e-12)


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError):
        j2_acceleration(np.zeros(3))
    with pytest.raises(ValueError):
        j2_potential(np.array([1.0, np.nan, 0.0]))
    with pytest.raises(ValueError):
        specific_mechanical_energy(np.ones(5))
    with pytest.raises(ValueError):
        j2_acceleration(np.array([7000.0, 1200.0, 800.0]), mu=-398600.4418)
    with pytest.raises(ValueError):
        j2_potential(np.array([7000.0, 1200.0, 800.0]), radius_earth=-6371.0)
    with pytest.raises(ValueError):
        j2_acceleration(np.array([7000.0, 1200.0, 800.0]), j2=np.nan)
    with pytest.raises(ValueError):
        relative_lz_drift(np.array([50000.0, 50001.0]), lz_floor_km2_s=0.0)


def test_nonzero_j2_acceleration_matches_independent_analytical_reference():
    position = np.array([7000.0, 1200.0, 800.0])
    expected = np.array([
        -0.007652167765629359,
        -0.0013118001883936044,
        -0.0008767877797991216,
    ])

    actual = j2_acceleration(position)
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=1e-14)
