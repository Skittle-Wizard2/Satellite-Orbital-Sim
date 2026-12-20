"""Production J2 propagation checked against independent force diagnostics."""

import numpy as np
import pytest

from simulation.integrator import propagate_orbit
from simulation.physics import j2_acceleration
from tests.reference.j2 import (
    EARTH_RADIUS_KM,
    J2_EARTH,
    MU_EARTH_KM3_S2,
    j2_acceleration as reference_j2_acceleration,
    lz_angular_momentum,
    relative_energy_drift,
    specific_mechanical_energy,
)
from tests.reference.kepler import propagate_keplerian_ellipse


def test_production_j2_acceleration_matches_independent_reference():
    positions = (
        np.array([7000.0, 1200.0, 800.0]),
        np.array([7000.0, -1200.0, 0.0]),
        np.array([0.0, 0.0, 7000.0]),
    )
    for position in positions:
        np.testing.assert_allclose(
            j2_acceleration(position), reference_j2_acceleration(position),
            rtol=2e-14, atol=2e-14,
        )


def test_j2_propagation_conserves_energy_and_z_angular_momentum():
    _, _, _, initial_states = propagate_keplerian_ellipse(
        7000.0, 0.01, np.deg2rad(50.0), np.deg2rad(20.0),
        np.deg2rad(40.0), np.deg2rad(10.0), np.array([0.0]),
    )
    initial_state = initial_states[0]
    times, states = propagate_orbit(
        initial_state, 5.0 * 86400.0, 120.0, force_model="j2",
        rtol=1e-11, atol=1e-13,
    )

    energy = np.array([specific_mechanical_energy(state) for state in states])
    lz = np.array([lz_angular_momentum(state) for state in states])
    assert times[-1] == pytest.approx(5.0 * 86400.0)
    assert relative_energy_drift(energy) < 2e-9
    assert np.max(np.abs(lz - lz[0])) / abs(lz[0]) < 1e-9

    angular_momentum = np.cross(states[:, :3], states[:, 3:])
    assert np.linalg.norm(angular_momentum[-1] - angular_momentum[0]) > 1e-3


def test_j2_secular_raan_precession_matches_first_order_theory():
    semi_major_axis = 7000.0
    eccentricity = 0.01
    inclination = np.deg2rad(50.0)
    _, _, _, initial_states = propagate_keplerian_ellipse(
        semi_major_axis, eccentricity, inclination, np.deg2rad(20.0),
        np.deg2rad(40.0), np.deg2rad(10.0), np.array([0.0]),
    )
    duration = 5.0 * 86400.0
    times, states = propagate_orbit(
        initial_states[0], duration, 120.0, force_model="j2",
    )
    h = np.cross(states[:, :3], states[:, 3:])
    raan = np.unwrap(np.arctan2(h[:, 0], -h[:, 1]))
    measured_rate = np.polyfit(times, raan, 1)[0]

    mean_motion = np.sqrt(MU_EARTH_KM3_S2 / semi_major_axis**3)
    semilatus_rectum = semi_major_axis * (1.0 - eccentricity**2)
    expected_rate = (
        -1.5 * mean_motion * J2_EARTH
        * (EARTH_RADIUS_KM / semilatus_rectum)**2 * np.cos(inclination)
    )
    assert measured_rate == pytest.approx(expected_rate, rel=0.02)


@pytest.mark.parametrize("force_model", ["", "j3", "J2"])
def test_unknown_force_model_is_rejected(force_model):
    with pytest.raises(ValueError, match="force_model"):
        propagate_orbit(np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0]), 10.0, 1.0, force_model)
