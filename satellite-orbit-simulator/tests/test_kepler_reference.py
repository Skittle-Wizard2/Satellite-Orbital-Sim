import numpy as np
import pytest

from tests.reference.kepler import (
    EARTH_RADIUS_KM,
    MU_EARTH_KM3_S2,
    orbital_period,
    periapsis_radius,
    perifocal_state,
    perifocal_to_inertial_rotation,
    propagate_keplerian_ellipse,
    solve_kepler_newton,
    true_anomaly_to_eccentric_anomaly,
)


MINIMUM_ALTITUDE_MARGIN_KM = 200.0


@pytest.mark.parametrize(
    "a_km,e",
    [
        (7000.0, 0.0),
        (12000.0, 0.3),
        (140000.0, 0.95),
    ],
)
def test_benchmark_periapsis_is_outside_earth_surface_with_margin(a_km, e):
    periapsis = periapsis_radius(a_km, e)
    altitude = periapsis - EARTH_RADIUS_KM
    assert altitude >= MINIMUM_ALTITUDE_MARGIN_KM


def test_kepler_solver_residual_is_small_across_mean_anomalies():
    eccentricity = 0.95
    mean_anomalies = np.linspace(-np.pi, np.pi, 2001)

    eccentric_anomalies = solve_kepler_newton(mean_anomalies, eccentricity)
    mean_wrapped = (mean_anomalies + np.pi) % (2.0 * np.pi) - np.pi
    residual = (
        eccentric_anomalies
        - eccentricity * np.sin(eccentric_anomalies)
        - mean_wrapped
    )

    np.testing.assert_array_less(np.abs(residual), 1e-12)


@pytest.mark.parametrize("eccentricity", [0.0, 0.3, 0.95])
def test_true_anomaly_zero_matches_known_periapsis_state(eccentricity):
    a_km = 10000.0
    eccentric_anomaly = true_anomaly_to_eccentric_anomaly(0.0, eccentricity)
    position, velocity = perifocal_state(a_km, eccentricity, eccentric_anomaly)

    expected_position = np.array([[a_km * (1.0 - eccentricity), 0.0, 0.0]])
    expected_speed = np.sqrt(MU_EARTH_KM3_S2 / a_km) * np.sqrt(
        (1.0 + eccentricity) / (1.0 - eccentricity)
    )
    expected_velocity = np.array([[0.0, expected_speed, 0.0]])

    np.testing.assert_allclose(position, expected_position, rtol=1e-14, atol=1e-12)
    np.testing.assert_allclose(velocity, expected_velocity, rtol=1e-13, atol=1e-12)


def test_circular_orbit_period_and_reference_state():
    a_km = 7000.0
    eccentricity = 0.0
    period = orbital_period(a_km)
    times = np.linspace(0.0, period, 101)

    times_out, positions, velocities, states = propagate_keplerian_ellipse(
        a=a_km,
        e=eccentricity,
        inclination_rad=np.deg2rad(35.0),
        raan_rad=np.deg2rad(20.0),
        argument_of_periapsis_rad=np.deg2rad(50.0),
        true_anomaly0_rad=0.0,
        times=times,
    )

    radii = np.linalg.norm(positions, axis=1)
    speeds = np.linalg.norm(velocities, axis=1)
    np.testing.assert_allclose(radii, a_km, rtol=2e-13, atol=1e-10)
    np.testing.assert_allclose(speeds, np.sqrt(MU_EARTH_KM3_S2 / a_km), rtol=2e-13, atol=1e-12)
    np.testing.assert_allclose(states[:, :3], positions, rtol=1e-14, atol=1e-12)
    np.testing.assert_allclose(states[:, 3:], velocities, rtol=1e-14, atol=1e-12)
    np.testing.assert_allclose(times_out, times, rtol=0.0, atol=0.0)


def test_moderate_eccentricity_vis_viva_and_radius_at_true_anomaly():
    a_km = 12000.0
    eccentricity = 0.3
    true_anomaly = np.deg2rad(75.0)

    eccentric_anomaly = true_anomaly_to_eccentric_anomaly(true_anomaly, eccentricity)
    position, velocity = perifocal_state(a_km, eccentricity, eccentric_anomaly)

    radius = np.linalg.norm(position[0])
    speed_squared = np.dot(velocity[0], velocity[0])
    expected_radius = a_km * (1.0 - eccentricity**2) / (
        1.0 + eccentricity * np.cos(true_anomaly)
    )
    expected_speed_squared = MU_EARTH_KM3_S2 * (
        2.0 / expected_radius - 1.0 / a_km
    )

    assert radius == pytest.approx(expected_radius, rel=1e-13, abs=1e-9)
    assert speed_squared == pytest.approx(expected_speed_squared, rel=1e-13, abs=1e-12)


def test_high_eccentricity_period_progression_reaches_initial_state():
    a_km = 140000.0
    eccentricity = 0.95
    period = orbital_period(a_km)

    times, positions, velocities, states = propagate_keplerian_ellipse(
        a=a_km,
        e=eccentricity,
        inclination_rad=np.deg2rad(63.0),
        raan_rad=np.deg2rad(120.0),
        argument_of_periapsis_rad=np.deg2rad(25.0),
        true_anomaly0_rad=np.deg2rad(30.0),
        times=np.array([0.0, 0.25 * period, 0.5 * period, 0.75 * period, period]),
    )

    assert positions.shape == (5, 3)
    assert velocities.shape == (5, 3)
    assert states.shape == (5, 6)
    assert times[-1] == pytest.approx(period, rel=1e-14)
    assert np.isfinite(states).all()

    np.testing.assert_allclose(states[0, :], states[-1, :], rtol=1e-13, atol=1e-12)

    periapsis = periapsis_radius(a_km, eccentricity)
    altitude = periapsis - EARTH_RADIUS_KM
    assert altitude >= MINIMUM_ALTITUDE_MARGIN_KM


@pytest.mark.parametrize(
    "inclination,raan,argument_of_periapsis",
    [
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 90.0),
        (0.0, 90.0, 0.0),
        (0.0, 90.0, 90.0),
        (90.0, 0.0, 0.0),
        (90.0, 0.0, 90.0),
        (90.0, 90.0, 0.0),
        (90.0, 90.0, 90.0),
    ]
)
def test_perifocal_rotation_is_independent_and_right_handed(inclination, raan, argument_of_periapsis):
    rotation = perifocal_to_inertial_rotation(
        inclination_rad=np.deg2rad(inclination),
        raan_rad=np.deg2rad(raan),
        argument_of_periapsis_rad=np.deg2rad(argument_of_periapsis),
    )

    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.linalg.det(rotation), 1.0, rtol=1e-13, atol=1e-13)


def test_reference_rejects_invalid_orbits_and_times():
    with pytest.raises(ValueError):
        propagate_keplerian_ellipse(7000.0, 1.0, 0.0, 0.0, 0.0, 0.0, [0.0])
    with pytest.raises(ValueError):
        propagate_keplerian_ellipse(7000.0, -0.1, 0.0, 0.0, 0.0, 0.0, [0.0])
    with pytest.raises(ValueError):
        propagate_keplerian_ellipse(0.0, 0.1, 0.0, 0.0, 0.0, 0.0, [0.0])
    with pytest.raises(ValueError):
        propagate_keplerian_ellipse(7000.0, 0.1, 0.0, 0.0, 0.0, 0.0, [0.0, -1.0])
