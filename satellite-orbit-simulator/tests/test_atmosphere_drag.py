import numpy as np
import pytest

from datetime import datetime, timedelta, timezone

from simulation.atmosphere import (
    EARTH_ROTATION_RATE_RAD_S,
    DragProperties,
    ExponentialAtmosphere,
    NRLMSISE00Atmosphere,
    atmospheric_drag_acceleration,
    eci_to_ecef_position_km,
    eci_to_geodetic,
)
from simulation.integrator import propagate_orbit
from simulation.physics import EARTH_J2_REFERENCE_RADIUS, MU_EARTH


def orbit_state(altitude_km=250.0):
    radius = EARTH_J2_REFERENCE_RADIUS + altitude_km
    speed = np.sqrt(MU_EARTH / radius)
    return np.array([radius, 0.0, 0.0, 0.0, speed, 0.0])


def test_exponential_density_reference_monotonicity_and_nonnegativity():
    model = ExponentialAtmosphere()
    assert model.density_kg_m3(model.reference_altitude_km) == pytest.approx(4e-12)
    samples = [model.density_kg_m3(altitude) for altitude in (100, 200, 400, 800, 1000)]
    assert all(np.isfinite(samples))
    assert all(value >= 0.0 for value in samples)
    assert np.all(np.diff(samples) < 0.0)


@pytest.mark.parametrize("altitude", [-1.0, 99.999, 1000.001, np.nan, np.inf])
def test_exponential_density_rejects_altitude_outside_supported_domain(altitude):
    with pytest.raises(ValueError):
        ExponentialAtmosphere().density_kg_m3(altitude)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"reference_density_kg_m3": 0.0},
        {"reference_density_kg_m3": -1.0},
        {"scale_height_km": 0.0},
        {"minimum_altitude_km": -1.0},
        {"minimum_altitude_km": 200.0, "maximum_altitude_km": 100.0},
        {"reference_altitude_km": 50.0},
    ],
)
def test_exponential_density_rejects_invalid_model_parameters(kwargs):
    with pytest.raises(ValueError):
        ExponentialAtmosphere(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mass_kg": 0.0, "reference_area_m2": 1.0},
        {"mass_kg": 1.0, "reference_area_m2": 0.0},
        {"mass_kg": 1.0, "reference_area_m2": 1.0, "drag_coefficient": 0.0},
        {"mass_kg": np.nan, "reference_area_m2": 1.0},
    ],
)
def test_drag_properties_reject_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        DragProperties(**kwargs)


def test_drag_acceleration_matches_si_equation_and_opposes_relative_velocity():
    position = orbit_state()[:3]
    velocity = np.array([0.0, 8.0, 0.0])
    properties = DragProperties(mass_kg=100.0, reference_area_m2=2.0, drag_coefficient=2.2)
    density = ExponentialAtmosphere().density_kg_m3(250.0)
    actual = atmospheric_drag_acceleration(position, velocity, properties, earth_rotation_rate_rad_s=0.0)
    v_m_s = velocity * 1000.0
    expected_m_s2 = -0.5 * density * 2.2 * 2.0 / 100.0 * np.linalg.norm(v_m_s) * v_m_s
    np.testing.assert_allclose(actual, expected_m_s2 / 1000.0, rtol=1e-14, atol=0.0)
    assert np.dot(actual, velocity) < 0.0


def test_drag_is_zero_at_zero_relative_velocity_in_corotating_atmosphere():
    position = orbit_state()[:3]
    atmosphere_velocity = np.cross([0.0, 0.0, EARTH_ROTATION_RATE_RAD_S], position)
    actual = atmospheric_drag_acceleration(
        position, atmosphere_velocity, DragProperties(100.0, 2.0),
    )
    np.testing.assert_array_equal(actual, np.zeros(3))


def test_drag_scales_linearly_with_density_area_coefficient_and_inverse_mass():
    position = orbit_state()[:3]
    velocity = np.array([0.0, 7.5, 0.0])
    base_props = DragProperties(100.0, 2.0, 2.0)
    base_model = ExponentialAtmosphere()

    class ScaledDensity:
        def __init__(self, scale):
            self.scale = scale

        def density_kg_m3(self, altitude_km):
            return self.scale * base_model.density_kg_m3(altitude_km)

    base = atmospheric_drag_acceleration(position, velocity, base_props, ScaledDensity(1.0), 0.0)
    doubled_density = atmospheric_drag_acceleration(position, velocity, base_props, ScaledDensity(2.0), 0.0)
    doubled_area = atmospheric_drag_acceleration(position, velocity, DragProperties(100.0, 4.0, 2.0), base_model, 0.0)
    half_mass = atmospheric_drag_acceleration(position, velocity, DragProperties(50.0, 2.0, 2.0), base_model, 0.0)
    doubled_cd = atmospheric_drag_acceleration(position, velocity, DragProperties(100.0, 2.0, 4.0), base_model, 0.0)
    for result in (doubled_density, doubled_area, half_mass, doubled_cd):
        np.testing.assert_allclose(result, 2.0 * base, rtol=1e-14, atol=0.0)


def test_gravity_only_propagation_is_bitwise_unchanged_when_drag_is_omitted():
    state = orbit_state()
    baseline = propagate_orbit(state, 600.0, 30.0)
    explicit_none = propagate_orbit(state, 600.0, 30.0, force_model="two_body", drag_properties=None)
    for first, second in zip(baseline, explicit_none):
        np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("force_model", ["two_body", "j2"])
def test_drag_disabled_gravity_models_are_bitwise_unchanged(force_model):
    state = orbit_state()
    baseline = propagate_orbit(state, 1200.0, 60.0, force_model=force_model)
    explicit_none = propagate_orbit(state, 1200.0, 60.0, force_model=force_model, drag_properties=None)
    for first, second in zip(baseline, explicit_none):
        np.testing.assert_array_equal(first, second)


def test_density_model_cannot_be_passed_without_enabling_drag():
    with pytest.raises(ValueError, match="requires drag_properties"):
        propagate_orbit(orbit_state(), 60.0, 10.0, atmosphere_model=ExponentialAtmosphere())


def test_eci_to_ecef_preserves_rotation_axis_and_rotates_longitude_with_time():
    epoch = datetime(2024, 3, 20, 12, tzinfo=timezone.utc)
    position = np.array([7000.0, 1200.0, 900.0])
    ecef0 = eci_to_ecef_position_km(position, epoch)
    ecef1 = eci_to_ecef_position_km(position, epoch + timedelta(hours=1))
    np.testing.assert_allclose(np.linalg.norm(ecef0), np.linalg.norm(position), rtol=1e-14)
    assert ecef0[2] == pytest.approx(position[2])
    delta_lon = (np.degrees(np.arctan2(ecef1[1], ecef1[0]) - np.arctan2(ecef0[1], ecef0[0])) + 180.0) % 360.0 - 180.0
    assert delta_lon == pytest.approx(-15.0411, abs=0.002)


def test_eci_to_geodetic_returns_wgs84_polar_altitude():
    epoch = datetime(2024, 1, 1, tzinfo=timezone.utc)
    semi_minor = 6356.752314245
    latitude, longitude, altitude = eci_to_geodetic(np.array([0.0, 0.0, semi_minor + 400.0]), epoch)
    assert latitude == pytest.approx(90.0)
    assert longitude == pytest.approx(0.0)
    assert altitude == pytest.approx(400.0)


def test_nrlmsise00_requires_aware_epoch_and_valid_environmental_inputs():
    with pytest.raises(ValueError, match="timezone-aware"):
        NRLMSISE00Atmosphere(datetime(2024, 1, 1))
    for kwargs in ({"f107_sfu": 0.0}, {"f107a_sfu": 501.0}, {"ap_daily": 401.0}):
        with pytest.raises(ValueError):
            NRLMSISE00Atmosphere(datetime(2024, 1, 1, tzinfo=timezone.utc), **kwargs)
    with pytest.raises(ValueError, match="seven"):
        NRLMSISE00Atmosphere(
            datetime(2024, 1, 1, tzinfo=timezone.utc), ap_history=(4.0, 4.0),
        )


def test_nrlmsise00_returns_reproducible_total_mass_density_with_explicit_inputs():
    epoch = datetime(2024, 3, 20, 12, tzinfo=timezone.utc)
    model = NRLMSISE00Atmosphere(epoch, f107_sfu=140.0, f107a_sfu=140.0, ap_daily=4.0)
    position = np.array([7000.0, 0.0, 0.0])
    first = model.density_from_eci(position, 0.0)
    repeat = model.density_from_eci(position, 0.0)
    assert first > 0.0 and np.isfinite(first)
    assert first == pytest.approx(repeat, rel=0.0, abs=0.0)
    with pytest.raises(ValueError, match="requires latitude"):
        model.density_kg_m3(400.0)
    with pytest.raises(ValueError, match="altitude"):
        model.density_kg_m3(1000.1, latitude_deg=0.0, longitude_deg=0.0, datetime_utc=epoch)


def test_nrlmsise00_can_use_explicit_seven_value_storm_ap_history():
    epoch = datetime(2024, 3, 20, 12, tzinfo=timezone.utc)
    model = NRLMSISE00Atmosphere(epoch, ap_history=(4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0))
    density = model.density_from_eci(np.array([7000.0, 0.0, 0.0]), 0.0)
    assert np.isfinite(density) and density > 0.0


def test_rotating_atmosphere_energy_power_can_differ_from_relative_dissipation():
    position = orbit_state()[:3]
    slow_prograde_velocity = np.array([0.0, 0.1, 0.0])
    acceleration = atmospheric_drag_acceleration(
        position, slow_prograde_velocity, DragProperties(100.0, 2.0),
    )
    relative_velocity = slow_prograde_velocity - np.cross(
        [0.0, 0.0, EARTH_ROTATION_RATE_RAD_S], position,
    )
    assert np.dot(acceleration, relative_velocity) < 0.0
    assert np.dot(acceleration, slow_prograde_velocity) > 0.0


def test_nrlmsise00_drag_can_be_used_in_cartesian_propagation():
    epoch = datetime(2024, 3, 20, 12, tzinfo=timezone.utc)
    model = NRLMSISE00Atmosphere(epoch, f107_sfu=140.0, f107a_sfu=140.0, ap_daily=4.0)
    times, states = propagate_orbit(
        orbit_state(altitude_km=250.0), 180.0, 30.0,
        drag_properties=DragProperties(100.0, 2.0), atmosphere_model=model,
    )
    assert times[-1] == pytest.approx(180.0)
    assert np.all(np.isfinite(states))


def test_propagator_can_stop_and_return_state_at_altitude_event():
    state = orbit_state(altitude_km=250.0)
    state[3:] = np.array([-0.3, 0.0, 0.0])
    times, states = propagate_orbit(
        state, 10.0, 1.0, stop_altitude_km=249.0,
    )
    assert times[-1] < 10.0
    assert np.linalg.norm(states[-1, :3]) - EARTH_J2_REFERENCE_RADIUS == pytest.approx(249.0, abs=1e-7)


def test_altitude_stop_rejects_invalid_or_already_crossed_threshold():
    with pytest.raises(ValueError, match="nonnegative"):
        propagate_orbit(orbit_state(), 10.0, 1.0, stop_altitude_km=-1.0)
    with pytest.raises(ValueError, match="above stop_altitude"):
        propagate_orbit(orbit_state(), 10.0, 1.0, stop_altitude_km=250.0)


def test_drag_and_j2_can_be_combined_without_nonfinite_states_and_reduce_energy():
    state = orbit_state(altitude_km=250.0)
    properties = DragProperties(mass_kg=100.0, reference_area_m2=2.0, drag_coefficient=2.2)
    model = ExponentialAtmosphere()
    times, states = propagate_orbit(
        state, 6.0 * 3600.0, 300.0, force_model="j2", drag_properties=properties,
        atmosphere_model=model, rtol=1e-9, atol=np.array([1e-8] * 3 + [1e-11] * 3),
    )
    assert np.all(np.isfinite(states))
    radii = np.linalg.norm(states[:, :3], axis=1)
    energies = 0.5 * np.sum(states[:, 3:] ** 2, axis=1) - MU_EARTH / radii
    assert energies[-1] < energies[0]
    assert radii[-1] > EARTH_J2_REFERENCE_RADIUS + model.minimum_altitude_km
    assert times[-1] == pytest.approx(6.0 * 3600.0)


def test_drag_changes_trajectory_relative_to_j2_only():
    state = orbit_state()
    args = dict(duration=1800.0, time_step=30.0, force_model="j2")
    _, gravity_states = propagate_orbit(state, **args)
    _, drag_states = propagate_orbit(
        state, **args, drag_properties=DragProperties(100.0, 2.0),
    )
    assert np.linalg.norm(drag_states[-1, 3:] - gravity_states[-1, 3:]) > 0.0
