"""Conservation-law validation for the production two-body propagator.

Units:
- Position: km
- Velocity: km/s
- Specific energy: km^2/s^2
- Specific angular momentum: km^2/s

This module uses the independent Kepler reference only to construct valid initial
states and timestamp grids. It calculates invariants directly from propagated
production states and does not import production orbital-element conversion.
"""

from dataclasses import dataclass

import numpy as np
import pytest

from simulation.integrator import propagate_orbit
from tests.reference.kepler import (
    EARTH_RADIUS_KM,
    MU_EARTH_KM3_S2,
    orbital_period,
    periapsis_radius,
    propagate_keplerian_ellipse,
)


INCLINATION_RAD = np.deg2rad(35.0)
RAAN_RAD = np.deg2rad(20.0)
ARGUMENT_OF_PERIAPSIS_RAD = np.deg2rad(50.0)
TRUE_ANOMALY0_RAD = np.deg2rad(30.0)
MINIMUM_PERIAPSIS_ALTITUDE_KM = 200.0


@dataclass(frozen=True)
class ConservationBenchmark:
    name: str
    semi_major_axis_km: float
    eccentricity: float
    orbital_periods: int


@dataclass(frozen=True)
class ConservationMetrics:
    initial_energy_km2_s2: float
    max_absolute_energy_deviation_km2_s2: float
    max_relative_energy_deviation: float
    initial_angular_momentum_km2_s: float
    max_relative_angular_momentum_magnitude_deviation: float
    max_angular_momentum_direction_deviation_deg: float


CIRCULAR = ConservationBenchmark("circular", 7000.0, 0.0, 3)
MODERATE = ConservationBenchmark("moderate", 12000.0, 0.3, 5)
HIGH_ECCENTRICITY = ConservationBenchmark("high_eccentricity", 140000.0, 0.95, 2)


def propagate_benchmark(benchmark: ConservationBenchmark) -> tuple[np.ndarray, np.ndarray]:
    """Propagate one benchmark and return identical-timestamp production states."""
    periapsis_km = periapsis_radius(
        benchmark.semi_major_axis_km,
        benchmark.eccentricity,
    )
    altitude_km = periapsis_km - EARTH_RADIUS_KM
    if altitude_km < MINIMUM_PERIAPSIS_ALTITUDE_KM:
        raise AssertionError(
            f"{benchmark.name} periapsis altitude is {altitude_km:.3f} km; "
            f"required at least {MINIMUM_PERIAPSIS_ALTITUDE_KM:.1f} km"
        )

    period_s = orbital_period(benchmark.semi_major_axis_km)
    duration_s = benchmark.orbital_periods * period_s
    time_step_s = period_s / 100.0
    num_steps = int(np.ceil(duration_s / time_step_s))
    timestamps = np.linspace(0.0, duration_s, num_steps + 1)

    _, _, _, reference_states = propagate_keplerian_ellipse(
        benchmark.semi_major_axis_km,
        benchmark.eccentricity,
        INCLINATION_RAD,
        RAAN_RAD,
        ARGUMENT_OF_PERIAPSIS_RAD,
        TRUE_ANOMALY0_RAD,
        timestamps,
    )

    numerical_times, numerical_states = propagate_orbit(
        reference_states[0],
        duration_s,
        time_step_s,
    )
    np.testing.assert_array_equal(numerical_times, timestamps)
    return numerical_times, numerical_states


def calculate_conservation_metrics(states: np.ndarray) -> ConservationMetrics:
    """Calculate specific energy and angular-momentum conservation metrics."""
    positions = states[:, :3]
    velocities = states[:, 3:]

    radii = np.linalg.norm(positions, axis=1)
    if np.any(radii == 0.0):
        raise AssertionError("A propagated state contains a zero-length position")

    speeds_squared = np.einsum("ij,ij->i", velocities, velocities)
    energy = 0.5 * speeds_squared - MU_EARTH_KM3_S2 / radii

    angular_momentum = np.cross(positions, velocities)
    angular_momentum_magnitude = np.linalg.norm(angular_momentum, axis=1)
    if np.any(angular_momentum_magnitude == 0.0):
        raise AssertionError("A propagated state has zero angular momentum")

    initial_energy = float(energy[0])
    absolute_energy_deviation = np.abs(energy - initial_energy)
    relative_energy_deviation = absolute_energy_deviation / max(
        abs(initial_energy),
        np.finfo(float).eps,
    )

    initial_h_magnitude = float(angular_momentum_magnitude[0])
    relative_h_magnitude_deviation = (
        np.abs(angular_momentum_magnitude - initial_h_magnitude)
        / initial_h_magnitude
    )

    initial_h_direction = angular_momentum[0] / initial_h_magnitude
    h_directions = angular_momentum / angular_momentum_magnitude[:, np.newaxis]
    direction_cosines = np.clip(h_directions @ initial_h_direction, -1.0, 1.0)
    direction_angles_rad = np.arccos(direction_cosines)

    return ConservationMetrics(
        initial_energy_km2_s2=initial_energy,
        max_absolute_energy_deviation_km2_s2=float(np.max(absolute_energy_deviation)),
        max_relative_energy_deviation=float(np.max(relative_energy_deviation)),
        initial_angular_momentum_km2_s=initial_h_magnitude,
        max_relative_angular_momentum_magnitude_deviation=float(
            np.max(relative_h_magnitude_deviation)
        ),
        max_angular_momentum_direction_deviation_deg=float(
            np.degrees(np.max(direction_angles_rad))
        ),
    )


@pytest.mark.parametrize(
    "benchmark",
    [CIRCULAR, MODERATE, HIGH_ECCENTRICITY],
)
def test_two_body_conservation_laws(benchmark: ConservationBenchmark):
    times, states = propagate_benchmark(benchmark)
    metrics = calculate_conservation_metrics(states)

    assert np.isfinite(times).all()
    assert np.isfinite(states).all()
    assert times[0] == 0.0
    assert times[-1] == pytest.approx(
        benchmark.orbital_periods
        * orbital_period(benchmark.semi_major_axis_km),
        rel=1e-14,
    )

    if benchmark is CIRCULAR:
        # Measured baseline over three periods:
        # 1.241e-7 km^2/s^2 absolute energy deviation; 4.360e-9 relative.
        # 2.180e-9 relative h magnitude; 1.207e-6 degrees direction deviation.
        assert metrics.max_absolute_energy_deviation_km2_s2 < 5.0e-7
        assert metrics.max_relative_energy_deviation < 2.0e-8
        assert metrics.max_relative_angular_momentum_magnitude_deviation < 1.0e-8
        assert metrics.max_angular_momentum_direction_deviation_deg < 5.0e-6
    elif benchmark is MODERATE:
        # Measured baseline over five periods:
        # 9.372e-8 km^2/s^2 absolute energy deviation; 5.643e-9 relative.
        # 3.320e-9 relative h magnitude; 1.479e-6 degrees direction deviation.
        assert metrics.max_absolute_energy_deviation_km2_s2 < 5.0e-7
        assert metrics.max_relative_energy_deviation < 2.0e-8
        assert metrics.max_relative_angular_momentum_magnitude_deviation < 1.0e-8
        assert metrics.max_angular_momentum_direction_deviation_deg < 5.0e-6
    else:
        # Measured baseline over two periods:
        # 1.813e-8 km^2/s^2 absolute energy deviation; 1.274e-8 relative.
        # 4.067e-9 relative h magnitude; 1.207e-6 degrees direction deviation.
        assert metrics.max_absolute_energy_deviation_km2_s2 < 1.0e-7
        assert metrics.max_relative_energy_deviation < 5.0e-8
        assert metrics.max_relative_angular_momentum_magnitude_deviation < 2.0e-8
        assert metrics.max_angular_momentum_direction_deviation_deg < 5.0e-6


def test_initial_and_terminal_conservation_values_are_recordable():
    """Ensure all requested report fields are present and finite."""
    for benchmark in (CIRCULAR, MODERATE, HIGH_ECCENTRICITY):
        _, states = propagate_benchmark(benchmark)
        metrics = calculate_conservation_metrics(states)

        assert np.isfinite(metrics.initial_energy_km2_s2)
        assert np.isfinite(metrics.max_absolute_energy_deviation_km2_s2)
        assert np.isfinite(metrics.max_relative_energy_deviation)
        assert np.isfinite(metrics.initial_angular_momentum_km2_s)
        assert np.isfinite(metrics.max_relative_angular_momentum_magnitude_deviation)
        assert np.isfinite(metrics.max_angular_momentum_direction_deviation_deg)
