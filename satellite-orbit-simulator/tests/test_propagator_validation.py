"""Independent numerical validation of the production two-body propagator.

Units:
- Semi-major axis and position: km
- Time: s
- Velocity: km/s

The expected states come exclusively from tests/reference/kepler.py.  This
module does not import or call production orbital-element conversion.
"""

from dataclasses import dataclass

import numpy as np
import pytest

from simulation.integrator import propagate_orbit
from tests.reference.kepler import (
    EARTH_RADIUS_KM,
    orbital_period,
    periapsis_radius,
    propagate_keplerian_ellipse,
)


@dataclass(frozen=True)
class OrbitBenchmark:
    name: str
    semi_major_axis_km: float
    eccentricity: float
    periods: int


CIRCULAR = OrbitBenchmark("circular", 7000.0, 0.0, 3)
MODERATE = OrbitBenchmark("moderate", 12000.0, 0.3, 5)
HIGH_ECCENTRICITY = OrbitBenchmark("high_eccentricity", 140000.0, 0.95, 2)

INCLINATION_RAD = np.deg2rad(35.0)
RAAN_RAD = np.deg2rad(20.0)
ARGUMENT_OF_PERIAPSIS_RAD = np.deg2rad(50.0)
TRUE_ANOMALY0_RAD = np.deg2rad(30.0)


@dataclass(frozen=True)
class ErrorMetrics:
    position_rms_km: float
    position_max_km: float
    velocity_rms_km_s: float
    velocity_max_km_s: float


def benchmark_initial_and_expected_states(
    benchmark: OrbitBenchmark,
    time_step_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a production/reference comparison on one identical timestamp grid."""
    period_s = orbital_period(benchmark.semi_major_axis_km)
    duration_s = benchmark.periods * period_s

    periapsis_km = periapsis_radius(
        benchmark.semi_major_axis_km,
        benchmark.eccentricity,
    )
    if periapsis_km - EARTH_RADIUS_KM <= 200.0:
        raise AssertionError(
            f"{benchmark.name} periapsis altitude is not at least 200 km"
        )

    num_steps = max(1, int(np.ceil(duration_s / time_step_s)))
    timestamps = np.linspace(0.0, duration_s, num_steps + 1)

    reference_times, reference_positions, reference_velocities, reference_states = (
        propagate_keplerian_ellipse(
            benchmark.semi_major_axis_km,
            benchmark.eccentricity,
            INCLINATION_RAD,
            RAAN_RAD,
            ARGUMENT_OF_PERIAPSIS_RAD,
            TRUE_ANOMALY0_RAD,
            timestamps,
        )
    )

    numerical_times, numerical_states = propagate_orbit(
        reference_states[0],
        duration_s,
        time_step_s,
    )

    np.testing.assert_array_equal(numerical_times, reference_times)
    np.testing.assert_array_equal(numerical_times, timestamps)
    return (
        numerical_times,
        numerical_states,
        reference_positions,
        reference_velocities,
        reference_states,
    )


def calculate_error_metrics(
    numerical_states: np.ndarray,
    reference_positions: np.ndarray,
    reference_velocities: np.ndarray,
) -> ErrorMetrics:
    position_errors_km = np.linalg.norm(
        numerical_states[:, :3] - reference_positions,
        axis=1,
    )
    velocity_errors_km_s = np.linalg.norm(
        numerical_states[:, 3:] - reference_velocities,
        axis=1,
    )

    return ErrorMetrics(
        position_rms_km=float(np.sqrt(np.mean(position_errors_km**2))),
        position_max_km=float(np.max(position_errors_km)),
        velocity_rms_km_s=float(np.sqrt(np.mean(velocity_errors_km_s**2))),
        velocity_max_km_s=float(np.max(velocity_errors_km_s)),
    )


def test_circular_orbit_matches_analytical_reference():
    period_s = orbital_period(CIRCULAR.semi_major_axis_km)
    timestamps, numerical, reference_positions, reference_velocities, _ = (
        benchmark_initial_and_expected_states(CIRCULAR, period_s / 100.0)
    )
    metrics = calculate_error_metrics(
        numerical,
        reference_positions,
        reference_velocities,
    )

    assert np.isfinite(numerical).all()
    assert timestamps[0] == 0.0
    assert timestamps[-1] == pytest.approx(CIRCULAR.periods * period_s)

    # Measured three-period baseline: 1.382e-4 km RMS and
    # 3.447e-4 km maximum position error. Velocity is 1.499e-7 km/s RMS
    # and 3.705e-7 km/s maximum. Limits retain roughly a 3x margin.
    assert metrics.position_rms_km < 5.0e-4
    assert metrics.position_max_km < 1.0e-3
    assert metrics.velocity_rms_km_s < 5.0e-7
    assert metrics.velocity_max_km_s < 1.0e-6


def test_moderate_eccentricity_matches_analytical_reference():
    period_s = orbital_period(MODERATE.semi_major_axis_km)
    timestamps, numerical, reference_positions, reference_velocities, _ = (
        benchmark_initial_and_expected_states(MODERATE, period_s / 100.0)
    )
    metrics = calculate_error_metrics(
        numerical,
        reference_positions,
        reference_velocities,
    )

    assert np.isfinite(numerical).all()
    assert timestamps[-1] == pytest.approx(MODERATE.periods * period_s)

    # Measured baseline: approximately 7.15e-4 km RMS and 2.24e-3 km maximum.
    assert metrics.position_rms_km < 2.0e-3
    assert metrics.position_max_km < 5.0e-3
    assert metrics.velocity_rms_km_s < 1.0e-6
    assert metrics.velocity_max_km_s < 3.0e-6


def test_high_eccentricity_matches_analytical_reference():
    period_s = orbital_period(HIGH_ECCENTRICITY.semi_major_axis_km)
    timestamps, numerical, reference_positions, reference_velocities, _ = (
        benchmark_initial_and_expected_states(HIGH_ECCENTRICITY, period_s / 100.0)
    )
    metrics = calculate_error_metrics(
        numerical,
        reference_positions,
        reference_velocities,
    )

    assert np.isfinite(numerical).all()
    assert timestamps[-1] == pytest.approx(HIGH_ECCENTRICITY.periods * period_s)

    # Measured baseline for two periods: approximately 3.09e-3 km RMS and
    # 2.47e-2 km maximum position error.  Velocity remained below 1.73e-5 km/s.
    assert metrics.position_rms_km < 1.0e-2
    assert metrics.position_max_km < 8.0e-2
    assert metrics.velocity_rms_km_s < 5.0e-6
    assert metrics.velocity_max_km_s < 5.0e-5


def test_output_sampling_does_not_change_underlying_solution():
    period_s = orbital_period(MODERATE.semi_major_axis_km)
    duration_s = 3.0 * period_s

    _, coarse_states, _, _, coarse_reference = benchmark_initial_and_expected_states(
        OrbitBenchmark("moderate", 12000.0, 0.3, 3),
        period_s / 100.0,
    )
    fine_times, fine_states, _, _, fine_reference = benchmark_initial_and_expected_states(
        OrbitBenchmark("moderate", 12000.0, 0.3, 3),
        period_s / 400.0,
    )

    coarse_times = np.linspace(0.0, duration_s, len(coarse_states))

    for coarse_index, timestamp in enumerate(coarse_times):
        matches = np.flatnonzero(np.abs(fine_times - timestamp) < 1e-9)
        if matches.size != 1:
            raise AssertionError(
                f"missing or duplicate fine-grid timestamp at {timestamp:.12e} s"
            )
        fine_index = int(matches[0])

        position_difference = np.linalg.norm(
            fine_states[fine_index, :3] - coarse_states[coarse_index, :3]
        )
        velocity_difference = np.linalg.norm(
            fine_states[fine_index, 3:] - coarse_states[coarse_index, 3:]
        )
        assert position_difference < 5.0e-9
        assert velocity_difference < 5.0e-12
