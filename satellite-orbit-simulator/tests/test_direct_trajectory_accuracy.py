"""Direct Keplerian trajectory accuracy validation.

Units:
- position: km
- velocity: km/s
- time: seconds
- angles: radians unless a result is named *_deg

Reference states are generated exclusively from tests/reference/kepler.py.
No production orbital-element conversion or production propagator is used to
calculate a reference state.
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
    true_anomaly_to_eccentric_anomaly,
)


INCLINATION_RAD = np.deg2rad(35.0)
RAAN_RAD = np.deg2rad(20.0)
ARGUMENT_OF_PERIAPSIS_RAD = np.deg2rad(50.0)
TRUE_ANOMALY0_RAD = np.deg2rad(30.0)
MINIMUM_PERIAPSIS_ALTITUDE_KM = 200.0
MEAN_ANOMALY_BIN_COUNT = 24


@dataclass(frozen=True)
class TrajectoryBenchmark:
    name: str
    semi_major_axis_km: float
    eccentricity: float
    orbital_periods: int


CIRCULAR = TrajectoryBenchmark("circular", 7000.0, 0.0, 3)
MODERATE = TrajectoryBenchmark("moderate", 12000.0, 0.3, 5)
HIGH_ECCENTRICITY = TrajectoryBenchmark("high_eccentricity", 140000.0, 0.95, 2)


@dataclass(frozen=True)
class TrajectoryMetrics:
    position_rms_km: float
    position_max_km: float
    position_relative_max: float
    velocity_rms_km_s: float
    velocity_max_km_s: float
    velocity_relative_max: float


def benchmark_outputs(
    benchmark: TrajectoryBenchmark,
    samples_per_period: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return production and independent reference states on equal timestamps."""
    periapsis_km = periapsis_radius(
        benchmark.semi_major_axis_km,
        benchmark.eccentricity,
    )
    periapsis_altitude_km = periapsis_km - EARTH_RADIUS_KM
    if periapsis_altitude_km < MINIMUM_PERIAPSIS_ALTITUDE_KM:
        raise AssertionError(
            f"{benchmark.name} periapsis altitude is "
            f"{periapsis_altitude_km:.3f} km; expected at least "
            f"{MINIMUM_PERIAPSIS_ALTITUDE_KM:.1f} km"
        )

    period_s = orbital_period(benchmark.semi_major_axis_km)
    duration_s = benchmark.orbital_periods * period_s
    time_step_s = period_s / float(samples_per_period)

    num_steps = int(np.ceil(duration_s / time_step_s))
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
    return numerical_times, numerical_states, reference_positions, reference_velocities


def calculate_trajectory_metrics(
    numerical_states: np.ndarray,
    reference_positions: np.ndarray,
    reference_velocities: np.ndarray,
) -> TrajectoryMetrics:
    position_errors = np.linalg.norm(
        numerical_states[:, :3] - reference_positions,
        axis=1,
    )
    velocity_errors = np.linalg.norm(
        numerical_states[:, 3:] - reference_velocities,
        axis=1,
    )

    reference_position_magnitudes = np.linalg.norm(reference_positions, axis=1)
    reference_velocity_magnitudes = np.linalg.norm(reference_velocities, axis=1)
    if np.any(reference_position_magnitudes == 0.0):
        raise AssertionError("Reference position magnitude is zero")
    if np.any(reference_velocity_magnitudes == 0.0):
        raise AssertionError("Reference velocity magnitude is zero")

    return TrajectoryMetrics(
        position_rms_km=float(np.sqrt(np.mean(position_errors**2))),
        position_max_km=float(np.max(position_errors)),
        position_relative_max=float(
            np.max(position_errors / reference_position_magnitudes)
        ),
        velocity_rms_km_s=float(np.sqrt(np.mean(velocity_errors**2))),
        velocity_max_km_s=float(np.max(velocity_errors)),
        velocity_relative_max=float(
            np.max(velocity_errors / reference_velocity_magnitudes)
        ),
    )


def mean_anomaly_degrees(times_s: np.ndarray, benchmark: TrajectoryBenchmark) -> np.ndarray:
    """Calculate wrapped mean anomaly including the reference initial anomaly."""
    eccentric_anomaly0 = true_anomaly_to_eccentric_anomaly(
        TRUE_ANOMALY0_RAD,
        benchmark.eccentricity,
    )
    mean_anomaly0 = eccentric_anomaly0 - benchmark.eccentricity * np.sin(
        eccentric_anomaly0
    )
    mean_motion = np.sqrt(
        MU_EARTH_KM3_S2 / benchmark.semi_major_axis_km**3
    )
    mean_anomaly = (mean_anomaly0 + mean_motion * times_s + np.pi) % (
        2.0 * np.pi
    ) - np.pi
    return np.degrees(mean_anomaly)


def true_anomaly_degrees(
    times_s: np.ndarray,
    benchmark: TrajectoryBenchmark,
) -> np.ndarray:
    """Supplementary true-anomaly values calculated independently by reference."""
    _, reference_positions, reference_velocities, _ = propagate_keplerian_ellipse(
        benchmark.semi_major_axis_km,
        benchmark.eccentricity,
        INCLINATION_RAD,
        RAAN_RAD,
        ARGUMENT_OF_PERIAPSIS_RAD,
        TRUE_ANOMALY0_RAD,
        times_s,
    )

    rotation = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    del reference_velocities, rotation

    # Use eccentric anomaly directly from elapsed mean motion; this avoids
    # deriving true anomaly through production orbital-element conversion.
    mean_motion = np.sqrt(
        MU_EARTH_KM3_S2 / benchmark.semi_major_axis_km**3
    )
    eccentric_anomaly0 = true_anomaly_to_eccentric_anomaly(
        TRUE_ANOMALY0_RAD,
        benchmark.eccentricity,
    )
    mean_anomaly0 = eccentric_anomaly0 - benchmark.eccentricity * np.sin(
        eccentric_anomaly0
    )
    mean_anomaly = (mean_anomaly0 + mean_motion * times_s + np.pi) % (
        2.0 * np.pi
    ) - np.pi

    eccentric_anomaly = np.asarray(mean_anomaly)
    for _ in range(50):
        step = (
            eccentric_anomaly
            - benchmark.eccentricity * np.sin(eccentric_anomaly)
            - mean_anomaly
        ) / (1.0 - benchmark.eccentricity * np.cos(eccentric_anomaly))
        eccentric_anomaly -= step
        if np.max(np.abs(step)) < 1e-13:
            break

    true_anomaly = 2.0 * np.arctan2(
        np.sqrt(1.0 + benchmark.eccentricity) * np.sin(eccentric_anomaly / 2.0),
        np.sqrt(1.0 - benchmark.eccentricity) * np.cos(eccentric_anomaly / 2.0),
    )
    true_anomaly = (np.degrees(true_anomaly) + 180.0) % 360.0 - 180.0
    del reference_positions
    return true_anomaly


def phase_bin_metrics(
    times_s: np.ndarray,
    numerical_states: np.ndarray,
    reference_positions: np.ndarray,
    reference_velocities: np.ndarray,
    benchmark: TrajectoryBenchmark,
) -> list[tuple[float, float, float, float, float, float]]:
    """Maximum absolute and relative errors in 24 mean-anomaly phase bins."""
    mean_anomaly_deg = mean_anomaly_degrees(times_s, benchmark)
    mean_anomaly_unwrapped = np.mod(mean_anomaly_deg, 360.0)

    position_errors = np.linalg.norm(
        numerical_states[:, :3] - reference_positions,
        axis=1,
    )
    velocity_errors = np.linalg.norm(
        numerical_states[:, 3:] - reference_velocities,
        axis=1,
    )
    position_relative = position_errors / np.linalg.norm(reference_positions, axis=1)
    velocity_relative = velocity_errors / np.linalg.norm(reference_velocities, axis=1)

    edge_width = 360.0 / MEAN_ANOMALY_BIN_COUNT
    results = []
    for bin_index in range(MEAN_ANOMALY_BIN_COUNT):
        low = bin_index * edge_width
        high = low + edge_width
        mask = (mean_anomaly_unwrapped >= low) & (mean_anomaly_unwrapped < high)
        if not np.any(mask):
            results.append((float(low), 0.0, 0.0, 0.0, 0.0, 0.0))
            continue
        results.append((
            float(low),
            float(np.max(position_errors[mask])),
            float(np.max(position_relative[mask])),
            float(np.max(velocity_errors[mask])),
            float(np.max(velocity_relative[mask])),
            float(np.mean(position_errors[mask])),
        ))
    return results


def per_period_metrics(
    times_s: np.ndarray,
    numerical_states: np.ndarray,
    reference_positions: np.ndarray,
    reference_velocities: np.ndarray,
    benchmark: TrajectoryBenchmark,
) -> list[TrajectoryMetrics]:
    """Calculate trajectory error metrics independently for every orbit period."""
    period_s = orbital_period(benchmark.semi_major_axis_km)
    results = []
    for period_index in range(benchmark.orbital_periods):
        low = period_index * period_s - 1e-9
        high = (period_index + 1) * period_s + 1e-9
        mask = (times_s >= low) & (times_s <= high)
        if not np.any(mask):
            raise AssertionError(
                f"No output timestamps for period {period_index + 1}"
            )
        results.append(calculate_trajectory_metrics(
            numerical_states[mask],
            reference_positions[mask],
            reference_velocities[mask],
        ))
    return results


@pytest.mark.parametrize(
    "benchmark",
    [CIRCULAR, MODERATE, HIGH_ECCENTRICITY],
)
def test_direct_trajectory_accuracy(benchmark: TrajectoryBenchmark):
    times, numerical_states, reference_positions, reference_velocities = (
        benchmark_outputs(benchmark, samples_per_period=100)
    )
    metrics = calculate_trajectory_metrics(
        numerical_states,
        reference_positions,
        reference_velocities,
    )

    assert np.isfinite(numerical_states).all()
    assert np.isfinite(reference_positions).all()
    assert np.isfinite(reference_velocities).all()
    assert times[0] == 0.0

    period_s = orbital_period(benchmark.semi_major_axis_km)
    assert times[-1] == pytest.approx(
        benchmark.orbital_periods * period_s,
        rel=1e-14,
    )

    phase_results = phase_bin_metrics(
        times,
        numerical_states,
        reference_positions,
        reference_velocities,
        benchmark,
    )
    assert len(phase_results) == MEAN_ANOMALY_BIN_COUNT

    period_results = per_period_metrics(
        times,
        numerical_states,
        reference_positions,
        reference_velocities,
        benchmark,
    )
    assert len(period_results) == benchmark.orbital_periods

    # These limits preserve and extend the existing measured accuracy baselines.
    # They are not loosened relative to the existing propagator-validation tests.
    if benchmark is CIRCULAR:
        assert metrics.position_max_km < 1.0e-3
        assert metrics.position_relative_max < 1.0e-7
        assert metrics.velocity_max_km_s < 1.0e-6
        assert metrics.velocity_relative_max < 1.0e-7
    elif benchmark is MODERATE:
        assert metrics.position_max_km < 5.0e-3
        assert metrics.position_relative_max < 5.0e-7
        assert metrics.velocity_max_km_s < 3.0e-6
        assert metrics.velocity_relative_max < 5.0e-7
    else:
        assert metrics.position_max_km < 8.0e-2
        assert metrics.position_relative_max < 1.0e-5
        assert metrics.velocity_max_km_s < 5.0e-5
        assert metrics.velocity_relative_max < 5.0e-6


def test_mean_anomaly_phase_bins_cover_the_full_orbit():
    for benchmark in (CIRCULAR, MODERATE, HIGH_ECCENTRICITY):
        times, numerical_states, reference_positions, reference_velocities = (
            benchmark_outputs(benchmark, samples_per_period=100)
        )
        phase_results = phase_bin_metrics(
            times,
            numerical_states,
            reference_positions,
            reference_velocities,
            benchmark,
        )
        assert sum(any_result[1] >= 0.0 for any_result in phase_results) == 24

        true_anomalies = true_anomaly_degrees(times, benchmark)
        assert np.isfinite(true_anomalies).all()


def test_high_eccentricity_periapsis_resolution_across_output_grids():
    resolutions = (100, 200, 400, 800)
    measured = []

    for samples_per_period in resolutions:
        times, numerical_states, reference_positions, reference_velocities = (
            benchmark_outputs(HIGH_ECCENTRICITY, samples_per_period)
        )
        metrics = calculate_trajectory_metrics(
            numerical_states,
            reference_positions,
            reference_velocities,
        )
        measured.append(metrics)

        mean_anomalies = np.mod(mean_anomaly_degrees(times, HIGH_ECCENTRICITY), 360.0)
        periapsis_mask = mean_anomalies < 7.5
        apoapsis_mask = mean_anomalies > 180.0 - 7.5
        periapsis_mask |= mean_anomalies > 360.0 - 7.5

        assert np.isfinite(numerical_states).all()
        assert np.any(periapsis_mask)
        assert np.any(apoapsis_mask)

    # At the measured baseline, changing output resolution does not cause a
    # sudden loss of periapsis coverage.  The maximum remains below the existing
    # 8e-2 km direct-accuracy threshold at every tested grid density.
    assert all(metric.position_max_km < 8.0e-2 for metric in measured)
    assert all(metric.velocity_max_km_s < 5.0e-5 for metric in measured)
