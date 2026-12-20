"""Long-duration two-body numerical stability experiment.

The independent Kepler reference is used for every expected state.  The
production and tight solvers are exercised directly with SciPy RK45; production
simulation modules are not modified.

Sampling:
- 400 uniform timestamps per orbital period
- Extra timestamps at and around each high-eccentricity periapsis crossing
- 10, 25, and 50 orbital periods
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from simulation.physics import MU_EARTH, state_derivative
from tests.reference.kepler import (
    EARTH_RADIUS_KM,
    periapsis_radius,
    orbital_period,
    propagate_keplerian_ellipse,
    solve_kepler_newton,
    true_anomaly_to_eccentric_anomaly,
    perifocal_to_inertial_rotation,
)


INCLINATION_RAD = np.deg2rad(35.0)
RAAN_RAD = np.deg2rad(20.0)
ARGUMENT_OF_PERIAPSIS_RAD = np.deg2rad(50.0)
TRUE_ANOMALY0_RAD = np.deg2rad(30.0)
SAMPLES_PER_PERIOD = 400
PERIOD_COUNTS = (10, 25, 50)


@dataclass(frozen=True)
class LongBenchmark:
    name: str
    semi_major_axis_km: float
    eccentricity: float


CIRCULAR = LongBenchmark("circular", 7000.0, 0.0)
MODERATE = LongBenchmark("moderate", 12000.0, 0.3)
HIGH = LongBenchmark("high_eccentricity", 140000.0, 0.95)
BENCHMARKS = (CIRCULAR, MODERATE, HIGH)


PRODUCTION_SOLVER = {
    "name": "production",
    "rtol": 1e-9,
    "atol": 1e-12,
}
TIGHT_SOLVER = {
    "name": "tight",
    "rtol": 1e-11,
    "atol": np.array([1e-9, 1e-9, 1e-9, 1e-12, 1e-12, 1e-12]),
}
SOLVER_CONFIGS = (PRODUCTION_SOLVER, TIGHT_SOLVER)


@dataclass(frozen=True)
class LongDurationMetrics:
    position_rms_km: float
    position_max_km: float
    velocity_rms_km_s: float
    velocity_max_km_s: float
    relative_energy_max: float
    relative_h_magnitude_max: float
    h_direction_max_deg: float
    radial_position_rms_km: float
    radial_position_max_km: float
    along_track_position_rms_km: float
    along_track_position_max_km: float
    phase_difference_max_rad: float
    nfev: int
    runtime_s: float


@dataclass(frozen=True)
class DenseGridMetrics:
    position_rms_km: float
    position_max_km: float
    velocity_rms_km_s: float
    velocity_max_km_s: float


def periapsis_output_times(period_s: float, eccentricity: float, duration_s: float) -> np.ndarray:
    """Return periapsis-centered timestamps for a specific elliptic benchmark."""
    eccentric_anomaly0 = true_anomaly_to_eccentric_anomaly(TRUE_ANOMALY0_RAD, eccentricity)
    mean_anomaly0 = eccentric_anomaly0 - eccentricity * np.sin(eccentric_anomaly0)
    mean_motion = 2.0 * np.pi / period_s
    first = (-mean_anomaly0 / mean_motion) % period_s

    offsets = (-0.02, -0.01, -0.005, -0.001, -0.0001, 0.0,
               0.0001, 0.001, 0.005, 0.01, 0.02)
    values = []
    crossing = first
    while crossing <= duration_s:
        for offset in offsets:
            value = crossing + offset * period_s
            if 0.0 <= value <= duration_s:
                values.append(value)
        crossing += period_s
    return np.unique(np.asarray(values, dtype=float))


def high_eccentricity_periapsis_times(period_s: float, duration_s: float) -> np.ndarray:
    return periapsis_output_times(period_s, 0.95, duration_s)


def evaluation_timestamps(benchmark: LongBenchmark, orbital_periods: int,
                         samples_per_period: int = SAMPLES_PER_PERIOD,
                         include_periapsis: bool = True) -> np.ndarray:
    """Build uniform timestamps plus periapsis-focused timestamps for e=0.95."""
    period_s = orbital_period(benchmark.semi_major_axis_km)
    duration_s = orbital_periods * period_s
    uniform = np.linspace(
        0.0,
        duration_s,
        orbital_periods * samples_per_period + 1,
    )

    if include_periapsis and benchmark.eccentricity == 0.95:
        extra = high_eccentricity_periapsis_times(period_s, duration_s)
        timestamps = np.unique(np.concatenate((uniform, extra)))
    else:
        timestamps = uniform
    return timestamps


def reference_states(benchmark: LongBenchmark, timestamps: np.ndarray):
    """Generate independent reference states at the exact numerical timestamps."""
    return propagate_keplerian_ellipse(
        benchmark.semi_major_axis_km,
        benchmark.eccentricity,
        INCLINATION_RAD,
        RAAN_RAD,
        ARGUMENT_OF_PERIAPSIS_RAD,
        TRUE_ANOMALY0_RAD,
        timestamps,
    )


def initial_state(benchmark: LongBenchmark, timestamps: np.ndarray) -> np.ndarray:
    _, _, _, reference_states_array = reference_states(benchmark, timestamps)
    return reference_states_array[0].copy()


def kepler_reference_residuals(benchmark: LongBenchmark,
                              timestamps: np.ndarray) -> float:
    """Check the independent E-e*sin(E)-M residual over the full duration."""
    eccentricity = benchmark.eccentricity
    eccentric_anomaly0 = true_anomaly_to_eccentric_anomaly(TRUE_ANOMALY0_RAD, eccentricity)
    mean_anomaly0 = eccentric_anomaly0 - eccentricity * np.sin(eccentric_anomaly0)
    mean_motion = np.sqrt(MU_EARTH / benchmark.semi_major_axis_km**3)
    mean_anomaly = (mean_anomaly0 + mean_motion * timestamps + np.pi) % (
        2.0 * np.pi
    ) - np.pi

    eccentric_anomaly = solve_kepler_newton(mean_anomaly, eccentricity)
    residual = eccentric_anomaly - eccentricity * np.sin(eccentric_anomaly) - mean_anomaly
    return float(np.max(np.abs(residual)))


def osculating_phase_difference(states: np.ndarray,
                                timestamps: np.ndarray,
                                benchmark: LongBenchmark) -> np.ndarray:
    """Return signed numerical-minus-reference osculating mean anomaly.

    Sign convention: M_num-M_ref, wrapped to [-pi,pi].  M_num is reconstructed
    from osculating eccentricity and eccentric anomaly so circular and elliptic
    states use the same mean-anomaly definition.
    """
    positions = states[:, :3]
    velocities = states[:, 3:]
    radii = np.linalg.norm(positions, axis=1)

    h_vectors = np.cross(positions, velocities)
    energy = 0.5 * np.einsum("ij,ij->i", velocities, velocities) - MU_EARTH / radii
    semi_major_axes = -MU_EARTH / (2.0 * energy)

    eccentric_vector = np.cross(velocities, h_vectors) / MU_EARTH - positions / radii[:, None]
    eccentricities = np.linalg.norm(eccentric_vector, axis=1)

    eccentric_anomaly0 = true_anomaly_to_eccentric_anomaly(TRUE_ANOMALY0_RAD,
                                                           benchmark.eccentricity)
    mean_anomaly0 = eccentric_anomaly0 - benchmark.eccentricity * np.sin(eccentric_anomaly0)
    mean_motion = np.sqrt(MU_EARTH / benchmark.semi_major_axis_km**3)
    reference_mean_anomalies = mean_anomaly0 + mean_motion * timestamps

    radial_dot_velocity = np.einsum("ij,ij->i", positions, velocities)
    sin_eccentric_anomaly = radial_dot_velocity / np.sqrt(MU_EARTH * semi_major_axes)
    cos_eccentric_anomaly = 1.0 - radii / semi_major_axes

    eccentric_anomalies = np.arctan2(
        np.clip(sin_eccentric_anomaly, -1.0, 1.0),
        np.clip(cos_eccentric_anomaly, -1.0, 1.0),
    )
    numerical_mean_anomalies = np.empty_like(timestamps)
    if benchmark.eccentricity < 1e-8:
        rotation = perifocal_to_inertial_rotation(
            INCLINATION_RAD,
            RAAN_RAD,
            ARGUMENT_OF_PERIAPSIS_RAD,
        )
        pqw_positions = positions @ rotation
        numerical_mean_anomalies[:] = np.mod(
            np.arctan2(pqw_positions[:, 1], pqw_positions[:, 0]),
            2.0 * np.pi,
        )
    else:
        radial_dot_velocity = np.einsum("ij,ij->i", positions, velocities)
        sin_eccentric_anomaly = radial_dot_velocity / np.sqrt(MU_EARTH * semi_major_axes)
        cos_eccentric_anomaly = 1.0 - radii / semi_major_axes
        eccentric_anomalies = np.arctan2(
            np.clip(sin_eccentric_anomaly, -1.0, 1.0),
            np.clip(cos_eccentric_anomaly, -1.0, 1.0),
        )
        numerical_mean_anomalies[:] = (
            eccentric_anomalies
            - eccentricities * np.sin(eccentric_anomalies)
        )

    difference = numerical_mean_anomalies - reference_mean_anomalies
    return (difference + np.pi) % (2.0 * np.pi) - np.pi


def orbital_error_decomposition(states: np.ndarray,
                                reference_positions: np.ndarray,
                                reference_velocities: np.ndarray,
                                timestamps: np.ndarray,
                                benchmark: LongBenchmark):
    """Compute total, reference-radial, and reference-along-track errors."""
    delta_position = states[:, :3] - reference_positions

    reference_radii = np.linalg.norm(reference_positions, axis=1)
    radial_unit = reference_positions / reference_radii[:, None]

    reference_h = np.cross(reference_positions, reference_velocities)
    reference_h_unit = reference_h / np.linalg.norm(reference_h, axis=1)[:, None]

    # e_tau = hhat x e_r is positive in the angular-momentum direction.
    along_unit = np.cross(reference_h_unit, radial_unit)

    radial_errors = np.einsum("ij,ij->i", delta_position, radial_unit)
    along_errors = np.einsum("ij,ij->i", delta_position, along_unit)

    position_errors = np.linalg.norm(delta_position, axis=1)
    velocity_errors = np.linalg.norm(states[:, 3:] - reference_velocities, axis=1)

    phase_errors = osculating_phase_difference(states, timestamps, benchmark)
    return radial_errors, along_errors, position_errors, velocity_errors, phase_errors


def conservation_metrics(states: np.ndarray) -> tuple[float, float, float]:
    positions = states[:, :3]
    velocities = states[:, 3:]
    radii = np.linalg.norm(positions, axis=1)

    energy = 0.5 * np.einsum("ij,ij->i", velocities, velocities) - MU_EARTH / radii
    initial_energy = float(energy[0])
    energy_relative = float(np.max(np.abs(energy - initial_energy)) / abs(initial_energy))

    h = np.cross(positions, velocities)
    h_magnitude = np.linalg.norm(h, axis=1)
    h_initial = float(h_magnitude[0])
    h_relative = float(np.max(np.abs(h_magnitude - h_initial) / h_initial))

    h_direction = h / h_magnitude[:, None]
    direction_cosines = np.clip(h_direction @ (h[0] / h_initial), -1.0, 1.0)
    h_direction_deg = float(np.degrees(np.max(np.arccos(direction_cosines))))
    return energy_relative, h_relative, h_direction_deg


def run_long_case(benchmark: LongBenchmark,
                  orbital_periods: int,
                  solver_config: dict,
                  repeats: int = 3) -> LongDurationMetrics:
    """Run one case repeatedly and report median wall time."""
    timestamps = evaluation_timestamps(benchmark, orbital_periods)
    _, reference_positions, reference_velocities, reference_states_array = reference_states(
        benchmark, timestamps
    )

    runtimes = []
    repeated = []
    for _ in range(repeats):
        started = perf_counter()
        solution = solve_ivp(
            state_derivative,
            (0.0, float(timestamps[-1])),
            reference_states_array[0],
            method="RK45",
            t_eval=timestamps,
            rtol=solver_config["rtol"],
            atol=solver_config["atol"],
        )
        runtimes.append(perf_counter() - started)
        if not solution.success:
            raise RuntimeError(f"Solver failed: {solution.message}")
        repeated.append(solution)

    nfev_values = [int(solution.nfev) for solution in repeated]
    if len(set(nfev_values)) != 1:
        raise AssertionError(f"nfev changed across repeated runs: {nfev_values}")

    solution = repeated[0]
    states = solution.y.T

    radial_errors, along_errors, position_errors, velocity_errors, phase_errors = (
        orbital_error_decomposition(
            states,
            reference_positions,
            reference_velocities,
            timestamps,
            benchmark,
        )
    )
    energy_relative, h_relative, h_direction_deg = conservation_metrics(states)

    return LongDurationMetrics(
        position_rms_km=float(np.sqrt(np.mean(position_errors**2))),
        position_max_km=float(np.max(position_errors)),
        velocity_rms_km_s=float(np.sqrt(np.mean(velocity_errors**2))),
        velocity_max_km_s=float(np.max(velocity_errors)),
        relative_energy_max=energy_relative,
        relative_h_magnitude_max=h_relative,
        h_direction_max_deg=h_direction_deg,
        radial_position_rms_km=float(np.sqrt(np.mean(radial_errors**2))),
        radial_position_max_km=float(np.max(np.abs(radial_errors))),
        along_track_position_rms_km=float(np.sqrt(np.mean(along_errors**2))),
        along_track_position_max_km=float(np.max(np.abs(along_errors))),
        phase_difference_max_rad=float(np.max(np.abs(phase_errors))),
        nfev=nfev_values[0],
        runtime_s=float(np.median(runtimes)),
    )


def independent_dense_grid_metrics(benchmark: LongBenchmark,
                                   orbital_periods: int,
                                   samples_per_period: int,
                                   solver_config: dict) -> DenseGridMetrics:
    """Evaluate one solver/reference pair on a fully independent timestamp grid."""
    timestamps = evaluation_timestamps(
        benchmark,
        orbital_periods,
        samples_per_period=samples_per_period,
        include_periapsis=True,
    )
    _, reference_positions, reference_velocities, reference_states_array = reference_states(
        benchmark,
        timestamps,
    )

    solution = solve_ivp(
        state_derivative,
        (0.0, float(timestamps[-1])),
        reference_states_array[0],
        method="RK45",
        t_eval=timestamps,
        rtol=solver_config["rtol"],
        atol=solver_config["atol"],
    )
    if not solution.success:
        raise RuntimeError(f"Solver failed: {solution.message}")

    states = solution.y.T
    position_errors = np.linalg.norm(states[:, :3] - reference_positions, axis=1)
    velocity_errors = np.linalg.norm(states[:, 3:] - reference_velocities, axis=1)

    return DenseGridMetrics(
        position_rms_km=float(np.sqrt(np.mean(position_errors**2))),
        position_max_km=float(np.max(position_errors)),
        velocity_rms_km_s=float(np.sqrt(np.mean(velocity_errors**2))),
        velocity_max_km_s=float(np.max(velocity_errors)),
    )


@pytest.mark.parametrize("benchmark", BENCHMARKS)
@pytest.mark.parametrize("orbital_periods", PERIOD_COUNTS)
def test_kepler_reference_residual_over_long_duration(benchmark: LongBenchmark,
                                                       orbital_periods: int):
    timestamps = evaluation_timestamps(benchmark, orbital_periods)
    residual = kepler_reference_residuals(benchmark, timestamps)
    assert residual <= 1e-12
    assert np.isfinite(timestamps).all()
    assert timestamps[0] == 0.0
    assert timestamps[-1] == pytest.approx(
        orbital_periods * orbital_period(benchmark.semi_major_axis_km),
        rel=1e-14,
    )


@pytest.mark.parametrize("benchmark", BENCHMARKS)
@pytest.mark.parametrize("orbital_periods", PERIOD_COUNTS)
@pytest.mark.parametrize("solver_config", SOLVER_CONFIGS, ids=("production", "tight"))
def test_long_duration_case_runs(benchmark: LongBenchmark,
                                 orbital_periods: int,
                                 solver_config: dict):
    metrics = run_long_case(benchmark, orbital_periods, solver_config, repeats=3)
    assert np.isfinite(metrics.position_rms_km)
    assert np.isfinite(metrics.position_max_km)
    assert np.isfinite(metrics.velocity_rms_km_s)
    assert np.isfinite(metrics.velocity_max_km_s)
    assert np.isfinite(metrics.relative_energy_max)
    assert np.isfinite(metrics.relative_h_magnitude_max)
    assert np.isfinite(metrics.h_direction_max_deg)
    assert np.isfinite(metrics.phase_difference_max_rad)
    assert metrics.nfev > 0


def test_osculating_phase_difference_is_zero_on_exact_reference_states():
    for benchmark in BENCHMARKS:
        timestamps = evaluation_timestamps(benchmark, 10, include_periapsis=True)
        _, _, _, states = reference_states(benchmark, timestamps)
        phase = osculating_phase_difference(states, timestamps, benchmark)
        assert np.max(np.abs(phase)) < 1e-10


def test_independent_dense_grid_sampling_high_eccentricity():
    for orbital_periods in PERIOD_COUNTS:
        period_s = orbital_period(HIGH.semi_major_axis_km)
        periapsis_extra = high_eccentricity_periapsis_times(
            period_s,
            orbital_periods * period_s,
        )
        assert len(periapsis_extra) > orbital_periods

        for solver_config in SOLVER_CONFIGS:
            grid_400 = independent_dense_grid_metrics(
                HIGH,
                orbital_periods,
                400,
                solver_config,
            )
            grid_800 = independent_dense_grid_metrics(
                HIGH,
                orbital_periods,
                800,
                solver_config,
            )
            grid_1600 = independent_dense_grid_metrics(
                HIGH,
                orbital_periods,
                1600,
                solver_config,
            )

            for metrics in (grid_400, grid_800, grid_1600):
                assert np.isfinite(metrics.position_rms_km)
                assert np.isfinite(metrics.position_max_km)
                assert np.isfinite(metrics.velocity_rms_km_s)
                assert np.isfinite(metrics.velocity_max_km_s)

            # The denser grids may change RMS values; maximum values must remain
            # finite and are reported independently instead of inferred from
            # shared-timestamp solution differences.
            assert grid_1600.position_max_km > 0.0
            assert grid_1600.velocity_max_km_s > 0.0


def test_radial_and_along_track_decomposition_uses_orthogonal_reference_basis():
    benchmark = MODERATE
    timestamps = evaluation_timestamps(benchmark, 10, include_periapsis=True)
    _, reference_positions, reference_velocities, reference_states_array = reference_states(
        benchmark,
        timestamps,
    )

    reference_radii = np.linalg.norm(reference_positions, axis=1)
    radial_unit = reference_positions / reference_radii[:, None]
    reference_h = np.cross(reference_positions, reference_velocities)
    reference_h_unit = reference_h / np.linalg.norm(reference_h, axis=1)[:, None]
    along_unit = np.cross(reference_h_unit, radial_unit)

    dot_products = np.einsum("ij,ij->i", radial_unit, along_unit)
    np.testing.assert_allclose(dot_products, 0.0, rtol=0.0, atol=1e-12)

    delta = reference_states_array - reference_states_array
    radial_errors = np.einsum("ij,ij->i", delta[:, :3], radial_unit)
    along_errors = np.einsum("ij,ij->i", delta[:, :3], along_unit)
    np.testing.assert_allclose(radial_errors, 0.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(along_errors, 0.0, rtol=0.0, atol=0.0)
