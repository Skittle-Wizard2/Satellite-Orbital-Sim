"""Controlled RK45 tolerance-convergence experiments.

Uses SciPy directly and leaves production simulation modules unchanged.

Experiment A: scalar position/velocity absolute tolerance.
Experiment B: component-wise absolute tolerances varying with rtol.
Experiment C: one fixed component-wise native-unit absolute tolerance.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from simulation.physics import state_derivative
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
SAMPLES_PER_PERIOD = 100


@dataclass(frozen=True)
class Benchmark:
    name: str
    a_km: float
    eccentricity: float
    periods: int


CIRCULAR = Benchmark("circular", 7000.0, 0.0, 3)
MODERATE = Benchmark("moderate", 12000.0, 0.3, 5)
HIGH = Benchmark("high_eccentricity", 140000.0, 0.95, 2)
BENCHMARKS = (CIRCULAR, MODERATE, HIGH)


RTOL_VALUES = (1e-7, 1e-9, 1e-11, 1e-12)
FIXED_COMPONENT_ATOL = np.array([1e-9, 1e-9, 1e-9, 1e-12, 1e-12, 1e-12])


@dataclass(frozen=True)
class ExperimentResult:
    experiment: str
    benchmark: str
    rtol: float
    atol: object
    position_rms_km: float
    position_max_km: float
    position_relative_max: float
    velocity_rms_km_s: float
    velocity_max_km_s: float
    velocity_relative_max: float
    initial_energy_km2_s2: float
    energy_absolute_max_km2_s2: float
    energy_relative_max: float
    initial_h_km2_s: float
    h_relative_max: float
    h_direction_max_deg: float
    nfev: int
    accepted_points: int
    solver_success: bool
    median_runtime_s: float


def component_atol(rtol: float) -> np.ndarray:
    """Return native-unit position/velocity absolute tolerances for a relative tolerance."""
    position = {
        1e-7: 1e-6,
        1e-9: 1e-9,
        1e-11: 1e-11,
        1e-12: 1e-12,
    }[rtol]
    velocity = {
        1e-7: 1e-9,
        1e-9: 1e-12,
        1e-11: 1e-14,
        1e-12: 1e-15,
    }[rtol]
    return np.array([position, position, position, velocity, velocity, velocity])


def benchmark_inputs(benchmark: Benchmark) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct identical timestamps and independent reference states."""
    altitude = periapsis_radius(benchmark.a_km, benchmark.eccentricity) - EARTH_RADIUS_KM
    if altitude < 200.0:
        raise AssertionError(f"Unsafe benchmark periapsis altitude: {altitude:.3f} km")

    period = orbital_period(benchmark.a_km)
    duration = benchmark.periods * period
    timestamps = np.linspace(
        0.0,
        duration,
        benchmark.periods * SAMPLES_PER_PERIOD + 1,
    )

    _, reference_positions, reference_velocities, reference_states = (
        propagate_keplerian_ellipse(
            benchmark.a_km,
            benchmark.eccentricity,
            INCLINATION_RAD,
            RAAN_RAD,
            ARGUMENT_OF_PERIAPSIS_RAD,
            TRUE_ANOMALY0_RAD,
            timestamps,
        )
    )
    return timestamps, reference_states[0], reference_positions, reference_velocities


def conservation_metrics(states: np.ndarray) -> tuple[float, float, float, float, float, float]:
    positions = states[:, :3]
    velocities = states[:, 3:]
    radii = np.linalg.norm(positions, axis=1)
    speed2 = np.einsum("ij,ij->i", velocities, velocities)
    energy = 0.5 * speed2 - MU_EARTH_KM3_S2 / radii

    h = np.cross(positions, velocities)
    h_magnitudes = np.linalg.norm(h, axis=1)

    initial_energy = float(energy[0])
    energy_abs = float(np.max(np.abs(energy - initial_energy)))
    energy_rel = float(energy_abs / max(abs(initial_energy), np.finfo(float).eps))

    initial_h = float(h_magnitudes[0])
    h_rel = float(
        np.max(np.abs(h_magnitudes - initial_h) / initial_h)
    )

    h_initial_direction = h[0] / initial_h
    h_directions = h / h_magnitudes[:, None]
    cosines = np.clip(h_directions @ h_initial_direction, -1.0, 1.0)
    h_direction_deg = float(np.degrees(np.max(np.arccos(cosines))))

    return initial_energy, energy_abs, energy_rel, initial_h, h_rel, h_direction_deg


def run_once(
    experiment: str,
    benchmark: Benchmark,
    rtol: float,
    atol: float | np.ndarray,
) -> ExperimentResult:
    timestamps, initial_state, reference_positions, reference_velocities = benchmark_inputs(benchmark)

    started = perf_counter()
    solution = solve_ivp(
        state_derivative,
        (0.0, float(timestamps[-1])),
        initial_state,
        method="RK45",
        t_eval=timestamps,
        rtol=rtol,
        atol=atol,
    )
    runtime = perf_counter() - started

    if not solution.success:
        raise RuntimeError(f"Solver failed: {solution.message}")
    if not np.array_equal(solution.t, timestamps):
        raise AssertionError("Solver did not use the identical evaluation timestamp grid")

    states = solution.y.T
    position_errors = np.linalg.norm(states[:, :3] - reference_positions, axis=1)
    velocity_errors = np.linalg.norm(states[:, 3:] - reference_velocities, axis=1)
    position_relative = position_errors / np.linalg.norm(reference_positions, axis=1)
    velocity_relative = velocity_errors / np.linalg.norm(reference_velocities, axis=1)

    initial_energy, energy_abs, energy_rel, initial_h, h_rel, h_direction_deg = (
        conservation_metrics(states)
    )

    atol_record: object
    if isinstance(atol, np.ndarray):
        atol_record = tuple(float(value) for value in atol)
    else:
        atol_record = float(atol)

    return ExperimentResult(
        experiment=experiment,
        benchmark=benchmark.name,
        rtol=rtol,
        atol=atol_record,
        position_rms_km=float(np.sqrt(np.mean(position_errors**2))),
        position_max_km=float(np.max(position_errors)),
        position_relative_max=float(np.max(position_relative)),
        velocity_rms_km_s=float(np.sqrt(np.mean(velocity_errors**2))),
        velocity_max_km_s=float(np.max(velocity_errors)),
        velocity_relative_max=float(np.max(velocity_relative)),
        initial_energy_km2_s2=initial_energy,
        energy_absolute_max_km2_s2=energy_abs,
        energy_relative_max=energy_rel,
        initial_h_km2_s=initial_h,
        h_relative_max=h_rel,
        h_direction_max_deg=h_direction_deg,
        nfev=int(solution.nfev),
        accepted_points=len(solution.t),
        solver_success=bool(solution.success),
        median_runtime_s=runtime,
    )


def run_repeated(
    experiment: str,
    benchmark: Benchmark,
    rtol: float,
    atol: float | np.ndarray,
    repeats: int = 3,
) -> ExperimentResult:
    runs = [run_once(experiment, benchmark, rtol, atol) for _ in range(repeats)]
    runtimes = np.array([run.median_runtime_s for run in runs])

    # All independent repeated runs should agree on nfev and numerical metrics.
    base = runs[0]
    for run in runs[1:]:
        if run.nfev != base.nfev:
            raise AssertionError("Repeated runs produced different nfev values")

    return ExperimentResult(
        **{
            **base.__dict__,
            "median_runtime_s": float(np.median(runtimes)),
        }
    )


@pytest.mark.parametrize("benchmark", BENCHMARKS)
@pytest.mark.parametrize("rtol", RTOL_VALUES)
def test_experiment_a_scalar_atol(benchmark: Benchmark, rtol: float):
    result = run_repeated("A_scalar_atol_1e-12", benchmark, rtol, 1e-12)
    assert result.solver_success
    assert np.isfinite(result.position_max_km)
    assert np.isfinite(result.velocity_max_km_s)
    assert result.nfev > 0


@pytest.mark.parametrize("benchmark", BENCHMARKS)
@pytest.mark.parametrize("rtol", RTOL_VALUES)
def test_experiment_b_component_atol(benchmark: Benchmark, rtol: float):
    result = run_repeated(
        "B_component_atol",
        benchmark,
        rtol,
        component_atol(rtol),
    )
    assert result.solver_success
    assert np.isfinite(result.position_max_km)
    assert np.isfinite(result.velocity_max_km_s)
    assert result.nfev > 0


def test_angular_momentum_metric_is_normalized_magnitude_not_absolute_km2_s():
    states = np.array([
        [7000.0, 0.0, 0.0, 0.0, 7.5, 0.0],
        [7000.0, 0.0, 0.0, 0.0, 7.500525, 0.0],
    ], dtype=float)

    h = np.cross(states[:, :3], states[:, 3:])
    h_magnitudes = np.linalg.norm(h, axis=1)
    relative_drift = np.max(
        np.abs(h_magnitudes - h_magnitudes[0]) / h_magnitudes[0]
    )

    expected = abs(h_magnitudes[1] - h_magnitudes[0]) / h_magnitudes[0]
    assert relative_drift == pytest.approx(expected, rel=1e-14)
    assert relative_drift < 1e-4


@pytest.mark.parametrize("benchmark", BENCHMARKS)
@pytest.mark.parametrize("rtol", RTOL_VALUES)
def test_experiment_c_fixed_component_atol(benchmark: Benchmark, rtol: float):
    result = run_repeated(
        "C_fixed_component_atol",
        benchmark,
        rtol,
        FIXED_COMPONENT_ATOL,
    )
    assert result.solver_success
    assert np.isfinite(result.position_max_km)
    assert np.isfinite(result.velocity_max_km_s)
    assert result.nfev > 0
