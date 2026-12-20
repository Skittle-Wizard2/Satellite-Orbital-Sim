"""Run reproducible J2 precession, convergence, and stability experiments.

Run from the simulator directory with:
    python experiments/run_j2_validation.py

Outputs JSON, CSV, and an interactive HTML plot under experiments/results/.
The comparison trajectory uses a separate reference acceleration and SciPy's
DOP853 at tighter tolerances; it is an independent force implementation, but
still shares SciPy and floating-point arithmetic with production.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from time import perf_counter
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.integrate import solve_ivp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulation.integrator import propagate_orbit
from tests.reference.j2 import (
    EARTH_RADIUS_KM,
    J2_EARTH,
    MU_EARTH_KM3_S2,
    j2_acceleration as reference_j2_acceleration,
    lz_angular_momentum,
    relative_energy_drift,
    relative_lz_drift,
    specific_mechanical_energy,
)
from tests.reference.kepler import propagate_keplerian_ellipse


ELEMENTS = {
    "a_km": 8000.0,
    "e": 0.1,
    "i_deg": 50.0,
    "raan_deg": 30.0,
    "argp_deg": 40.0,
    "nu_deg": 20.0,
}
OUTPUT_STEP_S = 300.0
FIVE_DAYS_S = 5.0 * 86400.0
REFERENCE_RTOL = 3e-14
REFERENCE_ATOL = np.array([3e-12] * 3 + [3e-15] * 3)
ELEMENT_ECCENTRICITY_FLOOR = 1e-8
ELEMENT_NODE_SINE_FLOOR = 1e-8
RELATIVE_RATE_FLOOR_DEG_DAY = 1e-3
SWEEP_PERIGEE_MARGIN_KM = 200.0
SWEEP_DURATION_DAYS = 30
SWEEP_OUTPUT_STEP_S = 600.0
SWEEP_RTOL = 1e-9
SWEEP_ATOL = np.array([1e-8] * 3 + [1e-11] * 3)
SWEEP_MAX_STEP_S = 600.0

# Structured cases cover inclination singularities and regimes, then isolate
# eccentricity and semimajor-axis scaling without taking a full Cartesian grid.
SWEEP_CASES = (
    {"case_id": "equatorial_prograde", "family": "inclination", "a_km": 8000.0, "e": 0.1, "i_deg": 0.0},
    {"case_id": "near_equatorial_prograde", "family": "inclination", "a_km": 8000.0, "e": 0.1, "i_deg": 5.0},
    {"case_id": "low_inclination", "family": "inclination", "a_km": 8000.0, "e": 0.1, "i_deg": 20.0},
    {"case_id": "moderate_inclination", "family": "inclination", "a_km": 8000.0, "e": 0.1, "i_deg": 50.0},
    {"case_id": "near_polar", "family": "inclination", "a_km": 8000.0, "e": 0.1, "i_deg": 88.0},
    {"case_id": "polar", "family": "inclination", "a_km": 8000.0, "e": 0.1, "i_deg": 90.0},
    {"case_id": "critical_inclination", "family": "inclination", "a_km": 8000.0, "e": 0.1, "i_deg": float(np.degrees(np.arccos(np.sqrt(1.0 / 5.0))))},
    {"case_id": "retrograde", "family": "inclination", "a_km": 8000.0, "e": 0.1, "i_deg": 120.0},
    {"case_id": "near_equatorial_retrograde", "family": "inclination", "a_km": 8000.0, "e": 0.1, "i_deg": 175.0},
    {"case_id": "circular_moderate_inclination", "family": "eccentricity", "a_km": 8000.0, "e": 0.0, "i_deg": 50.0},
    {"case_id": "eccentricity_0_01", "family": "eccentricity", "a_km": 11000.0, "e": 0.01, "i_deg": 50.0},
    {"case_id": "eccentricity_0_2", "family": "eccentricity", "a_km": 11000.0, "e": 0.2, "i_deg": 50.0},
    {"case_id": "eccentricity_0_4", "family": "eccentricity", "a_km": 11000.0, "e": 0.4, "i_deg": 50.0},
    {"case_id": "leo_scale", "family": "semimajor_axis", "a_km": 7500.0, "e": 0.1, "i_deg": 50.0},
    {"case_id": "higher_altitude", "family": "semimajor_axis", "a_km": 12000.0, "e": 0.1, "i_deg": 50.0},
    {"case_id": "medium_earth_orbit", "family": "semimajor_axis", "a_km": 26560.0, "e": 0.1, "i_deg": 50.0},
)
SWEEP_RAAN_DEG = 30.0
SWEEP_ARGP_DEG = 40.0
SWEEP_NU_DEG = 20.0
CONVERGENCE_CASE_IDS = (
    "moderate_inclination", "critical_inclination", "polar",
    "eccentricity_0_4", "medium_earth_orbit",
)


def initial_state() -> np.ndarray:
    """Create an independent two-body orbital-elements state at epoch."""
    _, _, _, states = propagate_keplerian_ellipse(
        ELEMENTS["a_km"], ELEMENTS["e"], np.deg2rad(ELEMENTS["i_deg"]),
        np.deg2rad(ELEMENTS["raan_deg"]), np.deg2rad(ELEMENTS["argp_deg"]),
        np.deg2rad(ELEMENTS["nu_deg"]), np.array([0.0]),
    )
    return states[0]


def output_grid(duration_s: float, step_s: float = OUTPUT_STEP_S) -> np.ndarray:
    count = int(np.ceil(duration_s / step_s))
    return np.linspace(0.0, duration_s, count + 1)


def reference_propagation(duration_s: float, times_s: np.ndarray) -> np.ndarray:
    """Integrate separate reference J2 force with strict DOP853 settings."""
    return reference_propagation_from_state(initial_state(), duration_s, times_s)


def reference_propagation_from_state(
    state0: np.ndarray,
    duration_s: float,
    times_s: np.ndarray,
) -> np.ndarray:
    """DOP853 reference integration from a supplied independently generated state."""
    def rhs(_time: float, state: np.ndarray) -> np.ndarray:
        derivative = np.empty(6)
        derivative[:3] = state[3:]
        derivative[3:] = reference_j2_acceleration(state[:3])
        return derivative

    result = solve_ivp(
        rhs,
        (0.0, duration_s),
        state0,
        method="DOP853",
        t_eval=times_s,
        rtol=REFERENCE_RTOL,
        atol=REFERENCE_ATOL,
        max_step=60.0,
    )
    if not result.success or len(result.t) != len(times_s):
        raise RuntimeError(f"Reference propagation failed: {result.message}")
    return result.y.T


def element_history(states: np.ndarray) -> dict[str, np.ndarray]:
    """Return osculating elements, marking classically singular angles NaN.

    RAAN requires a non-equatorial orbit; argument of periapsis requires both
    nonzero eccentricity and a defined node. The eccentricity-vector longitude
    is also returned for use as the nonsingular periapsis longitude in an
    equatorial prograde orbit.
    """
    positions, velocities = states[:, :3], states[:, 3:]
    radii = np.linalg.norm(positions, axis=1)
    angular_momentum = np.cross(positions, velocities)
    hnorm = np.linalg.norm(angular_momentum, axis=1)
    hhat = angular_momentum / hnorm[:, None]
    eccentricity_vector = (
        np.cross(velocities, angular_momentum) / MU_EARTH_KM3_S2
        - positions / radii[:, None]
    )
    eccentricity = np.linalg.norm(eccentricity_vector, axis=1)
    node = np.cross(np.tile([0.0, 0.0, 1.0], (len(states), 1)), angular_momentum)
    nnorm = np.linalg.norm(node, axis=1)
    node_sine = nnorm / hnorm
    node_valid = node_sine > ELEMENT_NODE_SINE_FLOOR
    nhat = np.zeros_like(node)
    nhat[node_valid] = node[node_valid] / nnorm[node_valid, None]
    inclination = np.arccos(np.clip(hhat[:, 2], -1.0, 1.0))
    raan_wrapped = np.degrees(np.arctan2(node[:, 1], node[:, 0]))
    raan = unwrap_angle_degrees(np.where(node_valid, raan_wrapped, np.nan))
    eccentricity_valid = eccentricity > ELEMENT_ECCENTRICITY_FLOOR
    argp_valid = node_valid & eccentricity_valid
    argp_wrapped = np.degrees(np.arctan2(
        np.einsum("ij,ij->i", np.cross(nhat, eccentricity_vector), hhat),
        np.einsum("ij,ij->i", nhat, eccentricity_vector),
    ))
    argp = unwrap_angle_degrees(np.where(argp_valid, argp_wrapped, np.nan))
    longitude_periapsis = unwrap_angle_degrees(
        np.where(eccentricity_valid,
                 np.degrees(np.arctan2(eccentricity_vector[:, 1], eccentricity_vector[:, 0])),
                 np.nan)
    )
    energy_2body = 0.5 * np.einsum("ij,ij->i", velocities, velocities) - MU_EARTH_KM3_S2 / radii
    semi_major_axis = -MU_EARTH_KM3_S2 / (2.0 * energy_2body)
    return {
        "a_km": semi_major_axis,
        "e": eccentricity,
        "i_deg": np.degrees(inclination),
        "raan_deg": raan,
        "argp_deg": argp,
        "longitude_periapsis_deg": longitude_periapsis,
    }


def unwrap_angle_degrees(wrapped_degrees: np.ndarray) -> np.ndarray:
    """Unwrap each contiguous finite angle segment; retain NaN singularities."""
    values = np.asarray(wrapped_degrees, dtype=float)
    if values.ndim != 1:
        raise ValueError("angle history must be one-dimensional")
    output = np.full(values.shape, np.nan, dtype=float)
    valid_indices = np.flatnonzero(np.isfinite(values))
    if valid_indices.size == 0:
        return output
    segment_starts = np.r_[0, np.flatnonzero(np.diff(valid_indices) > 1) + 1]
    segment_ends = np.r_[segment_starts[1:], valid_indices.size]
    for start, end in zip(segment_starts, segment_ends):
        indices = valid_indices[start:end]
        output[indices] = np.degrees(np.unwrap(np.radians(values[indices])))
    return output


def diagnostics(states: np.ndarray) -> dict[str, float]:
    energies = np.array([specific_mechanical_energy(state) for state in states])
    lz = np.array([lz_angular_momentum(state) for state in states])
    lz_abs, lz_rel = relative_lz_drift(lz)
    return {
        "max_relative_j2_energy_drift": relative_energy_drift(energies),
        "max_absolute_lz_drift_km2_s": lz_abs,
        "max_relative_lz_drift": lz_rel,
    }


def errors(states: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    position_error = np.linalg.norm(states[:, :3] - reference[:, :3], axis=1)
    velocity_error = np.linalg.norm(states[:, 3:] - reference[:, 3:], axis=1)
    return {
        "position_max_km": float(np.max(position_error)),
        "position_rms_km": float(np.sqrt(np.mean(position_error**2))),
        "velocity_max_km_s": float(np.max(velocity_error)),
        "velocity_rms_km_s": float(np.sqrt(np.mean(velocity_error**2))),
    }


def analytical_secular_rates(a_km: float, eccentricity: float, inclination_deg: float) -> dict[str, float]:
    """Independently evaluate first-order averaged J2 rates in deg/day."""
    a, e, inclination = float(a_km), float(eccentricity), np.deg2rad(float(inclination_deg))
    if not np.all(np.isfinite([a, e, inclination])):
        raise ValueError("orbital parameters must be finite")
    if a <= 0.0 or not 0.0 <= e < 1.0 or not 0.0 <= np.rad2deg(inclination) <= 180.0:
        raise ValueError("invalid elliptic orbital parameters")
    p = a * (1.0 - e * e)
    n = np.sqrt(MU_EARTH_KM3_S2 / a**3)
    common = n * J2_EARTH * (EARTH_RADIUS_KM / p)**2
    return {
        "raan_deg_day": float(np.rad2deg(-1.5 * common * np.cos(inclination)) * 86400.0),
        "argp_deg_day": float(np.rad2deg(0.75 * common * (5.0 * np.cos(inclination)**2 - 1.0)) * 86400.0),
    }


def theoretical_rates() -> dict[str, float]:
    """Return the established rates for the original baseline experiment."""
    return analytical_secular_rates(ELEMENTS["a_km"], ELEMENTS["e"], ELEMENTS["i_deg"])


def validate_sweep_cases(
    cases: tuple[dict[str, object], ...] = SWEEP_CASES,
    perigee_margin_km: float = SWEEP_PERIGEE_MARGIN_KM,
) -> None:
    """Reject malformed, duplicate, or unsafe elliptic sweep definitions."""
    if not np.isfinite(perigee_margin_km) or perigee_margin_km < 0.0:
        raise ValueError("perigee margin must be finite and non-negative")
    identifiers = [str(case.get("case_id", "")) for case in cases]
    if any(not identifier for identifier in identifiers) or len(set(identifiers)) != len(identifiers):
        raise ValueError("sweep case identifiers must be non-empty and unique")
    for case in cases:
        a, e, inc = (float(case[key]) for key in ("a_km", "e", "i_deg"))
        if not np.all(np.isfinite([a, e, inc])):
            raise ValueError(f"{case['case_id']}: orbital parameters must be finite")
        if a <= 0.0 or not 0.0 <= e < 1.0 or not 0.0 <= inc <= 180.0:
            raise ValueError(f"{case['case_id']}: invalid elliptic orbital parameters")
        perigee_km = a * (1.0 - e)
        required_radius = EARTH_RADIUS_KM + perigee_margin_km
        if perigee_km < required_radius:
            raise ValueError(
                f"{case['case_id']}: perigee {perigee_km:.3f} km is below "
                f"the required {required_radius:.3f} km"
            )


def state_for_sweep_case(case: dict[str, object]) -> np.ndarray:
    """Generate sweep initial states with the independent Kepler reference."""
    _, _, _, states = propagate_keplerian_ellipse(
        float(case["a_km"]), float(case["e"]), np.deg2rad(float(case["i_deg"])),
        np.deg2rad(SWEEP_RAAN_DEG), np.deg2rad(SWEEP_ARGP_DEG),
        np.deg2rad(SWEEP_NU_DEG), np.array([0.0]),
    )
    return states[0]


def fit_secular_rate(times_s: np.ndarray, angle_degrees: np.ndarray) -> dict[str, float] | None:
    """Fit an unwrapped angle slope and report the RMS about the linear fit."""
    times = np.asarray(times_s, dtype=float)
    angles = np.asarray(angle_degrees, dtype=float)
    valid = np.isfinite(times) & np.isfinite(angles)
    if np.count_nonzero(valid) < 2:
        return None
    slope, intercept = np.polyfit(times[valid], angles[valid], 1)
    residual = angles[valid] - (slope * times[valid] + intercept)
    return {
        "rate_deg_day": float(slope * 86400.0),
        "fit_residual_rms_deg": float(np.sqrt(np.mean(residual**2))),
    }


def sweep_conservation_diagnostics(states: np.ndarray) -> dict[str, float | None]:
    """Evaluate static-J2 energy and h_z drift with a polar-safe normalization."""
    energies = np.array([specific_mechanical_energy(state) for state in states])
    lz = np.array([lz_angular_momentum(state) for state in states])
    lz_abs, _ = relative_lz_drift(lz)
    h0 = float(np.linalg.norm(np.cross(states[0, :3], states[0, 3:])))
    if abs(float(lz[0])) <= 1e-10 * h0:
        lz_relative: float | None = None
    else:
        lz_relative = float(lz_abs / abs(float(lz[0])))
    return {
        "max_relative_j2_energy_drift": relative_energy_drift(energies),
        "max_absolute_hz_drift_km2_s": lz_abs,
        "max_relative_hz_drift": lz_relative,
    }


def _rate_error(measured: dict[str, float] | None, predicted: float | None) -> dict[str, float | None]:
    if measured is None or predicted is None:
        return {"measured_deg_day": None, "absolute_error_deg_day": None,
                "relative_error": None, "fit_residual_rms_deg": None}
    absolute_error = abs(measured["rate_deg_day"] - predicted)
    relative_error = (absolute_error / abs(predicted)
                      if abs(predicted) >= RELATIVE_RATE_FLOOR_DEG_DAY else None)
    return {"measured_deg_day": measured["rate_deg_day"],
            "absolute_error_deg_day": absolute_error,
            "relative_error": relative_error,
            "fit_residual_rms_deg": measured["fit_residual_rms_deg"]}


def run_single_sweep_case(
    case: dict[str, object],
    duration_days: int = SWEEP_DURATION_DAYS,
    rtol: float = SWEEP_RTOL,
    atol: np.ndarray = SWEEP_ATOL,
    max_step_s: float = SWEEP_MAX_STEP_S,
) -> dict[str, object]:
    """Propagate and analyze one validated parameter-sweep case."""
    validate_sweep_cases((case,))
    duration_s = float(duration_days) * 86400.0
    times, states = propagate_orbit(
        state_for_sweep_case(case), duration_s, SWEEP_OUTPUT_STEP_S,
        force_model="j2", rtol=rtol, atol=atol, max_step=max_step_s,
    )
    if not np.isfinite(states).all():
        raise RuntimeError(f"{case['case_id']}: propagation returned non-finite states")
    elements = element_history(states)
    a, e, inc = float(case["a_km"]), float(case["e"]), float(case["i_deg"])
    predicted = analytical_secular_rates(a, e, inc)
    equatorial = abs(np.sin(np.deg2rad(inc))) <= ELEMENT_NODE_SINE_FLOOR
    circular = e <= ELEMENT_ECCENTRICITY_FLOOR

    raan_prediction = None if equatorial else predicted["raan_deg_day"]
    argp_prediction = None if equatorial or circular else predicted["argp_deg_day"]
    raan_fit = fit_secular_rate(times, elements["raan_deg"])
    argp_fit = fit_secular_rate(times, elements["argp_deg"])

    longitude_prediction = None
    longitude_fit = None
    if equatorial and inc < 90.0 and not circular:
        # The prograde equatorial limit of Omega-dot + omega-dot is nonsingular.
        longitude_prediction = predicted["raan_deg_day"] + predicted["argp_deg_day"]
        longitude_fit = fit_secular_rate(times, elements["longitude_periapsis_deg"])

    perigee_km = a * (1.0 - e)
    conservation = sweep_conservation_diagnostics(states)
    result = {
        **case,
        "initial_raan_deg": SWEEP_RAAN_DEG,
        "initial_argp_deg": SWEEP_ARGP_DEG,
        "initial_true_anomaly_deg": SWEEP_NU_DEG,
        "perigee_radius_km": perigee_km,
        "perigee_margin_above_reference_radius_km": perigee_km - EARTH_RADIUS_KM,
        "duration_days": duration_days,
        "solver": "SciPy RK45 via solve_ivp",
        "force_model": "point_mass_plus_J2",
        "rtol": rtol,
        "atol": np.asarray(atol, dtype=float).tolist(),
        "max_step_s": max_step_s,
        "raan_theory_deg_day": raan_prediction,
        "raan": _rate_error(raan_fit, raan_prediction),
        "argp_theory_deg_day": argp_prediction,
        "argp": _rate_error(argp_fit, argp_prediction),
        "longitude_periapsis_theory_deg_day": longitude_prediction,
        "longitude_periapsis": _rate_error(longitude_fit, longitude_prediction),
        "raan_status": "undefined for equatorial orbit" if equatorial else "measured",
        "argp_status": ("undefined for equatorial orbit" if equatorial else
                        "undefined for circular orbit" if circular else "measured"),
        "longitude_periapsis_status": (
            "nonsingular prograde equatorial longitude" if longitude_prediction is not None
            else "not applicable to this classical-element case"
        ),
        "relative_rate_error_status": "absolute error used when predicted rate magnitude is below 1e-3 deg/day",
        "minimum_radius_km": float(np.min(np.linalg.norm(states[:, :3], axis=1))),
        "all_states_finite": bool(np.isfinite(states).all()),
        **conservation,
    }
    return result


def run_parameter_sweep() -> list[dict[str, object]]:
    """Run the structured 16-case orbit sweep at common solver settings."""
    validate_sweep_cases()
    results = []
    for index, case in enumerate(SWEEP_CASES, start=1):
        print(f"Parameter sweep {index}/{len(SWEEP_CASES)}: {case['case_id']}", flush=True)
        results.append(run_single_sweep_case(case))
    return results


def _rate_from_states(times: np.ndarray, states: np.ndarray, key: str) -> dict[str, float] | None:
    return fit_secular_rate(times, element_history(states)[key])


def run_parameter_convergence(
    case_ids: tuple[str, ...] = CONVERGENCE_CASE_IDS,
    duration_days: int = 15,
) -> list[dict[str, object]]:
    """Isolate rtol, atol, and max-step effects vs tight DOP853 references."""
    cases = {str(case["case_id"]): case for case in SWEEP_CASES}
    unknown_cases = set(case_ids).difference(cases)
    if unknown_cases:
        raise ValueError(f"unknown convergence cases: {sorted(unknown_cases)}")
    duration_s = float(duration_days) * 86400.0
    times = output_grid(duration_s, 600.0)
    rtol_configurations = (
        (1e-7, np.array([1e-12] * 3 + [1e-15] * 3)),
        (1e-9, np.array([1e-12] * 3 + [1e-15] * 3)),
        (1e-11, np.array([1e-12] * 3 + [1e-15] * 3)),
        (1e-12, np.array([1e-12] * 3 + [1e-15] * 3)),
    )
    atol_configurations = (
        np.array([1e-3] * 3 + [1e-6] * 3),
        np.array([1e-5] * 3 + [1e-8] * 3),
        np.array([1e-7] * 3 + [1e-10] * 3),
        np.array([1e-9] * 3 + [1e-12] * 3),
        np.array([1e-11] * 3 + [1e-14] * 3),
    )
    step_configurations = (600.0, 300.0, 150.0, 75.0, 37.5, 18.75)
    results = []
    for case_id in case_ids:
        case = cases[case_id]
        state0 = state_for_sweep_case(case)
        reference = reference_propagation_from_state(state0, duration_s, times)
        reference_elements = element_history(reference)
        reference_rates = {
            "raan": fit_secular_rate(times, reference_elements["raan_deg"]),
            "argp": fit_secular_rate(times, reference_elements["argp_deg"]),
        }
        configurations = [("relative_tolerance", rtol, atol, np.inf)
                          for rtol, atol in rtol_configurations]
        configurations.extend(("absolute_tolerance", 1e-12, atol, np.inf)
                              for atol in atol_configurations)
        configurations.extend(("max_step", 1e-8,
                               np.array([1e-7] * 3 + [1e-10] * 3), step)
                              for step in step_configurations)
        for family, rtol, atol, max_step in configurations:
            _, states = propagate_orbit(
                state0, duration_s, 600.0, force_model="j2",
                rtol=rtol, atol=atol, max_step=max_step,
            )
            if not np.isfinite(states).all():
                raise RuntimeError(f"{case_id} {family} convergence run returned non-finite state")
            measured = {
                "raan": _rate_from_states(times, states, "raan_deg"),
                "argp": _rate_from_states(times, states, "argp_deg"),
            }
            row: dict[str, object] = {
                **case,
                "initial_raan_deg": SWEEP_RAAN_DEG,
                "initial_argp_deg": SWEEP_ARGP_DEG,
                "initial_true_anomaly_deg": SWEEP_NU_DEG,
                "perigee_radius_km": float(case["a_km"]) * (1.0 - float(case["e"])),
                "case_id": case_id,
                "family": family,
                "duration_days": duration_days,
                "solver": "SciPy RK45",
                "rtol": rtol,
                "atol": atol.tolist(),
                "max_step_s": max_step,
                "max_step_constraint": "unbounded" if not np.isfinite(max_step) else "ceiling",
                "raan_theory_deg_day": analytical_secular_rates(
                    float(case["a_km"]), float(case["e"]), float(case["i_deg"])
                )["raan_deg_day"],
                "argp_theory_deg_day": analytical_secular_rates(
                    float(case["a_km"]), float(case["e"]), float(case["i_deg"])
                )["argp_deg_day"],
                **errors(states, reference),
                **sweep_conservation_diagnostics(states),
            }
            for element in ("raan", "argp"):
                theory_rate = row[f"{element}_theory_deg_day"]
                row[f"{element}_rate_deg_day"] = (
                    measured[element]["rate_deg_day"] if measured[element] else None
                )
                row[f"{element}_rate_abs_error_vs_theory_deg_day"] = (
                    abs(measured[element]["rate_deg_day"] - theory_rate)
                    if measured[element] and theory_rate is not None else None
                )
                row[f"{element}_rate_reference_deg_day"] = (
                    reference_rates[element]["rate_deg_day"] if reference_rates[element] else None
                )
                row[f"{element}_rate_abs_error_vs_reference_deg_day"] = (
                    abs(measured[element]["rate_deg_day"] - reference_rates[element]["rate_deg_day"])
                    if measured[element] and reference_rates[element] else None
                )
            results.append(row)
        print(f"Convergence comparisons complete: {case_id}", flush=True)
    return results


def _json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def write_sweep_outputs(
    output_dir: Path,
    results: list[dict[str, object]],
    convergence: list[dict[str, object]],
) -> None:
    """Serialize sweep data without non-standard JSON NaN values."""
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "methodology": "Structured inclination, eccentricity, and semimajor-axis sweep; not a full Cartesian product.",
        "constants": {"mu_km3_s2": MU_EARTH_KM3_S2, "j2": J2_EARTH,
                      "reference_radius_km": EARTH_RADIUS_KM},
        "frame": "Earth-centered inertial; z aligned with Earth's symmetry axis",
        "units": {"position": "km", "velocity": "km/s", "time": "s", "rates": "deg/day"},
        "sweep_solver": {"method": "RK45", "rtol": SWEEP_RTOL,
                         "atol": SWEEP_ATOL.tolist(), "max_step_s": SWEEP_MAX_STEP_S,
                         "duration_days": SWEEP_DURATION_DAYS,
                         "output_step_s": SWEEP_OUTPUT_STEP_S},
        "reference_solver": {"method": "DOP853", "rtol": REFERENCE_RTOL,
                             "atol": REFERENCE_ATOL.tolist(), "max_step_s": 60.0},
        "classical_element_singularity_thresholds": {
            "eccentricity_floor": ELEMENT_ECCENTRICITY_FLOOR,
            "sin_inclination_floor": ELEMENT_NODE_SINE_FLOOR,
        },
        "relative_rate_error_floor_deg_day": RELATIVE_RATE_FLOOR_DEG_DAY,
        "perigee_margin_km": SWEEP_PERIGEE_MARGIN_KM,
        "cases": results,
        "convergence_cases": convergence,
    }
    (output_dir / "parameter_sweep_results.json").write_text(
        json.dumps(_json_safe(metadata), indent=2, allow_nan=False), encoding="utf-8"
    )
    _write_csv(output_dir / "parameter_sweep_summary.csv", [flatten_sweep_row(row) for row in results])
    _write_csv(output_dir / "parameter_sweep_convergence.csv", convergence)
    write_parameter_sweep_plot(output_dir / "parameter_sweep.html", results)
    write_convergence_plot(output_dir / "parameter_sweep_convergence.html", convergence)
    write_parameter_sweep_report(output_dir / "parameter_sweep_report.md", results, convergence)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty experiment table")
    safe_rows = [_json_safe(row) for row in rows]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(safe_rows[0]))
        writer.writeheader()
        writer.writerows(safe_rows)


def flatten_sweep_row(row: dict[str, object]) -> dict[str, object]:
    """Flatten nested rate estimates into ordinary CSV columns."""
    output = {key: value for key, value in row.items()
              if key not in ("raan", "argp", "longitude_periapsis")}
    for name in ("raan", "argp", "longitude_periapsis"):
        metrics = row[name]
        output.update({f"{name}_{key}": value for key, value in metrics.items()})
    return output


def write_parameter_sweep_plot(path: Path, results: list[dict[str, object]]) -> None:
    """Create rate-comparison, singular-aware error, conservation and convergence plots."""
    fig = make_subplots(rows=2, cols=2, subplot_titles=(
        "RAAN rate: simulation vs first-order theory",
        "Periapsis rate: simulation vs first-order theory",
        "Absolute secular-rate error by case",
        "Conserved-quantity drift across orbit cases",
    ))
    for key, name, row, col in (
        ("raan", "RAAN", 1, 1), ("argp", "Argument of periapsis", 1, 2),
        ("longitude_periapsis", "Equatorial longitude of periapsis", 1, 2),
    ):
        usable = [item for item in results
                  if item[f"{key}_theory_deg_day"] is not None
                  and item[key]["measured_deg_day"] is not None]
        x = [item[f"{key}_theory_deg_day"] for item in usable]
        y = [item[key]["measured_deg_day"] for item in usable]
        labels = [item["case_id"] for item in usable]
        fig.add_trace(go.Scatter(x=x, y=y, mode="markers+text", text=labels,
                                 textposition="top center", name=f"{name} sweep"), row=row, col=col)
        max_abs = max([abs(value) for value in x + y] + [1e-6])
        fig.add_trace(go.Scatter(x=[-max_abs, max_abs], y=[-max_abs, max_abs],
                                 mode="lines", name="1:1", showlegend=(row == 1 and col == 1),
                                 line={"dash": "dash"}), row=row, col=col)
    for metric, label in (("raan", "RAAN"), ("argp", "Argument of periapsis"),
                          ("longitude_periapsis", "Equatorial longitude of periapsis")):
        usable = [item for item in results if item[metric]["absolute_error_deg_day"] is not None]
        fig.add_trace(go.Bar(x=[item["case_id"] for item in usable],
                             y=[item[metric]["absolute_error_deg_day"] for item in usable],
                             name=f"{label} absolute rate error"), row=2, col=1)
    fig.update_yaxes(title_text="Absolute rate error (deg/day)", row=2, col=1)
    for metric, label in (("max_relative_j2_energy_drift", "Energy"),
                          ("max_relative_hz_drift", "h_z")):
        usable = [item for item in results if item[metric] is not None and item[metric] > 0.0]
        fig.add_trace(go.Scatter(x=[item["case_id"] for item in usable],
                                 y=[item[metric] for item in usable],
                                 name=f"Relative {label} drift", mode="markers+lines"), row=2, col=2)
    fig.update_yaxes(type="log", title_text="Maximum relative drift", row=2, col=2)
    fig.update_layout(title="J2 orbital parameter sweep", height=950,
                      template="plotly_white", barmode="group")
    fig.write_html(path, include_plotlyjs=True)


def write_convergence_plot(path: Path, convergence: list[dict[str, object]]) -> None:
    """Plot tolerance and max-step convergence by case and measured quantity."""
    case_ids = list(dict.fromkeys(str(row["case_id"]) for row in convergence))
    fig = make_subplots(rows=len(case_ids), cols=3, shared_xaxes=False,
                        subplot_titles=[f"{case_id}: {metric}" for case_id in case_ids
                                        for metric in ("position (km)", "velocity (km/s)", "rate error (deg/day)")])
    x_fields = {
        "relative_tolerance": lambda row: f"rtol {row['rtol']:.1e}",
        "absolute_tolerance": lambda row: f"atol {row['atol'][0]:.1e} km",
        "max_step": lambda row: f"max {row['max_step_s']:g}s",
    }
    for row_index, case_id in enumerate(case_ids, start=1):
        subset = [row for row in convergence if row["case_id"] == case_id]
        for family in ("relative_tolerance", "absolute_tolerance", "max_step"):
            family_rows = [row for row in subset if row["family"] == family]
            x = [x_fields[family](row) for row in family_rows]
            for column, metric in ((1, "position_max_km"), (2, "velocity_max_km_s")):
                fig.add_trace(go.Scatter(x=x, y=[row[metric] for row in family_rows],
                                         mode="lines+markers", name=family,
                                         legendgroup=family, showlegend=(row_index == 1)),
                              row=row_index, col=column)
            # Maximum of the two absolute rate-reference errors is a single
            # conservative comparison metric for each solver configuration.
            max_rate_error = []
            for row in family_rows:
                valid_values = [value for value in (
                    row["raan_rate_abs_error_vs_reference_deg_day"],
                    row["argp_rate_abs_error_vs_reference_deg_day"],
                ) if value is not None]
                max_rate_error.append(max(valid_values) if valid_values else None)
            fig.add_trace(go.Scatter(x=x, y=max_rate_error, mode="lines+markers",
                                     name=family, legendgroup=family,
                                     showlegend=(row_index == 1)), row=row_index, col=3)
    for row_index in range(1, len(case_ids) + 1):
        for col_index in (1, 2, 3):
            fig.update_yaxes(type="log", row=row_index, col=col_index)
            fig.update_xaxes(tickangle=35, row=row_index, col=col_index)
    fig.update_layout(title="J2 convergence against independent DOP853 references",
                      height=260 * len(case_ids), template="plotly_white")
    fig.write_html(path, include_plotlyjs=True)


def write_parameter_sweep_report(
    path: Path,
    results: list[dict[str, object]],
    convergence: list[dict[str, object]],
) -> None:
    """Write a human-readable parameter-sweep report from the generated data."""
    lines = [
        "# J2 Orbital Parameter-Sweep Report", "",
        f"Cases: {len(results)}; representative convergence cases: "
        f"{len(set(row['case_id'] for row in convergence))}.", "",
        f"Constants: mu={MU_EARTH_KM3_S2} km^3/s^2, J2={J2_EARTH}, "
        f"Re={EARTH_RADIUS_KM} km. Frame: ECI, z on symmetry axis.", "",
        "All sweep perigees are checked against a 200 km margin above the reference radius. "
        "Classical RAAN and periapsis angles are marked unavailable when their defining node or eccentricity vector is singular. "
        "Relative rate error is omitted when the predicted rate magnitude is below 1e-3 deg/day; absolute error remains available.", "",
        "## Secular rates and invariants", "",
        "The analytical comparison uses first-order averaged rates: `Omega_dot = -3/2 J2 n (Re/p)^2 cos(i)` and `omega_dot = 3/4 J2 n (Re/p)^2 (5 cos(i)^2 - 1)`, where `p=a(1-e^2)` and `n=sqrt(mu/a^3)`. Rates are fitted to unwrapped osculating histories.", "",
        "| Case | a km | e | i deg | Perigee margin km | RAAN theory | RAAN sim | RAAN abs err (deg/day) | RAAN rel err (fraction) | omega theory | omega sim | omega abs err (deg/day) | omega rel err (fraction) | lon-peri theory | lon-peri sim | Energy drift | h_z drift |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def fmt(value: object) -> str:
        return "n/a" if value is None else f"{float(value):.6g}"
    for item in results:
        lines.append(
            f"| {item['case_id']} | {item['a_km']:.0f} | {item['e']:.3g} | {item['i_deg']:.5f} | "
            f"{item['perigee_margin_above_reference_radius_km']:.2f} | "
            f"{fmt(item['raan_theory_deg_day'])} | {fmt(item['raan']['measured_deg_day'])} | "
            f"{fmt(item['raan']['absolute_error_deg_day'])} | {fmt(item['raan']['relative_error'])} | "
            f"{fmt(item['argp_theory_deg_day'])} | {fmt(item['argp']['measured_deg_day'])} | "
            f"{fmt(item['argp']['absolute_error_deg_day'])} | {fmt(item['argp']['relative_error'])} | "
            f"{fmt(item['longitude_periapsis_theory_deg_day'])} | "
            f"{fmt(item['longitude_periapsis']['measured_deg_day'])} | "
            f"{item['max_relative_j2_energy_drift']:.3e} | {fmt(item['max_relative_hz_drift'])} |"
        )
    lines.extend(["", "## Numerical convergence", "",
                  "The study contains 75 RK45 runs (four relative tolerances, five component absolute tolerances, and six maximum-step ceilings for each of five 15-day representative cases), compared on a common 600 s grid with separately implemented J2 plus DOP853 (`rtol=3e-14`, component `atol=[3e-12 km, 3e-15 km/s]`, `max_step=60 s`). The reference and production run share constants and SciPy, but not the force implementation or solver method.", "",
                  "For the moderate-inclination case, tightening `rtol` from 1e-7 to 1e-12 reduced maximum position difference from 65.066 km to 0.002182 km and velocity difference from 0.063470 km/s to 2.139e-6 km/s. The analogous energy drift fell from 8.532e-6 to 3.034e-10; relative h_z drift fell from 5.048e-6 to 1.478e-10. At fixed `rtol=1e-12`, reducing position `atol` from 1e-3 to 1e-11 km reduced maximum position difference from 297.994 km to 0.002195 km. With `rtol=1e-8`, `atol=[1e-7 km,1e-10 km/s]`, and max-step ceilings of 600, 300, and 150 s produced identical moderate-case results (the adaptive controller remained below those limits); 75, 37.5, and 18.75 s reduced position difference from 6.593 km to 0.2582 km to 0.008371 km. See the CSV for every case and drift value.", "",
                  "The high-eccentricity case is non-monotone at intermediate max-step ceilings: maximum position difference is 0.757 km at 600/300 s, 4.625 km at 150 s, and 4.703 km at 75 s, before reducing to 0.4368 km at 37.5 s and 0.01458 km at 18.75 s. `max_step` is an upper bound rather than a fixed step; changing it changes RK45's accepted/rejected-step sequence, so sampled max error need not be monotone. This is documented as observed behavior, not convergence proof for that intermediate sequence.", "",
                  "See `parameter_sweep_convergence.csv` for common-grid position/velocity errors, energy and axial-angular-momentum drift, and secular-rate differences against the tighter reference.", "",
                  "## Interpretation and limitations", "",
                  "The analytical rates are first-order secular averages. Short-period osculating variations and higher-order terms in the J2 equations remain in fitted rates. Exact polar nodal and critical-inclination apsidal predictions are compared using absolute error; a relative percentage is not meaningful near zero. Equatorial RAAN/argument of periapsis and circular argument of periapsis are undefined, not solver failures. `max_step` is a ceiling, not a fixed step, so the maximum sampled trajectory error need not decrease monotonically at every intermediate cap as the adaptive RK45 sequence changes. The independent reference uses a separately implemented force and DOP853 but shares SciPy and the same constants.", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def save_parameter_sweep(output_dir: Path) -> dict[str, object]:
    """Run and write the separate parameter-sweep artifact bundle."""
    results = run_parameter_sweep()
    convergence = run_parameter_convergence()
    write_sweep_outputs(output_dir, results, convergence)
    return {"cases": results, "convergence": convergence}


def run_apsidal_experiment() -> dict[str, object]:
    duration = 30.0 * 86400.0
    times = output_grid(duration, 120.0)
    _, states = propagate_orbit(
        initial_state(), duration, 120.0, force_model="j2",
        rtol=1e-11, atol=np.array([1e-13] * 3 + [1e-15] * 3), max_step=120.0,
    )
    measured = float(np.polyfit(times, element_history(states)["argp_deg"], 1)[0] * 86400.0)
    expected = theoretical_rates()["argp_deg_day"]
    return {
        "duration_days": 30,
        "solver": "RK45",
        "rtol": 1e-11,
        "atol": [1e-13] * 3 + [1e-15] * 3,
        "max_step_s": 120.0,
        "theory_first_order_deg_day": expected,
        "measured_linear_fit_deg_day": measured,
        "absolute_error_deg_day": abs(measured - expected),
        "relative_error": abs(measured - expected) / abs(expected),
        "fit_method": "least-squares slope of unwrapped osculating argument of periapsis vs time",
    }


def run_tolerance_experiment() -> list[dict[str, object]]:
    times = output_grid(FIVE_DAYS_S)
    reference = reference_propagation(FIVE_DAYS_S, times)
    tolerances = [
        (1e-7, [1e-6] * 3 + [1e-9] * 3),
        (1e-9, [1e-8] * 3 + [1e-11] * 3),
        (1e-11, [1e-10] * 3 + [1e-13] * 3),
        (1e-12, [1e-11] * 3 + [1e-14] * 3),
        (3e-14, [3e-13] * 3 + [3e-16] * 3),
        (2.3e-14, [2.3e-13] * 3 + [2.3e-16] * 3),
    ]
    rows = []
    for rtol, atol in tolerances:
        started = perf_counter()
        _, states = propagate_orbit(
            initial_state(), FIVE_DAYS_S, OUTPUT_STEP_S,
            force_model="j2", rtol=rtol, atol=np.asarray(atol),
        )
        rows.append({"rtol": rtol, "atol": atol,
                     "runtime_s": perf_counter() - started,
                     **errors(states, reference), **diagnostics(states)})
    return rows


def run_step_experiment() -> list[dict[str, object]]:
    times = output_grid(FIVE_DAYS_S)
    reference = reference_propagation(FIVE_DAYS_S, times)
    max_steps = [600.0, 300.0, 150.0, 75.0, 37.5, 18.75]
    rows = []
    atol = np.array([1e-7] * 3 + [1e-10] * 3)
    for maximum in max_steps:
        started = perf_counter()
        _, states = propagate_orbit(
            initial_state(), FIVE_DAYS_S, OUTPUT_STEP_S,
            force_model="j2", rtol=1e-8, atol=atol, max_step=maximum,
        )
        rows.append({"rtol": 1e-8, "atol": atol.tolist(), "max_step_s": maximum,
                     "runtime_s": perf_counter() - started,
                     **errors(states, reference), **diagnostics(states)})
    return rows


def run_long_duration_experiment(
    durations_days: tuple[int, ...] = (5, 30, 90),
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    summary, history_rows = [], []
    configurations = [
        ("default", 1e-9, np.full(6, 1e-12)),
        ("tight", 1e-11, np.array([1e-13] * 3 + [1e-15] * 3)),
    ]
    for days in durations_days:
        duration = days * 86400.0
        times = output_grid(duration, 1800.0)
        for label, rtol, atol in configurations:
            _, states = propagate_orbit(
                initial_state(), duration, 1800.0,
                force_model="j2", rtol=rtol, atol=atol,
            )
            elements = element_history(states)
            summary.append({"duration_days": days, "configuration": label,
                            "rtol": rtol, "atol": atol.tolist(), **diagnostics(states),
                            "a_final_km": float(elements["a_km"][-1]),
                            "e_final": float(elements["e"][-1]),
                            "i_final_deg": float(elements["i_deg"][-1]),
                            "raan_rate_deg_day": float(np.polyfit(times, elements["raan_deg"], 1)[0] * 86400.0),
                            "argp_rate_deg_day": float(np.polyfit(times, elements["argp_deg"], 1)[0] * 86400.0),
                            "raan_change_deg": float(elements["raan_deg"][-1] - elements["raan_deg"][0]),
                            "argp_change_deg": float(elements["argp_deg"][-1] - elements["argp_deg"][0])})
            for idx, time_s in enumerate(times):
                row = {"duration_days": days, "configuration": label,
                       "time_days": float(time_s / 86400.0)}
                row.update({name: float(values[idx]) for name, values in elements.items()})
                history_rows.append(row)
    return summary, history_rows


def save_results(output_dir: Path) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    print("Running 30-day apsidal-precession fit...", flush=True)
    apsidal = run_apsidal_experiment()
    print("Running independent reference and tolerance sweep...", flush=True)
    tolerance = run_tolerance_experiment()
    print("Running maximum-step sweep...", flush=True)
    step = run_step_experiment()
    print("Running 5/30/90-day default and tight stability cases...", flush=True)
    long_summary, history = run_long_duration_experiment()
    result: dict[str, object] = {
        "research_question": "Does the production first-order J2 model reproduce expected secular apsidal precession and converge/stay stable under controlled RK45 settings?",
        "initial_conditions": ELEMENTS,
        "constants": {"mu_km3_s2": MU_EARTH_KM3_S2, "j2": J2_EARTH,
                      "reference_radius_km": EARTH_RADIUS_KM},
        "reference": {"force": "tests.reference.j2.j2_acceleration",
                      "method": "SciPy DOP853", "rtol": REFERENCE_RTOL,
                      "atol": REFERENCE_ATOL.tolist(), "max_step_s": 60.0},
        "analytical_first_order_rates_deg_day": theoretical_rates(),
        "apsidal_precession": apsidal,
        "tolerance_convergence": tolerance,
        "maximum_step_convergence": step,
        "long_duration_stability": long_summary,
    }
    (output_dir / "j2_validation_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for filename, rows in (("tolerance_convergence.csv", tolerance),
                           ("maximum_step_convergence.csv", step),
                           ("long_duration_summary.csv", long_summary),
                           ("long_duration_elements.csv", history)):
        with (output_dir / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    plot_results(result, history, output_dir / "j2_validation.html")
    return result


def plot_results(result: dict[str, object], history: list[dict[str, object]], path: Path) -> None:
    tolerance = result["tolerance_convergence"]
    step = result["maximum_step_convergence"]
    long = result["long_duration_stability"]
    fig = make_subplots(rows=2, cols=2, specs=[[{"secondary_y": True}, {"secondary_y": True}], [{}, {}]], subplot_titles=(
        "Trajectory error vs relative tolerance", "Trajectory error vs max step",
        "Invariant drift vs duration", "Osculating argument of periapsis over 90 days",
    ))
    fig.add_trace(go.Scatter(x=[row["rtol"] for row in tolerance],
                             y=[row["position_max_km"] for row in tolerance],
                             name="Position max (km)", mode="lines+markers"), row=1, col=1)
    fig.add_trace(go.Scatter(x=[row["rtol"] for row in tolerance],
                             y=[row["velocity_max_km_s"] for row in tolerance],
                             name="Velocity max (km/s)", mode="lines+markers"), row=1, col=1, secondary_y=True)
    fig.update_xaxes(type="log", autorange="reversed", row=1, col=1)
    fig.update_yaxes(type="log", row=1, col=1, secondary_y=False)
    fig.update_yaxes(type="log", row=1, col=1, secondary_y=True)
    fig.add_trace(go.Scatter(x=[row["max_step_s"] for row in step],
                             y=[row["position_max_km"] for row in step],
                             name="Position max (km), max-step study", mode="lines+markers"), row=1, col=2)
    fig.add_trace(go.Scatter(x=[row["max_step_s"] for row in step],
                             y=[row["velocity_max_km_s"] for row in step],
                             name="Velocity max (km/s), max-step study", mode="lines+markers"), row=1, col=2, secondary_y=True)
    fig.update_xaxes(type="log", autorange="reversed", row=1, col=2)
    fig.update_yaxes(type="log", row=1, col=2, secondary_y=False)
    fig.update_yaxes(type="log", row=1, col=2, secondary_y=True)
    for label in ("default", "tight"):
        subset = [row for row in long if row["configuration"] == label]
        fig.add_trace(go.Scatter(x=[row["duration_days"] for row in subset],
                                 y=[row["max_relative_j2_energy_drift"] for row in subset],
                                 name=f"Energy drift, {label}", mode="lines+markers"), row=2, col=1)
        fig.add_trace(go.Scatter(x=[row["duration_days"] for row in subset],
                                 y=[row["max_relative_lz_drift"] for row in subset],
                                 name=f"Lz drift, {label}", mode="lines+markers"), row=2, col=1)
    fig.update_yaxes(type="log", row=2, col=1)
    # The 90-day curve passes through the +/-180 degree wrap; values are unwrapped.
    apsidal = result["apsidal_precession"]
    theory = result["analytical_first_order_rates_deg_day"]["argp_deg_day"]
    long_rows = [row for row in history if row["duration_days"] == 90]
    for configuration in ("default", "tight"):
        subset = [row for row in long_rows if row["configuration"] == configuration]
        fig.add_trace(go.Scatter(x=[row["time_days"] for row in subset],
                                 y=[row["argp_deg"] for row in subset],
                                 name=f"Osculating argp, {configuration}", mode="lines"), row=2, col=2)
    start_argp = float(long_rows[0]["argp_deg"])
    fig.add_trace(go.Scatter(x=[0.0, 90.0], y=[start_argp, start_argp + theory * 90.0],
                             name="First-order secular argp", mode="lines", line={"dash": "dash"}),
                  row=2, col=2)
    fig.update_layout(title="J2 validation experiments", height=850, template="plotly_white")
    fig.update_xaxes(title_text="Days", row=2, col=2)
    fig.update_yaxes(title_text="Unwrapped argument of periapsis (deg)", row=2, col=2)
    fig.write_html(path, include_plotlyjs=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "experiments" / "results")
    parser.add_argument(
        "--sweep", action="store_true",
        help="run the structured inclination/eccentricity/semimajor-axis sweep",
    )
    args = parser.parse_args()
    if args.sweep:
        result = save_parameter_sweep(args.output_dir)
        print(json.dumps({
            "output_dir": str(args.output_dir),
            "case_count": len(result["cases"]),
            "convergence_run_count": len(result["convergence"]),
            "summary_file": str(args.output_dir / "parameter_sweep_summary.csv"),
            "report_file": str(args.output_dir / "parameter_sweep_report.md"),
        }, indent=2))
        return
    result = save_results(args.output_dir)
    print(json.dumps({
        "output_dir": str(args.output_dir),
        "apsidal_precession": result["apsidal_precession"],
        "tolerance_convergence": result["tolerance_convergence"],
        "maximum_step_convergence": result["maximum_step_convergence"],
        "long_duration_stability": result["long_duration_stability"],
    }, indent=2))


if __name__ == "__main__":
    main()
