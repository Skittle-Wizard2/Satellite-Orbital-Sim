"""Reusable trajectory diagnostics, comparisons, and portable exports.

Input states follow the simulator convention: ECI position in km, velocity in
km/s, and elapsed time in seconds. Osculating elements are derived using the
existing telemetry implementation so the dashboard and stored records agree.
"""
from __future__ import annotations

import csv
from io import StringIO
import json
from typing import Any

import numpy as np

from simulation.atmosphere import (
    AtmosphericDensityModel,
    DragProperties,
    ExponentialAtmosphere,
    atmospheric_drag_acceleration,
)
from simulation.physics import EARTH_J2_REFERENCE_RADIUS
from telemetry.features import orbital_features


def trajectory_records(times_s: np.ndarray, states: np.ndarray, *, force_model: str,
                       drag_properties: DragProperties | None = None,
                       atmosphere_model: AtmosphericDensityModel | None = None) -> list[dict[str, Any]]:
    """Build finite per-sample time-series records using canonical diagnostics."""
    times = np.asarray(times_s, dtype=float)
    values = np.asarray(states, dtype=float)
    if times.ndim != 1 or len(times) < 1 or values.shape != (len(times), 6):
        raise ValueError("times_s and states must have shapes (n,) and (n, 6), with n >= 1")
    if not np.all(np.isfinite(times)) or not np.all(np.isfinite(values)):
        raise ValueError("trajectory samples must be finite")
    if np.any(np.diff(times) <= 0.0):
        raise ValueError("times_s must be strictly increasing")
    if force_model not in ("two_body", "j2"):
        raise ValueError("force_model must be 'two_body' or 'j2'")

    if atmosphere_model is not None and drag_properties is None:
        raise ValueError("atmosphere_model requires drag_properties")
    density_model = atmosphere_model or ExponentialAtmosphere()
    records: list[dict[str, Any]] = []
    for time_s, state in zip(times, values):
        record: dict[str, Any] = {"elapsed_time_s": float(time_s)}
        record.update({f"position_{axis}_km": float(x) for axis, x in zip("xyz", state[:3])})
        record.update({f"velocity_{axis}_km_s": float(x) for axis, x in zip("xyz", state[3:])})
        features = orbital_features(state, force_model)
        record.update(features)
        record["radius_km"] = float(features["altitude_km"] + EARTH_J2_REFERENCE_RADIUS)
        semimajor = features["semimajor_axis_km"]
        eccentricity = features["eccentricity"]
        if semimajor is not None and semimajor > 0.0 and eccentricity < 1.0:
            record["periapsis_altitude_km"] = float(semimajor * (1.0 - eccentricity) - EARTH_J2_REFERENCE_RADIUS)
            record["apoapsis_altitude_km"] = float(semimajor * (1.0 + eccentricity) - EARTH_J2_REFERENCE_RADIUS)
        else:
            record["periapsis_altitude_km"] = None
            record["apoapsis_altitude_km"] = None
        if drag_properties is not None:
            density_from_eci = getattr(density_model, "density_from_eci", None)
            density = (density_from_eci(state[:3], float(time_s)) if callable(density_from_eci)
                       else density_model.density_kg_m3(record["altitude_km"]))
            acceleration = atmospheric_drag_acceleration(
                state[:3], state[3:], drag_properties, density_model, time_s=float(time_s)
            )
            record["atmospheric_density_kg_m3"] = float(density)
            record["drag_acceleration_km_s2"] = float(np.linalg.norm(acceleration))
        records.append(record)
    return records


def trajectory_diagnostics(records: list[dict[str, Any]], *, force_model: str,
                           drag_enabled: bool) -> dict[str, Any]:
    """Summarize drift without labeling physical dissipation as solver error."""
    if not records:
        raise ValueError("records must not be empty")
    if force_model not in ("two_body", "j2"):
        raise ValueError("force_model must be 'two_body' or 'j2'")
    energy = np.asarray([r["specific_energy_km2_s2"] for r in records], dtype=float)
    hz = np.asarray([r["specific_angular_momentum_z_km2_s"] for r in records], dtype=float)
    hmag = np.asarray([r["specific_angular_momentum_km2_s"] for r in records], dtype=float)
    if not all(np.all(np.isfinite(x)) for x in (energy, hz, hmag)):
        raise ValueError("diagnostic quantities must be finite")

    energy_delta = energy - energy[0]
    hz_delta = hz - hz[0]
    hmag_delta = hmag - hmag[0]
    energy_relative = float(np.max(np.abs(energy_delta)) / abs(energy[0])) if energy[0] else None
    hz_relative = float(np.max(np.abs(hz_delta)) / abs(hz[0])) if abs(hz[0]) > 1e-12 * hmag[0] else None
    hmag_relative = float(np.max(np.abs(hmag_delta)) / abs(hmag[0])) if hmag[0] else None

    conservative = not drag_enabled
    return {
        "sample_count": len(records),
        "initial_energy_km2_s2": float(energy[0]),
        "final_energy_km2_s2": float(energy[-1]),
        "max_absolute_energy_change_km2_s2": float(np.max(np.abs(energy_delta))),
        "max_relative_energy_change": energy_relative,
        "energy_interpretation": (
            "static gravity-model energy drift diagnostic" if conservative
            else "energy is non-conservative with drag; change includes modeled physical work and is not a solver-error estimate"
        ),
        "initial_hz_km2_s": float(hz[0]),
        "final_hz_km2_s": float(hz[-1]),
        "max_absolute_hz_change_km2_s": float(np.max(np.abs(hz_delta))),
        "max_relative_hz_change": hz_relative,
        "hz_interpretation": "expected invariant for the static axisymmetric gravity-only models" if conservative
        else "drag can exert torque; h_z change is not treated as a numerical invariant",
        "max_relative_h_magnitude_change": hmag_relative,
        "h_magnitude_interpretation": (
            "expected invariant in central two-body gravity" if force_model == "two_body" and conservative
            else "may physically vary under J2 or drag; no conservation claim"
        ),
        "classical_angles_may_be_null": any(
            r.get("raan_deg") is None or r.get("argument_of_periapsis_deg") is None for r in records
        ),
    }


def compare_trajectories(times_s: np.ndarray, reference_states: np.ndarray,
                         comparison_states: np.ndarray) -> dict[str, float | None]:
    """Compare sample-aligned histories; does not interpolate either solution."""
    times = np.asarray(times_s, dtype=float)
    left = np.asarray(reference_states, dtype=float)
    right = np.asarray(comparison_states, dtype=float)
    if times.ndim != 1 or len(times) == 0 or left.shape != (len(times), 6) or right.shape != left.shape:
        raise ValueError("comparison histories must share a nonempty (n,) time grid and (n, 6) states")
    if not np.all(np.isfinite(times)) or not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)):
        raise ValueError("comparison inputs must be finite")
    if np.any(np.diff(times) <= 0):
        raise ValueError("comparison timestamps must increase strictly")
    position = np.linalg.norm(left[:, :3] - right[:, :3], axis=1)
    velocity = np.linalg.norm(left[:, 3:] - right[:, 3:], axis=1)
    altitude_left = np.linalg.norm(left[:, :3], axis=1) - EARTH_J2_REFERENCE_RADIUS
    altitude_right = np.linalg.norm(right[:, :3], axis=1) - EARTH_J2_REFERENCE_RADIUS
    # Signed differences are always comparison minus reference.
    final_left = orbital_features(left[-1])
    final_right = orbital_features(right[-1])

    def final_delta(field: str, *, angular: bool = False) -> float | None:
        left_value = final_left[field]
        right_value = final_right[field]
        if left_value is None or right_value is None:
            return None
        delta = float(right_value - left_value)
        if angular:
            delta = (delta + 180.0) % 360.0 - 180.0
        return delta

    return {
        "sample_count": int(len(times)),
        "max_position_separation_km": float(np.max(position)),
        "rms_position_separation_km": float(np.sqrt(np.mean(position**2))),
        "final_position_separation_km": float(position[-1]),
        "max_velocity_separation_km_s": float(np.max(velocity)),
        "rms_velocity_separation_km_s": float(np.sqrt(np.mean(velocity**2))),
        "final_velocity_separation_km_s": float(velocity[-1]),
        "final_altitude_difference_km": float(altitude_right[-1] - altitude_left[-1]),
        "final_semimajor_axis_difference_km": final_delta("semimajor_axis_km"),
        "final_eccentricity_difference": final_delta("eccentricity"),
        "final_inclination_difference_deg": final_delta("inclination_deg"),
        "final_raan_difference_deg": final_delta("raan_deg", angular=True),
        "final_argument_of_periapsis_difference_deg": final_delta("argument_of_periapsis_deg", angular=True),
        "final_mean_anomaly_difference_deg": final_delta("mean_anomaly_deg", angular=True),
    }


def records_to_csv(records: list[dict[str, Any]]) -> str:
    """Serialize time-series data with a stable header and newline convention."""
    if not records:
        raise ValueError("records must not be empty")
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return stream.getvalue()


def export_payload(configuration: dict[str, Any], records: list[dict[str, Any]],
                   diagnostics: dict[str, Any], comparison: dict[str, Any] | None = None) -> str:
    """Create a JSON export linking exact submitted configuration to output."""
    if not configuration or not records:
        raise ValueError("configuration and trajectory records must not be empty")
    payload = {
        "schema_version": "1.0",
        "units": {"position": "km", "velocity": "km/s", "time": "s",
                  "specific_energy": "km^2/s^2", "angular_momentum": "km^2/s"},
        "configuration": configuration,
        "diagnostics": diagnostics,
        "comparison": comparison,
        "trajectory": records,
    }
    return json.dumps(payload, indent=2, allow_nan=False) + "\n"
