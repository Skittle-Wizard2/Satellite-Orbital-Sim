"""Versioned orbit telemetry derivation; inputs are Cartesian km and km/s."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

from simulation.atmosphere import (
    AtmosphericDensityModel, DragProperties, ExponentialAtmosphere,
    atmospheric_drag_acceleration,
)
from simulation.physics import EARTH_J2_REFERENCE_RADIUS, J2_EARTH, MU_EARTH

SCHEMA_VERSION = "1.0"
ELEMENT_SINGULARITY_TOL = 1e-10


def orbital_features(state: np.ndarray, force_model: str = "two_body") -> dict[str, float | None]:
    """Return osculating elements and diagnostics from one finite Cartesian state.

    Classical RAAN is null for equatorial geometry and argument of periapsis is
    null for circular geometry. Semimajor axis is signed; unbound states are
    represented by negative ``a`` rather than rejected.
    """
    y = np.asarray(state, dtype=float)
    if y.shape != (6,) or not np.all(np.isfinite(y)):
        raise ValueError("state must contain six finite Cartesian values")
    if force_model not in ("two_body", "j2"):
        raise ValueError("force_model must be 'two_body' or 'j2'")
    r, v = y[:3], y[3:]
    radius = float(np.linalg.norm(r))
    if radius <= 0:
        raise ValueError("position magnitude must be positive")
    h = np.cross(r, v)
    hmag = float(np.linalg.norm(h))
    if hmag <= 0:
        raise ValueError("radial states have undefined orbital plane")
    energy_kepler = float(np.dot(v, v) / 2 - MU_EARTH / radius)
    semimajor = -MU_EARTH / (2 * energy_kepler) if abs(energy_kepler) > 1e-15 else None
    evec = np.cross(v, h) / MU_EARTH - r / radius
    eccentricity = float(np.linalg.norm(evec))
    inclination = float(np.degrees(np.arctan2(np.hypot(h[0], h[1]), h[2])))
    node = np.cross([0.0, 0.0, 1.0], h)
    nmag = float(np.linalg.norm(node))
    raan = None
    if nmag > ELEMENT_SINGULARITY_TOL * hmag:
        raan = float(np.degrees(np.arctan2(node[1], node[0])) % 360.0)
    argp = mean_anomaly = None
    if eccentricity > ELEMENT_SINGULARITY_TOL:
        if raan is not None:
            argp_rad = np.arctan2(
                np.dot(np.cross(node, evec), h) / (nmag * eccentricity * hmag),
                np.dot(node, evec) / (nmag * eccentricity),
            )
            argp = float(np.degrees(argp_rad) % 360.0)
        # True anomaly then eccentric anomaly and mean anomaly (elliptic only).
        cos_nu = np.clip(np.dot(evec, r) / (eccentricity * radius), -1.0, 1.0)
        sin_nu = np.dot(np.cross(evec, r), h) / (eccentricity * radius * hmag)
        nu = float(np.arctan2(sin_nu, cos_nu))
        if eccentricity < 1.0:
            E = 2.0 * np.arctan2(
                np.sqrt(1.0 - eccentricity) * np.sin(nu / 2),
                np.sqrt(1.0 + eccentricity) * np.cos(nu / 2),
            )
            mean_anomaly = float(np.degrees(E - eccentricity * np.sin(E)) % 360.0)
    energy = energy_kepler
    if force_model == "j2":
        z2_over_r2 = (r[2] / radius) ** 2
        energy += MU_EARTH * J2_EARTH * EARTH_J2_REFERENCE_RADIUS**2 * (3*z2_over_r2 - 1) / (2 * radius**3)
    return {
        "altitude_km": radius - EARTH_J2_REFERENCE_RADIUS,
        "speed_km_s": float(np.linalg.norm(v)),
        "semimajor_axis_km": None if semimajor is None else float(semimajor),
        "orbital_period_s": (float(2*np.pi*np.sqrt(semimajor**3/MU_EARTH))
                             if semimajor is not None and semimajor > 0 and eccentricity < 1.0 else None),
        "eccentricity": eccentricity,
        "inclination_deg": inclination,
        "raan_deg": raan,
        "argument_of_periapsis_deg": argp,
        "mean_anomaly_deg": mean_anomaly,
        "specific_energy_km2_s2": float(energy),
        "specific_angular_momentum_km2_s": hmag,
        "specific_angular_momentum_z_km2_s": float(h[2]),
    }


def telemetry_records(
    times: np.ndarray, states: np.ndarray, *, run_id: str, config_id: str,
    force_model: str, method: str, rtol: float, atol: float,
    max_step_s: float | None, drag_properties: DragProperties | None = None,
    atmosphere: AtmosphericDensityModel | None = None,
    epoch_utc: datetime | None = None,
) -> list[dict[str, Any]]:
    """Build canonical version-1 records from propagator output."""
    t, y = np.asarray(times, dtype=float), np.asarray(states, dtype=float)
    if t.ndim != 1 or y.shape != (len(t), 6) or len(t) == 0:
        raise ValueError("time/state arrays must have shapes (n,) and (n, 6)")
    if epoch_utc is not None:
        if epoch_utc.tzinfo is None or epoch_utc.utcoffset() is None:
            raise ValueError("epoch_utc must be timezone-aware")
        epoch_utc = epoch_utc.astimezone(timezone.utc)
    density_model = atmosphere or ExponentialAtmosphere()
    records = []
    for time_s, state in zip(t, y):
        features = orbital_features(state, force_model)
        record: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "config_id": config_id,
            "elapsed_time_s": float(time_s),
            "timestamp_utc": (epoch_utc + timedelta(seconds=float(time_s))).isoformat() if epoch_utc else None,
            **{f"position_{axis}_km": float(value) for axis, value in zip("xyz", state[:3])},
            **{f"velocity_{axis}_km_s": float(value) for axis, value in zip("xyz", state[3:])},
            **features,
            "force_model": force_model,
            "integrator_method": method,
            "rtol": float(rtol),
            "atol": float(atol),
            "max_step_s": float(max_step_s) if max_step_s is not None and np.isfinite(max_step_s) else None,
            "atmosphere_model": type(density_model).__name__ if drag_properties else None,
            "spacecraft_mass_kg": drag_properties.mass_kg if drag_properties else None,
            "drag_reference_area_m2": drag_properties.reference_area_m2 if drag_properties else None,
            "drag_coefficient": drag_properties.drag_coefficient if drag_properties else None,
            "atmospheric_density_kg_m3": None,
            "drag_acceleration_km_s2": None,
        }
        if drag_properties:
            density_from_eci = getattr(density_model, "density_from_eci", None)
            density = density_from_eci(state[:3], float(time_s)) if callable(density_from_eci) else density_model.density_kg_m3(features["altitude_km"])
            accel = atmospheric_drag_acceleration(state[:3], state[3:], drag_properties, density_model, time_s=float(time_s))
            record["atmospheric_density_kg_m3"] = float(density)
            record["drag_acceleration_km_s2"] = float(np.linalg.norm(accel))
        records.append(record)
    return records
