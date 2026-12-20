"""Validated dashboard-safe orbit run inputs."""
from __future__ import annotations

import numpy as np

from simulation.physics import EARTH_J2_REFERENCE_RADIUS

MAX_OUTPUT_SAMPLES = 10_000
EARTH_RADIUS_KM = EARTH_J2_REFERENCE_RADIUS


def validate_orbit_inputs(
    semimajor_axis_km: float,
    eccentricity: float,
    inclination_deg: float,
    raan_deg: float,
    argument_of_periapsis_deg: float,
    true_anomaly_deg: float,
    duration_s: float,
    output_step_s: float,
) -> list[str]:
    """Check element domains, Earth intersection, and manageable output size."""
    errors: list[str] = []
    values = {
        "Semi-major axis": semimajor_axis_km,
        "Eccentricity": eccentricity,
        "Inclination": inclination_deg,
        "RAAN": raan_deg,
        "Argument of periapsis": argument_of_periapsis_deg,
        "True anomaly": true_anomaly_deg,
        "Duration": duration_s,
        "Time step": output_step_s,
    }
    for name, value in values.items():
        if not np.isfinite(value):
            errors.append(f"{name} must be finite.")
    if semimajor_axis_km <= 0.0:
        errors.append("Semi-major axis must be greater than zero.")
    if not 0.0 <= eccentricity < 1.0:
        errors.append("Eccentricity must satisfy 0 <= e < 1.")
    if not 0.0 <= inclination_deg <= 180.0:
        errors.append("Inclination must be between 0 and 180 degrees.")
    if duration_s <= 0.0:
        errors.append("Simulation duration must be positive.")
    if output_step_s <= 0.0:
        errors.append("Output time step must be positive.")
    if (np.isfinite(semimajor_axis_km) and np.isfinite(eccentricity)
            and semimajor_axis_km > 0.0 and 0.0 <= eccentricity < 1.0
            and semimajor_axis_km * (1.0 - eccentricity) <= EARTH_RADIUS_KM):
        errors.append(f"Initial perigee must remain above the {EARTH_RADIUS_KM:g} km Earth reference radius.")
    if (np.isfinite(duration_s) and np.isfinite(output_step_s)
            and duration_s > 0.0 and output_step_s > 0.0
            and np.ceil(duration_s / output_step_s) + 1 > MAX_OUTPUT_SAMPLES):
        errors.append(f"Requested output exceeds {MAX_OUTPUT_SAMPLES:,} samples; increase the interval or shorten duration.")
    return errors
