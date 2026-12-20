"""Canonical telemetry schema and field-level data dictionary."""
from __future__ import annotations

SCHEMA_VERSION = "1.0"
REQUIRED_COLUMNS = (
    "schema_version", "run_id", "config_id", "elapsed_time_s", "timestamp_utc",
    "position_x_km", "position_y_km", "position_z_km",
    "velocity_x_km_s", "velocity_y_km_s", "velocity_z_km_s",
    "altitude_km", "speed_km_s", "semimajor_axis_km", "orbital_period_s", "eccentricity",
    "inclination_deg", "raan_deg", "argument_of_periapsis_deg", "mean_anomaly_deg",
    "specific_energy_km2_s2", "specific_angular_momentum_km2_s",
    "specific_angular_momentum_z_km2_s", "force_model", "integrator_method",
    "rtol", "atol", "max_step_s", "atmosphere_model", "spacecraft_mass_kg",
    "drag_reference_area_m2", "drag_coefficient", "atmospheric_density_kg_m3",
    "drag_acceleration_km_s2",
)
STRING_COLUMNS = {"schema_version", "run_id", "config_id", "timestamp_utc", "force_model", "integrator_method", "atmosphere_model"}
NULLABLE_COLUMNS = {
    "timestamp_utc", "semimajor_axis_km", "orbital_period_s", "raan_deg",
    "argument_of_periapsis_deg", "mean_anomaly_deg", "atmosphere_model",
    "spacecraft_mass_kg", "drag_reference_area_m2", "drag_coefficient",
    "atmospheric_density_kg_m3", "drag_acceleration_km_s2", "max_step_s",
}
DATA_DICTIONARY = {
    "schema_version": "Telemetry format version; string.",
    "run_id": "Stable identifier for the immutable simulation configuration.",
    "config_id": "SHA-256 of canonical configuration JSON.",
    "elapsed_time_s": "Elapsed simulation time from initial state, seconds.",
    "timestamp_utc": "ISO-8601 UTC timestamp, null unless a UTC epoch was supplied.",
    "position_*_km": "Earth-centered inertial Cartesian coordinates, km.",
    "velocity_*_km_s": "Earth-centered inertial Cartesian velocity, km/s.",
    "altitude_km": "Geocentric radius minus the simulator reference radius (6371 km).",
    "speed_km_s": "Inertial speed magnitude, km/s.",
    "semimajor_axis_km": "Signed osculating Keplerian semimajor axis; null at zero specific Kepler energy.",
    "orbital_period_s": "Instantaneous Keplerian period for bound elliptic osculating states; otherwise null.",
    "eccentricity": "Magnitude of the osculating eccentricity vector, dimensionless.",
    "inclination_deg": "Osculating inclination relative to simulator z symmetry axis, degrees.",
    "raan_deg": "Osculating right ascension of ascending node; null for equatorial geometry.",
    "argument_of_periapsis_deg": "Osculating argument of periapsis; null for circular or equatorial geometry.",
    "mean_anomaly_deg": "Osculating mean anomaly for non-circular elliptic states; otherwise null.",
    "specific_energy_km2_s2": "Kinetic + selected static gravity potential per unit mass; drag is non-conservative.",
    "specific_angular_momentum_km2_s": "Magnitude of r cross v, km^2/s.",
    "specific_angular_momentum_z_km2_s": "Z component of r cross v, km^2/s.",
    "force_model": "Gravity configuration: two_body or j2; optional drag is recorded separately.",
    "integrator_method": "SciPy solve_ivp method name.",
    "rtol": "Relative integration tolerance.", "atol": "Scalar absolute integration tolerance.",
    "max_step_s": "Maximum adaptive solver step in seconds; infinity means unconstrained.",
    "atmosphere_model": "Density-model class, null when drag is disabled.",
    "spacecraft_mass_kg": "Spacecraft mass, kg; null when drag is disabled.",
    "drag_reference_area_m2": "Drag reference area, m^2; null when drag is disabled.",
    "drag_coefficient": "Dimensionless drag coefficient; null when drag is disabled.",
    "atmospheric_density_kg_m3": "Total mass density, kg/m^3; null when drag is disabled.",
    "drag_acceleration_km_s2": "Drag acceleration magnitude, km/s^2; null when drag is disabled.",
}
