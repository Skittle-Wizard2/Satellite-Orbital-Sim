"""Versioned synthetic-observation dataset definition."""
from __future__ import annotations

DATASET_SCHEMA_VERSION = "1.0"
OBSERVATION_CHANNELS = (
    "position_x_observed_km", "position_y_observed_km", "position_z_observed_km",
    "velocity_x_observed_km_s", "velocity_y_observed_km_s", "velocity_z_observed_km_s",
    "altitude_observed_km", "speed_observed_km_s",
)
TRUTH_COLUMNS = (
    "truth_position_x_km", "truth_position_y_km", "truth_position_z_km",
    "truth_velocity_x_km_s", "truth_velocity_y_km_s", "truth_velocity_z_km_s",
    "truth_altitude_km", "truth_speed_km_s",
)
FEATURE_EXCLUSION_COLUMNS = set(TRUTH_COLUMNS) | {
    "dataset_id", "experiment_id", "simulation_id", "config_id", "scenario_family_id",
    "variant_id", "elapsed_time_s", "timestamp_utc", "gravity_model", "drag_enabled",
    "noise_level", "noise_seed", "fault_seed", "dataset_split", "is_anomaly",
    "anomaly_type", "event_id", "anomalous_channels", "label_status",
    "telemetry_record_missing", "severity_level", "severity_scale",
}
DATA_DICTIONARY = {
    "dataset_schema_version": "Synthetic observation dataset format version.",
    "dataset_id": "Stable dataset identifier derived from generation configuration and seed.",
    "experiment_id": "Identifier for one end-to-end anomaly experiment.",
    "simulation_id": "Existing simulator run ID; all variants remain in one data split.",
    "config_id": "Simulator configuration hash from schema-v1 source telemetry.",
    "scenario_family_id": "Unique orbital/force configuration group for split isolation.",
    "variant_id": "clean or one controlled single-fault observation sequence.",
    "elapsed_time_s": "Canonical simulator elapsed time, seconds.",
    "timestamp_utc": "UTC timestamp from original run if present; otherwise null.",
    "position_*_observed_km": "Synthetic position sensor observation in Earth-centered inertial frame, km.",
    "velocity_*_observed_km_s": "Synthetic velocity sensor observation in ECI, km/s.",
    "altitude_observed_km": "Independent synthetic altitude channel, geocentric radius minus simulator reference radius, km.",
    "speed_observed_km_s": "Synthetic speed channel, km/s.",
    "truth_*": "Unmodified propagator state/features. Ground truth only; excluded from model features.",
    "noise_level": "Illustrative nominal noise tier (low/nominal/high); not a sensor specification.",
    "is_anomaly": "Point-level ground-truth label, 1 only during an injected event.",
    "anomalous_channels": "List of observation channels affected during this time sample.",
    "event_id": "Event-table key; null for clean observations and outside event windows.",
    "telemetry_record_missing": "True for a simulated multi-channel dropout; canonical time row is retained.",
    "label_status": "known for generated clean/fault cases; reserved unknown value is not used for training.",
}

EVENT_COLUMNS = (
    "dataset_id", "experiment_id", "simulation_id", "scenario_family_id", "dataset_split",
    "variant_id", "event_id", "anomaly_type", "affected_channels", "start_index", "end_index",
    "start_time_s", "end_time_s", "injection_magnitude", "magnitude_unit", "severity_level",
    "severity_scale", "fault_seed", "noise_seed", "parameters_json",
)
