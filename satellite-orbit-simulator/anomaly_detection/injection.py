"""Deterministic synthetic sensor noise and labeled fault injection."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Any

import numpy as np

from anomaly_detection.schema import DATASET_SCHEMA_VERSION, OBSERVATION_CHANNELS

ANOMALY_TYPES = (
    "measurement_spike", "sensor_bias", "gradual_drift", "missing_value",
    "telemetry_dropout", "increased_noise", "frozen_sensor", "cross_channel_inconsistency",
)
NOMINAL_NOISE_SIGMA = {
    "position_*_observed_km": 0.02,
    "velocity_*_observed_km_s": 2e-5,
    "altitude_observed_km": 0.05,
    "speed_observed_km_s": 2e-5,
}


def _seed(*parts: object) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def build_noisy_observations(source_rows: list[dict[str, Any]], *, simulation_id: str,
                             config_id: str, noise_level: str, noise_scale: float,
                             noise_seed: int) -> list[dict[str, Any]]:
    """Create a separate observation layer; source rows are never mutated."""
    if len(source_rows) < 8:
        raise ValueError("at least 8 baseline samples are required for event placement")
    if noise_level not in ("low", "nominal", "high") or not np.isfinite(noise_scale) or noise_scale <= 0:
        raise ValueError("invalid illustrative noise configuration")
    rng = np.random.default_rng(noise_seed)
    result = []
    for row in source_rows:
        record: dict[str, Any] = {
            "dataset_schema_version": DATASET_SCHEMA_VERSION,
            "elapsed_time_s": float(row["elapsed_time_s"]),
            "timestamp_utc": row.get("timestamp_utc"),
            "config_id": config_id,
            "simulation_id": simulation_id,
            "truth_position_x_km": float(row["position_x_km"]),
            "truth_position_y_km": float(row["position_y_km"]),
            "truth_position_z_km": float(row["position_z_km"]),
            "truth_velocity_x_km_s": float(row["velocity_x_km_s"]),
            "truth_velocity_y_km_s": float(row["velocity_y_km_s"]),
            "truth_velocity_z_km_s": float(row["velocity_z_km_s"]),
            "truth_altitude_km": float(row["altitude_km"]),
            "truth_speed_km_s": float(row["speed_km_s"]),
            "gravity_model": row["force_model"],
            "drag_enabled": row["drag_acceleration_km_s2"] is not None,
            "noise_level": noise_level,
            "noise_seed": int(noise_seed),
        }
        for observed, truth_key, sigma_key in [
            ("position_x_observed_km", "position_x_km", "position_*_observed_km"),
            ("position_y_observed_km", "position_y_km", "position_*_observed_km"),
            ("position_z_observed_km", "position_z_km", "position_*_observed_km"),
            ("velocity_x_observed_km_s", "velocity_x_km_s", "velocity_*_observed_km_s"),
            ("velocity_y_observed_km_s", "velocity_y_km_s", "velocity_*_observed_km_s"),
            ("velocity_z_observed_km_s", "velocity_z_km_s", "velocity_*_observed_km_s"),
            ("altitude_observed_km", "altitude_km", "altitude_observed_km"),
            ("speed_observed_km_s", "speed_km_s", "speed_observed_km_s"),
        ]:
            record[observed] = float(row[truth_key]) + float(rng.normal(0, NOMINAL_NOISE_SIGMA[sigma_key] * noise_scale))
        result.append(record)
    return result


def inject_fault(clean_observations: list[dict[str, Any]], anomaly_type: str, *,
                 dataset_id: str, experiment_id: str, scenario_family_id: str,
                 dataset_split: str, variant_id: str, fault_seed: int,
                 severity_level: str = "mild", severity_scale: float = 1.0,
                 duration_fraction: float | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Copy and inject one event. End index/time are inclusive in event labels."""
    if anomaly_type not in ANOMALY_TYPES:
        raise ValueError(f"unsupported anomaly_type {anomaly_type!r}")
    if len(clean_observations) < 8:
        raise ValueError("at least 8 observations are required")
    if severity_level not in ("mild", "strong") or not np.isfinite(severity_scale) or severity_scale <= 0:
        raise ValueError("severity must be mild/strong with a positive finite scale")
    if duration_fraction is not None and (not np.isfinite(duration_fraction) or not 0 < duration_fraction <= 1):
        raise ValueError("duration_fraction must lie in (0, 1]")
    output = deepcopy(clean_observations)
    rng = np.random.default_rng(fault_seed)
    n = len(output)
    start = int(rng.integers(max(1, n // 5), max(2, (3 * n) // 5)))
    default_length = max(3, n // 8)
    duration_length = max(1, int(round(n * duration_fraction))) if duration_fraction is not None else default_length
    end = min(n - 1, start + default_length - 1)
    channel_index = int(rng.integers(0, len(OBSERVATION_CHANNELS)))
    channel = OBSERVATION_CHANNELS[channel_index]
    magnitude = 0.0
    unit = "channel_native_units"
    parameters: dict[str, Any] = {"requested_severity_scale": float(severity_scale)}
    if anomaly_type == "measurement_spike":
        end = start
        channel = ("altitude_observed_km", "velocity_y_observed_km_s", "position_x_observed_km")[fault_seed % 3]
        base = NOMINAL_NOISE_SIGMA["altitude_observed_km"] if channel == "altitude_observed_km" else (
            NOMINAL_NOISE_SIGMA["velocity_*_observed_km_s"] if channel.startswith("velocity") else NOMINAL_NOISE_SIGMA["position_*_observed_km"])
        magnitude = float(base * (6 if severity_level == "mild" else 18) * severity_scale)
        output[start][channel] += magnitude
    elif anomaly_type == "sensor_bias":
        channel = "altitude_observed_km"
        end = min(n - 1, start + duration_length - 1)
        magnitude = float(NOMINAL_NOISE_SIGMA["altitude_observed_km"] * (5 if severity_level == "mild" else 15) * severity_scale)
        for index in range(start, end + 1):
            output[index][channel] += magnitude
    elif anomaly_type == "gradual_drift":
        channel = "altitude_observed_km"
        end = min(n - 1, start + duration_length - 1)
        magnitude = float(NOMINAL_NOISE_SIGMA["altitude_observed_km"] * (8 if severity_level == "mild" else 22) * severity_scale)
        for offset, index in enumerate(range(start, end + 1), start=1):
            output[index][channel] += magnitude * offset / (end - start + 1)
        parameters["ramp_shape"] = "linear causal ramp to final offset"
    elif anomaly_type == "missing_value":
        end = min(n - 1, start + (duration_length - 1 if duration_fraction is not None else 0))
        channel = OBSERVATION_CHANNELS[channel_index]
        magnitude = float(end-start+1)
        unit = "consecutive_missing_samples"
        for index in range(start, end + 1):
            output[index][channel] = None
    elif anomaly_type == "telemetry_dropout":
        dropout_length = duration_length if duration_fraction is not None else max(2, n // 20)
        end = min(n - 1, start + dropout_length - 1)
        for index in range(start, end + 1):
            for name in OBSERVATION_CHANNELS:
                output[index][name] = None
            output[index]["telemetry_record_missing"] = True
        channel = "all_observation_channels"
        magnitude = float(end - start + 1)
        unit = "consecutive_records"
    elif anomaly_type == "increased_noise":
        channel = "altitude_observed_km"
        end = min(n - 1, start + duration_length - 1)
        sigma = NOMINAL_NOISE_SIGMA["altitude_observed_km"] * (8 if severity_level == "mild" else 16) * severity_scale
        for index in range(start, end + 1):
            output[index][channel] += float(rng.normal(0, sigma))
        magnitude = float(sigma)
        unit = "km_standard_deviation"
    elif anomaly_type == "frozen_sensor":
        channel = "velocity_x_observed_km_s"
        freeze_length = duration_length if duration_fraction is not None else max(5, n // 7)
        end = min(n - 1, start + freeze_length - 1)
        magnitude = float(output[start][channel])
        for index in range(start + 1, end + 1):
            output[index][channel] = magnitude
        parameters["freeze_value_native_units"] = magnitude
    elif anomaly_type == "cross_channel_inconsistency":
        channel = "altitude_observed_km"
        end = min(n - 1, start + duration_length - 1)
        magnitude = float((2.0 if severity_level == "mild" else 8.0) * severity_scale)
        unit = "km_bias_relative_to_measured_position"
        for index in range(start, end + 1):
            output[index][channel] += magnitude
    affected = list(OBSERVATION_CHANNELS) if anomaly_type == "telemetry_dropout" else [channel]
    event_id = "event-" + hashlib.sha256(f"{dataset_id}|{scenario_family_id}|{variant_id}|{fault_seed}".encode()).hexdigest()[:16]
    for index, row in enumerate(output):
        row["dataset_schema_version"] = DATASET_SCHEMA_VERSION
        row["dataset_id"] = dataset_id
        row["experiment_id"] = experiment_id
        row["scenario_family_id"] = scenario_family_id
        row["dataset_split"] = dataset_split
        row["variant_id"] = variant_id
        row["fault_seed"] = int(fault_seed)
        row["severity_level"] = severity_level
        row["severity_scale"] = float(severity_scale)
        row["is_anomaly"] = bool(start <= index <= end)
        row["anomaly_type"] = anomaly_type if start <= index <= end else None
        row["event_id"] = event_id if start <= index <= end else None
        row["anomalous_channels"] = affected if start <= index <= end else []
        row["label_status"] = "known"
        row.setdefault("telemetry_record_missing", False)
    event = {
        "dataset_id": dataset_id, "experiment_id": experiment_id,
        "simulation_id": clean_observations[0]["simulation_id"],
        "scenario_family_id": scenario_family_id, "dataset_split": dataset_split,
        "variant_id": variant_id, "event_id": event_id, "anomaly_type": anomaly_type,
        "affected_channels": affected, "start_index": start, "end_index": end,
        "start_time_s": float(output[start]["elapsed_time_s"]),
        "end_time_s": float(output[end]["elapsed_time_s"]),
        "event_duration_samples": int(end-start+1),
        "duration_fraction_requested": (float(duration_fraction) if duration_fraction is not None else None),
        "injection_magnitude": magnitude, "magnitude_unit": unit,
        "severity_level": severity_level, "severity_scale": float(severity_scale),
        "fault_seed": int(fault_seed), "noise_seed": clean_observations[0]["noise_seed"],
        "parameters_json": json.dumps(parameters, sort_keys=True),
    }
    return output, event


def label_clean_observations(clean_observations: list[dict[str, Any]], *, dataset_id: str,
                             experiment_id: str, scenario_family_id: str,
                             dataset_split: str) -> list[dict[str, Any]]:
    output = deepcopy(clean_observations)
    for row in output:
        row.update({"dataset_schema_version": DATASET_SCHEMA_VERSION,
                    "dataset_id": dataset_id, "experiment_id": experiment_id,
                    "scenario_family_id": scenario_family_id, "dataset_split": dataset_split,
                    "variant_id": "clean", "fault_seed": None, "severity_level": None,
                    "severity_scale": None, "is_anomaly": False, "anomaly_type": None,
                    "event_id": None, "anomalous_channels": [], "label_status": "known",
                    "telemetry_record_missing": False})
    return output
