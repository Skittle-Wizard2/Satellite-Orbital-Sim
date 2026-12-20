"""Causal, inference-available feature extraction for observation records."""
from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from anomaly_detection.schema import OBSERVATION_CHANNELS

RAW_FEATURES = tuple(OBSERVATION_CHANNELS)
TEMPORAL_FEATURES = (
    "altitude_rate_km_s", "speed_rate_km_s2", "altitude_rolling_median_km",
    "altitude_rolling_mad_km", "speed_rolling_median_km_s", "speed_rolling_mad_km_s",
    "position_altitude_consistency_km", "altitude_consistency_rate_km_s",
    "speed_velocity_consistency_km_s", "speed_consistency_rate_km_s2",
    "position_frozen_count", "velocity_frozen_count", "altitude_frozen",
    "speed_frozen", "missing_channel_count", "telemetry_record_missing",
    *(f"missing_{channel}" for channel in OBSERVATION_CHANNELS),
)
FEATURE_NAMES = RAW_FEATURES + TEMPORAL_FEATURES


def extract_features(records: list[dict[str, Any]], *, rolling_window: int = 7) -> list[dict[str, float]]:
    """Calculate features by variant sequence with past-only rolling windows.

    Ground-truth fields, labels, run IDs, and event timing are deliberately not
    features. Missing measurements become NaN and explicit missing indicators.
    """
    if rolling_window < 2:
        raise ValueError("rolling_window must be at least 2")
    features: list[dict[str, float]] = []
    windows_by_sequence: dict[tuple[str, str], dict[str, deque[float]]] = {}
    previous_by_sequence: dict[tuple[str, str], dict[str, Any]] = {}
    for row in records:
        sequence = (str(row["simulation_id"]), str(row["variant_id"]))
        if sequence not in windows_by_sequence:
            windows_by_sequence[sequence] = {
                "altitude": deque(maxlen=rolling_window), "speed": deque(maxlen=rolling_window),
                "alt_residual": deque(maxlen=rolling_window), "speed_residual": deque(maxlen=rolling_window),
            }
        windows = windows_by_sequence[sequence]
        previous = previous_by_sequence.get(sequence)
        current: dict[str, float] = {}
        for name in OBSERVATION_CHANNELS:
            value = row.get(name)
            current[name] = float(value) if value is not None and np.isfinite(value) else float("nan")
            current[f"missing_{name}"] = float(not np.isfinite(current[name]))
        px = np.asarray([current[f"position_{axis}_observed_km"] for axis in "xyz"])
        vv = np.asarray([current[f"velocity_{axis}_observed_km_s"] for axis in "xyz"])
        geometric_altitude = float(np.linalg.norm(px) - 6371.0) if np.all(np.isfinite(px)) else float("nan")
        geometric_speed = float(np.linalg.norm(vv)) if np.all(np.isfinite(vv)) else float("nan")
        alt = current["altitude_observed_km"]
        speed = current["speed_observed_km_s"]
        alt_residual = alt - geometric_altitude if np.isfinite(alt) and np.isfinite(geometric_altitude) else float("nan")
        speed_residual = speed - geometric_speed if np.isfinite(speed) and np.isfinite(geometric_speed) else float("nan")
        dt = float(row["elapsed_time_s"] - previous["elapsed_time_s"]) if previous is not None else float("nan")
        if previous is not None and dt <= 0:
            raise ValueError("features require strictly increasing time per sequence")
        def rate(name: str) -> float:
            old = previous.get(name) if previous else None
            new = alt_residual if name == "_alt_residual" else speed_residual if name == "_speed_residual" else row.get(name)
            if previous is None or old is None or new is None or not np.isfinite(old) or not np.isfinite(new):
                return float("nan")
            return float((new - old) / dt)
        def median_mad(key: str) -> tuple[float, float]:
            values = np.asarray(windows[key], dtype=float)
            if not len(values):
                return float("nan"), float("nan")
            med = float(np.median(values))
            return med, float(np.median(np.abs(values-med)))
        current.update({
            "altitude_rate_km_s": rate("altitude_observed_km"),
            "speed_rate_km_s2": rate("speed_observed_km_s"),
            "position_altitude_consistency_km": alt_residual,
            "altitude_consistency_rate_km_s": rate("_alt_residual"),
            "speed_velocity_consistency_km_s": speed_residual,
            "speed_consistency_rate_km_s2": rate("_speed_residual"),
            "position_frozen_count": float(sum(
                current[f"position_{axis}_observed_km"] == previous.get(f"position_{axis}_observed_km")
                for axis in "xyz") if previous else 0),
            "velocity_frozen_count": float(sum(
                current[f"velocity_{axis}_observed_km_s"] == previous.get(f"velocity_{axis}_observed_km_s")
                for axis in "xyz") if previous else 0),
            "altitude_frozen": float(previous is not None and np.isfinite(alt) and alt == previous.get("altitude_observed_km")),
            "speed_frozen": float(previous is not None and np.isfinite(speed) and speed == previous.get("speed_observed_km_s")),
            "missing_channel_count": float(sum(current[f"missing_{name}"] for name in OBSERVATION_CHANNELS)),
            "telemetry_record_missing": float(bool(row.get("telemetry_record_missing", False))),
        })
        current["altitude_rolling_median_km"], current["altitude_rolling_mad_km"] = median_mad("altitude")
        current["speed_rolling_median_km_s"], current["speed_rolling_mad_km_s"] = median_mad("speed")
        # Append only after calculating so all window values are at or before t.
        if np.isfinite(alt): windows["altitude"].append(alt)
        if np.isfinite(speed): windows["speed"].append(speed)
        if np.isfinite(alt_residual): windows["alt_residual"].append(alt_residual)
        if np.isfinite(speed_residual): windows["speed_residual"].append(speed_residual)
        previous_by_sequence[sequence] = {
            **row, "_alt_residual": alt_residual, "_speed_residual": speed_residual,
        }
        features.append(current)
    return features
