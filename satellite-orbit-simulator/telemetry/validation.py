"""Schema, provenance, temporal, and basic physical telemetry checks."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable

import numpy as np

from telemetry.features import orbital_features
from telemetry.schema import NULLABLE_COLUMNS, REQUIRED_COLUMNS, SCHEMA_VERSION, STRING_COLUMNS


@dataclass
class ValidationResult:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    rows_checked: int = 0
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def valid(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict[str, Any]:
        return {"valid": self.valid, "rows_checked": self.rows_checked, "errors": self.errors,
                "warnings": self.warnings, "physical_diagnostics": self.diagnostics}


def validate_records(records: Iterable[dict[str, Any]], *, expected_run_id: str | None = None,
                     expected_config_id: str | None = None, expected_rows: int | None = None) -> ValidationResult:
    rows = list(records)
    result = ValidationResult(rows_checked=len(rows))
    if not rows:
        result.errors.append("telemetry contains no rows")
        return result
    columns = set(rows[0])
    missing = sorted(set(REQUIRED_COLUMNS) - columns)
    if missing:
        result.errors.append(f"missing required columns: {', '.join(missing)}")
        return result
    extras = sorted(columns - set(REQUIRED_COLUMNS))
    if extras:
        result.errors.append(f"unexpected columns: {', '.join(extras)}")
    ids = set()
    times = []
    for index, row in enumerate(rows):
        if set(row) != columns:
            result.errors.append(f"row {index} has inconsistent columns")
        if row.get("schema_version") != SCHEMA_VERSION:
            result.errors.append(f"row {index} has unsupported schema version")
        ids.add((repr(row.get("run_id")), repr(row.get("config_id"))))
        if expected_run_id and row.get("run_id") != expected_run_id:
            result.errors.append(f"row {index} run_id does not match metadata")
        if expected_config_id and row.get("config_id") != expected_config_id:
            result.errors.append(f"row {index} config_id does not match metadata")
        for column in REQUIRED_COLUMNS:
            value = row.get(column)
            if value is None:
                if column not in NULLABLE_COLUMNS:
                    result.errors.append(f"row {index} is missing non-nullable {column}")
                continue
            if column in STRING_COLUMNS:
                if not isinstance(value, str):
                    result.errors.append(f"row {index} has invalid string type for {column}")
                elif column in ("run_id", "config_id", "schema_version", "force_model", "integrator_method") and not value:
                    result.errors.append(f"row {index} has empty {column}")
            elif isinstance(value, bool) or not isinstance(value, (float, int, np.number)):
                result.errors.append(f"row {index} has invalid numeric type for {column}")
            elif not np.isfinite(value):
                result.errors.append(f"row {index} has non-finite {column}")
        times.append(row.get("elapsed_time_s"))
        if row.get("force_model") not in ("two_body", "j2"):
            result.errors.append(f"row {index} has unsupported force model")
        if row.get("altitude_km") is not None and isinstance(row["altitude_km"], (int, float, np.number)) and row["altitude_km"] <= 0:
            result.errors.append(f"row {index} is below the simulator Earth reference radius")
        drag_fields = ("atmosphere_model", "spacecraft_mass_kg", "drag_reference_area_m2", "drag_coefficient",
                       "atmospheric_density_kg_m3", "drag_acceleration_km_s2")
        drag_values = [row.get(name) for name in drag_fields]
        if any(value is None for value in drag_values) and not all(value is None for value in drag_values):
            result.errors.append(f"row {index} has incomplete drag configuration or diagnostics")
        for field_name in ("spacecraft_mass_kg", "drag_reference_area_m2", "drag_coefficient"):
            value = row.get(field_name)
            if value is not None and isinstance(value, (int, float, np.number)) and value <= 0:
                result.errors.append(f"row {index} has nonpositive {field_name}")
        if isinstance(row.get("eccentricity"), (int, float, np.number)) and row["eccentricity"] < 0:
            result.errors.append(f"row {index} has negative eccentricity")
        if isinstance(row.get("atmospheric_density_kg_m3"), (int, float, np.number)) and row["atmospheric_density_kg_m3"] < 0:
            result.errors.append(f"row {index} has negative atmospheric density")
        try:
            raw_state = np.asarray([
                row.get("position_x_km", np.nan), row.get("position_y_km", np.nan), row.get("position_z_km", np.nan),
                row.get("velocity_x_km_s", np.nan), row.get("velocity_y_km_s", np.nan), row.get("velocity_z_km_s", np.nan),
            ], dtype=float)
        except (TypeError, ValueError):
            raw_state = np.full(6, np.nan)
        if np.all(np.isfinite(raw_state)) and row.get("force_model") in ("two_body", "j2"):
            try:
                derived = orbital_features(raw_state, row["force_model"])
                for name, expected in derived.items():
                    actual = row.get(name)
                    if expected is None and actual is not None:
                        result.errors.append(f"row {index} processed {name} is inconsistent with raw state")
                    elif expected is not None and (actual is None or not isinstance(actual, (float, int, np.number)) or not np.isclose(actual, expected, rtol=1e-10, atol=1e-12)):
                        result.errors.append(f"row {index} processed {name} is inconsistent with raw state")
            except ValueError as exc:
                result.errors.append(f"row {index} has an invalid Cartesian state: {exc}")
    if len(ids) != 1:
        result.errors.append("telemetry mixes run/config identifiers")
    for field_name in ("force_model", "integrator_method", "rtol", "atol", "max_step_s",
                       "atmosphere_model", "spacecraft_mass_kg", "drag_reference_area_m2", "drag_coefficient"):
        if len({repr(row.get(field_name)) for row in rows}) != 1:
            result.errors.append(f"telemetry mixes configuration values for {field_name}")
    numeric_times = [float(t) for t in times if isinstance(t, (int, float, np.number)) and np.isfinite(t)]
    if len(numeric_times) != len(times):
        result.errors.append("elapsed times must be finite numeric values")
    elif len(set(numeric_times)) != len(numeric_times):
        result.errors.append("telemetry contains duplicate elapsed times")
    elif not np.all(np.diff(numeric_times) > 0):
        result.errors.append("elapsed times must be strictly increasing")
    if expected_rows is not None and len(rows) != expected_rows:
        result.errors.append(f"unexpected row count: expected {expected_rows}, got {len(rows)}")
    if rows[0].get("timestamp_utc") is None:
        result.warnings.append("absolute UTC timestamps unavailable; elapsed seconds remain authoritative")
    if rows[0].get("drag_acceleration_km_s2") is None:
        result.warnings.append("drag diagnostics unavailable for this gravity-only run")
    def diagnostic_range(field: str) -> float | None:
        values = [row.get(field) for row in rows]
        if any(not isinstance(value, (int, float, np.number)) or not np.isfinite(value) for value in values):
            return None
        arr = np.asarray(values, dtype=float)
        return float(np.max(np.abs(arr-arr[0])) / max(abs(float(arr[0])), 1e-15))

    if any(not isinstance(t, (int, float, np.number)) or not np.isfinite(t) for t in times):
        result.errors.append("elapsed times must be finite numeric values")
    for row in rows:
        if row.get("timestamp_utc") is not None:
            try:
                timestamp = datetime.fromisoformat(row["timestamp_utc"].replace("Z", "+00:00"))
                if timestamp.tzinfo is None:
                    raise ValueError("timezone is required")
            except (TypeError, ValueError, AttributeError):
                result.errors.append("timestamp_utc must be ISO-8601 with an explicit timezone")
                break
    model = rows[0].get("force_model")
    drag_on = rows[0].get("drag_acceleration_km_s2") is not None
    result.diagnostics = {
        "expected_invariants": ("none; drag makes the orbit non-conservative" if drag_on else
                                 "static J2 total specific energy and axial angular momentum" if model == "j2" else
                                 "point-mass specific energy and full angular-momentum magnitude"),
        "max_relative_specific_energy_variation": diagnostic_range("specific_energy_km2_s2"),
        "max_relative_angular_momentum_magnitude_variation": diagnostic_range("specific_angular_momentum_km2_s"),
        "max_relative_axial_angular_momentum_variation": diagnostic_range("specific_angular_momentum_z_km2_s"),
        "interpretation": "reported as diagnostics without a universal rejection threshold; use solver-specific convergence evidence",
    }
    return result
