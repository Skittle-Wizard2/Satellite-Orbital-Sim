from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from simulation.orbital_elements import orbital_elements_to_state
from telemetry.analytics import run_analytics, run_detail
from telemetry.features import orbital_features, telemetry_records
from telemetry.pipeline import PipelineConfig, run_pipeline
from telemetry.schema import DATA_DICTIONARY, REQUIRED_COLUMNS
from telemetry.storage import list_runs
from telemetry.validation import validate_records


def test_orbital_features_identify_circular_and_equatorial_singularities():
    circular_equatorial = orbital_elements_to_state(7000.0, 0.0, 0.0, 0.0, 0.0, 45.0)
    features = orbital_features(circular_equatorial)
    assert features["raan_deg"] is None
    assert features["argument_of_periapsis_deg"] is None
    assert features["mean_anomaly_deg"] is None
    assert features["semimajor_axis_km"] == pytest.approx(7000.0)


def test_orbital_features_return_signed_hyperbolic_semimajor_axis():
    state = np.array([7000.0, 0, 0, 0, 12.0, 1.0])
    features = orbital_features(state)
    assert features["eccentricity"] > 1.0
    assert features["semimajor_axis_km"] < 0.0
    assert features["mean_anomaly_deg"] is None


def test_schema_has_units_and_nullable_classical_angles():
    assert "position_*_km" in DATA_DICTIONARY
    assert "argument_of_periapsis_deg" in REQUIRED_COLUMNS
    assert "null" in DATA_DICTIONARY["argument_of_periapsis_deg"]


def test_validation_rejects_corrupted_nonfinite_and_duplicate_time():
    state = orbital_elements_to_state(6671, .001, 51.6, 15, 25, 0)
    rows = telemetry_records(np.array([0.0, 10.0]), np.vstack([state, state]),
                             run_id="r", config_id="c", force_model="two_body",
                             method="RK45", rtol=1e-9, atol=1e-12, max_step_s=10)
    corrupt = [dict(row) for row in rows]
    corrupt[1]["elapsed_time_s"] = 0.0
    corrupt[1]["position_x_km"] = float("nan")
    corrupt[0]["altitude_km"] += 1.0
    result = validate_records(corrupt, expected_run_id="other", expected_rows=3)
    assert not result.valid
    assert any("duplicate elapsed" in error for error in result.errors)
    assert any("non-finite position_x_km" in error for error in result.errors)
    assert any("run_id" in error for error in result.errors)
    assert any("row count" in error for error in result.errors)
    assert any("inconsistent with raw state" in error for error in result.errors)


def test_validation_rejects_wrong_field_type():
    state = orbital_elements_to_state(6671, .001, 51.6, 15, 25, 0)
    row = telemetry_records(np.array([0.0]), state.reshape(1, 6), run_id="r", config_id="c",
                            force_model="two_body", method="RK45", rtol=1e-9,
                            atol=1e-12, max_step_s=None)[0]
    row["velocity_y_km_s"] = "not a number"
    assert any("invalid numeric type" in err for err in validate_records([row]).errors)


def test_pipeline_parquet_duckdb_and_rerun_are_idempotent(tmp_path):
    config = PipelineConfig(duration_s=240.0, output_step_s=60.0)
    first = run_pipeline(config, tmp_path)
    second = run_pipeline(config, tmp_path)
    assert first["run_id"] == second["run_id"]
    assert second["status"] == "completed"
    assert first["row_count"] == 5
    assert first["validation"]["valid"]
    database = tmp_path / "mission_analytics.duckdb"
    stored_run = list_runs(database)[0]
    assert not Path(stored_run["telemetry_path"]).is_absolute()
    assert not Path(stored_run["report_path"]).is_absolute()
    summary = run_analytics(database)["run_summary"]
    assert len(summary) == 1
    assert summary[0]["row_count"] == 5
    detail = run_detail(database, first["run_id"])
    assert len(detail) == 5
    assert detail[0]["schema_version"] == "1.0"


def test_failed_model_range_is_recorded_without_completed_run(tmp_path):
    config = PipelineConfig(semimajor_axis_km=8000, duration_s=60, output_step_s=60,
                            drag_enabled=True)
    # At 1629 km, default exponential model is outside its supported interval.
    with pytest.raises(ValueError, match="outside atmosphere model range"):
        run_pipeline(config, tmp_path)
    failures = list((tmp_path / "failures").glob("*.json"))
    assert len(failures) == 1
    failure = json.loads(failures[0].read_text(encoding="utf-8"))
    assert failure["status"] == "failed"
    assert failure["failed_stage"] == "simulation"
    assert not list((tmp_path / "runs").glob("sim-*/run_manifest.json"))


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        PipelineConfig(eccentricity=1.0).validate()
    with pytest.raises(ValueError):
        PipelineConfig(drag_enabled=True, mass_kg=0).validate()
    with pytest.raises(ValueError, match="perigee"):
        PipelineConfig(semimajor_axis_km=6300, eccentricity=.01).validate()
