from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from anomaly_detection.dataset import validate_dataset
from anomaly_detection.detectors import fit_and_predict, load_trusted_model, quantile_threshold, supervised_fpr_threshold
from anomaly_detection.evaluation import evaluate, point_metrics
from anomaly_detection.features import FEATURE_NAMES, extract_features
from anomaly_detection.injection import (
    ANOMALY_TYPES, build_noisy_observations, inject_fault, label_clean_observations,
)
from anomaly_detection.schema import OBSERVATION_CHANNELS, TRUTH_COLUMNS
from anomaly_detection.splits import assert_no_leakage, validate_group_splits
from simulation.orbital_elements import orbital_elements_to_state
from telemetry.features import telemetry_records


def _base_rows(simulation_id="sim-a", count=36):
    times = np.arange(count, dtype=float)*60
    records = []
    for i, t in enumerate(times):
        phase = i*.04
        state = np.array([7000*np.cos(phase), 7000*np.sin(phase), 100*np.sin(phase),
                          -7.5*np.sin(phase), 7.5*np.cos(phase), .1*np.cos(phase)])
        records.append({
            "elapsed_time_s": float(t), "timestamp_utc": None, "run_id": simulation_id,
            "position_x_km": state[0], "position_y_km": state[1], "position_z_km": state[2],
            "velocity_x_km_s": state[3], "velocity_y_km_s": state[4], "velocity_z_km_s": state[5],
            "altitude_km": float(np.linalg.norm(state[:3])-6371), "speed_km_s": float(np.linalg.norm(state[3:])),
            "force_model": "two_body", "drag_acceleration_km_s2": None,
        })
    return records


def _observations(sim_id: str, split: str, family: str):
    from telemetry.pipeline import _canonical_config
    config_id = _canonical_config(__import__("telemetry.pipeline", fromlist=["PipelineConfig"]).PipelineConfig())[1]
    clean = build_noisy_observations(_base_rows(sim_id), simulation_id=sim_id, config_id=config_id,
                                     noise_level="nominal", noise_scale=1, noise_seed=54321)
    output = label_clean_observations(clean, dataset_id="d", experiment_id="x",
                                      scenario_family_id=family, dataset_split=split)
    events = []
    for index, fault in enumerate(ANOMALY_TYPES):
        faulty, event = inject_fault(clean, fault, dataset_id="d", experiment_id="x",
            scenario_family_id=family, dataset_split=split, variant_id=f"{fault}_mild",
            fault_seed=200+index, severity_level="mild")
        output.extend(faulty); events.append(event)
    return output, events


def test_all_fault_types_are_deterministic_labeled_and_preserve_source():
    source = _base_rows()
    before = deepcopy(source)
    clean = build_noisy_observations(source, simulation_id="sim-a", config_id="c",
        noise_level="nominal", noise_scale=1.0, noise_seed=9)
    one, event_one = inject_fault(clean, "measurement_spike", dataset_id="d", experiment_id="x",
        scenario_family_id="fam", dataset_split="test", variant_id="spike_mild", fault_seed=99)
    two, event_two = inject_fault(clean, "measurement_spike", dataset_id="d", experiment_id="x",
        scenario_family_id="fam", dataset_split="test", variant_id="spike_mild", fault_seed=99)
    assert one == two and event_one == event_two
    assert source == before
    assert sum(row["is_anomaly"] for row in one) == 1
    assert one[event_one["start_index"]]["event_id"] == event_one["event_id"]
    assert len(clean) == len(source)
    labeled_clean = label_clean_observations(clean, dataset_id="d", experiment_id="x",
                                             scenario_family_id="fam", dataset_split="test")
    assert not any(row["is_anomaly"] for row in labeled_clean)


@pytest.mark.parametrize("fault", ANOMALY_TYPES)
def test_fault_event_bounds_and_channel_labels_are_exact(fault):
    clean = build_noisy_observations(_base_rows(), simulation_id="sim-a", config_id="c",
        noise_level="low", noise_scale=.5, noise_seed=4)
    altered, event = inject_fault(clean, fault, dataset_id="d", experiment_id="x",
        scenario_family_id="fam", dataset_split="test", variant_id=fault, fault_seed=11)
    labels = [i for i, row in enumerate(altered) if row["is_anomaly"]]
    assert labels == list(range(event["start_index"], event["end_index"]+1))
    assert all(altered[i]["anomalous_channels"] == event["affected_channels"] for i in labels)
    assert all(row["truth_altitude_km"] == clean[i]["truth_altitude_km"] for i,row in enumerate(altered))
    assert len(altered) == len(clean)
    if fault == "telemetry_dropout":
        assert all(altered[i]["telemetry_record_missing"] for i in labels)
        assert all(all(altered[i][c] is None for c in OBSERVATION_CHANNELS) for i in labels)
    if fault == "missing_value":
        assert sum(altered[i][event["affected_channels"][0]] is None for i in labels) == 1


def test_fault_injection_rejects_unknown_type_and_too_short_trajectory():
    clean = build_noisy_observations(_base_rows(count=8), simulation_id="sim-a", config_id="c",
        noise_level="nominal", noise_scale=1, noise_seed=1)
    with pytest.raises(ValueError, match="unsupported"):
        inject_fault(clean, "unknown", dataset_id="d", experiment_id="x", scenario_family_id="f",
                     dataset_split="test", variant_id="x", fault_seed=1)
    with pytest.raises(ValueError, match="at least 8"):
        inject_fault(clean[:7], "measurement_spike", dataset_id="d", experiment_id="x",
                     scenario_family_id="f", dataset_split="test", variant_id="x", fault_seed=1)


def test_features_are_causal_and_do_not_include_ground_truth_or_labels():
    observations, _ = _observations("sim-a", "test", "fam-a")
    variant = [r for r in observations if r["variant_id"] == "clean"]
    first = extract_features(variant)
    changed = deepcopy(variant)
    changed[-1]["altitude_observed_km"] += 100
    second = extract_features(changed)
    for before, after in zip(first[:-1], second[:-1]):
        np.testing.assert_allclose([before[name] for name in FEATURE_NAMES],
                                   [after[name] for name in FEATURE_NAMES], equal_nan=True)
    assert not (set(FEATURE_NAMES) & set(TRUTH_COLUMNS))
    assert "is_anomaly" not in FEATURE_NAMES and "event_id" not in FEATURE_NAMES
    assert np.isnan(first[0]["altitude_rate_km_s"])
    assert np.isfinite(first[-1]["altitude_rate_km_s"])


def test_missing_data_features_and_irregular_time_handling():
    observations, _ = _observations("sim-a", "test", "fam-a")
    dropout = [row for row in observations if row["variant_id"] == "telemetry_dropout_mild"]
    features = extract_features(dropout)
    idx = next(i for i, row in enumerate(dropout) if row["telemetry_record_missing"])
    assert features[idx]["missing_channel_count"] == len(OBSERVATION_CHANNELS)
    assert features[idx]["telemetry_record_missing"] == 1
    dropout[idx+1]["elapsed_time_s"] = dropout[idx]["elapsed_time_s"]
    with pytest.raises(ValueError, match="strictly increasing"):
        extract_features(dropout)


def test_group_split_checks_prevent_run_and_scenario_leakage():
    records, _ = _observations("sim-a", "train", "family-a")
    records += _observations("sim-b", "test", "family-b")[0]
    assert validate_group_splits(records)["valid"]
    assert_no_leakage(records)
    leak = deepcopy(records)
    leak[0]["dataset_split"] = "test"
    assert not validate_group_splits(leak)["valid"]
    with pytest.raises(ValueError, match="leakage"):
        assert_no_leakage(leak)


def test_dataset_validator_checks_event_provenance_and_boundaries():
    records, events = _observations("sim-a", "test", "fam-a")
    result = validate_dataset(records, events, expected_splits={"sim-a": "test"})
    assert result["valid"]
    damaged = deepcopy(records)
    damaged[0]["dataset_split"] = "train"
    damaged[0]["truth_altitude_km"] += 100
    result = validate_dataset(damaged, events, expected_splits={"sim-a": "test"})
    assert not result["valid"]
    assert any("partition" in error for error in result["errors"])


def test_threshold_calibration_and_metrics_edge_cases():
    assert quantile_threshold(np.array([1., 2., 3., 4.]), false_alarm_fraction=.25) == 4
    threshold = supervised_fpr_threshold(np.array([0,0,0,1,1]), np.array([.1,.2,.3,.8,.9]), target_fpr=.05)
    assert threshold >= .3
    assert point_metrics([0,0,0], [False,True,False], [.1,.9,.2])["false_positive_rate"] == pytest.approx(1/3)
    assert point_metrics([0,0], [False,False], [.1,.2])["pr_auc"] is None
    with pytest.raises(ValueError):
        quantile_threshold(np.array([]))


def test_heldout_model_training_evaluation_and_trusted_serialization(tmp_path):
    observations, events = [], []
    groups = [("train", "sim-1"), ("train", "sim-2"),
              ("validation", "sim-3"), ("test", "sim-4")]
    for index, (split, sim_id) in enumerate(groups):
        rows, group_events = _observations(sim_id, split, f"family-{index}")
        observations.extend(rows)
        events.extend(group_events)
    feature_rows = extract_features(observations)
    predictions, metadata = fit_and_predict(observations, feature_rows, output_dir=tmp_path, seed=3)
    test_events = [e for e in events if e["dataset_split"] == "test"]
    result = evaluate(predictions, test_events)
    assert len(predictions) == 36*9
    assert set(result["point_level"]) == set(metadata["thresholds"])
    assert len(result["event_level"]["random_forest"]) > 0
    assert not Path(metadata["model_artifacts"]["models"]["random_forest"]["path"]).is_absolute()
    loaded = load_trusted_model(tmp_path / "models", "random_forest")
    assert hasattr(loaded, "predict_proba")
    assert set(metadata["training_simulation_ids"]).isdisjoint(metadata["test_simulation_ids"])
