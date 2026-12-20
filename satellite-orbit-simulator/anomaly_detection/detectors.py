"""Interpretable baselines and scikit-learn detectors with validation-only thresholds."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import time
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from anomaly_detection.features import FEATURE_NAMES, RAW_FEATURES

ROBUST_BASELINE_FEATURES = (
    "position_x_observed_km", "position_y_observed_km", "position_z_observed_km",
    "velocity_x_observed_km_s", "velocity_y_observed_km_s", "velocity_z_observed_km_s",
    "altitude_observed_km", "speed_observed_km_s", "altitude_rate_km_s",
    "speed_rate_km_s2", "position_altitude_consistency_km",
    "speed_velocity_consistency_km_s", "altitude_consistency_rate_km_s",
)


def matrix(rows: list[dict[str, float]], feature_names: tuple[str, ...] | list[str]) -> np.ndarray:
    return np.asarray([[row.get(name, np.nan) for name in feature_names] for row in rows], dtype=float)


def _robust_location_scale(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = np.nanmedian(x, axis=0)
    mad = np.nanmedian(np.abs(x-center), axis=0) * 1.4826
    q25, q75 = np.nanpercentile(x, [25, 75], axis=0)
    scale = np.where(mad > 1e-12, mad, (q75-q25)/1.349)
    scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, 1.0)
    center = np.where(np.isfinite(center), center, 0.0)
    return center, scale


def robust_scores(train_features: list[dict[str, float]], eval_features: list[dict[str, float]]) -> np.ndarray:
    train = matrix(train_features, ROBUST_BASELINE_FEATURES)
    data = matrix(eval_features, ROBUST_BASELINE_FEATURES)
    center, scale = _robust_location_scale(train)
    standardized = np.abs((data-center)/scale)
    scores = np.max(np.where(np.isfinite(standardized), standardized, 0.0), axis=1)
    for i, row in enumerate(eval_features):
        if row.get("missing_channel_count", 0) > 0 or row.get("telemetry_record_missing", 0) > 0:
            scores[i] = max(scores[i], 100.0)
    return scores


def consistency_scores(features: list[dict[str, float]], clean_validation: list[dict[str, float]]) -> np.ndarray:
    continuous = {
        "position_altitude_consistency_km": 0,
        "speed_velocity_consistency_km_s": 1,
        "altitude_rate_km_s": 2,
        "speed_rate_km_s2": 3,
    }
    clean_matrix = matrix(clean_validation, tuple(continuous))
    limits = np.nanpercentile(np.abs(clean_matrix), 99, axis=0)
    limits = np.maximum(np.where(np.isfinite(limits), limits, 0.0), [0.05, 2e-5, .2, 2e-4])
    result = []
    for row in features:
        continuous_values = [abs(row.get(name, np.nan))/limits[index] for name, index in continuous.items()]
        continuous_values = [value for value in continuous_values if np.isfinite(value)]
        score = max(continuous_values, default=0.0)
        score = max(score, 25.0 * row.get("missing_channel_count", 0),
                    25.0 * row.get("telemetry_record_missing", 0),
                    25.0 * row.get("altitude_frozen", 0),
                    25.0 * row.get("speed_frozen", 0),
                    25.0 * row.get("position_frozen_count", 0),
                    25.0 * row.get("velocity_frozen_count", 0))
        result.append(float(score) if np.isfinite(score) else 0.0)
    return np.asarray(result)


def quantile_threshold(scores: np.ndarray, *, false_alarm_fraction: float = 0.05) -> float:
    if not 0 < false_alarm_fraction < 1 or len(scores) == 0 or not np.all(np.isfinite(scores)):
        raise ValueError("threshold calibration needs finite validation scores and a fraction in (0,1)")
    return float(np.quantile(scores, 1-false_alarm_fraction, method="higher"))


def supervised_fpr_threshold(labels: np.ndarray, scores: np.ndarray, *, target_fpr: float = 0.05) -> float:
    """Choose the lowest validation threshold meeting the target FPR."""
    labels, scores = np.asarray(labels, dtype=int), np.asarray(scores, dtype=float)
    if len(labels) != len(scores) or not 0 < target_fpr < 1 or not np.any(labels == 0):
        raise ValueError("invalid validation data for FPR threshold calibration")
    candidates = np.r_[np.unique(scores), np.nextafter(np.max(scores), np.inf)]
    feasible = []
    for threshold in candidates:
        pred = scores >= threshold
        fpr = np.sum(pred & (labels == 0)) / np.sum(labels == 0)
        recall = np.sum(pred & (labels == 1)) / max(1, np.sum(labels == 1))
        if fpr <= target_fpr:
            feasible.append((recall, -threshold, float(threshold)))
    return max(feasible)[2] if feasible else float(np.nextafter(np.max(scores), np.inf))


def _clean_mask(records: list[dict[str, Any]], split: str) -> np.ndarray:
    return np.asarray([r["dataset_split"] == split and r["variant_id"] == "clean" for r in records])


def _pipeline(features: tuple[str, ...], estimator: Any, *, scale: bool = False) -> Pipeline:
    steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
    if scale:
        steps.append(("scale", RobustScaler(quantile_range=(25, 75))))
    steps.append(("model", estimator))
    return Pipeline(steps)


def fit_and_predict(records: list[dict[str, Any]], feature_rows: list[dict[str, float]], *,
                    output_dir: str | Path, seed: int = 20261205) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fit all thresholds on train/validation only and score the held-out test runs."""
    if len(records) != len(feature_rows):
        raise ValueError("records and feature rows must align")
    out = Path(output_dir)
    models_dir = out / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    train = np.asarray([r["dataset_split"] == "train" and r["label_status"] == "known" for r in records])
    validation = np.asarray([r["dataset_split"] == "validation" and r["label_status"] == "known" for r in records])
    test = np.asarray([r["dataset_split"] == "test" for r in records])
    clean_train = np.asarray([train[i] and r["variant_id"] == "clean" for i, r in enumerate(records)])
    clean_val = np.asarray([validation[i] and r["variant_id"] == "clean" for i, r in enumerate(records)])
    if not np.any(clean_train) or not np.any(clean_val) or not np.any(test):
        raise ValueError("train, clean validation, and held-out test partitions are required")
    x = matrix(feature_rows, FEATURE_NAMES)
    raw_x = matrix(feature_rows, RAW_FEATURES)
    y = np.asarray([int(r["is_anomaly"]) for r in records])
    model_entries: dict[str, dict[str, Any]] = {}
    scores: dict[str, np.ndarray] = {}
    thresholds: dict[str, float] = {}
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    stat_train = [feature_rows[i] for i in np.flatnonzero(clean_train)]
    stat_val = [feature_rows[i] for i in np.flatnonzero(clean_val)]
    stat_all = robust_scores(stat_train, feature_rows)
    stat_threshold = quantile_threshold(stat_all[clean_val])
    scores["robust_z"] = stat_all
    thresholds["robust_z"] = stat_threshold
    timings["robust_z_fit_and_score_s"] = time.perf_counter()-t0

    t0 = time.perf_counter()
    consistency_all = consistency_scores(feature_rows, stat_val)
    consistency_threshold = quantile_threshold(consistency_all[clean_val])
    scores["temporal_consistency"] = consistency_all
    thresholds["temporal_consistency"] = consistency_threshold
    timings["temporal_consistency_fit_and_score_s"] = time.perf_counter()-t0

    if_model = _pipeline(FEATURE_NAMES, IsolationForest(
        n_estimators=200, contamination="auto", random_state=seed, n_jobs=1,
    ), scale=True)
    t0 = time.perf_counter()
    if_model.fit(x[clean_train])
    if_scores = -if_model.decision_function(x)
    if_threshold = quantile_threshold(if_scores[clean_val])
    scores["isolation_forest"] = if_scores
    thresholds["isolation_forest"] = if_threshold
    timings["isolation_forest_fit_score_s"] = time.perf_counter()-t0
    model_entries["isolation_forest"] = {"pipeline": if_model, "features": FEATURE_NAMES,
        "threshold": if_threshold, "score_definition": "negative sklearn decision_function; higher is more anomalous",
        "contamination": "auto; reported scores are not calibrated probabilities"}

    def fit_rf(name: str, xmatrix: np.ndarray, feature_names: tuple[str, ...], train_mask: np.ndarray,
               *, threshold_mode: str = "supervised") -> tuple[Pipeline, np.ndarray, float, float]:
        estimator = RandomForestClassifier(n_estimators=300, max_features="sqrt", min_samples_leaf=2,
                                           class_weight="balanced_subsample", random_state=seed, n_jobs=1)
        model = _pipeline(feature_names, estimator, scale=False)
        begin = time.perf_counter()
        model.fit(xmatrix[train_mask], y[train_mask])
        values = model.predict_proba(xmatrix)[:, list(model.named_steps["model"].classes_).index(1)]
        if threshold_mode == "supervised":
            threshold = supervised_fpr_threshold(y[validation], values[validation], target_fpr=.05)
        else:
            threshold = quantile_threshold(values[clean_val])
        return model, values, threshold, time.perf_counter()-begin

    t0 = time.perf_counter()
    rf_model, rf_scores, rf_threshold, elapsed = fit_rf("random_forest_temporal", x, FEATURE_NAMES, train)
    scores["random_forest"] = rf_scores
    thresholds["random_forest"] = rf_threshold
    timings["random_forest_fit_score_s"] = elapsed
    model_entries["random_forest"] = {"pipeline": rf_model, "features": FEATURE_NAMES,
        "threshold": rf_threshold, "score_definition": "class-1 vote fraction (not calibrated probability)",
        "class_weight": "balanced_subsample"}

    raw_model, raw_scores, raw_threshold, elapsed = fit_rf("random_forest_raw", raw_x, RAW_FEATURES, train)
    scores["random_forest_raw"] = raw_scores
    thresholds["random_forest_raw"] = raw_threshold
    timings["random_forest_raw_fit_score_s"] = elapsed
    model_entries["random_forest_raw"] = {"pipeline": raw_model, "features": RAW_FEATURES,
        "threshold": raw_threshold, "score_definition": "class-1 vote fraction (raw channels only)"}

    train_runs = sorted({r["simulation_id"] for i, r in enumerate(records) if train[i]})
    reduced_runs = set(train_runs[:max(1, int(np.ceil(len(train_runs)*.5)))])
    half_train = np.asarray([train[i] and r["simulation_id"] in reduced_runs for i, r in enumerate(records)])
    half_model, half_scores, half_threshold, elapsed = fit_rf("random_forest_half_runs", x, FEATURE_NAMES, half_train)
    scores["random_forest_half_runs"] = half_scores
    thresholds["random_forest_half_runs"] = half_threshold
    timings["random_forest_half_runs_fit_score_s"] = elapsed
    model_entries["random_forest_half_runs"] = {"pipeline": half_model, "features": FEATURE_NAMES,
        "threshold": half_threshold, "training_simulation_ids": sorted(reduced_runs)}

    unseen_type = "cross_channel_inconsistency"
    unseen_train = train & np.asarray([r.get("anomaly_type") != unseen_type for r in records])
    unseen_model, unseen_scores, unseen_threshold, elapsed = fit_rf(
        "random_forest_unseen_fault", x, FEATURE_NAMES, unseen_train, threshold_mode="clean_validation")
    scores["random_forest_unseen_fault"] = unseen_scores
    thresholds["random_forest_unseen_fault"] = unseen_threshold
    timings["random_forest_unseen_fault_fit_score_s"] = elapsed
    model_entries["random_forest_unseen_fault"] = {"pipeline": unseen_model, "features": FEATURE_NAMES,
        "threshold": unseen_threshold, "held_out_fault_family": unseen_type,
        "score_definition": "class-1 vote fraction; threshold calibrated on clean validation only"}

    predictions: list[dict[str, Any]] = []
    methods = ("robust_z", "temporal_consistency", "isolation_forest", "random_forest",
               "random_forest_raw", "random_forest_half_runs", "random_forest_unseen_fault")
    for index in np.flatnonzero(test):
        row = dict(records[index])
        for method in methods:
            row[f"anomaly_score_{method}"] = float(scores[method][index])
            row[f"predicted_anomaly_{method}"] = bool(scores[method][index] > thresholds[method])
        predictions.append(row)
    # Models serialized by this experiment include preprocessing and fitted thresholds.
    model_specs = {}
    for name, metadata in model_entries.items():
        path = models_dir / f"{name}.joblib"
        joblib.dump(metadata["pipeline"], path, compress=3)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        model_specs[name] = {k: v for k, v in metadata.items() if k != "pipeline"}
        model_specs[name]["path"] = path.name
        model_specs[name]["sha256"] = digest
        model_specs[name]["feature_names"] = list(metadata["features"])
    artifact_manifest = {"warning": "Only load artifacts generated by this trusted local experiment. Joblib/pickle files can execute code when loaded; never load files from unknown sources.",
                         "models": model_specs, "sklearn_version": __import__("sklearn").__version__}
    (models_dir / "model_manifest.json").write_text(json.dumps(artifact_manifest, indent=2, default=str), encoding="utf-8")
    test_features = [feature_rows[i] for i in np.flatnonzero(test)]
    test_full = matrix(test_features, FEATURE_NAMES)
    test_raw = matrix(test_features, RAW_FEATURES)
    evaluation_time = {
        "robust_z": time.perf_counter(),
        "temporal_consistency": time.perf_counter(),
    }
    t0 = time.perf_counter(); if_model.decision_function(test_full); evaluation_time["isolation_forest"] = time.perf_counter()-t0
    t0 = time.perf_counter(); rf_model.predict_proba(test_full); evaluation_time["random_forest"] = time.perf_counter()-t0
    t0 = time.perf_counter(); raw_model.predict_proba(test_raw); evaluation_time["random_forest_raw"] = time.perf_counter()-t0
    t0 = time.perf_counter(); half_model.predict_proba(test_full); evaluation_time["random_forest_half_runs"] = time.perf_counter()-t0
    t0 = time.perf_counter(); unseen_model.predict_proba(test_full); evaluation_time["random_forest_unseen_fault"] = time.perf_counter()-t0
    # Time vectorized baselines on the held-out test set separately from fitting.
    t0 = time.perf_counter(); robust_scores(stat_train, test_features); evaluation_time["robust_z"] = time.perf_counter()-t0
    t0 = time.perf_counter(); consistency_scores(test_features, stat_val); evaluation_time["temporal_consistency"] = time.perf_counter()-t0
    model_results = {name: {"threshold": thresholds[name], "fit_and_calibration_s": timings.get(
                                "robust_z_fit_and_score_s" if name == "robust_z" else
                                "temporal_consistency_fit_and_score_s" if name == "temporal_consistency" else
                                f"{name}_fit_score_s", timings.get(f"{name}_fit_score_s")),
                            "test_inference_s": evaluation_time[name],
                            "test_observation_count": int(np.sum(test)),
                            "test_rows_per_s": float(np.sum(test) / max(evaluation_time[name], 1e-12))}
                     for name in methods}
    metadata = {"thresholds": thresholds, "timings": timings, "model_results": model_results,
                "model_artifacts": artifact_manifest, "feature_names": list(FEATURE_NAMES),
                "raw_feature_names": list(RAW_FEATURES), "training_simulation_ids": train_runs,
                "validation_simulation_ids": sorted({r["simulation_id"] for i, r in enumerate(records) if validation[i]}),
                "test_simulation_ids": sorted({r["simulation_id"] for i, r in enumerate(records) if test[i]}),
                "threshold_policy": "unsupervised/statistical methods use the 95th percentile of clean validation scores; supervised models choose the validation threshold with best recall subject to at most 5% false-positive rate; unseen-fault model uses clean validation only"}
    return predictions, metadata


def load_trusted_model(model_dir: str | Path, name: str) -> Any:
    """Load a model only from its local manifest after verifying its digest.

    Joblib uses pickle internally. The artifact directory must be controlled by
    the user; hashes protect against accidental edits, not a malicious manifest.
    """
    root = Path(model_dir).resolve()
    manifest = json.loads((root / "model_manifest.json").read_text(encoding="utf-8"))
    spec = manifest["models"][name]
    model_path = Path(spec["path"])
    if model_path.is_absolute():
        path = model_path.resolve()
    else:
        candidates = ((root / model_path).resolve(), (Path.cwd() / model_path).resolve())
        path = next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
    if root not in path.parents:
        raise ValueError("model path escapes the trusted artifact directory")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != spec["sha256"]:
        raise ValueError("model artifact checksum does not match its manifest")
    return joblib.load(path)
