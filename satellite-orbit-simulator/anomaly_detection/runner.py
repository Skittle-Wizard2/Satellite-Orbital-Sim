"""End-to-end reproducible synthetic telemetry anomaly benchmark."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import time
from typing import Any

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
import sklearn

from anomaly_detection.catalog import register_experiment
from anomaly_detection.dataset import generate_dataset
from anomaly_detection.detectors import fit_and_predict
from anomaly_detection.evaluation import METHODS, evaluate, false_positive_rows, missed_anomaly_rows
from anomaly_detection.features import extract_features
from anomaly_detection.schema import DATA_DICTIONARY
from anomaly_detection.splits import assert_no_leakage, validate_group_splits


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str, allow_nan=False)+"\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _metric_tables(metrics: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    overall, by_family = [], []
    for method in METHODS:
        point = metrics["point_level"][method]
        event = metrics["event_level"][method]
        overall.append({"detector": method, "precision": point["precision"], "recall": point["recall"],
                        "f1": point["f1"], "false_positive_rate": point["false_positive_rate"],
                        "pr_auc": point["pr_auc"], "event_recall": event["event_recall"],
                        "missed_events": event["missed_events"],
                        "mean_detection_delay_s": event["mean_detection_delay_s"],
                        "clean_only_false_alarm_rate": metrics["clean_only_false_alarm_rate"][method]})
        for family, score in metrics["by_anomaly_family"][method].items():
            by_family.append({"detector": method, "anomaly_family": family, **score})
    return overall, by_family


def _event_family_table(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"detector": method, "anomaly_family": family, **scores}
        for method, families in metrics["event_by_anomaly_family"].items()
        for family, scores in families.items()
    ]


def _make_plots(output: Path, predictions: list[dict[str, Any]], events: list[dict[str, Any]],
                metrics: dict[str, Any], overall: list[dict[str, Any]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, method in zip(axes, ("isolation_forest", "random_forest")):
        cm = np.asarray(metrics["point_level"][method]["confusion_matrix"])
        image = ax.imshow(cm, cmap="Blues")
        for (i, j), value in np.ndenumerate(cm):
            ax.text(j, i, str(value), ha="center", va="center", color="black")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Normal", "Anomaly"],
               yticklabels=["Normal", "Anomaly"], xlabel="Predicted label", ylabel="Injected label",
               title=method.replace("_", " ").title())
        fig.colorbar(image, ax=ax, shrink=.78)
    fig.suptitle("Held-out test confusion matrices (synthetic telemetry)")
    fig.tight_layout()
    fig.savefig(output / "confusion_matrices.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(overall))
    width = .24
    ax.bar(x-width, [r["f1"] for r in overall], width, label="F1")
    ax.bar(x, [r["event_recall"] for r in overall], width, label="Event recall")
    ax.bar(x+width, [r["false_positive_rate"] for r in overall], width, label="False-positive rate")
    ax.set_xticks(x, [r["detector"].replace("_", "\n") for r in overall], rotation=0)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Metric")
    ax.set_title("Held-out run metrics at validation-calibrated thresholds")
    ax.legend(); ax.grid(axis="y", alpha=.25); fig.tight_layout()
    fig.savefig(output / "detector_comparison.png", dpi=170)
    plt.close(fig)

    family_names = sorted(metrics["by_anomaly_family"]["random_forest"])
    fig, ax = plt.subplots(figsize=(10, 5))
    methods = ("robust_z", "temporal_consistency", "isolation_forest", "random_forest")
    for method in methods:
        values = [metrics["by_anomaly_family"][method][family]["recall"] for family in family_names]
        ax.plot(family_names, values, marker="o", label=method.replace("_", " "))
    ax.set_ylim(-.05, 1.05); ax.set_ylabel("Point recall"); ax.set_xlabel("Injected fault family")
    ax.set_title("Held-out point recall by synthetic fault family"); ax.tick_params(axis="x", rotation=35)
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(output / "recall_by_fault_family.png", dpi=170)
    plt.close(fig)

    spike_event = next((e for e in events if e["dataset_split"] == "test" and e["anomaly_type"] == "measurement_spike"), None)
    if spike_event:
        rows = sorted([r for r in predictions if r["simulation_id"] == spike_event["simulation_id"]
                       and r["variant_id"] == spike_event["variant_id"]], key=lambda r: r["elapsed_time_s"])
        times = np.asarray([r["elapsed_time_s"] for r in rows])
        figure = go.Figure()
        figure.add_trace(go.Scatter(x=times, y=[r["truth_altitude_km"] for r in rows],
                                    name="Physical reference (not model input)", mode="lines"))
        figure.add_trace(go.Scatter(x=times, y=[r["altitude_observed_km"] for r in rows],
                                    name="Observed altitude", mode="lines+markers"))
        figure.add_trace(go.Scatter(x=times, y=[r["anomaly_score_random_forest"] for r in rows],
                                    name="Random Forest score", mode="lines", yaxis="y2"))
        figure.add_vrect(x0=spike_event["start_time_s"], x1=spike_event["end_time_s"],
                         fillcolor="red", opacity=.18, line_width=0,
                         annotation_text="Injected event", annotation_position="top left")
        figure.update_layout(title="Synthetic held-out altitude spike and detector score",
            xaxis_title="Elapsed time (s)", yaxis_title="Altitude (km)",
            yaxis2={"title": "Anomaly score (not probability)", "overlaying": "y", "side": "right"},
            template="plotly_white")
        figure.write_html(output / "example_detection.html", include_plotlyjs=True)


def _write_report(output: Path, manifest: dict[str, Any], metrics: dict[str, Any],
                  overall: list[dict[str, Any]], by_family: list[dict[str, Any]],
                  split_check: dict[str, Any]) -> None:
    report = [
        "# Synthetic Satellite Telemetry Anomaly Detection Report", "",
        "## Research question and scope", "",
        "Can detectors separate nominal synthetic observations from injected sensor/data faults on whole unseen simulation runs while keeping false alarms controlled? These results are solely for the documented synthetic observation process. No real satellite telemetry or operational hardware fault data was used.", "",
        "The orbit propagator is treated as physical reference. Gaussian observation noise and all faults are applied in a separate measurement layer. Ground-truth state columns are retained for auditing and visualization but excluded from every model feature.", "",
        "## Dataset and split design", "",
        f"Dataset `{manifest['dataset_id']}` contains **{manifest['observation_count']:,} observations**, **{manifest['simulation_count']} independent simulator runs**, **{manifest['variant_count']} sequences**, and **{manifest['event_count']} labeled fault events**. Each run has one clean-noisy sequence and eight one-fault variants. There are four whole runs in each of train, validation, and held-out test. Every variant of a run shares its partition; no row/time window from a physical run crosses splits. The automated split check passed: `{json.dumps(split_check['partition_run_counts'])}`.", "",
        "Scenario matrix varies initial altitude (300–600 km), inclination (25–115°), eccentricity (0.001–0.03), two-body/J₂, drag enabled/disabled, duration, and output cadence. All initial perigees are outside the simulator reference Earth radius. Training, validation, and test groups are separately configured, not randomly sampled rows.", "",
        "Nominal independent Gaussian noise uses illustrative standard deviations of 0.02 km position, 2e-5 km/s velocity, 0.05 km altitude, and 2e-5 km/s speed, scaled by low/nominal/high group tiers (0.5/1/2). These are experimental assumptions, not sensor specifications. The same noisy clean sequence is the source for its fault variants; their records all stay within one run group.", "",
        "## Fault families and annotation", "",
        "Injected families are measurement spike, persistent altitude bias, linear gradual altitude drift, one missing channel value, multi-channel telemetry dropout, increased altitude noise, frozen velocity channel, and altitude/position cross-channel inconsistency. Each event has an ID, event type, channels, inclusive start/end indices and elapsed times, severity, injection magnitude/unit, deterministic seed, and scenario provenance. Dropouts retain canonical time rows with missing channel fields and a record-dropout flag; they are not represented as absent time samples.", "",
        "The binary point label is 1 only within the event interval. Per-channel annotations are saved separately. The original source Parquet is not edited. No injected event changes orbital dynamics.", "",
        "## Features, baselines, and model setup", "",
        "Features include measured channels, causal time rates, causal rolling median/MAD, geometric-altitude vs independent altitude residual, speed vs measured-velocity residual, missingness indicators, dropout indicators, and frozen-reading indicators. Rolling windows use only current/past observations; all partitions retain the same canonical times. A future-data perturbation test verifies earlier feature rows do not change. Truth, anomaly labels, event IDs, run metadata, and split labels are excluded from feature matrices.", "",
        "Robust z-score centers/scales are learned from clean training runs using median/MAD with IQR fallback. The temporal/physical baseline combines missing/frozen flags and consistency/rate residuals; its continuous limits are calibrated from clean validation runs. Both thresholds use the 95th percentile of clean validation scores.", "",
        "Isolation Forest is trained only on clean training variants (`n_estimators=200`, `contamination='auto'`, fixed seed); its negative decision function is an anomaly score, not a calibrated probability. The supervised Random Forest uses training labels, 300 trees, balanced-sub-sample class weighting, and fixed seed. Its threshold is selected on validation labels for best recall subject to ≤5% validation false-positive rate. Missing data is median-imputed with a `SimpleImputer` fitted only on training samples; Isolation Forest also uses a training-fitted RobustScaler. A raw-channel RF ablation, half-training-run RF, and RF trained without one held-out fault family are included.", "",
        "## Held-out test results", "",
        "| Detector | Precision | Recall | F1 | FPR | PR-AUC | Event recall | Mean delay (s) | Clean-only FAR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in overall:
        report.append(f"| {r['detector']} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['false_positive_rate']:.3f} | {r['pr_auc'] if r['pr_auc'] is not None else 'n/a'} | {r['event_recall']:.3f} | {r['mean_detection_delay_s'] if r['mean_detection_delay_s'] is not None else 'n/a'} | {r['clean_only_false_alarm_rate']:.3f} |")
    report += ["", "### Results by fault family", "", "| Detector | Family | Precision | Recall | F1 | FPR (clean reference) |", "|---|---|---:|---:|---:|---:|"]
    for row in by_family:
        report.append(f"| {row['detector']} | {row['anomaly_family']} | {row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} | {row['false_positive_rate']:.3f} |")
    report += ["", "Event recall counts an event detected if at least one alarm occurs from event onset through its end. Delay is the first such alarm minus onset; missed events are reported separately and excluded from mean delay. The held-out test FPR and clean-only false-alarm rate are measured after thresholds were frozen on validation. Point PR-AUC is average precision; it is not a probability-calibration metric.", "",
        "### Event detection by fault family", "", "| Detector | Family | Events | Detected | Event recall | Missed | Mean delay (s) |", "|---|---|---:|---:|---:|---:|---:|"]
    for row in _event_family_table(metrics):
        report.append(f"| {row['detector']} | {row['anomaly_family']} | {row['events_in_test']} | {row['detected_events']} | {row['event_recall']:.3f} | {row['missed_events']} | {row['mean_detection_delay_s'] if row['mean_detection_delay_s'] is not None else 'n/a'} |")
    report += ["", "### Results by nominal noise tier", "", "| Detector | Noise tier | Precision | Recall | F1 | FPR |", "|---|---|---:|---:|---:|---:|"]
    for method, tiers in metrics["by_noise_level"].items():
        for tier, score in tiers.items():
            report.append(f"| {method} | {tier} | {score['precision']:.3f} | {score['recall']:.3f} | {score['f1']:.3f} | {score['false_positive_rate']:.3f} |")
    report += ["",
        "Per-run means and population standard deviations use independent held-out simulation groups as the uncertainty unit, not temporally correlated rows. With only four held-out groups, these summarize scenario spread but are not confidence intervals.", "",
        "![Confusion matrices](confusion_matrices.png)", "", "![Detector metric comparison](detector_comparison.png)", "", "![Recall by fault family](recall_by_fault_family.png)", "", "[Interactive example detection plot](example_detection.html)", "",
        "## Ablations and error analysis", "",
        "The overall table includes the full causal feature set vs raw-only Random Forest, all four training runs vs half the training runs, and an RF whose training omitted cross-channel inconsistency. The held-out event-family table exposes family-specific misses; `false_positives.csv` and `missed_anomalies.csv` preserve individual cases and event IDs. Feature importance is saved for the supervised RF; correlated position and derived consistency features make impurity importance descriptive, not causal.", "",
        "Noise-tier and severity-specific metrics are saved in `metrics.json` and `severity_metrics.csv`; event-level family results are also written to `event_family_metrics.csv`. Inference times are measured on held-out test observations only; the report distinguishes them from fit/calibration time. A clean-only test subset quantifies alarm frequency independently from anomalous sequences.", "",
        "## Reproduction and provenance", "",
        "```powershell\npython -m pip install -r requirements.txt\npython -m anomaly_detection.cli run --seed 20261205\npython -m pytest tests/test_anomaly_detection.py -q\nstreamlit run app.py\n```", "",
        "The runner reuses or generates source simulations using the existing telemetry pipeline and stores its dataset and model artifacts under `experiments/anomaly_detection/results/`. It records simulation run IDs, orbit/force/integrator configurations, noise/fault seeds, schema version, dependency versions, feature names, model parameters, thresholds, split assignments, and hashes of joblib files. Only load the experiment's own trusted model artifacts; joblib/pickle is unsafe for files from unknown sources.", "",
        "## Limitations", "",
        "The number of scenario groups is modest (4 per partition), faults are controlled and synthetic, the sensor-noise model is independent Gaussian noise, and most injected patterns are intentionally explicit. A high score demonstrates performance on this generator and split only. It does not establish real telemetry accuracy, detect genuine spacecraft failures, validate hardware signatures, or qualify an operational monitoring system. Physical states are available here for ground-truth auditing, but the model does not consume them. The no-oracle residuals use separately measured observation channels only.", "",
        "## Future work", "",
        "Increase independent scenario-family groups, define calibrated instrument noise from public mission documents, add delayed/irregular delivery and realistic correlated errors, evaluate domain shift, add anomaly labels from public spacecraft datasets with license and provenance review, and run prospective streaming detection with frozen models/thresholds.", "",
        "## References", "",
        "- [scikit-learn IsolationForest documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html).\n- [scikit-learn RandomForestClassifier documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html).\n- [scikit-learn SimpleImputer documentation](https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html).",
    ]
    (output / "ANOMALY_DETECTION_REPORT.md").write_text("\n".join(report)+"\n", encoding="utf-8")


def run_experiment(*, output_dir: str | Path = "experiments/anomaly_detection/results",
                   baseline_root: str | Path = "experiments/mission_analytics/results",
                   seed: int = 20261205) -> dict[str, Any]:
    output = Path(output_dir).resolve(); output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    data_dir = output / "dataset"
    dataset_manifest = generate_dataset(data_dir, baseline_root=baseline_root, master_seed=seed)
    observations = pq.read_table(data_dir / dataset_manifest["artifacts"]["observations"]).to_pylist()
    events = pq.read_table(data_dir / dataset_manifest["artifacts"]["events"]).to_pylist()
    split_check = validate_group_splits(observations)
    assert_no_leakage(observations)
    feature_rows = extract_features(observations, rolling_window=7)
    feature_records = [{**{k: r[k] for k in (
        "dataset_schema_version", "dataset_id", "experiment_id", "simulation_id", "config_id",
        "scenario_family_id", "variant_id", "dataset_split", "elapsed_time_s", "is_anomaly",
        "anomaly_type", "event_id", "noise_level", "severity_level")}, **feature}
        for r, feature in zip(observations, feature_rows)]
    pq.write_table(pa.Table.from_pylist(feature_records), output / "features.parquet", compression="zstd")
    predictions, model_meta = fit_and_predict(observations, feature_rows, output_dir=output, seed=seed)
    test_events = [e for e in events if e["dataset_split"] == "test"]
    metrics = evaluate(predictions, test_events)
    pq.write_table(pa.Table.from_pylist(predictions), output / "predictions.parquet", compression="zstd")
    _write_json(output / "metrics.json", metrics)
    _write_json(output / "model_metadata.json", model_meta)
    _write_json(output / "feature_dictionary.json", {
        **DATA_DICTIONARY,
        "feature_generation": {"rolling_window_records": 7, "causal": True,
            "position_altitude_consistency_km": "measured altitude minus radius computed from measured position; no truth input",
            "speed_velocity_consistency_km_s": "separately observed speed minus norm of observed velocity",
            "*_rate_*": "first difference divided by positive elapsed time; first sample NaN",
            "rolling_median_mad": "past-only finite values; first sample NaN",
        },
    })
    overall, family = _metric_tables(metrics)
    _write_csv(output / "model_metrics.csv", overall)
    _write_csv(output / "fault_family_metrics.csv", family)
    _write_csv(output / "event_family_metrics.csv", _event_family_table(metrics))
    noise_rows = [{"detector": method, "noise_level": tier, **scores}
                  for method, tiers in metrics["by_noise_level"].items()
                  for tier, scores in tiers.items()]
    _write_csv(output / "noise_level_metrics.csv", noise_rows)
    severity_rows = []
    for method, result in metrics["by_severity"].items():
        for severity, scores in result.items():
            severity_rows.append({"detector": method, "severity": severity, **scores})
    _write_csv(output / "severity_metrics.csv", severity_rows)
    _write_csv(output / "false_positives.csv", [dict(detector=method, **row)
        for method in METHODS for row in false_positive_rows(predictions, method)])
    _write_csv(output / "missed_anomalies.csv", [dict(detector=method, **row)
        for method in METHODS for row in missed_anomaly_rows(predictions, method)])
    _make_plots(output, predictions, test_events, metrics, overall)
    manifest = {
        **dataset_manifest, "status": "completed", "split_check": split_check,
        "software_versions": {"python": platform.python_version(), "numpy": np.__version__,
                              "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
                              "duckdb": duckdb.__version__, "pyarrow": pa.__version__},
        "model_configuration": model_meta, "test_metrics": metrics["point_level"],
        "artifacts": {"dataset": {key: f"dataset/{value}"
                                    for key, value in dataset_manifest["artifacts"].items()},
                      "features": "features.parquet",
                      "predictions": "predictions.parquet",
                      "metrics": "metrics.json",
                      "report": "ANOMALY_DETECTION_REPORT.md"},
        "runtime_s": time.perf_counter()-started,
    }
    # Register in the existing local DuckDB catalog used for schema-v1 runs.
    telemetry_db = Path(baseline_root).resolve() / "mission_analytics.duckdb"
    register_experiment(telemetry_db, dataset_manifest=manifest, metrics=metrics,
                        events_path=data_dir / dataset_manifest["artifacts"]["events"],
                        predictions_path=output / "predictions.parquet")
    _write_json(output / "experiment_manifest.json", manifest)
    _write_report(output, dataset_manifest, metrics, overall, family, split_check)
    # Report is generated last; metadata status and artifact location remain complete.
    manifest["artifacts"]["report"] = "ANOMALY_DETECTION_REPORT.md"
    _write_json(output / "experiment_manifest.json", manifest)
    return manifest
