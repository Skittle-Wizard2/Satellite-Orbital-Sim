"""Point/event metrics, run-level uncertainty summaries, and error tables."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score

METHODS = ("robust_z", "temporal_consistency", "isolation_forest", "random_forest",
           "random_forest_raw", "random_forest_half_runs", "random_forest_unseen_fault")


def point_metrics(labels: list[int] | np.ndarray, predictions: list[bool] | np.ndarray,
                  scores: list[float] | np.ndarray) -> dict[str, Any]:
    y = np.asarray(labels, dtype=int)
    pred = np.asarray(predictions, dtype=bool)
    score = np.asarray(scores, dtype=float)
    if len(y) == 0:
        return {"count": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0,
                "false_positive_rate": 0.0, "pr_auc": None, "confusion_matrix": [[0,0],[0,0]]}
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    pr_auc = float(average_precision_score(y, score)) if len(set(y)) == 2 else None
    return {"count": int(len(y)), "positive_count": int(np.sum(y)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "false_positive_rate": float(fp/max(1, fp+tn)),
            "pr_auc": pr_auc, "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]]}


def _metric_for(rows: list[dict[str, Any]], method: str) -> dict[str, Any]:
    return point_metrics([r["is_anomaly"] for r in rows],
                         [r[f"predicted_anomaly_{method}"] for r in rows],
                         [r[f"anomaly_score_{method}"] for r in rows])


def evaluate(predictions: list[dict[str, Any]], events: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate test predictions; each injected event is one independent case."""
    if not predictions:
        raise ValueError("test predictions are empty")
    results: dict[str, Any] = {"point_level": {}, "by_anomaly_family": {}, "by_severity": {},
                               "by_noise_level": {}, "event_level": {}, "event_by_anomaly_family": {},
                               "per_test_simulation": {}, "run_level_uncertainty": {}}
    clean = [r for r in predictions if r["variant_id"] == "clean"]
    types = sorted({r["anomaly_type"] for r in predictions if r["anomaly_type"]})
    severities = sorted({r["severity_level"] for r in predictions if r["severity_level"]})
    noise_levels = sorted({r["noise_level"] for r in predictions if r["noise_level"]})
    for method in METHODS:
        results["point_level"][method] = _metric_for(predictions, method)
        family_result = {}
        for anomaly_type in types:
            subset = clean + [r for r in predictions if r["anomaly_type"] == anomaly_type]
            family_result[anomaly_type] = _metric_for(subset, method)
        results["by_anomaly_family"][method] = family_result
        severity_result = {}
        for severity in severities:
            subset = clean + [r for r in predictions if r["severity_level"] == severity and r["is_anomaly"]]
            severity_result[severity] = _metric_for(subset, method)
        results["by_severity"][method] = severity_result
        noise_result = {}
        for noise in noise_levels:
            subset = [r for r in predictions if r["noise_level"] == noise]
            noise_result[noise] = _metric_for(subset, method)
        results["by_noise_level"][method] = noise_result
        event_hits = 0
        delays = []
        for event in events:
            matches = [r for r in predictions if r["simulation_id"] == event["simulation_id"]
                       and r["variant_id"] == event["variant_id"]]
            if not matches:
                continue
            alarm_times = [r["elapsed_time_s"] for r in matches
                           if r[f"predicted_anomaly_{method}"] and
                           event["start_time_s"] <= r["elapsed_time_s"] <= event["end_time_s"]]
            if alarm_times:
                event_hits += 1
                delays.append(float(min(alarm_times)-event["start_time_s"]))
        event_count = sum(any(r["simulation_id"] == e["simulation_id"] and r["variant_id"] == e["variant_id"] for r in predictions) for e in events)
        results["event_level"][method] = {
            "events_in_test": int(event_count), "detected_events": int(event_hits),
            "event_recall": float(event_hits/max(1, event_count)),
            "missed_events": int(event_count-event_hits),
            "mean_detection_delay_s": float(np.mean(delays)) if delays else None,
            "median_detection_delay_s": float(np.median(delays)) if delays else None,
            "delay_definition": "first alarm at or after event onset and no later than event end; misses excluded from delay mean",
        }
        event_family = {}
        for family in types:
            family_events = [e for e in events if e["anomaly_type"] == family and
                             any(r["simulation_id"] == e["simulation_id"] and r["variant_id"] == e["variant_id"] for r in predictions)]
            family_delays = []
            hits = 0
            for event in family_events:
                alarms = [r["elapsed_time_s"] for r in predictions
                          if r["simulation_id"] == event["simulation_id"] and r["variant_id"] == event["variant_id"]
                          and r[f"predicted_anomaly_{method}"] and event["start_time_s"] <= r["elapsed_time_s"] <= event["end_time_s"]]
                if alarms:
                    hits += 1
                    family_delays.append(min(alarms)-event["start_time_s"])
            event_family[family] = {"events_in_test": len(family_events), "detected_events": hits,
                "event_recall": float(hits/max(1, len(family_events))), "missed_events": len(family_events)-hits,
                "mean_detection_delay_s": float(np.mean(family_delays)) if family_delays else None}
        results["event_by_anomaly_family"][method] = event_family
        by_run = {}
        for sim in sorted({r["simulation_id"] for r in predictions}):
            by_run[sim] = _metric_for([r for r in predictions if r["simulation_id"] == sim], method)
        results["per_test_simulation"][method] = by_run
        f1s = [m["f1"] for m in by_run.values()]
        fprs = [m["false_positive_rate"] for m in by_run.values()]
        results["run_level_uncertainty"][method] = {
            "unit": "held-out simulation run (not telemetry row)", "run_count": len(by_run),
            "mean_f1": float(np.mean(f1s)), "std_f1_population": float(np.std(f1s)),
            "mean_false_positive_rate": float(np.mean(fprs)), "std_false_positive_rate_population": float(np.std(fprs)),
        }
    results["clean_only_false_alarm_rate"] = {
        method: float(np.mean([r[f"predicted_anomaly_{method}"] for r in clean])) if clean else None
        for method in METHODS
    }
    return results


def false_positive_rows(predictions: list[dict[str, Any]], method: str) -> list[dict[str, Any]]:
    return [{"simulation_id": r["simulation_id"], "variant_id": r["variant_id"],
             "elapsed_time_s": r["elapsed_time_s"], "anomaly_type": r["anomaly_type"],
             "score": r[f"anomaly_score_{method}"]}
            for r in predictions if not r["is_anomaly"] and r[f"predicted_anomaly_{method}"]]


def missed_anomaly_rows(predictions: list[dict[str, Any]], method: str) -> list[dict[str, Any]]:
    return [{"simulation_id": r["simulation_id"], "variant_id": r["variant_id"],
             "elapsed_time_s": r["elapsed_time_s"], "anomaly_type": r["anomaly_type"],
             "event_id": r["event_id"], "score": r[f"anomaly_score_{method}"]}
            for r in predictions if r["is_anomaly"] and not r[f"predicted_anomaly_{method}"]]
