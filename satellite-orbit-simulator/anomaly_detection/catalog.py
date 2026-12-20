"""DuckDB registration for ML experiments within the existing telemetry catalog."""
from __future__ import annotations

from pathlib import Path
import os
from typing import Any
import json

import duckdb


def register_experiment(database_path: str | Path, *, dataset_manifest: dict[str, Any],
                        metrics: dict[str, Any], events_path: str | Path,
                        predictions_path: str | Path) -> None:
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(path)) as con:
        con.execute("""
          CREATE TABLE IF NOT EXISTS anomaly_datasets (
            dataset_id VARCHAR PRIMARY KEY, experiment_id VARCHAR NOT NULL,
            schema_version VARCHAR NOT NULL, created_at_utc VARCHAR NOT NULL,
            simulation_count INTEGER NOT NULL, observation_count BIGINT NOT NULL,
            event_count INTEGER NOT NULL, events_parquet VARCHAR NOT NULL,
            predictions_parquet VARCHAR NOT NULL, manifest_json JSON NOT NULL
          )
        """)
        con.execute("""
          CREATE TABLE IF NOT EXISTS anomaly_model_metrics (
            dataset_id VARCHAR NOT NULL, model_name VARCHAR NOT NULL,
            precision DOUBLE, recall DOUBLE, f1 DOUBLE, false_positive_rate DOUBLE,
            pr_auc DOUBLE, event_recall DOUBLE, mean_detection_delay_s DOUBLE,
            metrics_json JSON NOT NULL, PRIMARY KEY (dataset_id, model_name)
          )
        """)
        con.execute("""
          INSERT INTO anomaly_datasets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
          ON CONFLICT(dataset_id) DO UPDATE SET
            observation_count=excluded.observation_count, event_count=excluded.event_count,
            events_parquet=excluded.events_parquet, predictions_parquet=excluded.predictions_parquet,
            manifest_json=excluded.manifest_json
        """, [dataset_manifest["dataset_id"], dataset_manifest["experiment_id"],
               dataset_manifest["dataset_schema_version"], dataset_manifest["created_at_utc"],
               dataset_manifest["simulation_count"], dataset_manifest["observation_count"],
               dataset_manifest["event_count"],
               Path(os.path.relpath(Path(events_path).resolve(), path.resolve().parent)).as_posix(),
               Path(os.path.relpath(Path(predictions_path).resolve(), path.resolve().parent)).as_posix(),
               json.dumps(dataset_manifest, default=str)])
        for model, values in metrics["point_level"].items():
            event_values = metrics["event_level"][model]
            con.execute("""
              INSERT INTO anomaly_model_metrics VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
              ON CONFLICT(dataset_id, model_name) DO UPDATE SET
                precision=excluded.precision, recall=excluded.recall, f1=excluded.f1,
                false_positive_rate=excluded.false_positive_rate, pr_auc=excluded.pr_auc,
                event_recall=excluded.event_recall,
                mean_detection_delay_s=excluded.mean_detection_delay_s,
                metrics_json=excluded.metrics_json
            """, [dataset_manifest["dataset_id"], model, values["precision"], values["recall"],
                   values["f1"], values["false_positive_rate"], values["pr_auc"],
                   event_values["event_recall"], event_values["mean_detection_delay_s"],
                   json.dumps({"point_level": values, "event_level": event_values})])


def query_metrics(database_path: str | Path, dataset_id: str) -> list[dict[str, Any]]:
    with duckdb.connect(str(database_path), read_only=True) as con:
        con.execute("SELECT * FROM anomaly_model_metrics WHERE dataset_id=? ORDER BY f1 DESC", [dataset_id])
        names = [item[0] for item in con.description]
        return [dict(zip(names, row)) for row in con.fetchall()]
