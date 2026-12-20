"""Optional local Airflow DAG for four deterministic mission scenarios.

The standalone package owns all physics and pipeline stages. Each task passes a
small run identifier/result summary through Airflow; time-series data stays on disk.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from airflow.decorators import dag, task

from telemetry.analytics import run_analytics
from telemetry.pipeline import PipelineConfig, run_pipeline

OUTPUT_ROOT = Path(__file__).resolve().parents[2] / "experiments" / "mission_analytics" / "results"


@dag(
    dag_id="satellite_mission_analytics",
    description="Run matched satellite simulation ETL and publish local analytics",
    schedule=None,
    start_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    tags=["local", "simulation", "analytics"],
)
def satellite_mission_analytics():
    @task(retries=2, retry_delay=timedelta(minutes=1))
    def run_scenario(force_model: str, drag_enabled: bool) -> str:
        result = run_pipeline(PipelineConfig(force_model=force_model, drag_enabled=drag_enabled), OUTPUT_ROOT)
        return result["run_id"]

    @task
    def publish_sql_summary(run_ids: list[str]) -> str:
        database = OUTPUT_ROOT / "mission_analytics.duckdb"
        summary = run_analytics(database)
        path = OUTPUT_ROOT / "airflow_summary.json"
        path.write_text(json.dumps({"run_ids": run_ids, **summary}, indent=2), encoding="utf-8")
        return str(path)

    scenarios = [
        run_scenario.override(task_id="two_body")("two_body", False),
        run_scenario.override(task_id="j2")("j2", False),
        run_scenario.override(task_id="drag")("two_body", True),
        run_scenario.override(task_id="j2_drag")("j2", True),
    ]
    publish_sql_summary(scenarios)


satellite_mission_analytics()
