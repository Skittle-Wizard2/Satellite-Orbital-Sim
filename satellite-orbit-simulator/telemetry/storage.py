"""Local Parquet and DuckDB persistence for completed simulation runs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from telemetry.schema import REQUIRED_COLUMNS

_FLOATS = set(REQUIRED_COLUMNS) - {
    "schema_version", "run_id", "config_id", "timestamp_utc", "force_model",
    "integrator_method", "atmosphere_model",
}


def write_parquet(records: list[dict[str, Any]], path: Path) -> None:
    fields = []
    for name in REQUIRED_COLUMNS:
        if name in ("schema_version", "run_id", "config_id", "timestamp_utc", "force_model", "integrator_method", "atmosphere_model"):
            typ = pa.string()
        else:
            typ = pa.float64()
        fields.append(pa.field(name, typ, nullable=True))
    table = pa.Table.from_pylist(records, schema=pa.schema(fields))
    pq.write_table(table, path, compression="zstd")


def register_run(database_path: Path, metadata: dict[str, Any]) -> None:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(database_path)) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS simulation_runs (
                run_id VARCHAR PRIMARY KEY,
                config_id VARCHAR NOT NULL,
                status VARCHAR NOT NULL,
                created_at_utc VARCHAR NOT NULL,
                force_model VARCHAR NOT NULL,
                drag_enabled BOOLEAN NOT NULL,
                atmosphere_model VARCHAR,
                method VARCHAR NOT NULL,
                rtol DOUBLE NOT NULL,
                atol DOUBLE NOT NULL,
                max_step_s DOUBLE,
                duration_s DOUBLE NOT NULL,
                row_count BIGINT NOT NULL,
                validation_json JSON NOT NULL,
                config_json JSON NOT NULL,
                telemetry_path VARCHAR NOT NULL,
                report_path VARCHAR NOT NULL
            )
        """)
        connection.execute("""
            INSERT INTO simulation_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (run_id) DO UPDATE SET
              status=excluded.status, row_count=excluded.row_count,
              validation_json=excluded.validation_json, telemetry_path=excluded.telemetry_path,
              report_path=excluded.report_path
        """, [metadata[k] for k in (
            "run_id", "config_id", "status", "created_at_utc", "force_model", "drag_enabled",
            "atmosphere_model", "method", "rtol", "atol", "max_step_s", "duration_s",
            "row_count", "validation_json", "config_json", "telemetry_path", "report_path",
        )])


def set_run_status(database_path: Path, run_id: str, status: str) -> None:
    if not database_path.exists():
        return
    with duckdb.connect(str(database_path)) as connection:
        connection.execute("UPDATE simulation_runs SET status=? WHERE run_id=?", [status, run_id])


def list_runs(database_path: Path, *, include_failed: bool = False) -> list[dict[str, Any]]:
    if not database_path.exists():
        return []
    with duckdb.connect(str(database_path), read_only=True) as con:
        if not include_failed:
            con.execute("SELECT * FROM simulation_runs WHERE status='completed' ORDER BY created_at_utc, run_id")
        else:
            con.execute("SELECT * FROM simulation_runs ORDER BY created_at_utc, run_id")
        names = [item[0] for item in con.description]
        return [dict(zip(names, row)) for row in con.fetchall()]
