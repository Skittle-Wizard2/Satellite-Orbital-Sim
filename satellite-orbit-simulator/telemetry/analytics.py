"""DuckDB SQL analytics over registered runs and their Parquet telemetry."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb


def _resolve_parquet_path(database_path: Path, stored_path: str) -> str:
    """Support new database-relative paths and historical absolute entries."""
    path = Path(stored_path)
    if not path.is_absolute():
        path = Path(database_path).resolve().parent / path
    return str(path.resolve())


def run_analytics(database_path: Path, *, include_publishing: bool = False) -> dict[str, list[dict[str, Any]]]:
    """Return reproducible summaries and within-run density/decay correlation."""
    if not database_path.exists():
        return {"run_summary": [], "density_decay_correlation": []}
    with duckdb.connect(str(database_path), read_only=True) as con:
        statuses = ["completed", "publishing"] if include_publishing else ["completed"]
        paths = con.execute("SELECT telemetry_path FROM simulation_runs WHERE status IN (?, ?)", [statuses[0], statuses[-1]]).fetchall()
        parquet_paths = [_resolve_parquet_path(database_path, row[0]) for row in paths]
        if not parquet_paths:
            return {"run_summary": [], "density_decay_correlation": []}
        con.execute("""
          SELECT r.run_id, r.force_model, r.drag_enabled, r.atmosphere_model,
                 CAST(json_extract(r.config_json, '$.drag_coefficient') AS DOUBLE) AS drag_coefficient,
                 CAST(json_extract(r.config_json, '$.mass_kg') AS DOUBLE) AS spacecraft_mass_kg,
                 CAST(json_extract(r.config_json, '$.reference_area_m2') AS DOUBLE) AS drag_reference_area_m2,
                 r.method, r.rtol, r.atol, r.max_step_s, r.duration_s, r.row_count,
                 first(t.altitude_km ORDER BY t.elapsed_time_s) AS initial_altitude_km,
                 last(t.altitude_km ORDER BY t.elapsed_time_s) AS final_altitude_km,
                 last(t.altitude_km ORDER BY t.elapsed_time_s)-first(t.altitude_km ORDER BY t.elapsed_time_s) AS altitude_change_km,
                 min(t.altitude_km)-first(t.altitude_km ORDER BY t.elapsed_time_s) AS minimum_altitude_offset_km,
                 max(t.altitude_km)-first(t.altitude_km ORDER BY t.elapsed_time_s) AS maximum_altitude_offset_km,
                 max(t.altitude_km)-min(t.altitude_km) AS sampled_altitude_range_km,
                 max(t.drag_acceleration_km_s2) AS peak_drag_accel_km_s2
          FROM simulation_runs r JOIN read_parquet(?) t USING (run_id)
          WHERE r.status IN (?, ?)
          GROUP BY ALL ORDER BY altitude_change_km ASC
        """, [parquet_paths, statuses[0], statuses[-1]])
        names = [x[0] for x in con.description]
        summary = [dict(zip(names, row)) for row in con.fetchall()]
        # A per-run correlation of density and orbital altitude is descriptive only;
        # osculating altitude also has periodic variations without drag.
        correlations = []
        for entry in summary:
            if not entry["drag_enabled"]:
                continue
            values = con.execute("""
              SELECT corr(atmospheric_density_kg_m3, altitude_km)
              FROM read_parquet(?) WHERE run_id=?
            """, [parquet_paths, entry["run_id"]]).fetchone()[0]
            correlations.append({"run_id": entry["run_id"], "density_altitude_correlation": values,
                                 "interpretation": "descriptive within-run association; not causal inference"})
        return {"run_summary": summary, "density_decay_correlation": correlations}


def run_detail(database_path: Path, run_id: str) -> list[dict[str, Any]]:
    with duckdb.connect(str(database_path), read_only=True) as con:
        paths = con.execute("SELECT telemetry_path FROM simulation_runs WHERE run_id=? AND status='completed'", [run_id]).fetchone()
        if paths is None:
            raise KeyError(f"no completed run {run_id}")
        parquet_path = _resolve_parquet_path(database_path, paths[0])
        con.execute("SELECT * FROM read_parquet(?) ORDER BY elapsed_time_s", [[parquet_path]])
        names = [x[0] for x in con.description]
        return [dict(zip(names, row)) for row in con.fetchall()]
