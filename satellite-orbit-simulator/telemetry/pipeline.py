"""Standalone, deterministic simulation-to-Parquet mission analytics pipeline."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
import platform
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np
import scipy
import duckdb
import pyarrow

from simulation.atmosphere import DragProperties, ExponentialAtmosphere, EARTH_ROTATION_RATE_RAD_S
from simulation.integrator import propagate_orbit
from simulation.orbital_elements import orbital_elements_to_state
from simulation.physics import EARTH_J2_REFERENCE_RADIUS, J2_EARTH, MU_EARTH
from telemetry.analytics import run_analytics
from telemetry.features import telemetry_records
from telemetry.storage import list_runs, register_run, set_run_status, write_parquet
from telemetry.validation import validate_records

LOGGER = logging.getLogger("telemetry.pipeline")


@dataclass(frozen=True)
class PipelineConfig:
    """Immutable scenario definition. Distances use km and time uses seconds."""
    semimajor_axis_km: float = 6671.0
    eccentricity: float = 0.001
    inclination_deg: float = 51.6
    raan_deg: float = 15.0
    argument_of_periapsis_deg: float = 25.0
    true_anomaly_deg: float = 0.0
    duration_s: float = 14_400.0
    output_step_s: float = 120.0
    force_model: str = "two_body"
    drag_enabled: bool = False
    mass_kg: float = 100.0
    reference_area_m2: float = 2.0
    drag_coefficient: float = 2.2
    method: str = "RK45"
    rtol: float = 1e-9
    atol: float = 1e-12
    max_step_s: float | None = 120.0
    epoch_utc: str | None = None

    def validate(self) -> None:
        vals = [self.semimajor_axis_km, self.eccentricity, self.inclination_deg,
                self.duration_s, self.output_step_s, self.rtol, self.atol]
        if not all(np.isfinite(vals)):
            raise ValueError("scenario numeric inputs must be finite")
        if self.duration_s <= 0 or self.output_step_s <= 0 or self.rtol <= 0 or self.atol <= 0:
            raise ValueError("duration, output_step, rtol, and atol must be positive")
        if self.force_model not in ("two_body", "j2"):
            raise ValueError("force_model must be two_body or j2")
        if self.method not in ("RK45", "DOP853", "Radau"):
            raise ValueError("unsupported integration method")
        if self.max_step_s is not None and (not np.isfinite(self.max_step_s) or self.max_step_s <= 0):
            raise ValueError("max_step_s must be positive or null for unconstrained")
        if self.semimajor_axis_km * (1.0 - self.eccentricity) <= EARTH_J2_REFERENCE_RADIUS:
            raise ValueError("initial perigee must lie outside the simulator Earth reference radius")
        if self.drag_enabled:
            DragProperties(self.mass_kg, self.reference_area_m2, self.drag_coefficient)
        if self.epoch_utc is not None:
            parsed = datetime.fromisoformat(self.epoch_utc.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                raise ValueError("epoch_utc must include timezone information")
        # Constructor validates bound elliptic elements and angular domains.
        orbital_elements_to_state(self.semimajor_axis_km, self.eccentricity,
                                  self.inclination_deg, self.raan_deg,
                                  self.argument_of_periapsis_deg, self.true_anomaly_deg)


def _canonical_config(config: PipelineConfig) -> tuple[dict[str, Any], str, str]:
    payload = {**asdict(config), "physics_constants": {
        "mu_earth_km3_s2": MU_EARTH,
        "j2_reference_radius_km": EARTH_J2_REFERENCE_RADIUS,
        "j2_dimensionless": J2_EARTH,
        "earth_rotation_rate_rad_s": EARTH_ROTATION_RATE_RAD_S,
    }}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    return payload, digest, f"sim-{digest[:16]}"


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n", encoding="utf-8")


def _summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    first, last = records[0], records[-1]
    def numeric_values(key: str) -> list[float]:
        return [float(row[key]) for row in records if row.get(key) is not None]
    summary: dict[str, Any] = {
        "record_count": len(records), "initial_altitude_km": first["altitude_km"],
        "final_altitude_km": last["altitude_km"],
        "altitude_change_km": last["altitude_km"] - first["altitude_km"],
        "initial_semimajor_axis_km": first["semimajor_axis_km"],
        "final_semimajor_axis_km": last["semimajor_axis_km"],
        "semimajor_axis_change_km": (None if last["semimajor_axis_km"] is None or first["semimajor_axis_km"] is None else last["semimajor_axis_km"]-first["semimajor_axis_km"]),
        "specific_energy_change_km2_s2": last["specific_energy_km2_s2"] - first["specific_energy_km2_s2"],
        "peak_drag_acceleration_km_s2": max(numeric_values("drag_acceleration_km_s2"), default=None),
        "density_min_kg_m3": min(numeric_values("atmospheric_density_kg_m3"), default=None),
        "density_max_kg_m3": max(numeric_values("atmospheric_density_kg_m3"), default=None),
    }
    return summary


def run_pipeline(config: PipelineConfig, output_root: str | Path = "data/mission_analytics") -> dict[str, Any]:
    """Execute one idempotent scenario, publish only after validation and storage.

    Repeating the same config returns the already completed manifest. Failed
    attempts are kept in ``failures`` and do not become queryable completed runs.
    """
    config.validate()
    root = Path(output_root).resolve()
    runs_dir, failures_dir = root / "runs", root / "failures"
    runs_dir.mkdir(parents=True, exist_ok=True)
    failures_dir.mkdir(parents=True, exist_ok=True)
    database_path = root / "mission_analytics.duckdb"
    payload, config_id, run_id = _canonical_config(config)
    final_dir = runs_dir / run_id
    if (final_dir / "run_manifest.json").exists():
        manifest = json.loads((final_dir / "run_manifest.json").read_text(encoding="utf-8"))
        if manifest.get("status") == "completed":
            return manifest
    stage_dir = runs_dir / f".staging-{run_id}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir()
    started = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    status = "simulation"
    registered = False
    stage_timings: dict[str, float] = {}
    try:
        LOGGER.info("pipeline start run_id=%s config_id=%s", run_id, config_id)
        t0 = time.perf_counter()
        initial_state = orbital_elements_to_state(
            config.semimajor_axis_km, config.eccentricity, config.inclination_deg,
            config.raan_deg, config.argument_of_periapsis_deg, config.true_anomaly_deg,
        )
        drag = DragProperties(config.mass_kg, config.reference_area_m2, config.drag_coefficient) if config.drag_enabled else None
        atmosphere = ExponentialAtmosphere() if drag else None
        epoch = datetime.fromisoformat(config.epoch_utc.replace("Z", "+00:00")) if config.epoch_utc else None
        times, states = propagate_orbit(
            initial_state, config.duration_s, config.output_step_s,
            force_model=config.force_model, drag_properties=drag,
            atmosphere_model=atmosphere, rtol=config.rtol, atol=config.atol,
            max_step=config.max_step_s if config.max_step_s is not None else np.inf,
            method=config.method,
        )
        stage_timings["simulation_s"] = time.perf_counter() - t0
        status = "ingestion"
        t0 = time.perf_counter()
        records = telemetry_records(
            times, states, run_id=run_id, config_id=config_id, force_model=config.force_model,
            method=config.method, rtol=config.rtol, atol=config.atol,
            max_step_s=config.max_step_s,
            drag_properties=drag, atmosphere=atmosphere, epoch_utc=epoch,
        )
        stage_timings["ingestion_s"] = time.perf_counter() - t0
        status = "validation"
        t0 = time.perf_counter()
        validation = validate_records(records, expected_run_id=run_id,
                                      expected_config_id=config_id, expected_rows=len(times))
        _write_json(stage_dir / "validation.json", validation.as_dict())
        stage_timings["validation_s"] = time.perf_counter() - t0
        if not validation.valid:
            raise ValueError("telemetry validation failed: " + "; ".join(validation.errors))
        status = "transformation"
        summary = _summarize(records)
        _write_json(stage_dir / "summary.json", summary)
        status = "storage"
        t0 = time.perf_counter()
        staged_parquet = stage_dir / "telemetry.parquet"
        write_parquet(records, staged_parquet)
        stage_timings["parquet_write_s"] = time.perf_counter() - t0
        manifest: dict[str, Any] = {
            "run_id": run_id, "config_id": config_id, "schema_version": "1.0",
            "status": "publishing", "started_at_utc": started_at,
            "config": payload, "summary": summary,
            "validation": validation.as_dict(), "row_count": len(records),
            "stage_durations_s": stage_timings,
            "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "duckdb": duckdb.__version__,
                        "pyarrow": pyarrow.__version__},
        }
        _write_json(stage_dir / "run_manifest.json", manifest)
        if final_dir.exists():
            shutil.rmtree(final_dir)
        os.replace(stage_dir, final_dir)
        now = datetime.now(timezone.utc).isoformat()
        metadata = {
            "run_id": run_id, "config_id": config_id, "status": "publishing", "created_at_utc": now,
            "force_model": config.force_model, "drag_enabled": config.drag_enabled,
            "atmosphere_model": "ExponentialAtmosphere" if drag else None,
            "method": config.method, "rtol": config.rtol, "atol": config.atol,
            "max_step_s": config.max_step_s, "duration_s": config.duration_s,
            "row_count": len(records), "validation_json": json.dumps(validation.as_dict()),
            "config_json": json.dumps(payload, sort_keys=True),
            "telemetry_path": Path(os.path.relpath(final_dir / "telemetry.parquet", database_path.parent)).as_posix(),
            "report_path": Path(os.path.relpath(final_dir / "report.md", database_path.parent)).as_posix(),
        }
        register_run(database_path, metadata)
        registered = True
        status = "analytics"
        t0 = time.perf_counter()
        analytics = run_analytics(database_path, include_publishing=True)
        _write_json(final_dir / "analytics.json", analytics)
        stage_timings["analytics_s"] = time.perf_counter() - t0
        status = "report"
        report = "# Simulation run report\n\n"
        report += f"- Run: `{run_id}`\n- Schema: `1.0`\n- Force model: `{config.force_model}`\n- Drag: `{config.drag_enabled}`\n- Records: {len(records)}\n- Validation: **passed** ({len(validation.warnings)} warnings)\n\n"
        report += "## Scenario summary\n\n| Metric | Value | Unit |\n|---|---:|---|\n"
        for name, value, unit in [
            ("Initial altitude", summary["initial_altitude_km"], "km"),
            ("Final altitude", summary["final_altitude_km"], "km"),
            ("Altitude change", summary["altitude_change_km"], "km"),
            ("Specific energy change", summary["specific_energy_change_km2_s2"], "km²/s²"),
            ("Peak drag acceleration", summary["peak_drag_acceleration_km_s2"], "km/s²"),
        ]:
            report += f"| {name} | {value if value is not None else 'not applicable'} | {unit} |\n"
        report += "\nEnergy uses the point-mass potential for two_body and static point-mass + J₂ potential for j2. Drag runs are non-conservative; sampled endpoint differences are not treated as monotonicity proof.\n"
        (final_dir / "report.md").write_text(report, encoding="utf-8")
        status = "completed"
        manifest.update({"status": status, "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                         "stage_durations_s": stage_timings, "artifacts": {
                             "telemetry": "telemetry.parquet", "validation": "validation.json",
                             "summary": "summary.json", "analytics": "analytics.json", "report": "report.md"}})
        _write_json(final_dir / "run_manifest.json", manifest)
        metadata["report_path"] = Path(os.path.relpath(final_dir / "report.md", database_path.parent)).as_posix()
        set_run_status(database_path, run_id, "completed")
        LOGGER.info("pipeline complete run_id=%s rows=%d duration_s=%.3f", run_id, len(records), time.perf_counter()-started)
        return manifest
    except Exception as exc:
        if registered:
            set_run_status(database_path, run_id, "failed")
        failure = {
            "run_id": run_id, "config_id": config_id, "status": "failed",
            "failed_stage": status, "started_at_utc": started_at,
            "failed_at_utc": datetime.now(timezone.utc).isoformat(),
            "stage_durations_s": stage_timings, "exception_type": type(exc).__name__,
            "exception": str(exc), "duration_s": time.perf_counter()-started,
        }
        _write_json(failures_dir / f"{run_id}.json", failure)
        LOGGER.exception("pipeline failed run_id=%s stage=%s", run_id, status)
        raise
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir)


def run_demo(output_root: str | Path = "data/mission_analytics") -> list[dict[str, Any]]:
    """Execute matched 4-hour, 300-km examples for the four requested models."""
    results = []
    for force, drag in (("two_body", False), ("j2", False), ("two_body", True), ("j2", True)):
        config = PipelineConfig(force_model=force, drag_enabled=drag)
        results.append(run_pipeline(config, output_root))
    return results


def completed_runs(output_root: str | Path = "data/mission_analytics") -> list[dict[str, Any]]:
    return list_runs(Path(output_root) / "mission_analytics.duckdb")
