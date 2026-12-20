"""Generate and validate grouped, labeled synthetic-observation datasets."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from anomaly_detection.injection import ANOMALY_TYPES, build_noisy_observations, inject_fault, label_clean_observations
from anomaly_detection.scenarios import scenario_configs
from anomaly_detection.schema import DATASET_SCHEMA_VERSION, EVENT_COLUMNS
from telemetry.pipeline import run_pipeline

BASE_NOISE_SIGMA = {
    "position_km": 0.02, "velocity_km_s": 2e-5,
    "altitude_km": 0.05, "speed_km_s": 2e-5,
}


def _stable_seed(*parts: object) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def validate_dataset(records: list[dict[str, Any]], events: list[dict[str, Any]],
                     *, expected_splits: dict[str, str] | None = None) -> dict[str, Any]:
    """Enforce labels, canonical grids, and whole-run split isolation."""
    errors: list[str] = []
    if not records:
        return {"valid": False, "errors": ["dataset contains no observations"], "row_count": 0}
    by_sim: dict[str, set[str]] = {}
    by_variant: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in records:
        sim = str(row.get("simulation_id"))
        by_sim.setdefault(sim, set()).add(str(row.get("dataset_split")))
        by_variant.setdefault((sim, str(row.get("variant_id"))), []).append(row)
        if row.get("dataset_schema_version") != DATASET_SCHEMA_VERSION:
            errors.append("unsupported or missing dataset schema version")
        if row.get("label_status") not in ("known", "unknown"):
            errors.append("label_status must be known or unknown")
        if row.get("is_anomaly") and (not row.get("anomaly_type") or not row.get("event_id")):
            errors.append("anomalous observations must identify their event and type")
        if not row.get("is_anomaly") and row.get("anomaly_type") is not None:
            errors.append("normal observation may not carry an anomaly type")
        if row.get("label_status") == "unknown" and row.get("dataset_split") != "inference":
            errors.append("unknown labels may not be included in supervised train/evaluation splits")
    for sim, memberships in by_sim.items():
        if len(memberships) != 1:
            errors.append(f"simulation {sim} appears in more than one partition")
        if expected_splits and sim in expected_splits and memberships != {expected_splits[sim]}:
            errors.append(f"simulation {sim} does not match declared partition")
    event_keys = {(e["simulation_id"], e["variant_id"], e["event_id"]): e for e in events}
    for (sim, variant), rows in by_variant.items():
        rows.sort(key=lambda row: row["elapsed_time_s"])
        times = [row["elapsed_time_s"] for row in rows]
        if len(set(times)) != len(times) or not np.all(np.diff(times) > 0):
            errors.append(f"time grid is invalid for {sim}/{variant}")
        if variant == "clean" and any(row["is_anomaly"] for row in rows):
            errors.append(f"clean variant contains anomaly labels for {sim}")
        labels = [row for row in rows if row["is_anomaly"]]
        if labels:
            event_id = labels[0].get("event_id")
            event = event_keys.get((sim, variant, event_id))
            if event is None:
                errors.append(f"no event ground truth exists for {sim}/{variant}")
            else:
                expected_idx = list(range(event["start_index"], event["end_index"] + 1))
                observed_idx = [i for i, row in enumerate(rows) if row["is_anomaly"]]
                if expected_idx != observed_idx:
                    errors.append(f"event label boundary does not match event table for {sim}/{variant}")
                if any(row.get("event_id") != event_id for row in labels):
                    errors.append(f"multiple event ids found in one single-fault variant {sim}/{variant}")
    if len(event_keys) != len(events):
        errors.append("duplicate event IDs")
    # Every variant of a simulator run retains the source canonical time grid.
    for sim in by_sim:
        variants = [times for (run, _), rows in by_variant.items() if run == sim
                    for times in [[row["elapsed_time_s"] for row in sorted(rows, key=lambda r: r["elapsed_time_s"])]]]
        if variants and any(v != variants[0] for v in variants[1:]):
            errors.append(f"fault variants changed the canonical time grid for {sim}")
    return {"valid": not errors, "errors": sorted(set(errors)), "row_count": len(records),
            "event_count": len(events), "simulation_count": len(by_sim),
            "split_counts": {split: sum(next(iter(splits)) == split for splits in by_sim.values())
                              for split in ("train", "validation", "test")}}


def generate_dataset(output_dir: str | Path, *, baseline_root: str | Path,
                     master_seed: int = 20261205) -> dict[str, Any]:
    """Reuse/create twelve physical runs and add clean plus one-fault variants."""
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    scenarios = scenario_configs()
    config_spec = [{**{k: v for k, v in scenario.items() if k != "config"},
                    "simulation_config": scenario["config"].__dict__} for scenario in scenarios]
    canonical = json.dumps({"schema": DATASET_SCHEMA_VERSION, "seed": master_seed, "scenarios": config_spec,
                            "fault_types": ANOMALY_TYPES, "noise_sigma": BASE_NOISE_SIGMA},
                           sort_keys=True, separators=(",", ":"), default=str)
    dataset_id = "telemetry-anomaly-" + hashlib.sha256(canonical.encode()).hexdigest()[:16]
    experiment_id = "exp-" + hashlib.sha256(f"{dataset_id}|{master_seed}".encode()).hexdigest()[:12]
    observations: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    run_metadata = []
    expected_splits: dict[str, str] = {}
    for idx, scenario in enumerate(scenarios):
        manifest = run_pipeline(scenario["config"], baseline_root)
        sim_id = manifest["run_id"]
        expected_splits[sim_id] = scenario["dataset_split"]
        source = Path(baseline_root).resolve() / "runs" / sim_id / "telemetry.parquet"
        clean_states = pq.read_table(source).to_pylist()
        nseed = _stable_seed(master_seed, sim_id, "nominal-noise")
        clean = build_noisy_observations(
            clean_states, simulation_id=sim_id, config_id=manifest["config_id"],
            noise_level=scenario["noise_level"], noise_scale=scenario["noise_scale"], noise_seed=nseed,
        )
        observations.extend(label_clean_observations(clean, dataset_id=dataset_id,
            experiment_id=experiment_id, scenario_family_id=scenario["scenario_family_id"],
            dataset_split=scenario["dataset_split"]))
        for anomaly_type in ANOMALY_TYPES:
            fseed = _stable_seed(master_seed, sim_id, anomaly_type)
            severity = "mild" if idx % 2 == 0 else "strong"
            variant = f"{anomaly_type}_{severity}"
            faulty, event = inject_fault(
                clean, anomaly_type, dataset_id=dataset_id, experiment_id=experiment_id,
                scenario_family_id=scenario["scenario_family_id"],
                dataset_split=scenario["dataset_split"], variant_id=variant,
                fault_seed=fseed, severity_level=severity, severity_scale=scenario["noise_scale"],
            )
            observations.extend(faulty)
            events.append(event)
        run_metadata.append({
            "simulation_id": sim_id, "config_id": manifest["config_id"],
            "scenario_family_id": scenario["scenario_family_id"],
            "dataset_split": scenario["dataset_split"], "noise_level": scenario["noise_level"],
            "noise_scale": scenario["noise_scale"], "simulation_config": scenario["config"].__dict__,
            "source_telemetry": source.relative_to(Path(baseline_root).resolve()).as_posix(),
        })
    validation = validate_dataset(observations, events, expected_splits=expected_splits)
    if not validation["valid"]:
        raise ValueError("dataset validation failed: " + "; ".join(validation["errors"][:10]))
    observations_path = output / "observations.parquet"
    events_path = output / "events.parquet"
    pq.write_table(pa.Table.from_pylist(observations), observations_path, compression="zstd")
    event_table = pa.Table.from_pylist(events)
    # Keep event columns stable even for unusual test fixtures.
    event_table = event_table.select(EVENT_COLUMNS)
    pq.write_table(event_table, events_path, compression="zstd")
    config_path = output / "dataset_config.json"
    config_path.write_text(json.dumps({"dataset_id": dataset_id, "experiment_id": experiment_id,
        "master_seed": master_seed, "schema_version": DATASET_SCHEMA_VERSION,
        "noise_model": {"assumption": "illustrative independent Gaussian channel noise, not a spacecraft specification",
                        "base_sigma": BASE_NOISE_SIGMA, "scenario_tiers": {"low": .5, "nominal": 1.0, "high": 2.0}},
        "fault_types": list(ANOMALY_TYPES), "faults_per_run": 1,
        "scenarios": run_metadata, "split_policy": "all variants of one simulator run remain in exactly one run-level partition",
    }, indent=2, default=str), encoding="utf-8")
    manifest = {
        "dataset_id": dataset_id, "experiment_id": experiment_id,
        "dataset_schema_version": DATASET_SCHEMA_VERSION, "status": "completed",
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "seed": master_seed,
        "observation_count": len(observations), "event_count": len(events),
        "simulation_count": len(run_metadata), "variant_count": len(set((r["simulation_id"], r["variant_id"]) for r in observations)),
        "validation": validation, "artifacts": {"observations": observations_path.name,
                      "events": events_path.name, "configuration": config_path.name},
        "scenarios": run_metadata,
    }
    (output / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return manifest
