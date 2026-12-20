"""Independent physical-scenario design and leakage-safe protocol assignments."""
from __future__ import annotations

from dataclasses import asdict
import math
from typing import Any

import numpy as np

from telemetry.pipeline import PipelineConfig


def expanded_scenarios(seed: int = 20261206) -> list[dict[str, Any]]:
    """Create 50 distinct, balanced orbit/force configurations deterministically."""
    rng = np.random.default_rng(seed)
    candidates: list[tuple[float, float, float]] = []
    altitudes = (220.0, 280.0, 340.0, 400.0, 500.0, 600.0)
    inclinations = (10.0, 30.0, 50.0, 65.0, 85.0, 110.0, 150.0)
    eccentricities = (0.001, 0.03)
    for inclination in inclinations:
        block = [(altitude, inclination, eccentricity)
                 for altitude in altitudes for eccentricity in eccentricities]
        picks = rng.choice(len(block), size=7, replace=False)
        candidates.extend(block[int(index)] for index in picks)
    candidates.append((400.0, 65.0, 0.01))
    rng.shuffle(candidates)
    modes = [("two_body", False), ("j2", False), ("two_body", True), ("j2", True)] * 13
    rng.shuffle(modes)
    modes = modes[:len(candidates)]
    altitudes_extended = (220.0, 280.0, 340.0, 400.0, 500.0, 600.0)
    phases = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)
    durations = (1800.0, 3600.0, 5400.0)
    cadences = (60.0, 90.0, 120.0)
    noise_levels = ("low", "nominal", "high")
    configs: list[dict[str, Any]] = []
    for idx, ((altitude, inclination, eccentricity), (gravity, drag)) in enumerate(zip(candidates, modes)):
        config = PipelineConfig(
            semimajor_axis_km=(6371.0 + altitude) / (1.0 - eccentricity),
            eccentricity=eccentricity, inclination_deg=inclination,
            raan_deg=float((idx * 37) % 360), argument_of_periapsis_deg=float((idx * 19) % 360),
            true_anomaly_deg=phases[idx % len(phases)], duration_s=durations[idx % len(durations)],
            output_step_s=cadences[idx % len(cadences)], force_model=gravity, drag_enabled=drag,
            mass_kg=(70.0, 100.0, 150.0)[idx % 3],
            reference_area_m2=(0.8, 1.5, 2.5)[(idx // 3) % 3],
            drag_coefficient=(1.8, 2.1, 2.4)[(idx // 5) % 3],
            rtol=1e-9, atol=1e-12, max_step_s=120.0,
        )
        config.validate()
        perigee_altitude = config.semimajor_axis_km * (1.0-eccentricity) - 6371.0
        configs.append({"scenario_index": idx, "scenario_id": f"orbit-generalization-{idx:03d}",
                        "initial_altitude_parameter_km": altitude, "inclination_deg": inclination,
                        "eccentricity": eccentricity, "perigee_altitude_km": perigee_altitude,
                        "force_model": gravity, "drag_enabled": drag,
                        "noise_level": noise_levels[idx % 3],
                        "noise_scale": {"low": 0.5, "nominal": 1.0, "high": 2.0}[noise_levels[idx % 3]],
                        "config": config, "config_json": asdict(config)})
    return configs


def protocol_assignments(scenarios: list[dict[str, Any]], seed: int = 20261206) -> dict[str, dict[str, str]]:
    """Return per-scenario assignments for run-held-out and regime-shift studies."""
    rng = np.random.default_rng(seed)
    result: dict[str, dict[str, str]] = {}
    grouped = {mode: [s for s in scenarios if (s["force_model"], s["drag_enabled"]) == mode]
               for mode in (("two_body", False), ("j2", False), ("two_body", True), ("j2", True))}
    random_split: dict[str, str] = {}
    grouped_items = list(grouped.values())
    def proportional_quotas(target: int, ratio: float) -> list[int]:
        raw = [len(members) * ratio for members in grouped_items]
        quotas = [math.floor(value) for value in raw]
        remainder = target - sum(quotas)
        order = sorted(range(len(raw)), key=lambda i: (raw[i] - quotas[i], len(grouped_items[i])), reverse=True)
        for i in order[:remainder]:
            quotas[i] += 1
        return quotas

    train_quotas = proportional_quotas(30, 0.60)
    validation_quotas = proportional_quotas(10, 0.20)
    for group_index, members in enumerate(grouped_items):
        order = rng.permutation(len(members))
        train_count = train_quotas[group_index]
        validation_count = validation_quotas[group_index]
        for rank, position in enumerate(order):
            split = "train" if rank < train_count else (
                "validation" if rank < train_count + validation_count else "test")
            random_split[members[int(position)]["scenario_id"]] = split
    result["A_run_held_out"] = random_split

    result["B1_unseen_inclination"] = {
        s["scenario_id"]: ("train" if s["inclination_deg"] <= 50.0 else
                           "validation" if s["inclination_deg"] == 65.0 else "test")
        for s in scenarios
    }

    eccentricity_split: dict[str, str] = {}
    near_circular = [s for s in scenarios if s["eccentricity"] == 0.001]
    shuffled = list(rng.permutation(near_circular))
    val_ids = {s["scenario_id"] for s in shuffled[::4]}
    for s in scenarios:
        eccentricity_split[s["scenario_id"]] = (
            "test" if s["eccentricity"] > 0.001 else
            "validation" if s["scenario_id"] in val_ids else "train")
    result["B2_unseen_eccentricity"] = eccentricity_split

    no_drag = [s for s in scenarios if not s["drag_enabled"]]
    drag_ids = {s["scenario_id"] for s in scenarios if s["drag_enabled"]}
    shuffled_no_drag = list(rng.permutation(no_drag))
    val_no_drag = {s["scenario_id"] for s in shuffled_no_drag[::5]}
    result["B3_unseen_drag_regime"] = {
        s["scenario_id"]: ("test" if s["scenario_id"] in drag_ids else
                           "validation" if s["scenario_id"] in val_no_drag else "train")
        for s in scenarios
    }
    return result


def validate_scenario_partition(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify physical runs and all observation variants remain in one split."""
    membership: dict[str, set[str]] = {}
    variants: dict[tuple[str, str], set[str]] = {}
    scenario_membership: dict[str, set[str]] = {}
    for row in records:
        membership.setdefault(row["simulation_id"], set()).add(row["dataset_split"])
        variants.setdefault((row["simulation_id"], row["variant_id"]), set()).add(row["dataset_split"])
        scenario_membership.setdefault(row["scenario_family_id"], set()).add(row["dataset_split"])
    errors = [f"run crosses partitions: {k}" for k,v in membership.items() if len(v) != 1]
    errors.extend(f"variant crosses partitions: {k}" for k,v in variants.items() if len(v) != 1)
    errors.extend(f"scenario crosses partitions: {k}" for k,v in scenario_membership.items() if len(v) != 1)
    return {"valid": not errors, "errors": errors,
            "partition_scenarios": {name: sum(next(iter(v)) == name for v in scenario_membership.values())
                                     for name in ("train", "validation", "test") if any(name in x for x in scenario_membership.values())}}
