"""Run-group split and leakage checks."""
from __future__ import annotations

from collections import defaultdict
from typing import Any


def validate_group_splits(records: list[dict[str, Any]]) -> dict[str, Any]:
    run_splits: dict[str, set[str]] = defaultdict(set)
    scenario_splits: dict[str, set[str]] = defaultdict(set)
    variant_membership: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in records:
        split = row["dataset_split"]
        run_splits[row["simulation_id"]].add(split)
        scenario_splits[row["scenario_family_id"]].add(split)
        variant_membership[(row["simulation_id"], row["variant_id"])].add(split)
    errors = []
    for run_id, splits in run_splits.items():
        if len(splits) != 1:
            errors.append(f"simulation run {run_id} is split across partitions")
    for (run_id, variant_id), splits in variant_membership.items():
        if len(splits) != 1:
            errors.append(f"variant {run_id}/{variant_id} crosses partitions")
    for family, splits in scenario_splits.items():
        if len(splits) != 1:
            errors.append(f"scenario family {family} crosses partitions")
    return {"valid": not errors, "errors": errors,
            "simulation_groups": {k: next(iter(v)) for k, v in run_splits.items()},
            "scenario_groups": {k: next(iter(v)) for k, v in scenario_splits.items()},
            "partition_run_counts": {name: sum(next(iter(v)) == name for v in run_splits.values())
                                      for name in ("train", "validation", "test")}}


def assert_no_leakage(records: list[dict[str, Any]]) -> None:
    result = validate_group_splits(records)
    if not result["valid"]:
        raise ValueError("data leakage check failed: " + "; ".join(result["errors"]))
