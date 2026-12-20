"""Run additional fixed-seed noise/fault/model replicates on the same orbit cases.

These are stochastic generator replicates, not independent physical orbit samples.
Run from the simulator project root with its local environment activated.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from anomaly_detection.runner import run_experiment


ROOT = Path("experiments/anomaly_detection/results")
SEEDS = (271828, 314159)
METHODS = ("robust_z", "temporal_consistency", "isolation_forest", "random_forest")


def main() -> None:
    runs = []
    primary = json.loads((ROOT / "metrics.json").read_text(encoding="utf-8"))
    runs.append((20261205, primary))
    for seed in SEEDS:
        result_dir = ROOT / "seed_replicates" / f"seed_{seed}"
        run_experiment(output_dir=result_dir, seed=seed)
        runs.append((seed, json.loads((result_dir / "metrics.json").read_text(encoding="utf-8"))))

    rows = []
    for seed, metrics in runs:
        for method in METHODS:
            point = metrics["point_level"][method]
            event = metrics["event_level"][method]
            rows.append({"seed": seed, "detector": method, "precision": point["precision"],
                         "recall": point["recall"], "f1": point["f1"],
                         "false_positive_rate": point["false_positive_rate"],
                         "event_recall": event["event_recall"],
                         "detected_events": event["detected_events"], "events": event["events_in_test"]})
    summary = []
    for method in METHODS:
        selected = [r for r in rows if r["detector"] == method]
        summary.append({"detector": method, "seed_count": len(selected),
                        **{f"mean_{key}": sum(r[key] for r in selected) / len(selected)
                           for key in ("precision", "recall", "f1", "false_positive_rate", "event_recall")},
                        **{f"std_{key}_population": (sum((r[key] - sum(x[key] for x in selected) / len(selected)) ** 2
                                                           for r in selected) / len(selected)) ** 0.5
                           for key in ("f1", "false_positive_rate", "event_recall")}})
    destination = ROOT / "seed_replicates"
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "seed_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    (destination / "seed_summary.json").write_text(json.dumps({
        "seed_ids": [seed for seed, _ in runs], "replicate_type": "observation, fault, and estimator randomness on reused physical runs",
        "physical_run_count_per_seed": 12, "metrics": summary,
    }, indent=2) + "\n", encoding="utf-8")
    with (destination / "seed_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader(); writer.writerows(summary)
    report_path = ROOT / "ANOMALY_DETECTION_REPORT.md"
    report_text = report_path.read_text(encoding="utf-8")
    marker = "## Fixed-seed repeatability"
    if marker in report_text:
        report_text = report_text.split(marker, 1)[0].rstrip() + "\n"
    report_text += "\n" + marker + "\n\n"
    report_text += ("Three fixed seeds were evaluated on the same 12 physical simulation runs; "
                    "observation noise, injection details, and estimator randomness changed. "
                    "These are stochastic replicates, not three independent orbit-scenario samples. "
                    "The table gives mean and population standard deviation across the three test runs.\n\n")
    report_text += "| Detector | Mean F1 | SD F1 | Mean FPR | SD FPR | Mean event recall | SD event recall |\n"
    report_text += "|---|---:|---:|---:|---:|---:|---:|\n"
    for row in summary:
        report_text += (f"| {row['detector']} | {row['mean_f1']:.3f} | {row['std_f1_population']:.3f} "
                        f"| {row['mean_false_positive_rate']:.3f} | {row['std_false_positive_rate_population']:.3f} "
                        f"| {row['mean_event_recall']:.3f} | {row['std_event_recall_population']:.3f} |\n")
    report_text += ("\nReplicate data and summaries: `seed_replicates/seed_results.csv`, "
                    "`seed_replicates/seed_summary.csv`, and `seed_replicates/seed_summary.json`. "
                    "Run `python experiments/anomaly_detection/run_seed_replicates.py` to reproduce.\n")
    report_path.write_text(report_text, encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
