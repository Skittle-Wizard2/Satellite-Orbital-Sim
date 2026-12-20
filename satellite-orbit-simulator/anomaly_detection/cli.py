"""Local runner for synthetic fault generation, training, and held-out evaluation."""
from __future__ import annotations

import argparse
import json

from anomaly_detection.runner import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local synthetic satellite telemetry anomaly benchmark")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="generate grouped data, fit detectors, evaluate, and report")
    run.add_argument("--seed", type=int, default=20261205)
    run.add_argument("--output", default="experiments/anomaly_detection/results")
    run.add_argument("--baseline-root", default="experiments/mission_analytics/results")
    args = parser.parse_args()
    result = run_experiment(output_dir=args.output, baseline_root=args.baseline_root, seed=args.seed)
    print(json.dumps({"dataset_id": result["dataset_id"], "observation_count": result["observation_count"],
                      "event_count": result["event_count"], "simulation_count": result["simulation_count"],
                      "report": result["artifacts"]["report"], "test_metrics": result["test_metrics"]},
                     indent=2, default=str))


if __name__ == "__main__":
    main()
