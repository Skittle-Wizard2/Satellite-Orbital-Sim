"""Command-line entry points for reproducible local telemetry experiments."""
from __future__ import annotations

import argparse
from pathlib import Path
import json

from telemetry.analytics import run_analytics
from telemetry.pipeline import PipelineConfig, run_demo, run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local satellite telemetry pipeline")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="run matched two-body/J2/drag cases")
    demo.add_argument("--output", default="experiments/mission_analytics/results")
    scenario = commands.add_parser("run", help="run one scenario from a JSON configuration")
    scenario.add_argument("config", type=Path)
    scenario.add_argument("--output", default="data/mission_analytics")
    analytics = commands.add_parser("analytics", help="print SQL analytics for completed runs")
    analytics.add_argument("--output", default="data/mission_analytics")
    args = parser.parse_args()
    if args.command == "demo":
        results = run_demo(args.output)
    elif args.command == "run":
        results = run_pipeline(PipelineConfig(**json.loads(args.config.read_text(encoding="utf-8"))), args.output)
    else:
        results = run_analytics(Path(args.output) / "mission_analytics.duckdb")
    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
