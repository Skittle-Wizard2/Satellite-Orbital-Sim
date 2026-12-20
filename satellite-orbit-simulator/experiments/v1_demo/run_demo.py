"""Generate an isolated end-to-end mission and synthetic-anomaly demo."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anomaly_detection.runner import run_experiment
from experiments.mission_analytics.run_demo import run_demo as run_mission_demo


def run_v1_demo(output_root: str | Path, *, seed: int = 20261205) -> dict[str, Any]:
    """Run simulation-to-analytics and synthetic anomaly workflows safely.

    Existing output is never replaced. Choose a fresh output directory for each
    run so generated mission, dataset, model, and report artifacts are preserved.
    """
    output = Path(output_root).expanduser().resolve()
    try:
        portable_output = output.relative_to(PROJECT_ROOT)
    except ValueError as exc:
        raise ValueError("demo output must be inside the project directory for portable artifacts") from exc
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite nonempty demonstration directory: {output}; "
            "choose a new --output path"
        )
    output.mkdir(parents=True, exist_ok=True)

    mission_root = output / "mission_analytics"
    anomaly_root = output / "anomaly_detection"
    mission_relative = (portable_output / "mission_analytics").as_posix()
    anomaly_relative = (portable_output / "anomaly_detection").as_posix()
    mission_result = run_mission_demo(mission_root)
    anomaly_result = run_experiment(
        output_dir=anomaly_root, baseline_root=mission_root, seed=seed
    )

    mission_runs = mission_result["runs"]
    if len(mission_runs) != 4:
        raise RuntimeError(f"expected four matched mission cases, got {len(mission_runs)}")
    if anomaly_result.get("status") != "completed" or not anomaly_result.get("split_check", {}).get("valid"):
        raise RuntimeError("anomaly workflow did not complete with valid grouped splits")

    result = {
        "status": "completed",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "mission_case_count": len(mission_runs),
        "mission_run_ids": mission_runs,
        "anomaly_dataset_id": anomaly_result["dataset_id"],
        "anomaly_simulation_count": anomaly_result["simulation_count"],
        "anomaly_observation_count": anomaly_result["observation_count"],
        "anomaly_event_count": anomaly_result["event_count"],
        "mission_analytics_root": mission_relative,
        "anomaly_results_root": anomaly_relative,
        "artifacts": {
            "mission_figure_png": (portable_output / "mission_analytics" / "mission_comparison.png").as_posix(),
            "mission_figure_html": (portable_output / "mission_analytics" / "mission_comparison.html").as_posix(),
            "mission_summary_csv": (portable_output / "mission_analytics" / "summary.csv").as_posix(),
            "telemetry_database": (portable_output / "mission_analytics" / "mission_analytics.duckdb").as_posix(),
            "anomaly_report": (portable_output / "anomaly_detection" / "ANOMALY_DETECTION_REPORT.md").as_posix(),
            "anomaly_metrics": (portable_output / "anomaly_detection" / "metrics.json").as_posix(),
            "anomaly_predictions": (portable_output / "anomaly_detection" / "predictions.parquet").as_posix(),
        },
    }
    (output / "demo_manifest.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_walkthrough(output, result, mission_result)
    return result


def _write_walkthrough(output: Path, result: dict[str, Any], mission: dict[str, Any]) -> None:
    rows = mission["summary"]
    table = [
        "| Gravity | Drag | Δ semimajor axis (km) | Δ model-consistent energy (km²/s²) |",
        "|---|---:|---:|---:|",
    ]
    for row in rows:
        change_a = row["final_semimajor_axis_km"] - row["initial_semimajor_axis_km"]
        table.append(
            f"| {row['force_model']} | {row['drag_enabled']} | {change_a:.6f} | "
            f"{row['specific_energy_change_km2_s2']:.8g} |"
        )
    text = [
        "# Satellite Mission Intelligence Platform v1.0 demonstration",
        "",
        "This generated package exercises four matched four-hour orbital cases, the validated local telemetry pipeline, DuckDB analytics, synthetic fault generation, grouped model evaluation, and saved visualizations. The observation faults are synthetic and do not modify propagated orbital truth.",
        "",
        "## Mission comparison results",
        "",
        *table,
        "",
        "Endpoint altitude is phase-dependent and is not interpreted here as a secular decay rate. The exponential atmosphere is a simplified model, not an operational weather prediction.",
        "",
        "![Mission altitude and energy comparison](mission_analytics/mission_comparison.png)",
        "",
        "## Anomaly experiment",
        "",
        f"The anomaly dataset contains {result['anomaly_simulation_count']} independent simulation runs, {result['anomaly_observation_count']} observations, and {result['anomaly_event_count']} labeled synthetic events. Complete runs remain grouped in train, validation, or test partitions; the report and `metrics.json` contain detector results and limitations.",
        "",
        "Open the Streamlit dashboard against these generated files from the project root:",
        "",
        "```powershell",
        f"$env:SATELLITE_MISSION_ANALYTICS_ROOT = '{result['mission_analytics_root']}'",
        f"$env:SATELLITE_ANOMALY_RESULTS_ROOT = '{result['anomaly_results_root']}'",
        "python -m streamlit run app.py",
        "```",
        "",
        "To reproduce with a different fresh directory and fixed seed:",
        "",
        "```powershell",
        "python experiments/v1_demo/run_demo.py --output experiments/v1_demo/results --seed 20261205",
        "```",
        "",
        "The runner refuses to overwrite a nonempty output directory. Use another path for another run. This demonstration is synthetic and is not validated on real spacecraft fault telemetry or suitable for operational flight decisions.",
        "",
    ]
    (output / "DEMO_WALKTHROUGH.md").write_text("\n".join(text), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the reproducible local v1 demonstration")
    parser.add_argument("--output", type=Path, default=Path("experiments/v1_demo/results"))
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args()
    result = run_v1_demo(args.output, seed=args.seed)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
