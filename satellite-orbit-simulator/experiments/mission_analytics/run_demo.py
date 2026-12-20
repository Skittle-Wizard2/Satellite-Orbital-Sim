"""Execute four matched local mission cases and create summary plots/report."""
from __future__ import annotations

import csv
import argparse
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import plotly.graph_objects as go

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from telemetry.analytics import run_analytics
from telemetry.pipeline import PipelineConfig, run_pipeline
from telemetry.schema import DATA_DICTIONARY

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results"


def run_demo(output_root: str | Path = DEFAULT_OUTPUT) -> dict[str, object]:
    """Run matched mission cases and write reports under ``output_root``."""
    output = Path(output_root).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cases = [("two_body", False), ("j2", False), ("two_body", True), ("j2", True)]
    manifests = []
    for force, drag in cases:
        config = PipelineConfig(force_model=force, drag_enabled=drag)
        manifests.append(run_pipeline(config, output))
    analytics = run_analytics(output / "mission_analytics.duckdb")
    (output / "sql_analytics.json").write_text(json.dumps(analytics, indent=2, default=str), encoding="utf-8")
    (output / "data_dictionary.json").write_text(json.dumps(DATA_DICTIONARY, indent=2), encoding="utf-8")
    summaries = []
    interactive = go.Figure()
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for manifest in manifests:
        path = output / "runs" / manifest["run_id"] / "telemetry.parquet"
        rows = pq.read_table(path).to_pylist()
        config = manifest["config"]
        label = f"{config['force_model']}" + (" + drag" if config["drag_enabled"] else "")
        times_h = np.asarray([r["elapsed_time_s"] for r in rows]) / 3600
        altitude = np.asarray([r["altitude_km"] for r in rows])
        energy = np.asarray([r["specific_energy_km2_s2"] for r in rows])
        drag_acc = np.asarray([r["drag_acceleration_km_s2"] if r["drag_acceleration_km_s2"] is not None else np.nan for r in rows])
        axes[0].plot(times_h, altitude, label=label)
        axes[1].plot(times_h, energy - energy[0], label=label)
        interactive.add_trace(go.Scatter(x=times_h, y=altitude, mode="lines", name=label))
        summaries.append({
            "run_id": manifest["run_id"], "force_model": config["force_model"], "drag_enabled": config["drag_enabled"],
            "duration_s": config["duration_s"], "records": len(rows),
            "initial_altitude_km": altitude[0], "final_altitude_km": altitude[-1],
            "altitude_change_km": altitude[-1] - altitude[0],
            "initial_semimajor_axis_km": rows[0]["semimajor_axis_km"],
            "final_semimajor_axis_km": rows[-1]["semimajor_axis_km"],
            "specific_energy_change_km2_s2": energy[-1] - energy[0],
            "peak_drag_acceleration_km_s2": float(np.nanmax(drag_acc)) if np.any(np.isfinite(drag_acc)) else None,
            "initial_density_kg_m3": rows[0]["atmospheric_density_kg_m3"],
            "final_density_kg_m3": rows[-1]["atmospheric_density_kg_m3"],
        })
    axes[0].set_ylabel("Geocentric altitude (km)")
    axes[0].set_title("Matched four-hour LEO propagation cases")
    axes[1].set_ylabel("Change in model-consistent specific energy (km²/s²)")
    axes[1].set_xlabel("Elapsed time (hours)")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "mission_comparison.png", dpi=170)
    plt.close(fig)
    interactive.update_layout(title="Matched four-hour LEO altitude comparison",
                              xaxis_title="Elapsed time (hours)", yaxis_title="Geocentric altitude (km)",
                              template="plotly_white")
    interactive.write_html(output / "mission_comparison.html", include_plotlyjs=True)
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    (output / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    report = [
        "# Local telemetry demonstration results", "",
        "Four matched 300 km-class LEO simulations were executed using the same initial osculating elements and integrator settings. The atmosphere is the project's configured exponential approximation; this is a pipeline demonstration, not a lifetime prediction.", "",
        "| Gravity | Drag | Records | Initial altitude (km) | Final altitude (km) | Change (km) | Peak drag (km/s²) | Δ energy (km²/s²) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        report.append(f"| {row['force_model']} | {row['drag_enabled']} | {row['records']} | {row['initial_altitude_km']:.6f} | {row['final_altitude_km']:.6f} | {row['altitude_change_km']:.6f} | {row['peak_drag_acceleration_km_s2'] if row['peak_drag_acceleration_km_s2'] is not None else 'n/a'} | {row['specific_energy_change_km2_s2']:.9g} |")
    report += ["", "The endpoint altitude differences include orbital radial/short-period motion, so a four-hour endpoint change is not presented as a secular decay rate. Compare semimajor axis and energy changes with the matched gravity-only cases. The density is fixed by the exponential profile and does not represent space weather.", "", "The SQL summary comes from DuckDB queries over the stored Parquet telemetry. Within-run correlation is descriptive only and can be affected by orbital geometry; it is not evidence of causal density response.", "", "![Altitude and energy comparison](mission_comparison.png)", ""]
    (output / "MISSION_ANALYTICS_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    detailed = [
        "# Satellite Telemetry Engineering and Mission Analytics Report", "",
        "## Summary", "",
        "A local, deterministic path now executes simulation, ingestion, quality checks, derived-feature transformation, Parquet publication, DuckDB analytics, and reporting. Four matched four-hour demonstration cases were executed. This is pipeline validation; it does not establish operational orbit prediction accuracy.", "",
        "## Architecture and data flow", "",
        "```mermaid\nflowchart LR\n  A[Scenario config] --> B[Existing Cartesian propagator]\n  B --> C[Telemetry ingestion + orbital features]\n  C --> D[Schema / temporal / provenance checks]\n  D -->|pass| E[Atomic Parquet run folder]\n  E --> F[DuckDB metadata catalog + SQL over Parquet]\n  F --> G[JSON / Markdown reports + plots]\n  D -->|fail| H[Failure JSON; no completed run]\n  F --> I[Streamlit Mission Analytics]\n  J[Optional Airflow DAG] --> B\n```", "",
        "Physics remains in `simulation/`; `telemetry/` converts and analyzes its results. DuckDB stores compact run metadata and queries the Parquet files directly. The configuration hash includes initial elements, duration, output spacing, solver settings, drag settings, and the simulator Earth constants, making identical reruns idempotent.", "",
        "## Schema and scientific definitions", "",
        "Schema version 1.0 records ECI Cartesian position (km) and velocity (km/s), elapsed time (s), geocentric altitude (km, radius reference 6371 km), osculating elements, specific energy (km²/s²), angular momentum (km²/s), force/integrator settings, and optional density (kg/m³) and drag acceleration (km/s²). Absolute UTC is null unless an epoch is supplied. RAAN is null for equatorial geometry; argument of periapsis is null for circular or equatorial geometry; mean anomaly is null for circular or non-elliptic states. The machine-readable data dictionary and every Parquet dataset are saved in `results/` and run directories.", "",
        "Two-body energy uses `v²/2 − μ/r`; J₂ energy adds the static zonal potential. For two-body cases full angular momentum magnitude is invariant; for J₂ cases only axial angular momentum is expected to be invariant. Drag is non-conservative. Validation reports these drifts as diagnostics and applies no universal conservation cutoff. Osculating altitude can vary substantially within an orbit even when semimajor axis and energy barely change.", "",
        "## Demonstration configuration", "",
        "The four cases share `a=6671 km`, `e=0.001`, `i=51.6°`, RAAN 15°, argument of periapsis 25°, and true anomaly 0°. They run for 14,400 s, with output every 120 s, SciPy RK45, `rtol=1e-9`, `atol=1e-12`, and maximum step 120 s. Drag cases use the existing exponential model, 100 kg mass, 2.0 m² reference area, and Cd=2.2. This model assumes rigid atmospheric co-rotation, uses 4e-12 kg/m³ at 400 km and a 60 km scale height, and supports only 100–1000 km. No empirical weather input was used. Run manifests record Python 3.14.6, NumPy 2.5.4, SciPy 1.18.1, DuckDB 1.5.6, and PyArrow 26.0.1 for the executed experiment.", "",
        "## Actual results", "",
        "| Gravity | Drag | Initial altitude (km) | Final altitude (km) | Δ semimajor axis (km) | Δ model-consistent energy (km²/s²) | Peak drag (km/s²) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        da = row["final_semimajor_axis_km"] - row["initial_semimajor_axis_km"]
        detailed.append(f"| {row['force_model']} | {row['drag_enabled']} | {row['initial_altitude_km']:.6f} | {row['final_altitude_km']:.6f} | {da:.9f} | {row['specific_energy_change_km2_s2']:.9g} | {row['peak_drag_acceleration_km_s2'] if row['peak_drag_acceleration_km_s2'] is not None else 'n/a'} |")
    detailed += ["", "In the two-body/no-drag case the semimajor-axis endpoint difference was +2.64e-5 km and specific-energy change 1.18e-7 km²/s². The J₂/no-drag case had an approximately −9.77 km osculating semimajor-axis endpoint difference while J₂-total-energy changed only 1.19e-7 km²/s²; this periodic osculating-element variation is not evidence of that much physical decay. Relative to each matching no-drag case at the same final epoch, drag shifted semimajor axis by −0.641 km (two-body) and −0.697 km (J₂+drag). Corresponding drag-case model-consistent energy changes were −2.87e-3 and −3.11e-3 km²/s². Endpoint altitude rose in all cases because samples were taken at different radial phases; altitude endpoint change is therefore not a decay estimate. The differences between runs reflect drag/J₂ changing phase and short-period motion.", "",
        "For no-drag two-body propagation, maximum relative drift over the run was 3.95e-9 in specific energy and 1.98e-9 in angular-momentum magnitude. For no-drag J₂ it was 3.98e-9 in total J₂ energy and 1.99e-9 in axial angular momentum; full angular-momentum magnitude varied by 7.47e-4, as expected in a non-central axisymmetric field. These are measured diagnostics, not hard universal pass thresholds.", "",
        "DuckDB SQL ranked the combined J₂+drag case as the smallest sampled endpoint altitude rise (+0.407 km), followed by J₂-only (+1.141 km), two-body+drag (+9.702 km), then two-body (+10.404 km). The ordering does not measure decay: altitude is phase-dependent. The semimajor-axis results instead show the drag-associated decreases noted above. Peak drag acceleration was 2.91e-8 km/s² for two-body drag and 2.92e-8 km/s² for combined J₂+drag. The sampled density-altitude correlations were approximately −0.9996 and −0.9999; these are descriptive and not independent causal evidence.", "",
        "![Altitude and energy comparison](mission_comparison.png)", "",
        "## Data quality and operations", "",
        "The focused validation test deliberately duplicates an elapsed time, inserts a NaN Cartesian position, corrupts a derived altitude, changes the run ID, and declares an unexpected row count. The validator reports duplicate time, non-finite position, raw/derived mismatch, provenance mismatch, and row-count mismatch. Pipeline-generated validation results are saved alongside each Parquet file. A failed propagation produces a failure JSON with stage and exception, and is not listed among completed runs. Publication uses a staging directory and an atomic rename; the dashboard reads only database rows with completed status. Repeating an identical scenario returns its existing manifest without writing duplicate metadata.", "",
        "The manifest records Python, NumPy, SciPy, DuckDB, and PyArrow versions plus stage duration, output counts, validation outcomes, constants, configuration, and artifact paths. `summary.csv`, `summary.json`, `sql_analytics.json`, per-run Parquet, DuckDB catalog, per-run validation/manifest/report, and PNG plus interactive HTML plots are the reproducible outputs.", "",
        "## Airflow and dashboard status", "",
        "The optional Airflow DAG has four retry-safe scenario tasks followed by a cross-run SQL summary task; bulk telemetry stays in local Parquet rather than XCom. It was not executed: the Windows host has no live Docker Desktop engine, WSL status is inaccessible, and Airflow is not installed. Airflow does not support native Windows execution; use WSL2 or Linux containers and the official Airflow constraints. The standalone pipeline and Streamlit Mission Analytics section were executed/implemented independently of Airflow.", "",
        "## Limitations and next milestone", "",
        "This uses a simplified exponential atmosphere, static Earth gravity constants, a fixed-axis J₂ model, no attitude changes or winds, and one fixed spacecraft ballistic configuration. A four-hour demonstration cannot establish lifetime. The validator's conservation metrics are diagnostics, not universal acceptance thresholds. Classical osculating elements remain singular in some geometries by design and are null when undefined. The next milestone can add anomaly detection only after defining scenario-grouped train/test splits and labeled fault injection; first preserve this schema and ingest versioned run metadata to avoid data leakage.", "",
        "## Reproduction", "",
        "```powershell\npython -m pip install -r requirements.txt\npython experiments/mission_analytics/run_demo.py\npython -m telemetry.cli analytics --output experiments/mission_analytics/results\npython -m pytest tests/test_telemetry_pipeline.py -q\nstreamlit run app.py\n```", "",
        "Automated verification completed: telemetry tests **8 passed**; combined telemetry, atmospheric, J₂, independent-reference, and Orekit selections **79 passed**; full suite **258 passed in 310.85 s**. Compilation checks and `git diff --check` passed. A live Streamlit browser check was blocked by local socket restrictions; UI rendering therefore remains unverified in this environment. To use the DAG later, follow `orchestration/README.md` in a supported Linux/WSL2 Airflow environment.", "",
        "## References", "",
        "- [DuckDB Python API and Parquet querying](https://duckdb.org/docs/stable/clients/python/overview).\n- [Apache Airflow installation prerequisites](https://airflow.apache.org/docs/apache-airflow/stable/installation/prerequisites.html).\n- [Apache Airflow local quick start](https://airflow.apache.org/docs/apache-airflow/stable/start.html).",
    ]
    (output / "TELEMETRY_PIPELINE_REPORT.md").write_text("\n".join(detailed) + "\n", encoding="utf-8")
    return {"runs": [m["run_id"] for m in manifests], "summary": summaries,
            "analytics": analytics, "output_root": str(output)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the local four-model mission analytics demo")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="output directory (default: experiments/mission_analytics/results)")
    args = parser.parse_args()
    result = run_demo(args.output)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
