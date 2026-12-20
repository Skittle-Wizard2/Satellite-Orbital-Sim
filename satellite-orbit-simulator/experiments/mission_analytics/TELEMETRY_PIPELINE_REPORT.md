# Satellite Telemetry Engineering and Mission Analytics Report

## Summary

A local, deterministic path now executes simulation, ingestion, quality checks, derived-feature transformation, Parquet publication, DuckDB analytics, and reporting. Four matched four-hour demonstration cases were executed. This is pipeline validation; it does not establish operational orbit prediction accuracy.

## Architecture and data flow

```mermaid
flowchart LR
  A[Scenario config] --> B[Existing Cartesian propagator]
  B --> C[Telemetry ingestion + orbital features]
  C --> D[Schema / temporal / provenance checks]
  D -->|pass| E[Atomic Parquet run folder]
  E --> F[DuckDB metadata catalog + SQL over Parquet]
  F --> G[JSON / Markdown reports + plots]
  D -->|fail| H[Failure JSON; no completed run]
  F --> I[Streamlit Mission Analytics]
  J[Optional Airflow DAG] --> B
```

Physics remains in `simulation/`; `telemetry/` converts and analyzes its results. DuckDB stores compact run metadata and queries the Parquet files directly. The configuration hash includes initial elements, duration, output spacing, solver settings, drag settings, and the simulator Earth constants, making identical reruns idempotent.

## Schema and scientific definitions

Schema version 1.0 records ECI Cartesian position (km) and velocity (km/s), elapsed time (s), geocentric altitude (km, radius reference 6371 km), osculating elements, specific energy (km²/s²), angular momentum (km²/s), force/integrator settings, and optional density (kg/m³) and drag acceleration (km/s²). Absolute UTC is null unless an epoch is supplied. RAAN is null for equatorial geometry; argument of periapsis is null for circular or equatorial geometry; mean anomaly is null for circular or non-elliptic states. The machine-readable data dictionary and every Parquet dataset are saved in `results/` and run directories.

Two-body energy uses `v²/2 − μ/r`; J₂ energy adds the static zonal potential. For two-body cases full angular momentum magnitude is invariant; for J₂ cases only axial angular momentum is expected to be invariant. Drag is non-conservative. Validation reports these drifts as diagnostics and applies no universal conservation cutoff. Osculating altitude can vary substantially within an orbit even when semimajor axis and energy barely change.

## Demonstration configuration

The four cases share `a=6671 km`, `e=0.001`, `i=51.6°`, RAAN 15°, argument of periapsis 25°, and true anomaly 0°. They run for 14,400 s, with output every 120 s, SciPy RK45, `rtol=1e-9`, `atol=1e-12`, and maximum step 120 s. Drag cases use the existing exponential model, 100 kg mass, 2.0 m² reference area, and Cd=2.2. This model assumes rigid atmospheric co-rotation, uses 4e-12 kg/m³ at 400 km and a 60 km scale height, and supports only 100–1000 km. No empirical weather input was used. Run manifests record Python 3.14.6, NumPy 2.5.4, SciPy 1.18.1, DuckDB 1.5.6, and PyArrow 26.0.1 for the executed experiment.

## Actual results

| Gravity | Drag | Initial altitude (km) | Final altitude (km) | Δ semimajor axis (km) | Δ model-consistent energy (km²/s²) | Peak drag (km/s²) |
|---|---:|---:|---:|---:|---:|---:|
| two_body | False | 293.329000 | 303.732924 | 0.000026354 | 1.18024328e-07 | n/a |
| j2 | False | 293.329000 | 294.469567 | -9.767241316 | 1.1884838e-07 | n/a |
| two_body | True | 293.329000 | 303.031274 | -0.641122532 | -0.00287149906 | 2.9073587746271887e-08 |
| j2 | True | 293.329000 | 293.735769 | -10.464494473 | -0.00310624098 | 2.923649226570483e-08 |

In the two-body/no-drag case the semimajor-axis endpoint difference was +2.64e-5 km and specific-energy change 1.18e-7 km²/s². The J₂/no-drag case had an approximately −9.77 km osculating semimajor-axis endpoint difference while J₂-total-energy changed only 1.19e-7 km²/s²; this periodic osculating-element variation is not evidence of that much physical decay. Relative to each matching no-drag case at the same final epoch, drag shifted semimajor axis by −0.641 km (two-body) and −0.697 km (J₂+drag). Corresponding drag-case model-consistent energy changes were −2.87e-3 and −3.11e-3 km²/s². Endpoint altitude rose in all cases because samples were taken at different radial phases; altitude endpoint change is therefore not a decay estimate. The differences between runs reflect drag/J₂ changing phase and short-period motion.

For no-drag two-body propagation, maximum relative drift over the run was 3.95e-9 in specific energy and 1.98e-9 in angular-momentum magnitude. For no-drag J₂ it was 3.98e-9 in total J₂ energy and 1.99e-9 in axial angular momentum; full angular-momentum magnitude varied by 7.47e-4, as expected in a non-central axisymmetric field. These are measured diagnostics, not hard universal pass thresholds.

DuckDB SQL ranked the combined J₂+drag case as the smallest sampled endpoint altitude rise (+0.407 km), followed by J₂-only (+1.141 km), two-body+drag (+9.702 km), then two-body (+10.404 km). The ordering does not measure decay: altitude is phase-dependent. The semimajor-axis results instead show the drag-associated decreases noted above. Peak drag acceleration was 2.91e-8 km/s² for two-body drag and 2.92e-8 km/s² for combined J₂+drag. The sampled density-altitude correlations were approximately −0.9996 and −0.9999; these are descriptive and not independent causal evidence.

![Altitude and energy comparison](mission_comparison.png)

## Data quality and operations

The focused validation test deliberately duplicates an elapsed time, inserts a NaN Cartesian position, corrupts a derived altitude, changes the run ID, and declares an unexpected row count. The validator reports duplicate time, non-finite position, raw/derived mismatch, provenance mismatch, and row-count mismatch. Pipeline-generated validation results are saved alongside each Parquet file. A failed propagation produces a failure JSON with stage and exception, and is not listed among completed runs. Publication uses a staging directory and an atomic rename; the dashboard reads only database rows with completed status. Repeating an identical scenario returns its existing manifest without writing duplicate metadata.

The manifest records Python, NumPy, SciPy, DuckDB, and PyArrow versions plus stage duration, output counts, validation outcomes, constants, configuration, and artifact paths. `summary.csv`, `summary.json`, `sql_analytics.json`, per-run Parquet, DuckDB catalog, per-run validation/manifest/report, and PNG plus interactive HTML plots are the reproducible outputs.

## Airflow and dashboard status

The optional Airflow DAG has four retry-safe scenario tasks followed by a cross-run SQL summary task; bulk telemetry stays in local Parquet rather than XCom. It was not executed: the Windows host has no live Docker Desktop engine, WSL status is inaccessible, and Airflow is not installed. Airflow does not support native Windows execution; use WSL2 or Linux containers and the official Airflow constraints. The standalone pipeline and Streamlit Mission Analytics section were executed/implemented independently of Airflow.

## Limitations and next milestone

This uses a simplified exponential atmosphere, static Earth gravity constants, a fixed-axis J₂ model, no attitude changes or winds, and one fixed spacecraft ballistic configuration. A four-hour demonstration cannot establish lifetime. The validator's conservation metrics are diagnostics, not universal acceptance thresholds. Classical osculating elements remain singular in some geometries by design and are null when undefined. The next milestone can add anomaly detection only after defining scenario-grouped train/test splits and labeled fault injection; first preserve this schema and ingest versioned run metadata to avoid data leakage.

## Reproduction

```powershell
python -m pip install -r requirements.txt
python experiments/mission_analytics/run_demo.py
python -m telemetry.cli analytics --output experiments/mission_analytics/results
python -m pytest tests/test_telemetry_pipeline.py -q
streamlit run app.py
```

Automated verification completed: telemetry tests **8 passed**; combined telemetry, atmospheric, J₂, independent-reference, and Orekit selections **79 passed**; full suite **258 passed in 310.85 s**. Compilation checks and `git diff --check` passed. A live Streamlit browser check was blocked by local socket restrictions; UI rendering therefore remains unverified in this environment. To use the DAG later, follow `orchestration/README.md` in a supported Linux/WSL2 Airflow environment.

## References

- [DuckDB Python API and Parquet querying](https://duckdb.org/docs/stable/clients/python/overview).
- [Apache Airflow installation prerequisites](https://airflow.apache.org/docs/apache-airflow/stable/installation/prerequisites.html).
- [Apache Airflow local quick start](https://airflow.apache.org/docs/apache-airflow/stable/start.html).
