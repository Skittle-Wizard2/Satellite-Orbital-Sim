# Satellite Orbital Mechanics Simulator

An Earth-centered Python simulator for Cartesian orbit propagation and interactive 3D visualization.

## Current capabilities

- Newtonian two-body propagation using SciPy `solve_ivp` with RK45.
- Optional first-order Earth J2 gravity, selectable in the Streamlit app or through `propagate_orbit(..., force_model="j2")`.
- Optional atmospheric drag through `propagate_orbit` using a configurable exponential density approximation and co-rotating atmosphere.
- Optional NRLMSISE-00 total-mass-density evaluation through PyMSIS, with ECI-to-ECEF and WGS84 geodetic conversion.
- Orbital-element to Cartesian-state conversion for elliptic initial orbits.
- Streamlit and Plotly trajectory animation.
- Independent Keplerian two-body reference tests and independent J2 force/invariant reference tests.
- Reproducible J2 validation experiments for apsidal precession, RK45 tolerance and maximum-step convergence, and long-duration stability.

Two-body remains the default propagation model. The J2 model uses the conventional zonal acceleration with `mu = 398600.4418 km^3/s^2`, `J2 = 1.08262668e-3`, and the project's documented reference radius `6371.0 km`. Its frame is Earth-centered inertial with z aligned to Earth's symmetry axis. The optional drag model uses Earth rotation only to calculate atmosphere-relative velocity; it does not transform the gravity frame or include higher harmonics, third-body gravity, or maneuvers.

## Setup and run

From this directory, install the packages in `requirements.txt` into a Python environment, then run:

```powershell
python -m streamlit run app.py
```

The app has three workspaces: **Orbit Simulator**, **Mission Analytics**, and **Mission Health / Anomaly Detection**. In Orbit Simulator, enter elliptic orbital elements and select gravity, optional drag and atmosphere, integration method/tolerances, and matched comparison mode. Submit to propagate. Results include 3D trajectory, labeled histories, model-appropriate conservation diagnostics, comparison metrics, and JSON/CSV downloads. At most 10,000 output samples are accepted; perigee must remain above the model's Earth reference radius. Mission Analytics and Mission Health browse stored telemetry and synthetic anomaly experiment outputs.

## Propagation API

```python
from simulation.integrator import propagate_orbit

times, states = propagate_orbit(
    initial_state, duration=86400.0, time_step=60.0,
    force_model="j2", rtol=1e-9, atol=1e-12, method="RK45",
)
```

The state is `[x, y, z, vx, vy, vz]` in km and km/s; time is seconds. `atol` may be a positive scalar or a six-element vector in the corresponding state units. `method` accepts `RK45` (the backward-compatible default), `DOP853`, or `Radau`. For the J2 axisymmetric model, specific mechanical energy (including the matching J2 potential) and `Lz` are conserved, while the full angular-momentum vector is expected to change.

## Atmospheric drag

The optional acceleration is `a_drag = -0.5 * rho * Cd * (A/m) * |v_rel| * v_rel`. Density is in kg/m³, reference area in m², mass in kg, and drag coefficient is dimensionless. Position and velocity use km and km/s. The implementation computes atmosphere velocity as `omega_Earth × r`, converts relative velocity to m/s for the SI drag equation, and converts acceleration back to km/s². It assumes a rigidly co-rotating atmosphere at `7.2921150e-5 rad/s`; winds and other atmospheric motion are not modeled.

`ExponentialAtmosphere` is a configurable educational approximation referenced to 400 km, with density `4e-12 kg/m³`, scale height 60 km, and supported altitude range 100–1000 km. Requests outside this range raise `ValueError` rather than silently extrapolating. The fixed model ignores solar and geomagnetic activity and is not equivalent to an operational empirical atmosphere. `DragProperties` requires positive spacecraft mass (kg), reference area (m²), and drag coefficient. Spacecraft mass and area remain constant during this orbit propagation.

Drag is disabled by default. To run two-body + drag, pass `drag_properties` while leaving `force_model` at its default. To combine J2 and drag, select `force_model="j2"` and pass the properties:

```python
from simulation.atmosphere import DragProperties, ExponentialAtmosphere
from simulation.integrator import propagate_orbit

drag = DragProperties(mass_kg=100.0, reference_area_m2=2.0, drag_coefficient=2.2)
times, states = propagate_orbit(
    initial_state, duration=86400.0, time_step=60.0,
    force_model="j2", drag_properties=drag,
    atmosphere_model=ExponentialAtmosphere(),
)
```

Omit `drag_properties` to disable drag and retain the gravity-only path. An atmosphere model without drag properties is rejected.

### NRLMSISE-00 empirical atmosphere

Install `requirements.txt` to get the optional-for-legacy-use but declared project dependency `pymsis`. Select `NRLMSISE00Atmosphere` to evaluate NRLMSISE-00 version 0. It requires an aware UTC epoch, WGS84 geodetic latitude/longitude/altitude, previous-day F10.7, centered 81-day F10.7a, and daily Ap (or an explicitly supplied seven-value Ap history). All inputs are explicit, so this path does not need network access. The returned value is PyMSIS `MASS_DENSITY` (total atmospheric mass density, kg/m³). During propagation, the model derives UTC from elapsed time and transforms the ECI position using the IERS Earth Rotation Angle relation, approximating UT1 as UTC, then converts the ECEF location to WGS84 geodetic coordinates. Polar motion, precession/nutation, UT1−UTC, and atmospheric winds are omitted. See [the atmospheric validation report](experiments/atmospheric_validation/ATMOSPHERIC_MODEL_VALIDATION_REPORT.md) for scientific scope and measured results.

Example:

```python
from datetime import datetime, timezone
from simulation.atmosphere import DragProperties, NRLMSISE00Atmosphere

atmosphere = NRLMSISE00Atmosphere(
    epoch_utc=datetime(2024, 3, 20, 12, tzinfo=timezone.utc),
    f107_sfu=140.0, f107a_sfu=140.0, ap_daily=4.0,
)
times, states = propagate_orbit(
    initial_state, duration=86400.0, time_step=60.0,
    force_model="j2", drag_properties=DragProperties(100.0, 2.0, 2.2),
    atmosphere_model=atmosphere,
)
```

### Atmospheric validation experiments

Run the reproducible study from this directory with:

```powershell
python experiments/atmospheric_validation/run_atmospheric_validation.py
```

It writes JSON metadata/results, CSV summaries and histories, Plotly HTML figures, and static PNGs under `experiments/atmospheric_validation/results/`, plus a Markdown report at `experiments/atmospheric_validation/ATMOSPHERIC_MODEL_VALIDATION_REPORT.md`. The matrix compares the legacy exponential density model with NRLMSISE-00 at 11 altitudes; varies controlled hypothetical solar and geomagnetic inputs; and runs two-body/J2 with exponential/empirical drag at five LEO semimajor-axis altitudes. Descending runs stop at the documented 120 km study boundary. The run also isolates relative tolerance, absolute tolerance, maximum-step, and output-sampling sensitivity. To regenerate figures and reports from existing integrations, use `--reuse-computed-json`; `--recompute-convergence-only` reuses decay data and reruns only the one-day convergence cases. Controlled indices are illustrative inputs, not historical space-weather measurements, and short runs do not establish orbital lifetime.

Run the four-model demonstration (two-body, two-body + J2, two-body + drag, and two-body + J2 + drag) using `python experiments/run_drag_experiment.py`. It writes `drag_demo_results.json`, `drag_demo_timeseries.csv`, `drag_demo.html`, and `drag_demo_report.md` under `experiments/results/`. The common initial orbit is near-circular at approximately 300 km altitude and runs for three days with a 100 kg spacecraft, 2 m² reference area, and Cd = 2.2. The short demonstration shows model behavior but does not establish long-term decay or orbital-lifetime accuracy.

## Tests

Run the suite from this directory:

```powershell
python -m pytest -q
```

Tests cover input validation, two-body conservation and independent Kepler reference accuracy, solver convergence, spacecraft dynamics, J2 force and invariants, and atmospheric-density and drag direction, scaling, co-rotation, unit conversion, and integration behavior. Detailed milestones and measured results are recorded in the repository-level `RESEARCH_LOG.md`.

## J2 validation experiments

Run the complete reproducible experiment set from this directory:

```powershell
python experiments/run_j2_validation.py
```

The script writes JSON results, CSV tables and histories, and a self-contained interactive Plotly report to `experiments/results/`. It compares production RK45 runs with an independently implemented J2 acceleration integrated using SciPy DOP853. It also fits unwrapped osculating argument of periapsis and compares its measured rate with the first-order secular prediction. The study uses the existing constants and frame convention documented above; it is not a high-fidelity Earth gravity model.

The experiment covers five-day tolerance and maximum-step sweeps, and 5-, 30-, and 90-day stability cases with default and tighter tolerances. `max_step` is an upper bound on RK45's adaptive internal steps; it is not a fixed step size. Larger bounds can have no effect when the adaptive controller already chooses smaller steps.

Run the structured orbital-parameter sweep without replacing those baseline artifacts:

```powershell
python experiments/run_j2_validation.py --sweep
```

This evaluates 16 selected inclination, eccentricity, and semimajor-axis cases, plus 75 convergence runs across 5 representative 15-day cases. Relative tolerance, absolute tolerance, and maximum step are varied separately against tighter DOP853 references. The new `parameter_sweep_results.json`, summary and convergence CSVs, two interactive HTML plots, and a Markdown report are written to `experiments/results/`. Perigees must remain at least 200 km above the model reference radius. Exact equatorial and circular cases retain unavailable classical angles as null/blank; the equatorial prograde case also uses the nonsingular longitude of periapsis. Near-zero theoretical rates are assessed by absolute error.

## Mission intelligence demonstration

Generate an isolated local workflow covering four matched orbital cases, telemetry validation and storage, mission analytics, and synthetic anomaly inference:

```powershell
python experiments/v1_demo/run_demo.py --output experiments/v1_demo/results --seed 20261205
```

The command refuses to overwrite a nonempty output directory. See `experiments/v1_demo/README.md`; the run writes a manifest and generated walkthrough. The Streamlit dashboard can browse the demo outputs by setting `SATELLITE_MISSION_ANALYTICS_ROOT` and `SATELLITE_ANOMALY_RESULTS_ROOT` before launching it.

## Dashboard diagnostics and comparison

The orbit workspace reports sampled osculating elements and trajectories; it does not smooth them into secular trends. Energy uses the selected static gravity potential; with drag enabled it is a physical dissipation diagnostic, not an integrator error estimate. For J2 the axial angular momentum is the relevant conserved component, while the full angular momentum vector can vary. Matched comparisons use the same requested time grid and initial state. Relative differences in nearly singular classical angles should be interpreted cautiously. JSON and CSV exports carry the submitted configuration and units.

## Known limits

The parameter sweep is a structured representative sample, not a full Cartesian grid or proof of accuracy for every orbit. It uses first-order secular theory, one fixed J2 coefficient/reference radius, and a test-only independently implemented J2 force with SciPy DOP853 as its tight numerical comparison. It does not validate other geopotential conventions, Earth orientation effects, or flight-grade accuracy. The dashboard does not provide ground tracks, and browser rendering/visual appearance requires manual verification on a machine where a browser can reach the local Streamlit service.

## Independent validation and uncertainty study

Run the independent analytical, J2 secular, numerical-method, atmosphere-context, and illustrative uncertainty experiments with:

```powershell
python experiments/independent_validation/run_independent_validation.py
```

The detailed report is `experiments/independent_validation/INDEPENDENT_VALIDATION_REPORT.md`; JSON metadata/results, CSV time histories and summaries, PNG figures, and interactive HTML comparison plots are in `experiments/independent_validation/results/`. `--reuse-results` regenerates plots and the report from saved results without repeating integrations. The test suite includes Cartesian/Kepler element conversion, independent J2 acceleration, secular-rate limits, method validation, and statistical utility checks.

The two-body reference solves Kepler's equation independently of production propagation across four cases for eight periods. J2 secular rates are compared to unwrapped osculating-angle regressions. RK45, DOP853, and Radau comparisons use an independently coded force derivative, but still share SciPy and numerical libraries; no Orekit run was possible in the active environment because Orekit, Java, and Orekit data were not configured. Published NRLMSISE residual statistics are supplied as external context, not as a matched-condition validation of this run. Monte Carlo inputs are illustrative independent-uniform ranges, not calibrated probability distributions or confidence intervals. The Streamlit app does not launch these long-running studies automatically; use the explicit command above.

## Orekit external propagation benchmark

The separately configured benchmark compares the production RK45 propagator with Orekit for three two-body cases and three J2 cases (moderate inclination, near-polar, and retrograde). It also compares the Orekit J2-only acceleration directly against the simulator's J2 correction at the initial states. The run used Orekit Java 13.1.9, `orekit-jpype` 13.1.9.1, Java 25.0.5.1, Python 3.14.6, and SciPy 1.18.1. The setup is isolated from the project's `.venv`.

The selected-case position disagreement was 0.000258–0.000421 km for two-body and 0.00963–0.01433 km for J2. Tightening RK45 `rtol` from 1e-6 to 1e-12 reduced the moderate-inclination J2 case's RMS position disagreement from 0.164 km to 5.53e-6 km. The runner also sweeps component absolute tolerances and maximum steps. See [the detailed report](experiments/orekit_benchmark/OREKIT_BENCHMARK_REPORT.md) for all state/element metrics, invariant drift, force checks, convergence results, frame assumptions, and limitations.

With the existing project dependencies available, create a separate Orekit environment and run the benchmark:

```powershell
python -m venv "$env:TEMP\satellite-project-orekit-benchmark"
& "$env:TEMP\satellite-project-orekit-benchmark\Scripts\python.exe" -m pip install -r experiments/orekit_benchmark/requirements-orekit.txt
python experiments/orekit_benchmark/run_orekit_benchmark.py --orekit-python "$env:TEMP\satellite-project-orekit-benchmark\Scripts\python.exe"
```

The setup needs network access to install pinned Python packages, but the gravity-only benchmark itself requires no Orekit data bundle or runtime network access. Raw Orekit states, CSV summaries/time histories, JSON metadata/configuration, direct J2-force checks, and PNG plots are under `experiments/orekit_benchmark/results/`. The runner refuses to replace nonempty outputs unless `--overwrite` is passed.

The comparison uses an identity pseudo-inertial frame with a fixed z symmetry axis, the project's μ, J2, and 6371 km radius, and no drag. It is a selected numerical cross-check, not a flight-accuracy claim. It does not validate Earth orientation, atmospheric forces, or a terrestrial frame transformation. Future atmosphere validation must match epoch, geodetic inputs, F10.7/F10.7a, Ap history, total mass-density units, and atmosphere-relative velocity assumptions; no empirical atmosphere validation was performed here.

The five new benchmark utility tests passed, and the complete test suite passed (**250 passed in 326.48 s**). Compilation checks passed. `git diff --check` passed; Git emitted only the existing README line-ending normalization notices.

## Local telemetry engineering and mission analytics

The `telemetry/` package adds a deterministic local pipeline around the existing simulator. It derives a versioned telemetry schema from Cartesian states, validates provenance/time/numerical fields, writes Parquet, registers completed-run metadata in DuckDB, and uses SQL to summarize altitude, drag, force model, solver settings, and density relationships. A separate data dictionary records units, the ECI frame convention, the 6371 km altitude reference, and nullable orbital-angle behavior. Classical RAAN is null for equatorial geometry; periapsis argument is null for circular/equatorial geometry; non-elliptic mean anomaly is null. Energy is computed with the selected static gravity potential: point-mass for two-body, point-mass plus J2 potential for J2. Drag runs are non-conservative.

Run the four-case reproducible demonstration (two-body, J2, two-body + exponential drag, J2 + exponential drag):

```powershell
python -m pip install -r requirements.txt
python experiments/mission_analytics/run_demo.py
python -m telemetry.cli analytics --output experiments/mission_analytics/results
streamlit run app.py
```

The default demonstration uses one 300 km-class orbit for four hours, RK45 (`rtol=1e-9`, `atol=1e-12`, max step 120 s), and in drag cases the existing exponential atmosphere with 100 kg, 2 m², and Cd 2.2. Machine-readable telemetry, manifests, validation, reports, CSV/JSON summaries, DuckDB, and PNG/HTML plots are in `experiments/mission_analytics/results/`; details are in [the telemetry pipeline report](experiments/mission_analytics/TELEMETRY_PIPELINE_REPORT.md). These runs show a matched endpoint semimajor-axis difference of −0.641 km for two-body drag against two-body-only and −0.697 km for J2+drag against J2-only. They are short illustrative comparisons, not lifetime forecasts. Osculating altitude and J2 semimajor axis shift with orbital phase, so endpoint altitude is not called a decay rate.

Select **Mission Analytics** from the Streamlit sidebar to browse completed runs, configuration metadata, validation results, SQL summaries, telemetry plots, and recorded failures. The main simulator remains available as **Orbit Simulator**.

An optional TaskFlow DAG is in `orchestration/dags/mission_analytics.py`; local setup notes are in `orchestration/README.md`. Airflow is not a project runtime dependency. Airflow was not executed on the Windows host because Docker's Linux engine was unavailable and WSL2 could not be accessed. The standalone pipeline works without Airflow. DuckDB and PyArrow are listed in `requirements.txt`; DuckDB stores metadata and queries Parquet locally. No AWS, Stanford, or paid services are used.

The new telemetry tests cover schema and singular cases, corrupted input rejection, Parquet round-tripping, real DuckDB queries, idempotent reruns, and failure visibility. See the report for exact results and scientific limitations.

## Synthetic telemetry anomaly detection

The `anomaly_detection/` package builds versioned synthetic observation datasets from existing mission-analytics simulation runs, injects labeled sensor/data-quality faults in a separate layer, extracts causal features, trains interpretable baselines and local scikit-learn models, and reports held-out results. It does not modify orbital dynamics and does not use real spacecraft telemetry.

Reproduce the fixed-seed experiment locally:

```powershell
python -m pip install -r requirements.txt
python -m anomaly_detection.cli run --seed 20261205
python experiments/anomaly_detection/run_seed_replicates.py
python -m pytest tests/test_anomaly_detection.py -q
streamlit run app.py
```

The schema-v1 dataset keeps physical reference states, observed telemetry, point/channel labels, event-level labels, and run-level split membership distinct. Train, validation, and test each contain four complete simulation runs; all fault variants stay with their source run. Training fits preprocessing and models, validation selects thresholds, and the held-out test is used only for final evaluation. Eight synthetic fault families are included. Noise scales are illustrative assumptions, not satellite sensor specifications.

The experiment writes Parquet observations/features/predictions, event and metric CSVs, JSON provenance and metrics, trusted local model artifacts, plots, and a Markdown report under `experiments/anomaly_detection/results/`. The optional repeatability runner evaluates two additional fixed seeds on the same physical simulation runs and reports stochastic variability separately. The report presents false alarms, event-level misses and delays, family/noise-level breakdowns, and the limitations of the small synthetic scenario set. Streamlit's **Mission Health / Anomaly Detection** view reads those completed artifacts; it labels the data as synthetic. See [the technical report](experiments/anomaly_detection/results/ANOMALY_DETECTION_REPORT.md) and [the experiment README](experiments/anomaly_detection/README.md).

## Scientific generalization and atmosphere validation study

The reproducible 50-scenario extension, protocol definitions, outputs, and report are under `experiments/validation_generalization/`. Run `python experiments/validation_generalization/run_generalization_study.py` for grouped ML studies and `python experiments/validation_generalization/run_atmospheric_benchmark.py` for matched-coordinate atmosphere and common-window decay analyses. The atmospheric runner reuses previously generated, matched trajectories and does not overwrite those earlier experiment artifacts.

The ML dataset contains 50 distinct physical configurations, 50,960 observation rows, and 1,250 labeled events across eight synthetic fault families, both mild/strong severities, and controlled duration variants. It covers 220–600 km perigee-altitude parameters, 10–150° inclination, e=0.001–0.03 (with an additional e=0.01 case), two-body/J₂, drag on/off, phases, duration, cadence, and drag-property variation. The four held-out protocols use whole-run grouping: random run holdout (30/10/10 train/validation/test), unseen inclination (21/8/21), unseen eccentricity (18/7/25), and train without drag/test with drag (19/5/26). Every variant of each physical run remains in one partition.

The full-feature Random Forest test event recall was 0.936 on the run-held-out protocol, 0.901 on unseen inclination, 0.931 on unseen eccentricity, and 0.909 on unseen drag; corresponding F1 scores were 0.815, 0.865, 0.754, and 0.824. Eccentricity shift caused major false-alarm increases for the statistical baselines (robust-z FPR 0.902; temporal consistency 0.501), while the Random Forest FPR was 0.054. On run holdout, raw-channel RF F1/event recall were 0.370/0.268 versus 0.815/0.936 with causal temporal/consistency features. These are synthetic-generator results, not operational spacecraft performance.

Atmospheric comparisons align the WGS84 point before evaluating the spherical exponential profile. Across 33 altitude/latitude points at one fixed epoch and hypothetical environmental indices, NRLMSISE-00/exponential density ratios ranged 0.748–8.825; mean absolute relative model disagreement was 42.40%. This is model-to-model disagreement, not empirical model error. The public TU Delft density portal identifies CC BY 4.0 observations, but local DNS resolution failed during retrieval, so no independent density records were used. The report documents this open validation gap and the matched numerical decay sensitivity without making an orbital-lifetime claim.

See [the scientific validation report](experiments/validation_generalization/results/SCIENTIFIC_VALIDATION_REPORT.md), [protocol metrics](experiments/validation_generalization/results/protocol_detector_metrics.csv), and [atmospheric results](experiments/validation_generalization/results/atmosphere/).
