# Satellite Orbit Simulator

How much of a change in a satellite trajectory comes from the force model, and how much comes from numerical error? This Python project holds the initial state and timestamps fixed, varies gravity or drag, and checks the result against analytical solutions and conservation laws.

![Orbit explorer showing a propagated orbit, playback controls and state metrics](docs/orbit.png)

**294 tests passed** on Windows with Python 3.12.16. [Inspect the test log](docs/pytest.txt).

## Reproduce the main result

For a 7,000 km semimajor axis, eccentricity 0.02 and inclination 51.6°, tightening DOP853 relative tolerance from 10⁻⁸ to 10⁻¹¹ reduced peak sampled position disagreement with Kepler propagation from **0.640 m to 1.05 mm** over five periods. In a separate 30-period J₂ run the fitted node rate was **−4.46054°/day**, compared with **−4.46262°/day** from first-order theory. These are model checks. The [validation report](VALIDATION.md) gives initial angles, sampling, errors, limitations and test evidence.

From the repository root, with Python 3.12 in an activated virtual environment, run

~~~sh
python -m pip install -r satellite-orbit-simulator/requirements-dev.txt
python -m streamlit run satellite-orbit-simulator/app.py
~~~

The first orbit loads automatically. Open **Perturbations**, select **Two-body vs J2**, and click **Generate Orbit**. Inspect **Comparison and export** to see the separation history. Signed differences use the alternative run minus the reference. The Timeline slider selects an exact output sample for the metrics. Play animates a separate preview of up to 240 frames. The initial period uses osculating elements.

## Equations and conventions

The six-state vector uses geocentric inertial coordinates in km and km/s. The z axis follows the fixed symmetry axis. The simulator uses $\mu=398600.4418$ km³/s², $R=6371$ km and $J_2=0.00108262668$. This spherical reference radius matters when comparing published gravity models.

$$
\ddot{\mathbf r}=-\frac{\mu\mathbf r}{r^3}
+\frac{3 J_2\mu R^2}{2r^5}
\begin{bmatrix}x(5q-1)\\y(5q-1)\\z(5q-3)\end{bmatrix}
+\mathbf a_D,\qquad q=z^2/r^2
$$

The second and third terms are optional. With $\mathbf u=\mathbf v-\boldsymbol\omega_E\times\mathbf r$, the code evaluates $\mathbf a_D=-\rho C_D A\|\mathbf u\|\mathbf u/(2m)$ in SI and converts acceleration back to km/s². The exponential profile is limited to 100–1,000 km. The alternative NRLMSISE-00 model takes explicit UTC and space-weather inputs.

$$
T=2\pi\sqrt{a^3/\mu},\quad v^2=\mu(2/r-1/a),\quad
\dot\Omega\simeq-\frac32 J_2\sqrt{\mu/a^3}\left(\frac{R}{a(1-e^2)}\right)^2\cos i
$$

Two-body motion conserves $\epsilon=v^2/2-\mu/r$ and $\mathbf h=\mathbf r\times\mathbf v$. For J₂, add $\mu J_2R^2(3q-1)/(2r^3)$ to the energy and check $h_z$. With drag, compare energy change with integrated inertial power. The adaptive solver uses independent internal steps and samples a uniform output grid including the final time.

## Streamlit Community Cloud

Select the branch containing this release, Python 3.12 and entrypoint **satellite-orbit-simulator/app.py**. Runtime requirements sit beside the entrypoint. The root Streamlit theme loads when launching from the repository root. The orbit explorer works immediately. This source branch excludes generated datasets. To populate both optional analytics views locally, follow the end-to-end demonstration below. Keep generated experiments local and export desired results before restarting a cloud session. See [Streamlit dependency discovery](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies).

## What it demonstrates

- Earth-centered Cartesian two-body propagation with optional J₂ and atmospheric drag.
- An exponential density approximation and a PyMSIS-backed NRLMSISE-00 interface with explicit environmental inputs.
- Analytical Kepler reference comparisons, J₂ force and secular-rate checks, numerical convergence, and a selected external Orekit propagation comparison.
- A local simulation-to-telemetry workflow with schema checks, Parquet records, DuckDB run/experiment catalogs, and SQL analytics.
- Reproducible synthetic measurement-fault generation and grouped evaluation of statistical baselines, Isolation Forest, and Random Forest.
- Streamlit views for orbital configuration, stored mission analytics, and synthetic mission-health analysis.

## Architecture

```mermaid
flowchart LR
    A[Orbit / scenario configuration] --> B[Cartesian propagator<br/>two-body, J2, optional drag]
    B --> C[Telemetry feature and schema layer]
    C --> D[Validation and provenance]
    D --> E[Parquet run records]
    E --> F[DuckDB analytics catalog]
    E --> G[Synthetic observation and fault layer]
    G --> H[Grouped model evaluation]
    F --> I[Streamlit mission analytics]
    H --> J[Streamlit mission health]
    B --> K[Analytical and Orekit reference studies]
```

Physics remains in `satellite-orbit-simulator/simulation/`; telemetry, anomaly detection, orchestration, and reproducible studies are separate packages. The optional Airflow DAG calls the same local telemetry pipeline and is not required to run the application.

## Earlier December studies

The following values come from earlier local experiments. Generated tables and plots remain local. The release check above is a separate run.

- Independent Kepler comparisons covered four orbital cases over eight periods. Maximum position disagreement ranged from **0.000311 km** to **0.002125 km** at the tested RK45 tolerances.
- In one 20-day J₂ case, measured RAAN and apsidal rates differed from first-order secular predictions by **0.0788%** and **0.0567%**, respectively. The theory predicts averaged rates; osculating elements retain periodic variation.
- The selected Orekit comparison reported two-body position disagreement of **0.000258–0.000421 km** and J₂ disagreement of **0.00963–0.01433 km** at production settings. Results depend on the matched pseudo-inertial frame and solver configurations.
- Across 50 independent synthetic orbital scenarios, the run-held-out Random Forest result was **0.815 F1**, **2.8% test false-positive rate**, and **0.936 event recall**. It detected only half of the injected measurement-spike events. Under unseen eccentricity, statistical baseline false-positive rates rose sharply.
- NRLMSISE-00 and the exponential atmosphere differed by a mean absolute relative **42.40%** at 33 matched location points in one controlled model-to-model comparison. No independent density observations were obtained, so this is disagreement, not empirical error.

Each value is scoped to its stated experiment, not a universal accuracy guarantee. Detailed assumptions, convergence evidence, and output tables are linked below.

## Quick start (Windows PowerShell)

The release check used **Python 3.12.16**. Earlier experiments used Python 3.14.6. The requirements use bounded version ranges; other Python/package combinations have not been tested as a matrix.

```powershell
cd satellite-orbit-simulator
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run a quick two-body simulation from Python:

```powershell
@'
import numpy as np
from simulation.integrator import propagate_orbit

state = np.array([7000.0, 0.0, 0.0, 0.0, 7.54605329, 0.0])
times, states = propagate_orbit(state, duration=5400.0, time_step=60.0)
print(f"{len(times)} samples; final radius={np.linalg.norm(states[-1, :3]):.3f} km")
'@ | .\.venv\Scripts\python.exe -
```

Start the dashboard from the simulator project directory:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The core quick start does not need Orekit, Airflow, AWS, or a paid service. `pymsis`, DuckDB, PyArrow, and scikit-learn are installed by the main requirements because the integrated app and experiment workflows expose those capabilities.

## End-to-end demonstration

From the simulator project directory, generate a new isolated output package:

```powershell
.\.venv\Scripts\python.exe experiments/v1_demo/run_demo.py --output experiments/v1_demo/results --seed 20261205
```

The runner refuses to overwrite a nonempty output directory. It executes four matched orbital/force-model cases, schema-validates and stores telemetry, creates analytics/figures, then runs the existing synthetic anomaly pipeline on grouped simulation runs. Outputs include a portable manifest and generated walkthrough at `experiments/v1_demo/results/DEMO_WALKTHROUGH.md`. See the [demo guide](satellite-orbit-simulator/experiments/v1_demo/README.md). To open the dashboard using these results:

```powershell
$env:SATELLITE_MISSION_ANALYTICS_ROOT = "experiments/v1_demo/results/mission_analytics"
$env:SATELLITE_ANOMALY_RESULTS_ROOT = "experiments/v1_demo/results/anomaly_detection"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The environment variables are optional; without them the dashboard reads the established experiment result directories.

## Reproduce selected studies

Run commands from `satellite-orbit-simulator/`:

```powershell
# Fast focused validation
.\.venv\Scripts\python.exe -m pytest tests/test_physics.py tests/test_kepler_reference.py -q

# Mission telemetry demonstration (uses its documented output directory)
.\.venv\Scripts\python.exe experiments/mission_analytics/run_demo.py --output experiments/mission_analytics/results

# 50-scenario generalization and grouped anomaly experiments
.\.venv\Scripts\python.exe experiments/validation_generalization/run_generalization_study.py

# Matched atmosphere-model and common-window decay sensitivity
.\.venv\Scripts\python.exe experiments/validation_generalization/run_atmospheric_benchmark.py

# Analytical, J2, integration-method and uncertainty studies
.\.venv\Scripts\python.exe experiments/independent_validation/run_independent_validation.py
```

Some study commands write into established experiment artifact folders; inspect their local README/report first and back up or choose a fresh output path where supported. The 50-scenario study and longer atmospheric simulations take substantially longer than the quick-start demo.

## Project map

```text
satellite-orbit-simulator/
  simulation/                 Orbital physics, atmosphere, propagation, spacecraft
  telemetry/                  Versioned records, validation, Parquet and DuckDB
  anomaly_detection/          Synthetic faults, causal features, detectors, evaluation
  experiments/                Runners, configurations, results, figures, reports
  tests/                      Physics, integration, data, model and experiment tests
  orchestration/              Optional Airflow DAG and platform notes
```

## Validation and research reports

- [Independent analytical and numerical validation](satellite-orbit-simulator/experiments/independent_validation/INDEPENDENT_VALIDATION_REPORT.md)
- [Orekit external propagation benchmark](satellite-orbit-simulator/experiments/orekit_benchmark/OREKIT_BENCHMARK_REPORT.md)
- [Atmospheric model and decay study](satellite-orbit-simulator/experiments/atmospheric_validation/ATMOSPHERIC_MODEL_VALIDATION_REPORT.md)
- [Telemetry pipeline report](satellite-orbit-simulator/experiments/mission_analytics/TELEMETRY_PIPELINE_REPORT.md)
- [Technical portfolio summary](satellite-orbit-simulator/TECHNICAL_PORTFOLIO_SUMMARY.md)
- [Release readiness report](satellite-orbit-simulator/V1_RELEASE_READINESS_REPORT.md)
- [Chronological research log](RESEARCH_LOG.md)

## Testing

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m compileall -q simulation telemetry anomaly_detection experiments tests app.py
git diff --check
```

Orekit requires a separate environment; see [the benchmark report](satellite-orbit-simulator/experiments/orekit_benchmark/OREKIT_BENCHMARK_REPORT.md) and its pinned requirements. Optional Airflow execution requires Linux or WSL2; see [orchestration notes](satellite-orbit-simulator/orchestration/README.md).

## Scientific scope and limitations

- Gravity uses a fixed-axis first-order J₂ model; the simulator is not a comprehensive geopotential or operational orbit-determination system.
- Exponential density is illustrative. NRLMSISE-00 needs matched time/location/space-weather inputs and simplified Earth orientation is used in the ECI-to-ECEF transform.
- Atmospheric model-to-model differences were measured, but independent matched density observations were unavailable.
- Telemetry noise and faults are synthetic and use illustrative assumptions. No operational spacecraft anomaly dataset was tested.
- Published validation covers selected configurations, numerical references, and finite run durations; it does not establish performance outside those conditions.
- Airflow is optional and its DAG was not executed in the Windows environment.

## Next studies

1. Compare density with matched accelerometer-derived observations and document time, latitude, altitude and solar activity.
2. Repeat the external propagation comparison with common Earth orientation, gravity radius and integrator settings.
3. Quantify uncertainty in drag coefficient and area-to-mass ratio before interpreting decay predictions.

## Dependencies and safety

`requirements.txt` provides bounded integrated runtime dependencies. `requirements-dev.txt` adds pytest. Orekit is isolated in `experiments/orekit_benchmark/requirements-orekit.txt`. Airflow has separate setup guidance and should use its official constraints in a supported Linux/WSL environment. Model artifacts use joblib/pickle and must only be loaded from trusted local experiment outputs. Do not add credentials, private configuration, or real telemetry to public artifacts.

## References

- NASA Community Coordinated Modeling Center, [NRLMSIS-00 model documentation](https://ccmc.gsfc.nasa.gov/models/NRLMSIS~00/).
- Picone et al. (2002), [NRLMSISE-00 empirical model](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2002JA009430).
- [Orekit documentation](https://www.orekit.org/).
- [scikit-learn Isolation Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html) and [Random Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html).
