# Satellite Mission Intelligence Platform — Technical Portfolio Summary

## Engineering problem

This project joins an Earth-centered orbital simulator with reproducible mission telemetry and anomaly-analysis workflows. The central engineering challenge is maintaining clear boundaries between physical state propagation, measurement-like telemetry, data validation, analytics, and synthetic fault labels so that downstream results remain traceable and scientifically interpretable.

## Architecture and implementation

The Python simulation layer propagates Cartesian states in km, km/s, and seconds with SciPy `solve_ivp`. Two-body gravity is the default; first-order J₂ and optional atmospheric drag are selectable. Density is supplied through an exponential profile or a PyMSIS NRLMSISE-00 adapter. Diagnostics and Plotly/Matplotlib figure construction are separated into reusable analysis and visualization modules. Classical orbital elements remain explicitly undefined at singular geometries.

The local telemetry package validates time series and provenance, writes Parquet, registers completed runs in DuckDB, and computes SQL summaries. The anomaly package creates synthetic observation faults, keeps physical reference data and labels outside detector features, performs causal feature extraction, and evaluates statistical thresholds, Isolation Forest, and Random Forest using whole-run partitions. Streamlit provides an orbit workspace and analytics/mission-health views over generated artifacts.

## Methods and evidence

- Two-body propagation was compared with an independently implemented Kepler-equation reference across four cases and eight periods. Reported maximum position disagreement ranged from 0.000311 to 0.002125 km at the recorded settings.
- A selected 20-day J₂ case had RAAN and apsidal regression errors of 0.0788% and 0.0567% against first-order secular theory. J₂ energy and axial-angular-momentum drift were measured at 2.49e-11 and 7.35e-12 in that study.
- A configured Orekit benchmark compared matched two-body and J₂ cases. At production settings, selected position disagreement was 0.000258–0.000421 km for two-body and 0.00963–0.01433 km for J₂. The report documents frames, constants, force checks, and convergence limits.
- A 50-configuration synthetic telemetry study generated 50,960 rows and 1,250 event instances. In the run-held-out protocol the Random Forest reached F1 0.815, point false-positive rate 0.028, and event recall 0.936; spike-event recall was 0.50. Unseen eccentricity caused sharp false-alarm increases for simple baselines.
- The exponential and PyMSIS atmosphere profiles differed by 42.40% mean absolute relative disagreement at 33 controlled matched locations. No matched independent density observations were obtained, so this is a model comparison, not measured atmospheric error.

These values apply to the documented configurations. They are not universal error bounds, flight validation, or real spacecraft anomaly-performance estimates.

## Technologies and reproducibility

The repository uses Python, NumPy, SciPy, Streamlit, Plotly, Matplotlib, PyArrow/Parquet, DuckDB, PyMSIS, and scikit-learn. Orekit is isolated in its own optional environment. The local workflow requires no cloud account, paid API, or external telemetry. Experiment runners save configurations, metadata, tables, reports, and plots. Synthetic-data and Monte Carlo ranges are identified as illustrative when they are not empirically calibrated.

From the simulator root, install `requirements.txt`, run `python -m pytest -q`, and launch the dashboard using `python -m streamlit run app.py`. The self-contained demonstration command and generated-file layout are documented in `experiments/v1_demo/README.md`.

## Technical challenges

Key design concerns include keeping unit conversions explicit at the SI drag boundary, using the appropriate conserved quantities for central and axisymmetric gravity, handling undefined classical angles, separating osculating variation from secular behavior, preventing scenario leakage in ML splits, and preserving failed-run status instead of making incomplete output appear successful.

## Limitations and next research

The J₂ model is not a full gravity field. The exponential atmosphere is simplified, while NRLMSISE-00 accuracy depends on environmental inputs and Earth-orientation assumptions. No matched observed density benchmark or operational spacecraft telemetry was available. The ML benchmark is entirely synthetic and its generalization is limited to tested scenario families. Optional Airflow orchestration was not executed. Streamlit browser rendering remains unverified in this restricted environment.

The next useful research step is matched atmospheric density validation against a documented observation product with aligned epochs, coordinates, space-weather inputs, and uncertainty, followed by a controlled drag propagation comparison. Before a public v1.0 release, a human reviewer should also run the dashboard interactively in a normal local browser environment.
