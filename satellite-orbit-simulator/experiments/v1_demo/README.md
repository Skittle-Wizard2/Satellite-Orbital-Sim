# Reproducible v1 demonstration

Run commands from the `satellite-orbit-simulator/` project directory. Install the integrated dependencies once with `python -m pip install -r requirements.txt`, then execute:

```powershell
python experiments/v1_demo/run_demo.py --output experiments/v1_demo/results --seed 20261205
```

The runner refuses to overwrite a nonempty output directory. Choose a fresh `--output` path for each execution. It runs four matched four-hour cases (two-body, J₂, two-body with exponential drag, and J₂ with exponential drag), validates and stores their telemetry, produces analytics outputs, then executes the existing local synthetic anomaly workflow on complete simulation runs.

Generated outputs include `demo_manifest.json`, a Markdown walkthrough, matched-run summaries and plots, Parquet telemetry, a local DuckDB catalog, the synthetic anomaly dataset, model metrics, predictions, and the anomaly report. The manifest uses project-relative artifact paths. The exact scenario counts and metrics are recorded by the executed run; no values are prewritten into this guide.

To view the just-generated datasets in Streamlit:

```powershell
$env:SATELLITE_MISSION_ANALYTICS_ROOT = "experiments/v1_demo/results/mission_analytics"
$env:SATELLITE_ANOMALY_RESULTS_ROOT = "experiments/v1_demo/results/anomaly_detection"
python -m streamlit run app.py
```

The environment variables are optional and affect only result discovery. The dashboard still has to be inspected interactively on a machine where the browser and Streamlit server can communicate. Synthetic events are observation faults; they do not alter physical propagation truth and do not represent verified spacecraft failure modes.

This demonstration does not overwrite the established experiment results under `experiments/mission_analytics/results/` or `experiments/anomaly_detection/results/`.
