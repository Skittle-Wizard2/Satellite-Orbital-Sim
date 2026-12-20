# Anomaly detection experiment

Run from the simulator project root:

```powershell
python -m pip install -r requirements.txt
python -m anomaly_detection.cli run --seed 20261205
```

The runner reuses local mission-analytics simulation runs, generates clean and single-fault synthetic variants, creates run-grouped train/validation/test partitions, trains baseline and scikit-learn detectors, and writes reproducible data, metadata, metrics, models, plots, and a report under `results/`. Fixed seed plus recorded software versions and configuration reproduce a run. The seeded dataset splits are fixed scenario groups; changing the seed changes the observation noise and fault details, not the split principle.

All observations and faults are synthetic. The noise and fault magnitudes are illustrative assumptions. Joblib model files are executable pickle-based artifacts; do not load files from untrusted sources.
