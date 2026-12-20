# Scientific validation and generalization

Run from the simulator project root:

```powershell
python experiments/validation_generalization/run_generalization_study.py
python experiments/validation_generalization/run_atmospheric_benchmark.py
python -m pytest tests/test_validation_generalization.py -q
```

The first command creates 50 deterministic unique physical orbit configurations and synthetic observation/fault datasets, runs four complete-run generalization protocols, and saves metrics/models/plots. The second compares exponential and NRLMSISE-00 at aligned coordinates and analyzes existing matched atmosphere-propagation histories. Output is under `results/`. All sensor and fault magnitudes are illustrative assumptions; no operational spacecraft telemetry is used.

The TU Delft observation portal is documented in the report. External measurements were not downloaded in this environment because local DNS could not resolve the portal. Do not interpret model-to-model differences as density error against nature.
