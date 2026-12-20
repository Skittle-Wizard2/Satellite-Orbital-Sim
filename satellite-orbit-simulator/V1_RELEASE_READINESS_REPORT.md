# v1.0 Release Readiness Report

**Review status: ready for informed human review; not yet cleared for an unconditional public release.** This report records checks executed in the current Windows workspace and distinguishes them from checks blocked by the runtime environment.

## Baseline and repository preservation

The stated prior baseline of 280 passing tests was verified at the start of this milestone: `python -m pytest -q` completed with **280 passed**. Existing uncommitted physics, validation, telemetry, anomaly, experiment, and documentation work was preserved. No commits, pushes, resets, or public release actions were performed. The project `.gitignore` was extended for local secrets, temporary files, logs, and DuckDB WAL files; existing research datasets were not deleted or untracked.

## Verified capabilities

- The simulation layer retains two-body as its default and supports J₂, optional drag, supported integration methods/tolerances, and density models.
- Reusable configuration validation, time-series diagnostics, comparative-state metrics, JSON/CSV export, and visualization functions are now separated from Streamlit rendering in `simulation/configuration.py`, `simulation/analysis.py`, and `simulation/visualization.py`.
- The orbit UI forwards selected gravity, drag, atmosphere, solver, tolerance, and output settings into the propagation API. Comparisons use matched initial conditions and timestamps. The app retains submitted results in session state and offers JSON/CSV downloads.
- A new isolated end-to-end demo runner writes to a caller-selected directory and refuses to replace nonempty output. It exercises four mission configurations and the established synthetic anomaly workflow without overwriting the established experiment result trees.
- The final focused analysis, telemetry, and anomaly path-compatibility selection completed: **32 passed**. The original full baseline was 280 passing tests.

## Scientific evidence carried forward

Existing reports contain selected Kepler-reference, J₂ secular, Orekit, telemetry, generalization, and atmosphere model-comparison results. Examples include 0.000311–0.002125 km maximum position disagreement in four eight-period Kepler cases; 0.0788% and 0.0567% secular-rate errors in one 20-day J₂ case; and selected Orekit position disagreements of 0.000258–0.000421 km for two-body and 0.00963–0.01433 km for J₂ at production settings. The 50-scenario anomaly study reported Random Forest F1 0.815 and 0.028 point FPR for its run-held-out protocol, with only 0.50 spike event recall. The 42.40% atmosphere figure is model-to-model disagreement at controlled conditions, not empirical density error.

## Runtime and UI verification

The app and new modules passed compilation checks, and UI-to-compute boundaries were exercised through deterministic pure functions and simulation analysis tests. Attempted Streamlit `AppTest` execution hung even for a minimal title-only app under Python 3.14.6/Streamlit 1.67; the local Streamlit health URL was also unreachable because loopback sockets are prohibited in this environment. The launched server process was stopped. Therefore no browser interaction, Plotly browser rendering, animation behavior, visual layout, or responsive laptop rendering is claimed as verified. Manual interactive checks remain required on a host permitting local browser-to-server communication.

## Portability and dependency notes

The main project dependencies are bounded in `requirements.txt`; development testing is isolated in `requirements-dev.txt`. Orekit remains an optional separate environment. Airflow remains optional and requires Linux/WSL2/container support; its DAG was not run. The active environment used for verification is the existing sibling `..\.venv` (Python 3.14.6). The public quick start creates a fresh `.venv` inside the simulator project directory. Generated text artifacts and DuckDB catalog path columns were normalized to project-relative paths. A post-normalization scan found no developer-machine absolute paths.

## Remaining checks and release blockers

1. Manually exercise all Streamlit workspaces in a normal browser environment, including configuration changes, repeated runs, exports, and stored artifact browsing.
2. Confirm installation from a clean environment. Python 3.14.6 is the execution version; a fresh dependency install was not run in this milestone.
3. Review the optional Airflow instructions on a supported Linux/WSL environment if presenting that capability as runnable.
4. Complete a final human review of the complete repository diff, including historical uncommitted work preserved from earlier milestones.

## Reproduction commands

Run from `satellite-orbit-simulator/`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe experiments/v1_demo/run_demo.py --output experiments/v1_demo/results --seed 20261205
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m compileall -q simulation telemetry anomaly_detection experiments tests app.py
git diff --check
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The demo refuses to overwrite a nonempty output directory. Set `SATELLITE_MISSION_ANALYTICS_ROOT` and `SATELLITE_ANOMALY_RESULTS_ROOT` to its generated subdirectories before starting Streamlit if you want the dashboard to browse that demo.

## Release recommendation

The isolated v1 demonstration completed with 4 matched mission runs and the established synthetic anomaly workflow generated 12 runs, 17,748 observations, and 96 synthetic event instances. Its outputs are under `experiments/v1_demo/results/`. The repository has substantial reproducible research and automated coverage, and the v1 demonstration now provides one isolated local entry point. Treat the release as **conditionally ready for human review**, not yet fully release-ready: complete the final checks and conduct manual browser verification before publishing. Public-facing material must retain the stated limitations: no flight qualification, no real-spacecraft anomaly test, no matched empirical atmospheric-density validation, and no claim that model agreement establishes physical truth.

## Final verification addendum (2026-12-08)

The current full-suite baseline was rerun before QA changes: **288 passed in 371.55 s**. No project source or test files were changed during this verification pass.

### Runtime checks actually completed

- Direct in-process orbit-backend check: two-body and J₂ runs used the same 31 output epochs over 900 s with DOP853; states were finite. The comparison returned a maximum separation of **4.6384 km**. Diagnostics, the 13 history-figure builders, and JSON/CSV serialization returned data. The invalid eccentricity check was rejected. This is a backend smoke check, not browser verification.
- Existing Mission Analytics artifacts loaded: **16 completed runs**, **16 analytics summary rows**, and **121 Parquet telemetry records** for a selected run.
- Existing Mission Health artifacts loaded: predictions Parquet has **5,796 held-out records**, with **96 event-level labels** in the event table. The saved Isolation Forest and Random Forest trusted pipelines loaded. The full anomaly dataset has **17,748 observations**. These are saved synthetic experiment outputs; their presence does not constitute new model evaluation.
- The v1 demonstration runner completed in a new temporary output directory using seed `20261208`: **4 mission cases, 12 anomaly simulations, 17,748 anomaly observations, and 96 anomaly events**. The established `experiments/v1_demo/results/` artifacts were not overwritten.
- `pip check` reported no broken requirements in the existing environment. `compileall` and `git diff --check` succeeded.

### Browser and clean-install blockers

No browser interaction occurred in this environment. Streamlit AppTest is not repeated in this pass because it hung previously even on a minimal app; the prior local server startup could not be reached because loopback access is prohibited. The three workspace data paths and supporting simulation/export functions were exercised in process, but widget interaction, actual Plotly rendering, visual layout, and downloads through a browser remain unverified.

A new temporary virtual environment was created without changing the project's existing `.venv`, but dependency installation did **not** complete: pip could not resolve `pypi.org` (DNS/network restriction) and no wheel cache was available. Therefore there is no clean-install success claim, no clean-environment import or test result, and no verified supported-version matrix. The only verified runtime was the existing Python **3.14.6** environment with NumPy 2.5.4, SciPy 1.18.1, Streamlit 1.67.0, Plotly 7.1.0, PyMSIS 0.13.0, DuckDB 1.5.6, PyArrow 26.0.1, scikit-learn 1.9.1, and pytest 9.2.0.

### Updated release assessment

**Version 1.0 is not yet cleared for public release.** The code-level full suite and local artifacts passed their available checks, but the two stated release blockers remain open: a real browser check and a successful clean dependency installation/reproduction. On a laptop with normal package-index access, follow the README setup in a newly created environment, run the commands below, then manually check each of the three workspaces. Keep the established demonstration output untouched by selecting a new output directory:

```powershell
cd satellite-orbit-simulator
py -3.14 -m venv .release-check-venv
.\.release-check-venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.release-check-venv\Scripts\python.exe -m pip check
.\.release-check-venv\Scripts\python.exe -m pytest -q
.\.release-check-venv\Scripts\python.exe experiments/v1_demo/run_demo.py --output experiments/v1_demo/release-check-output --seed 20261208
.\.release-check-venv\Scripts\python.exe -m streamlit run app.py
```

Manual browser checklist: (1) Orbit Simulator—submit defaults, change eccentricity/inclination, compare two-body/J₂, enable/disable drag, select a solver, repeat, and download CSV/JSON; (2) Mission Analytics—open completed-run history, inspect a run and validation summary, compare scenarios, and confirm missing artifacts show a readable message; (3) Mission Health—open the saved synthetic experiment, inspect metrics and detector comparison, and verify event labels align with prediction times. Confirm plot axes/units and laptop layout. This checklist is not a claim of completed verification.
