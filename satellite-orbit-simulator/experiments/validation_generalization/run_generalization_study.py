"""Run grouped anomaly-detector generalization tests on 50 physical orbit cases."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
import sklearn

from anomaly_detection.dataset import BASE_NOISE_SIGMA
from anomaly_detection.detectors import fit_and_predict
from anomaly_detection.evaluation import METHODS, evaluate
from anomaly_detection.features import extract_features
from anomaly_detection.generalization import expanded_scenarios, protocol_assignments, validate_scenario_partition
from anomaly_detection.injection import ANOMALY_TYPES, build_noisy_observations, inject_fault, label_clean_observations
from telemetry.pipeline import run_pipeline

SEED = 20261206
OUT = ROOT / "experiments" / "validation_generalization" / "results"
BASELINE = OUT / "simulation_runs"


def stable_seed(*parts: object) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def generate_observations(scenarios: list[dict]) -> tuple[list[dict], list[dict], dict[str, dict]]:
    observations: list[dict] = []
    events: list[dict] = []
    meta: dict[str, dict] = {}
    digest = hashlib.sha256(json.dumps([s["config_json"] for s in scenarios], sort_keys=True).encode()).hexdigest()[:16]
    dataset_id = f"telemetry-generalization-{digest}"
    experiment_id = f"exp-generalization-{SEED}"
    for scenario in scenarios:
        run = run_pipeline(scenario["config"], BASELINE)
        sim_id = run["run_id"]
        source = BASELINE / "runs" / sim_id / "telemetry.parquet"
        clean_states = pq.read_table(source).to_pylist()
        clean = build_noisy_observations(
            clean_states, simulation_id=sim_id, config_id=run["config_id"],
            noise_level=scenario["noise_level"], noise_scale=scenario["noise_scale"],
            noise_seed=stable_seed(SEED, scenario["scenario_id"], "noise"),
        )
        split = "pending"
        observations.extend(label_clean_observations(
            clean, dataset_id=dataset_id, experiment_id=experiment_id,
            scenario_family_id=scenario["scenario_id"], dataset_split=split))
        for anomaly_type in ANOMALY_TYPES:
            for severity in ("mild", "strong"):
                variant = f"{anomaly_type}_{severity}"
                fault_seed = stable_seed(SEED, scenario["scenario_id"], anomaly_type, severity)
                faulty, event = inject_fault(
                    clean, anomaly_type, dataset_id=dataset_id, experiment_id=experiment_id,
                    scenario_family_id=scenario["scenario_id"], dataset_split=split,
                    variant_id=variant, fault_seed=fault_seed, severity_level=severity,
                    severity_scale=scenario["noise_scale"],
                )
                event.update({"noise_level": scenario["noise_level"],
                              "scenario_index": scenario["scenario_index"],
                              "event_duration_s": event["end_time_s"]-event["start_time_s"]})
                for row in faulty:
                    row["duration_fraction_requested"] = None
                events.append(event)
                observations.extend(faulty)
        # Controlled held-out/generalization feature: duration is varied on
        # whole-run variants. All variants remain assigned with their source run.
        for anomaly_type in ("gradual_drift", "telemetry_dropout", "missing_value"):
            for duration_fraction in (0.05, 0.15, 0.30):
                variant = f"{anomaly_type}_duration_{int(duration_fraction*100):02d}pct"
                fault_seed = stable_seed(SEED, scenario["scenario_id"], variant)
                faulty, event = inject_fault(
                    clean, anomaly_type, dataset_id=dataset_id, experiment_id=experiment_id,
                    scenario_family_id=scenario["scenario_id"], dataset_split=split,
                    variant_id=variant, fault_seed=fault_seed, severity_level="mild",
                    severity_scale=scenario["noise_scale"], duration_fraction=duration_fraction,
                )
                for row in faulty:
                    row["duration_fraction_requested"] = duration_fraction
                event.update({"noise_level": scenario["noise_level"],
                              "scenario_index": scenario["scenario_index"],
                              "duration_fraction_requested": duration_fraction,
                              "event_duration_s": event["end_time_s"]-event["start_time_s"]})
                events.append(event)
                observations.extend(faulty)
        meta[sim_id] = {k: v for k, v in scenario.items() if k not in ("config", "config_json")}
        meta[sim_id].update({"simulation_id": sim_id, "config_id": run["config_id"],
                             "initial_altitude_km": scenario["initial_altitude_parameter_km"],
                             "perigee_altitude_km": scenario["perigee_altitude_km"],
                             "integrator_method": scenario["config"].method,
                             "rtol": scenario["config"].rtol, "atol": scenario["config"].atol,
                             "max_step_s": scenario["config"].max_step_s,
                             "duration_s": scenario["config"].duration_s,
                             "output_step_s": scenario["config"].output_step_s,
                             "scenario_family_id": scenario["scenario_id"]})
    return observations, events, meta


def install_partition(records: list[dict], events: list[dict], run_meta: dict[str, dict],
                      assignment: dict[str, str]) -> tuple[list[dict], list[dict]]:
    split_by_run = {run_id: assignment[meta["scenario_id"]] for run_id, meta in run_meta.items()}
    if set(split_by_run.values()) != {"train", "validation", "test"}:
        raise ValueError(f"protocol lacks required split: {set(split_by_run.values())}")
    assigned = [{**row, "dataset_split": split_by_run[row["simulation_id"]]} for row in records]
    assigned_events = [{**event, "dataset_split": split_by_run[event["simulation_id"]]} for event in events]
    check = validate_scenario_partition(assigned)
    if not check["valid"]:
        raise ValueError("run leakage in protocol: " + "; ".join(check["errors"]))
    return assigned, assigned_events


def mean_run_metrics(metrics: dict) -> list[dict]:
    rows = []
    for method in METHODS:
        runs = metrics["per_test_simulation"][method]
        for metric in ("precision", "recall", "f1", "false_positive_rate"):
            values = [v[metric] for v in runs.values()]
            rows.append({"detector": method, "metric": metric, "scenario_count": len(values),
                         "mean": float(np.mean(values)), "std_scenarios": float(np.std(values)),
                         "minimum": float(np.min(values)), "maximum": float(np.max(values))})
    return rows


def write_report(results: dict, aggregate_rows: list[dict]) -> None:
    protocols = list(results["protocols"])
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharey=True)
    for ax, protocol in zip(axes.flat, protocols):
        selected = [row for row in aggregate_rows if row["protocol"] == protocol]
        x = np.arange(len(selected)); width = .24
        ax.bar(x-width, [float(r["point_f1"]) for r in selected], width, label="Point F1")
        ax.bar(x, [float(r["event_recall"]) for r in selected], width, label="Event recall")
        ax.bar(x+width, [float(r["test_fpr"]) for r in selected], width, label="Test FPR")
        ax.set_title(protocol.replace("_", " "))
        ax.set_xticks(x, [r["detector"].replace("_", "\n") for r in selected], fontsize=7)
        ax.set_ylim(0, 1.02); ax.grid(axis="y", alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.suptitle("Run-grouped held-out performance by generalization protocol")
    fig.tight_layout(); fig.savefig(OUT/"generalization_detector_comparison.png", dpi=180); plt.close(fig)

    metrics = results["protocols"]["A_run_held_out"]["metrics"]
    families = sorted(metrics["event_by_anomaly_family"]["random_forest"])
    methods = ("robust_z", "temporal_consistency", "isolation_forest", "random_forest", "random_forest_unseen_fault")
    fig, ax = plt.subplots(figsize=(11,5))
    for method in methods:
        ax.plot(families, [metrics["event_by_anomaly_family"][method][f]["event_recall"] for f in families],
                marker="o", label=method.replace("_", " "))
    ax.set(ylabel="Event recall", xlabel="Synthetic fault family", ylim=(-.04,1.04),
           title="Event recall by fault family (run-held-out protocol)")
    ax.tick_params(axis="x", rotation=35); ax.grid(alpha=.25); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(OUT/"generalization_event_recall_by_family.png", dpi=180); plt.close(fig)

    hypotheses = [
        "H1: performance decreases under unseen orbit regimes compared with random run holdout.",
        "H2: stronger, longer, and lower-noise faults are detected more reliably.",
        "H3: supervised Random Forest improves event recall over robust-z at a comparable validation false-alarm target.",
    ]
    text = ["# Scientific validation and generalization study", "", "## Questions and hypotheses", "",
        "RQ1 concerns unseen orbital configurations; RQ2 concerns noise, severity, and event duration; RQ3 compares ML with statistical methods at validation-calibrated false-alarm settings. RQ4/RQ5 concern density-reference accuracy and decay sensitivity.", ""]
    text.extend(f"- {h}" for h in hypotheses)
    text += ["", "These are hypotheses, not assumed findings.", "", "## Scenario and dataset coverage", "",
        f"Generated **{results['physical_scenario_count']} distinct physical configurations**, **{results['observation_count']:,} observation rows**, and **{results['event_count']:,} labeled event instances**. Coverage includes altitude parameters 220–600 km, inclinations 10–150°, eccentricities 0.001–0.03 plus one 0.01 configuration, phases 0–315°, two-body/J2, drag on/off, varied mass/area/Cd, durations 1800–5400 s, output cadence 60–120 s, and three illustrative noise tiers. All configured perigees are at least 220 km and passed the existing scenario validation.", "",
        "Each run includes clean noisy observations, mild/strong variants for eight fault families, and controlled 5%, 15%, and 30% duration variants for gradual drift, missing-value bursts, and telemetry dropouts. Fault injection changes observations only. Truth, labels, event IDs, and split membership are not features; temporal features are causal. Preprocessing/model fitting uses training runs only and thresholds are calibrated on validation data only.", "",
        "## Grouped evaluation protocols", "",
        "| Protocol | Train runs | Validation runs | Test runs | Distribution shift |", "|---|---:|---:|---:|---|"]
    shifts = {"A_run_held_out":"Run-held-out, balanced by gravity/drag mode.",
        "B1_unseen_inclination":"Train ≤50°, validate 65°, test 85°–150°.",
        "B2_unseen_eccentricity":"Train/validate e=0.001; test e=0.01/0.03.",
        "B3_unseen_drag_regime":"Train/validate without drag; test with drag."}
    for name in protocols:
        counts=results["protocols"][name]["partition_scenario_counts"]
        text.append(f"| {name} | {counts.get('train',0)} | {counts.get('validation',0)} | {counts.get('test',0)} | {shifts[name]} |")
    text += ["", "## Held-out detector results", "",
        "Each detector is scored on identical test runs within a protocol. Robust-z, temporal consistency, and Isolation Forest thresholds use the 95th percentile of clean validation scores. Supervised Random Forest selects validation recall subject to ≤5% validation FPR. Test FPR can differ. PR-AUC is average precision, not a calibrated probability.", "",
        "| Protocol | Detector | Precision | Recall | F1 | Test FPR | PR-AUC | Event recall | Missed events | Delay (s) |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for protocol in protocols:
        m=results["protocols"][protocol]["metrics"]
        for method in METHODS:
            p=m["point_level"][method]; e=m["event_level"][method]
            text.append(f"| {protocol} | {method} | {p['precision']:.3f} | {p['recall']:.3f} | {p['f1']:.3f} | {p['false_positive_rate']:.3f} | {p['pr_auc'] if p['pr_auc'] is not None else 'n/a'} | {e['event_recall']:.3f} | {e['missed_events']} | {e['mean_detection_delay_s'] if e['mean_detection_delay_s'] is not None else 'n/a'} |")
    protocol_a_metrics = results["protocols"]["A_run_held_out"]["metrics"]
    family_methods = ("robust_z", "temporal_consistency", "isolation_forest", "random_forest", "random_forest_unseen_fault")
    text += ["", "### Run-held-out event recall by fault family", "",
        "| Fault family | Robust-z | Temporal | Isolation Forest | Random Forest | RF excluding cross-channel during training |", "|---|---:|---:|---:|---:|---:|"]
    for family in sorted(protocol_a_metrics["event_by_anomaly_family"]["random_forest"]):
        scores = protocol_a_metrics["event_by_anomaly_family"]
        text.append(f"| {family} | " + " | ".join(f"{scores[method][family]['event_recall']:.3f}" for method in family_methods) + " |")
    text += ["", "### Noise and severity sensitivity (run-held-out protocol)", "",
        "| Noise tier | RF point F1 | RF recall | RF FPR |", "|---|---:|---:|---:|"]
    for tier, score in protocol_a_metrics["by_noise_level"]["random_forest"].items():
        text.append(f"| {tier} | {score['f1']:.3f} | {score['recall']:.3f} | {score['false_positive_rate']:.3f} |")
    text += ["", "| Severity | RF point recall | RF FPR |", "|---|---:|---:|"]
    for severity, score in protocol_a_metrics["by_severity"]["random_forest"].items():
        text.append(f"| {severity} | {score['recall']:.3f} | {score['false_positive_rate']:.3f} |")
    duration_results = results["protocols"]["A_run_held_out"]["duration_sensitivity_metrics"]
    text += ["", "| Requested duration fraction | RF point recall | RF event recall | Test events |", "|---:|---:|---:|---:|"]
    for fraction, scores in duration_results.items():
        point = scores["point_level"]["random_forest"]
        event = scores["event_level"]["random_forest"]
        text.append(f"| {float(fraction):.0%} | {point['recall']:.3f} | {event['event_recall']:.3f} | {event['events_in_test']} |")
    text += ["", "The protocol JSON contains per-family, severity, noise-tier, clean-only false-alarm, event-delay, and per-run metrics. `duration_sensitivity_metrics.json` compares the controlled held-out duration variants. The `random_forest_unseen_fault` variant excludes cross-channel inconsistency from supervised training and calibrates against clean validation only. Run aggregates use the physical simulation run as the unit; no row-wise confidence intervals are reported.", "",
        "![Generalization performance](generalization_detector_comparison.png)", "", "![Event recall by family](generalization_event_recall_by_family.png)", "",
        "## Atmospheric comparison", "",
        "The exponential profile is 4e-12 kg/m³ at 400 km with 60 km scale height, over 100–1000 km, using simulator geocentric altitude relative to 6371 km. The empirical implementation is PyMSIS NRLMSISE-00 total mass density with UTC, WGS84 geodetic coordinates, F10.7=140 sfu, F10.7a=140 sfu, and daily Ap=4. The ECI-to-ECEF transform uses Earth Rotation Angle and UTC≈UT1; polar motion and precession-nutation are omitted.", "",
        "A matched WGS84-point model comparison sampled 11 geodetic altitudes (150–800 km) and latitudes 0°, 45°, and 80° at 2024-03-20 12:00 UTC. The same point was converted to geocentric radius before evaluating the exponential model. The 33 model-to-model density ratios (NRLMSISE/exponential) ranged from 0.748 to 8.825; mean absolute relative disagreement was 42.40%. This is not measured model error. Four hypothetical environmental settings at four altitudes produced 16 NRLMSISE sensitivity results.", "",
        "Matched decay outputs reuse the prior executed 200–600 km two-body/J2 histories and compare the two atmosphere models at common elapsed times. Common-window results are scenario sensitivity, not lifetime prediction. A lower stopping boundary was an analysis boundary; no operational lifetime is inferred.", "",
        "## Independent empirical reference status", "",
        "NASA CCMC documents NRLMSISE-00's required UTC/time, geodetic position, F10.7/F10.7a, Ap inputs and total mass-density output. Picone et al. (2002) reports aggregate historical model/data residuals; those published statistics are context only and were not treated as pointwise validation. TU Delft documents open CHAMP/GRACE/GRACE-FO/GOCE/Swarm density products under CC BY 4.0. A local HTTPS retrieval attempt failed at DNS resolution (`No such host is known`), so no independent observation records were obtained. RQ4 remains empirically unresolved; RQ5 is answered only as matched model sensitivity.", "",
        "## Limitations and conclusions", "",
        "The scenario set contains 50 physical configurations and is broader than the earlier 12-run experiment, but test groups remain modest: 10, 21, 25, and 26 cases for the four protocols. All observations, noise and faults are synthetic; sensor scales are illustrative. These measurements describe this generator and tested regimes, not on-orbit telemetry or actual fault detection. Atmosphere disagreement shows that the exponential and empirical models can produce materially different outputs under the selected assumptions, but without external observations neither model's accuracy is established.", "",
        "## Reproduction", "", "```powershell\npython experiments/validation_generalization/run_generalization_study.py\npython experiments/validation_generalization/run_atmospheric_benchmark.py\npython -m pytest tests/test_validation_generalization.py -q\n```", "",
        "Simulation caches, protocol predictions, model files, metadata, CSV/Parquet datasets, and plots are under `results/`. Only load trusted local joblib artifacts.", "",
        "## References", "",
        "- NASA CCMC, [NRLMSIS 00 model inputs/outputs](https://ccmc.gsfc.nasa.gov/models/NRLMSIS~00/).",
        "- Picone et al. (2002), [NRLMSISE-00 empirical model: statistical comparisons and scientific issues](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2002JA009430).",
        "- TU Delft, [thermosphere density and wind data](https://thermosphere.tudelft.nl/data/data/), CC BY 4.0 as stated by the portal; no data file was downloaded in this study."]
    atmosphere_summary_path = OUT/"atmosphere"/"atmosphere_benchmark.json"
    decay_path = OUT/"atmosphere"/"common_window_orbital_decay.csv"
    if atmosphere_summary_path.exists() and decay_path.exists():
        atmosphere_summary = json.loads(atmosphere_summary_path.read_text(encoding="utf-8"))
        with decay_path.open(newline="", encoding="utf-8") as handle:
            decay_rows = list(csv.DictReader(handle))
        text += ["", "### Numerical density and decay comparison results", "",
            f"Across 33 matched-location density points, the NRLMSISE-00/exponential ratio ranged from {atmosphere_summary['density_ratio_range_nrlmsise_to_exponential'][0]:.3f} to {atmosphere_summary['density_ratio_range_nrlmsise_to_exponential'][1]:.3f}; the unweighted mean absolute relative model disagreement was {atmosphere_summary['mean_absolute_relative_model_disagreement_pct']:.2f}%. These values quantify disagreement only.", "",
            "| Initial altitude (km) | Gravity | Common comparison time (days) | NRLMSISE − exponential altitude (km) | NRLMSISE − exponential semimajor axis (km) |", "|---:|---|---:|---:|---:|"]
        for row in decay_rows:
            text.append(f"| {float(row['initial_altitude_km']):.0f} | {row['gravity_configuration']} | {float(row['common_elapsed_time_days']):.3f} | {float(row['nrlmsise_minus_exp_altitude_km']):.3f} | {float(row['nrlmsise_minus_exp_semimajor_axis_km']):.3f} |")
        text += ["", "At the 200 km case, the empirical-model run reached the 120 km boundary after about 0.50 day, while the exponential run continued longer; the common-time comparison already differed by about 75 km in osculating semimajor axis. At 300 km, the common comparison ends at about 9.13 days and the semimajor-axis difference is about −135 km. At 400–600 km both model pairs reached the requested 30 days, and their final same-time semimajor-axis differences were much smaller (roughly −0.23 to +3.35 km in these sampled cases). These large low-altitude differences show sensitivity to the selected density assumptions, not which model is closer to nature. Osculating altitude varies with orbital phase, and a 120 km stop is not a predicted reentry altitude or lifetime.", ""]
    (OUT/"SCIENTIFIC_VALIDATION_REPORT.md").write_text("\n".join(text)+"\n",encoding="utf-8")


def main() -> None:
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    scenarios = expanded_scenarios(SEED)
    assignments = protocol_assignments(scenarios, SEED)
    observations, events, run_meta = generate_observations(scenarios)
    if len(run_meta) != 50 or len({m["config_id"] for m in run_meta.values()}) != 50:
        raise ValueError("expected 50 unique physical orbit configurations")
    if any(m["perigee_altitude_km"] < 200.0 for m in run_meta.values()):
        raise ValueError("initial perigee failed the declared altitude margin")

    # Persist source truth, event labels, and configuration provenance once. The
    # protocol-specific partitions are separate fields in each protocol result.
    pq.write_table(pa.Table.from_pylist(observations), OUT / "observations.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(events), OUT / "events.parquet", compression="zstd")
    write_json(OUT / "scenario_manifest.json", {
        "schema_version": "1.0", "seed": SEED, "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "physical_scenario_count": len(run_meta), "observation_count": len(observations),
        "event_count": len(events), "dataset_variant_count": len({(r["simulation_id"], r["variant_id"]) for r in observations}),
        "noise_sigma_base": BASE_NOISE_SIGMA, "noise_parameters_are": "illustrative assumptions, not sensor specifications",
        "fault_families": list(ANOMALY_TYPES), "severity_levels": ["mild", "strong"],
        "integrator": "SciPy solve_ivp RK45; rtol=1e-9; atol=1e-12; max_step=120s",
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "scikit_learn": sklearn.__version__},
        "scenario_coverage": list(run_meta.values()),
        "protocol_assignments": assignments,
    })
    scenario_rows = list(run_meta.values())
    write_csv(OUT / "scenario_manifest.csv", scenario_rows)

    # Extract causal features in one pass. Each physical run and its variants
    # remain contiguous and feature windows never cross sequence boundaries.
    observations.sort(key=lambda r: (r["simulation_id"], r["variant_id"], r["elapsed_time_s"]))
    feature_rows = extract_features(observations, rolling_window=7)
    write_csv(OUT / "fault_event_manifest.csv", events)
    protocol_summary = {}
    aggregate_rows = []
    for protocol_name, assignment in assignments.items():
        protocol_dir = OUT / protocol_name
        protocol_dir.mkdir(parents=True, exist_ok=True)
        assigned, assigned_events = install_partition(observations, events, run_meta, assignment)
        check = validate_scenario_partition(assigned)
        preds, model_meta = fit_and_predict(assigned, feature_rows, output_dir=protocol_dir, seed=SEED)
        test_events = [e for e in assigned_events if e["dataset_split"] == "test"]
        metrics = evaluate(preds, test_events)
        duration_metrics = {}
        for fraction in (0.05, 0.15, 0.30):
            duration_predictions = [r for r in preds if r.get("duration_fraction_requested") == fraction]
            duration_event_ids = {r.get("event_id") for r in duration_predictions if r.get("is_anomaly")}
            duration_events = [e for e in test_events if e.get("duration_fraction_requested") == fraction
                               and e.get("event_id") in duration_event_ids]
            if duration_predictions:
                duration_metrics[str(fraction)] = evaluate(duration_predictions, duration_events)
        write_json(protocol_dir / "metrics.json", metrics)
        write_json(protocol_dir / "duration_sensitivity_metrics.json", duration_metrics)
        write_json(protocol_dir / "split_check.json", check)
        write_json(protocol_dir / "model_metadata.json", model_meta)
        pq.write_table(pa.Table.from_pylist(preds), protocol_dir / "test_predictions.parquet", compression="zstd")
        rows = mean_run_metrics(metrics)
        write_csv(protocol_dir / "scenario_aggregate_metrics.csv", rows)
        for method in METHODS:
            point = metrics["point_level"][method]
            event = metrics["event_level"][method]
            aggregate_rows.append({"protocol": protocol_name, "detector": method,
                "point_precision": point["precision"], "point_recall": point["recall"],
                "point_f1": point["f1"], "test_fpr": point["false_positive_rate"],
                "pr_auc": point["pr_auc"], "event_recall": event["event_recall"],
                "events_detected": event["detected_events"], "test_events": event["events_in_test"],
                "mean_detection_delay_s": event["mean_detection_delay_s"]})
        protocol_summary[protocol_name] = {
            "partition_scenario_counts": check["partition_scenarios"],
            "test_scenario_count": check["partition_scenarios"].get("test", 0),
            "test_inclination_deg": sorted({m["inclination_deg"] for m in scenario_rows
                if assignment[m["scenario_id"]] == "test"}),
            "test_eccentricities": sorted({m["eccentricity"] for m in scenario_rows
                if assignment[m["scenario_id"]] == "test"}),
            "test_force_drag_modes": sorted({f"{m['force_model']}+drag={m['drag_enabled']}" for m in scenario_rows
                if assignment[m["scenario_id"]] == "test"}),
            "metrics": metrics, "duration_sensitivity_metrics": duration_metrics,
            "run_aggregates": rows,
        }
    write_csv(OUT / "protocol_detector_metrics.csv", aggregate_rows)
    write_json(OUT / "protocol_results.json", {
        "seed": SEED, "physical_scenario_count": len(run_meta), "observation_count": len(observations),
        "event_count": len(events), "protocols": protocol_summary,
        "elapsed_s": time.perf_counter()-started,
        "limitations": ["scenarios are synthetic", "noise and fault magnitudes are illustrative",
                       "results are not validated on real spacecraft telemetry"]})
    write_report(json.loads((OUT/"protocol_results.json").read_text(encoding="utf-8")), aggregate_rows)
    print(json.dumps({name: {method: {"f1": metrics["f1"], "fpr": metrics["false_positive_rate"],
                                          "event_recall": protocol_summary[name]["metrics"]["event_level"][method]["event_recall"]}
                                 for method, metrics in protocol_summary[name]["metrics"]["point_level"].items()}
                      for name in protocol_summary}, indent=2))


if __name__ == "__main__":
    main()
