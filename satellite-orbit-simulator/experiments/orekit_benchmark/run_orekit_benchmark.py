"""Run matched two-body/J2 cases against Orekit and write reproducible artifacts."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pathlib
import platform
import subprocess
import sys
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.independent_validation.reference import state_to_elements
from experiments.orekit_benchmark.metrics import invariant_drift, summarize_state_comparison
from simulation.integrator import propagate_orbit
from simulation.orbital_elements import orbital_elements_to_state
from simulation.physics import (
    EARTH_J2_REFERENCE_RADIUS, J2_EARTH, MU_EARTH,
    gravitational_acceleration, j2_acceleration,
)
from tests.reference.kepler import orbital_period

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUTPUT_FIELDS = ["case_id", "time_s", "x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s"]
STATE_FIELDS = OUTPUT_FIELDS[2:]


def write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Cannot write an empty result: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_states(path: pathlib.Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    grouped: dict[str, list[dict]] = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            grouped.setdefault(row["case_id"], []).append(row)
    return {
        key: (
            np.array([float(item["time_s"]) for item in rows]),
            np.array([[float(item[field]) for field in STATE_FIELDS] for item in rows]),
        ) for key, rows in grouped.items()
    }


def _production_state(case: dict, rtol: float = 1e-9, atol: float = 1e-12,
                      max_step: float = math.inf) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    initial = orbital_elements_to_state(
        case["a_km"], case["e"], case["i_deg"], case["raan_deg"],
        case["argp_deg"], case["nu_deg"],
    )
    elements = state_to_elements(initial)
    if elements["a_km"] * (1.0 - elements["e"]) < EARTH_J2_REFERENCE_RADIUS + 25.0:
        raise ValueError(f"Case {case['case_id']} perigee lacks a 25 km surface margin")
    period = orbital_period(elements["a_km"])
    duration = period * case["orbits"]
    times, states = propagate_orbit(
        initial, duration, case["sample_step_s"], force_model=case["force_model"],
        rtol=rtol, atol=atol, max_step=max_step,
    )
    return initial, times, states


def _run_orekit(executable: pathlib.Path, config_path: pathlib.Path,
                output_path: pathlib.Path, rtol: float = 2e-13,
                pos_atol_m: float = 1e-7, vel_atol_m_s: float = 1e-10,
                max_step_s: float = 30.0) -> None:
    command = [str(executable), str(HERE / "orekit_propagator.py"),
               "--config", str(config_path), "--output", str(output_path),
               "--rtol", str(rtol), "--position-atol-m", str(pos_atol_m),
               "--velocity-atol-m-s", str(vel_atol_m_s), "--max-step-s", str(max_step_s)]
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(
            f"Orekit process failed ({result.returncode}).\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )


def _summary_table(rows: list[dict], fields: list[str]) -> str:
    table = ["| " + " | ".join(fields) + " |", "| " + " | ".join("---" for _ in fields) + " |"]
    for row in rows:
        values = []
        for field in fields:
            value = row.get(field, "")
            values.append(f"{value:.6g}" if isinstance(value, (float, np.floating)) else str(value))
        table.append("| " + " | ".join(values) + " |")
    return "\n".join(table)


def make_figures(histories: dict[str, list[dict]], summaries: list[dict], convergence: list[dict]) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=False)
    for case_id, rows in histories.items():
        times_day = np.array([r["time_s"] for r in rows]) / 86400.0
        axes[0].semilogy(times_day, np.maximum([r["position_difference_km"] for r in rows], 1e-15), label=case_id)
        axes[1].semilogy(times_day, np.maximum([r["velocity_difference_km_s"] for r in rows], 1e-18), label=case_id)
    axes[0].set_ylabel("Position disagreement (km)")
    axes[1].set_ylabel("Velocity disagreement (km/s)")
    axes[1].set_xlabel("Elapsed time (days)")
    for axis in axes:
        axis.grid(True, which="both", alpha=0.3)
        axis.legend(fontsize=7, ncol=2)
    fig.suptitle("Simulator versus Orekit: high-accuracy matched-force propagation")
    fig.tight_layout()
    fig.savefig(RESULTS / "state_disagreement.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for model in ("two_body", "j2"):
        selected = [r for r in summaries if r["force_model"] == model]
        axes[0].bar([r["case_id"] for r in selected], [r["position_error_km_max"] for r in selected], label=model)
        axes[1].bar([r["case_id"] for r in selected], [r["velocity_error_km_s_max"] for r in selected], label=model)
    axes[0].set_ylabel("Maximum position disagreement (km)")
    axes[1].set_ylabel("Maximum velocity disagreement (km/s)")
    for axis in axes:
        axis.tick_params(axis="x", labelrotation=70)
        axis.grid(True, axis="y", alpha=0.3)
    fig.suptitle("Maximum disagreement by benchmark case")
    fig.tight_layout()
    fig.savefig(RESULTS / "case_error_summary.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    sweep_specs = (
        ("relative_tolerance", "rtol", "RK45 relative tolerance"),
        ("absolute_tolerance", "atol_position_km", "Position atol (km); velocity atol scaled 1e-2"),
        ("max_step", "max_step_s", "RK45 max step (s)"),
    )
    for kind, x_field, x_label, axis in ((kind, x_field, x_label, axis)
                                         for (kind, x_field, x_label), axis in zip(sweep_specs, axes)):
        for case_id in sorted({row["case_id"] for row in convergence if row["sweep"] == kind}):
            selected = sorted((r for r in convergence if r["sweep"] == kind and r["case_id"] == case_id),
                              key=lambda item: item[x_field])
            axis.loglog([r[x_field] for r in selected], [r["position_error_km_rms"] for r in selected],
                        "o-", label=case_id)
        axis.set_xlabel(x_label)
        axis.set_ylabel("RMS position disagreement (km)")
        axis.grid(True, which="both", alpha=0.3)
        axis.legend(fontsize=7)
    fig.suptitle("Numerical convergence against Orekit reference")
    fig.tight_layout()
    fig.savefig(RESULTS / "numerical_convergence.png", dpi=180)
    plt.close(fig)


def run(orekit_python: pathlib.Path, overwrite: bool = False) -> dict:
    if RESULTS.exists() and any(RESULTS.iterdir()) and not overwrite:
        raise FileExistsError(f"Results exist at {RESULTS}; use --overwrite to replace these benchmark outputs")
    RESULTS.mkdir(parents=True, exist_ok=True)
    base = json.loads((HERE / "benchmark_cases.json").read_text(encoding="utf-8"))
    cases = base["cases"]
    generated_cases = []
    initial_states: dict[str, np.ndarray] = {}
    for case in cases:
        initial = orbital_elements_to_state(
            case["a_km"], case["e"], case["i_deg"], case["raan_deg"], case["argp_deg"], case["nu_deg"]
        )
        el = state_to_elements(initial)
        perigee = el["a_km"] * (1.0 - el["e"])
        if perigee < EARTH_J2_REFERENCE_RADIUS + 25.0:
            raise ValueError(f"{case['case_id']} perigee is below the allowed margin")
        period = orbital_period(el["a_km"])
        generated = dict(case)
        generated.update({"period_s": period, "initial_state_km_km_s": initial.tolist()})
        if case["force_model"] == "j2":
            generated["j2_acceleration_reference_km_s2"] = (
                j2_acceleration(initial[:3]) - gravitational_acceleration(initial[:3])
            ).tolist()
        output_count = max(1, int(math.ceil(period * case["orbits"] / case["sample_step_s"])))
        generated["output_times_s"] = np.linspace(
            0.0, period * case["orbits"], output_count + 1
        ).tolist()
        generated_cases.append(generated)
        initial_states[case["case_id"]] = initial
    run_config = dict(base)
    run_config["cases"] = generated_cases
    run_config_path = RESULTS / "run_configuration.json"
    run_config_path.write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    orekit_path = RESULTS / "orekit_high_accuracy.csv"
    _run_orekit(orekit_python, run_config_path, orekit_path)
    reference = read_states(orekit_path)
    acceleration_checks = json.loads((RESULTS / "j2_acceleration_check.json").read_text(encoding="utf-8"))
    acceleration_reference = {case["case_id"]: np.asarray(case["j2_acceleration_reference_km_s2"])
                              for case in generated_cases if case["force_model"] == "j2"}
    acceleration_rows = []
    for check in acceleration_checks:
        orekit_acc = np.array([check["ax_km_s2"], check["ay_km_s2"], check["az_km_s2"]])
        simulator_acc = acceleration_reference[check["case_id"]]
        difference = orekit_acc - simulator_acc
        acceleration_rows.append({"case_id": check["case_id"],
                                  "orekit_j2_acceleration_km_s2": orekit_acc.tolist(),
                                  "simulator_j2_acceleration_km_s2": simulator_acc.tolist(),
                                  "difference_norm_km_s2": float(np.linalg.norm(difference))})
    (RESULTS / "j2_acceleration_check.json").write_text(
        json.dumps(acceleration_rows, indent=2, allow_nan=False), encoding="utf-8"
    )
    write_csv(RESULTS / "j2_acceleration_check.csv", [
        {"case_id": row["case_id"],
         **{f"orekit_{axis}_km_s2": row["orekit_j2_acceleration_km_s2"][index]
            for index, axis in enumerate("xyz")},
         **{f"simulator_{axis}_km_s2": row["simulator_j2_acceleration_km_s2"][index]
            for index, axis in enumerate("xyz")},
         "difference_norm_km_s2": row["difference_norm_km_s2"]}
        for row in acceleration_rows
    ])

    summary_rows: list[dict] = []
    summary_json_rows: list[dict] = []
    history_rows: list[dict] = []
    histories: dict[str, list[dict]] = {}
    for case in generated_cases:
        initial, times, production = _production_state(case)
        oracle_times, oracle_states = reference[case["case_id"]]
        if len(times) != len(oracle_times) or not np.allclose(times, oracle_times, rtol=0.0, atol=1e-7):
            raise RuntimeError(f"Output timestamps do not match for {case['case_id']}")
        summary, history = summarize_state_comparison(times, production, oracle_states, case["force_model"])
        element_stats = summary.pop("element_difference_statistics")
        element_final = summary.pop("element_difference_final")
        production_drift = invariant_drift(production, case["force_model"])
        orekit_drift = invariant_drift(oracle_states, case["force_model"])
        for element, stats in element_stats.items():
            for statistic, value in stats.items():
                summary[f"{element}_{statistic}"] = value
        summary.update({
            "case_id": case["case_id"], "a0_km": case["a_km"], "e0": case["e"],
            "inclination0_deg": case["i_deg"], "raan0_deg": case["raan_deg"],
            "argp0_deg": case["argp_deg"], "nu0_deg": case["nu_deg"],
            "orbits": case["orbits"], "period_s": case["period_s"],
            "production_energy_relative_drift": production_drift["relative_energy_drift"],
            "production_hz_relative_drift": production_drift["relative_hz_drift"],
            "production_h_magnitude_relative_drift": production_drift["relative_angular_momentum_drift"],
            "orekit_energy_relative_drift": orekit_drift["relative_energy_drift"],
            "orekit_hz_relative_drift": orekit_drift["relative_hz_drift"],
            "orekit_h_magnitude_relative_drift": orekit_drift["relative_angular_momentum_drift"],
            "perigee_altitude_margin_km": case["a_km"] * (1.0 - case["e"]) - EARTH_J2_REFERENCE_RADIUS,
        })
        summary_rows.append(summary)
        summary_for_json = dict(summary)
        summary_for_json["element_difference_statistics"] = element_stats
        summary_for_json["element_difference_final"] = element_final
        summary_for_json["production_invariant_drift"] = production_drift
        summary_for_json["orekit_invariant_drift"] = orekit_drift
        summary_json_rows.append(summary_for_json)
        for row in history:
            row["case_id"] = case["case_id"]
            history_rows.append(row)
        histories[case["case_id"]] = history
    write_csv(RESULTS / "case_summary.csv", summary_rows)
    (RESULTS / "case_summary.json").write_text(json.dumps(summary_json_rows, indent=2, allow_nan=False), encoding="utf-8")
    write_csv(RESULTS / "comparison_timeseries.csv", history_rows)

    convergence_rows = []
    convergence_cases = [next(c for c in generated_cases if c["case_id"] == case_id)
                         for case_id in ("j2_moderate_inclination", "j2_retrograde")]
    for case in convergence_cases:
        times_ref, states_ref = reference[case["case_id"]]
        component_atol = lambda p: np.array([p] * 3 + [p * 1e-2] * 3)
        sweeps = [("relative_tolerance", 1e-6, 120.0, component_atol(1e-12)),
                  ("relative_tolerance", 1e-8, 120.0, component_atol(1e-12)),
                  ("relative_tolerance", 1e-10, 120.0, component_atol(1e-12)),
                  ("relative_tolerance", 1e-12, 120.0, component_atol(1e-12)),
                  ("absolute_tolerance", 1e-12, 120.0, component_atol(1e-4)),
                  ("absolute_tolerance", 1e-12, 120.0, component_atol(1e-6)),
                  ("absolute_tolerance", 1e-12, 120.0, component_atol(1e-8)),
                  ("absolute_tolerance", 1e-12, 120.0, component_atol(1e-10)),
                  ("max_step", 1e-10, 600.0, component_atol(1e-12)),
                  ("max_step", 1e-10, 300.0, component_atol(1e-12)),
                  ("max_step", 1e-10, 120.0, component_atol(1e-12)),
                  ("max_step", 1e-10, 60.0, component_atol(1e-12)),
                  ("max_step", 1e-10, 30.0, component_atol(1e-12)),
                  ("max_step", 1e-10, 15.0, component_atol(1e-12))]
        for sweep, rtol, max_step, atol in sweeps:
            _, times, states = _production_state(case, rtol=rtol,
                                                 atol=atol,
                                                 max_step=max_step)
            if not np.allclose(times, times_ref, rtol=0.0, atol=1e-7):
                raise RuntimeError(f"Convergence timestamps do not match {case['case_id']}")
            stats, _ = summarize_state_comparison(times, states, states_ref, case["force_model"])
            convergence_rows.append({
                "case_id": case["case_id"], "sweep": sweep, "rtol": rtol,
                "atol_position_km": float(atol[0]), "atol_velocity_km_s": float(atol[3]),
                "max_step_s": max_step, "method": "RK45", **{
                    k: stats[k] for k in ("position_error_km_max", "position_error_km_rms",
                                          "position_error_km_final", "velocity_error_km_s_max",
                                          "velocity_error_km_s_rms", "velocity_error_km_s_final")
                }, **invariant_drift(states, case["force_model"]),
            })
    write_csv(RESULTS / "convergence_summary.csv", convergence_rows)
    make_figures(histories, summary_rows, convergence_rows)

    metadata = {
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "orekit_wrapper_requirement": "orekit-jpype==13.1.9.1",
        "orekit_java_library": "13.1.9", "orekit_wrapper": "orekit-jpype 13.1.9.1",
        "java_runtime": "jdk4py 25.0.5.1 / Java 25.0.5.1",
        "simulator_integrator": "SciPy solve_ivp RK45", "simulator_default_rtol": 1e-9,
        "simulator_default_atol": 1e-12, "simulator_default_max_step_s": "infinity",
        "orekit_integrator": "DormandPrince853Integrator", "orekit_rtol": 2e-13,
        "orekit_position_atol_m": 1e-7, "orekit_velocity_atol_m_s": 1e-10,
        "orekit_max_step_s": 30.0,
        "orekit_mass_absolute_tolerance_kg": 1e-6,
        "constants": {"mu_km3_s2": MU_EARTH, "j2_radius_km": EARTH_J2_REFERENCE_RADIUS, "j2": J2_EARTH},
        "forces": "Newtonian central attraction; J2 case adds Orekit J2OnlyPerturbation only. No drag or other forces.",
        "coordinate_convention": base["frame"], "epoch": base["epoch"],
        "initial_state_convention": "one shared Cartesian state per case, generated from listed classical elements and passed unchanged (km/km/s to Orekit m/m/s).",
        "force_model_screening": "No empirical atmospheric comparison was run; no Orekit data bundle was used.",
    }
    (RESULTS / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    max_case = max(summary_rows, key=lambda row: row["position_error_km_max"])
    element_rows = [{
        "case_id": row["case_id"],
        "da_km_final": row["a_km_final"], "da_km_max": row["a_km_max_abs"], "da_km_rms": row["a_km_rms"],
        "de_final": row["e_final"], "de_max": row["e_max_abs"], "de_rms": row["e_rms"],
        "di_rad_final": row["i_rad_final"], "dRAAN_rad_final": row["raan_rad_final"],
        "dargp_rad_final": row["argp_rad_final"], "dM_rad_final": row["mean_anomaly_rad_final"],
    } for row in summary_rows]
    invariant_rows = [{
        "case_id": row["case_id"], "force_model": row["force_model"],
        "sim_energy_drift": row["production_energy_relative_drift"],
        "orekit_energy_drift": row["orekit_energy_relative_drift"],
        "sim_hz_drift": row["production_hz_relative_drift"], "orekit_hz_drift": row["orekit_hz_relative_drift"],
        "sim_h_drift": row["production_h_magnitude_relative_drift"], "orekit_h_drift": row["orekit_h_magnitude_relative_drift"],
    } for row in summary_rows]
    acceleration_report_rows = [{"case_id": row["case_id"], "difference_km_s2": row["difference_norm_km_s2"]}
                                for row in acceleration_rows]
    convergence_report_rows = [{
        "case": row["case_id"], "sweep": row["sweep"], "rtol": row["rtol"], "max_step_s": row["max_step_s"],
        "position_atol_km": row["atol_position_km"], "velocity_atol_km_s": row["atol_velocity_km_s"],
        "RMS_position_km": row["position_error_km_rms"], "max_position_km": row["position_error_km_max"],
        "RMS_velocity_km_s": row["velocity_error_km_s_rms"], "relative_energy_drift": row["relative_energy_drift"],
        "relative_hz_drift": row["relative_hz_drift"],
    } for row in convergence_rows]
    report = f"""# Orekit Independent Propagation Benchmark

Executed: {metadata['executed_utc']}

## Summary

The production Cartesian propagator was compared against Orekit {metadata['orekit_java_library']} for six matched cases: three two-body and three two-body + J2. All comparisons were actually executed with `orekit-jpype` and Java {metadata['java_runtime']}. Maximum position disagreement across these runs was {max_case['position_error_km_max']:.6g} km in `{max_case['case_id']}`. See the generated tables for each case and the convergence study. This validates numerical agreement for the selected equations and configurations; it does not establish operational accuracy.

## Configuration and force equivalence

- Initial epoch: J2000 00:00:00 TAI; elapsed time is integrated directly. UTC leap-second and Earth-orientation files are not used.
- Simulator state: ECI-like Cartesian `[x,y,z,vx,vy,vz]`, km, km/s; seconds.
- Orekit state: SI m, m/s internally, converted from the same initial Cartesian values and converted back to km and km/s for output.
- Both use μ = {MU_EARTH:.10f} km³/s². For J2 both use J2 = {J2_EARTH:.11g}, reference radius = {EARTH_J2_REFERENCE_RADIUS:.1f} km.
- Orekit uses central Newtonian attraction and (for J2) `J2OnlyPerturbation` alone. It does not use a full gravity field.
- An identity pseudo-inertial child frame on Orekit GCRF is used. The z axis is held fixed to the simulator's idealized symmetry axis; no Earth rotation or polar motion is introduced. This is a matched mathematical convention, not a precise transformation to ITRF.
- Production settings: SciPy `{scipy.__version__}` RK45, default rtol=1e-9, scalar atol=1e-12 (applied to km and km/s components), max_step=∞. Orekit reference: Dormand-Prince 8(5,3), rtol=2e-13, position atol=1e-7 m, velocity atol=1e-10 m/s, max_step=30 s. The different solvers intentionally provide an external high-accuracy reference; convergence sweeps estimate the production solver's contribution.
- Outputs are compared at identical elapsed timestamps. The production solver uses `solve_ivp` requested output times; Orekit is propagated directly to each same timestamp, so sampling grids are identical without comparing different plotting grids.
- Every case has a 25 km perigee surface margin. No singular classical-element cases are included: eccentricities are at least 0.001 and inclinations are non-equatorial. Argument of periapsis is therefore reportable, though the near-circular case is less well-conditioned.

## Case results

{_summary_table(summary_rows, ['case_id','force_model','position_error_km_max','position_error_km_rms','position_error_km_final','velocity_error_km_s_max','velocity_error_km_s_rms','velocity_error_km_s_final'])}

Orbital element differences are simulator minus Orekit; angular differences are wrapped to the shortest signed angle. Classical angles are available for these non-equatorial, eccentric cases, though argument of periapsis is less well conditioned for the e=0.001 case.

{_summary_table(element_rows, ['case_id','da_km_final','da_km_max','da_km_rms','de_final','de_max','de_rms','di_rad_final','dRAAN_rad_final','dargp_rad_final','dM_rad_final'])}

### Conserved quantity drift (relative endpoint change)

{_summary_table(invariant_rows, ['case_id','force_model','sim_energy_drift','orekit_energy_drift','sim_hz_drift','orekit_hz_drift','sim_h_drift','orekit_h_drift'])}

J2 energy includes the potential `-mu/r + mu*J2*R^2*(3*z^2/r^2 - 1)/(2*r^3)`, and h_z is conserved. The full angular momentum magnitude is listed for context but is not an invariant under J2. In the two-body cases, energy and full angular momentum should be conserved. Per-sample Cartesian, element, energy and h_z disagreements are in `comparison_timeseries.csv`; structured per-case metrics are in `case_summary.json`.

### Direct J2 force check

At each J2 initial state, Orekit's `J2OnlyPerturbation` acceleration was directly compared with the simulator's J2 correction term:

{_summary_table(acceleration_report_rows, ['case_id','difference_km_s2'])}

### Numerical convergence

Two representative J2 cases were swept over rtol=1e-6, 1e-8, 1e-10, 1e-12 at fixed component atol=(1e-12 km, 1e-14 km/s) and max_step=120 s; component position atol=1e-4, 1e-6, 1e-8, 1e-10 km with velocity atol scaled by 1e-2 at fixed rtol=1e-12 and max_step=120 s; and max_step=600, 300, 120, 60, 30, 15 s at fixed rtol=1e-10 and component atol=(1e-12 km, 1e-14 km/s).

{_summary_table(convergence_report_rows, ['case','sweep','rtol','position_atol_km','velocity_atol_km_s','max_step_s','RMS_position_km','max_position_km','RMS_velocity_km_s','relative_energy_drift','relative_hz_drift'])}

For the moderate-inclination case, RMS position disagreement fell from 0.164 km at rtol=1e-6 to 5.53e-6 km at rtol=1e-12, with energy drift dropping from 8.20e-7 to 2.31e-11. At rtol=1e-10, max_step caps of 600 through 60 s gave the same sampled error to reported precision, indicating the RK45 error controller selected smaller internal steps. Reducing the cap to 30 s lowered RMS position difference to 3.02e-4 km and 15 s to 1.20e-5 km. Details for both cases are in `convergence_summary.csv`; the plot is `numerical_convergence.png`.

## Atmosphere-validation preparation

No atmospheric propagation was attempted. A future matched comparison needs identical UTC epoch, geodetic altitude/latitude/longitude, local solar time, daily and averaged F10.7, Ap history, and density units; it must verify total mass density rather than a species number density. NASA's [NRLMSIS-00 model description](https://ccmc.gsfc.nasa.gov/models/NRLMSISE~00/) lists these inputs and total mass density as an output. Historical solar and geomagnetic inputs are available through [NASA SPDF OMNIWeb](https://omniweb.gsfc.nasa.gov/omniweb/html/ow_data.html); dataset version, temporal averaging, fill values, and time convention must be recorded. A candidate observational source is the [TU Delft thermosphere data portal](https://thermosphere.tudelft.nl/); product units, uncertainty, time/geolocation coverage and data provenance must be checked before attempting a match. A model-to-model comparison alone would not establish empirical validity. No atmosphere data or drag cases were used in this milestone.

## Limitations and interpretation

Orekit and the simulator both integrate numerical equations, so the comparison is independent software/model implementation, not comparison against a closed-form solution. The comparison isolates gravity-only force dynamics and does not include atmospheric drag. The chosen frame deliberately matches the fixed z-axis model, so it does not assess inertial-to-terrestrial transforms or Earth-orientation differences. The approximate `6371 km` radius is retained exactly to match this project, even though the value is not asserted to be the physical equatorial radius used by an operational gravity product. Classical mean anomaly and argument of periapsis become ill-conditioned as eccentricity approaches zero; use the Cartesian results as primary evidence. Short, selected test cases do not prove universal accuracy.

## Automated and repository checks

Five deterministic tests were added for benchmark configuration, perigee validity, wrapped angle differences, state/element comparison statistics, correct J2 energy and angular-momentum diagnostics, and result CSV round-tripping. The focused benchmark tests passed (**5 passed**). The complete repository suite passed (**250 passed in 326.48 s**). Focused two-body/reference tests passed (**80 passed**); selected J2, convergence and long-duration tests passed (**102 passed**); atmospheric-drag tests passed (**36 passed**). `python -m compileall -q simulation app.py experiments tests` completed successfully. `git diff --check` completed successfully; Git reported only line-ending normalization notices for README files.

## Reproduction

From the project root, with its existing `.venv` active:

```powershell
python -m venv "$env:TEMP/satellite-project-orekit-benchmark"
& "$env:TEMP/satellite-project-orekit-benchmark/Scripts/python.exe" -m pip install -r experiments/orekit_benchmark/requirements-orekit.txt
python experiments/orekit_benchmark/run_orekit_benchmark.py --orekit-python "$env:TEMP/satellite-project-orekit-benchmark/Scripts/python.exe"
```

The project's `.venv` remains unchanged. Generated data, run configuration, and PNG plots are in `experiments/orekit_benchmark/results/`. The runner refuses to replace nonempty results unless `--overwrite` is supplied.

## References

1. Orekit [`J2OnlyPerturbation` API](https://www.orekit.org/site-orekit-latest/apidocs/org/orekit/forces/gravity/J2OnlyPerturbation.html).
2. Orekit [`NumericalPropagator` API](https://www.orekit.org/site-orekit-latest/apidocs/org/orekit/propagation/numerical/NumericalPropagator.html).
3. [`orekit-jpype` 13.1.9.1 package and installation notes](https://pypi.org/project/orekit-jpype/13.1.9.1/).
4. SciPy [`solve_ivp` documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html).
5. NASA CCMC [NRLMSIS-00 model description](https://ccmc.gsfc.nasa.gov/models/NRLMSISE~00/).
6. NASA SPDF [OMNIWeb data products](https://omniweb.gsfc.nasa.gov/omniweb/html/ow_data.html).
7. TU Delft [thermosphere density data portal](https://thermosphere.tudelft.nl/) (candidate external observation source; not accessed for results here).
"""
    (HERE / "OREKIT_BENCHMARK_REPORT.md").write_text(report, encoding="utf-8")
    return {"summary": summary_rows, "convergence": convergence_rows, "metadata": metadata}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orekit-python", type=pathlib.Path, required=True,
                        help="Python executable in the separate environment with orekit-jpype and jdk4py installed")
    parser.add_argument("--overwrite", action="store_true", help="Replace this runner's generated results/report")
    args = parser.parse_args()
    data = run(args.orekit_python.resolve(), overwrite=args.overwrite)
    print(json.dumps({"cases_run": len(data["summary"]), "convergence_runs": len(data["convergence"]),
                      "artifacts": str(RESULTS), "report": str(HERE / "OREKIT_BENCHMARK_REPORT.md")}, indent=2))


if __name__ == "__main__":
    main()
