"""Run a reproducible four-case atmospheric-drag demonstration.

From the simulator directory run ``python experiments/run_drag_experiment.py``.
Outputs are written beside the existing J2 experiments.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulation.atmosphere import DragProperties, ExponentialAtmosphere, atmospheric_drag_acceleration
from simulation.integrator import propagate_orbit
from simulation.orbital_elements import orbital_elements_to_state
from simulation.physics import EARTH_J2_REFERENCE_RADIUS, J2_EARTH, MU_EARTH

OUTPUT_DIR = Path(__file__).resolve().parent / "results"
ELEMENTS = {
    "a_km": EARTH_J2_REFERENCE_RADIUS + 300.0,
    "e": 0.001,
    "i_deg": 51.6,
    "raan_deg": 25.0,
    "argp_deg": 40.0,
    "nu_deg": 10.0,
}
DURATION_S = 3.0 * 86400.0
OUTPUT_STEP_S = 300.0
DRAG_PROPERTIES = DragProperties(mass_kg=100.0, reference_area_m2=2.0, drag_coefficient=2.2)
ATMOSPHERE = ExponentialAtmosphere()
CASES = (
    ("two_body", "two_body", False),
    ("two_body_j2", "j2", False),
    ("two_body_drag", "two_body", True),
    ("two_body_j2_drag", "j2", True),
)


def _state_metrics(state: np.ndarray, drag_enabled: bool, j2_enabled: bool) -> dict[str, float | None]:
    position, velocity = state[:3], state[3:]
    radius = float(np.linalg.norm(position))
    speed2 = float(np.dot(velocity, velocity))
    specific_kepler_energy = 0.5 * speed2 - MU_EARTH / radius
    semimajor_axis = -MU_EARTH / (2.0 * specific_kepler_energy) if specific_kepler_energy < 0 else float("nan")
    eccentricity_vector = np.cross(velocity, np.cross(position, velocity)) / MU_EARTH - position / radius
    eccentricity = float(np.linalg.norm(eccentricity_vector))
    period = 2.0 * np.pi * np.sqrt(semimajor_axis**3 / MU_EARTH) if semimajor_axis > 0.0 else float("nan")
    x, y, z = position
    radius2 = radius * radius
    j2_potential = J2_EARTH * MU_EARTH * EARTH_J2_REFERENCE_RADIUS**2 * (3.0 * z * z - radius2) / (2.0 * radius2**2.5)
    total_j2_energy = specific_kepler_energy + j2_potential if j2_enabled else None
    altitude = radius - EARTH_J2_REFERENCE_RADIUS
    density = ATMOSPHERE.density_kg_m3(altitude)
    drag_magnitude = (
        float(np.linalg.norm(atmospheric_drag_acceleration(position, velocity, DRAG_PROPERTIES, ATMOSPHERE)))
        if drag_enabled else 0.0
    )
    return {
        "altitude_km": altitude,
        "semimajor_axis_km": semimajor_axis,
        "eccentricity": eccentricity,
        "specific_kepler_energy_km2_s2": specific_kepler_energy,
        "specific_total_j2_energy_km2_s2": total_j2_energy,
        "orbital_period_s": period,
        "density_kg_m3": density,
        "drag_acceleration_km_s2": drag_magnitude,
    }


def run_experiment() -> dict[str, object]:
    initial_state = orbital_elements_to_state(
        ELEMENTS["a_km"], ELEMENTS["e"], ELEMENTS["i_deg"], ELEMENTS["raan_deg"],
        ELEMENTS["argp_deg"], ELEMENTS["nu_deg"],
    )
    result_cases = []
    csv_rows = []
    for case_id, force_model, drag_enabled in CASES:
        times, states = propagate_orbit(
            initial_state,
            duration=DURATION_S,
            time_step=OUTPUT_STEP_S,
            force_model=force_model,
            rtol=1e-9,
            atol=np.array([1e-8] * 3 + [1e-11] * 3),
            max_step=300.0,
            drag_properties=DRAG_PROPERTIES if drag_enabled else None,
            atmosphere_model=ATMOSPHERE if drag_enabled else None,
        )
        if not np.all(np.isfinite(states)):
            raise RuntimeError(f"{case_id} propagation returned a non-finite state.")
        history = []
        for time_s, state in zip(times, states):
            row = {"time_s": float(time_s), **_state_metrics(state, drag_enabled, force_model == "j2")}
            history.append(row)
            csv_rows.append({"case_id": case_id, **row})
        result_cases.append({
            "case_id": case_id,
            "gravity_model": force_model,
            "drag_enabled": drag_enabled,
            "solver": "SciPy RK45",
            "rtol": 1e-9,
            "atol": [1e-8] * 3 + [1e-11] * 3,
            "max_step_s": 300.0,
            "duration_s": DURATION_S,
            "initial_state_km_km_s": initial_state.tolist(),
            "history": history,
            "summary": {
                "initial_altitude_km": history[0]["altitude_km"],
                "final_altitude_km": history[-1]["altitude_km"],
                "initial_semimajor_axis_km": history[0]["semimajor_axis_km"],
                "final_semimajor_axis_km": history[-1]["semimajor_axis_km"],
                "initial_eccentricity": history[0]["eccentricity"],
                "final_eccentricity": history[-1]["eccentricity"],
                "initial_orbital_period_s": history[0]["orbital_period_s"],
                "final_orbital_period_s": history[-1]["orbital_period_s"],
                "specific_kepler_energy_change_km2_s2": (
                    history[-1]["specific_kepler_energy_km2_s2"]
                    - history[0]["specific_kepler_energy_km2_s2"]
                ),
                "specific_total_j2_energy_change_km2_s2": (
                    history[-1]["specific_total_j2_energy_km2_s2"]
                    - history[0]["specific_total_j2_energy_km2_s2"]
                    if force_model == "j2" else None
                ),
                "initial_density_kg_m3": history[0]["density_kg_m3"],
                "initial_drag_acceleration_km_s2": history[0]["drag_acceleration_km_s2"],
                "final_drag_acceleration_km_s2": history[-1]["drag_acceleration_km_s2"],
            },
        })
        print(f"Completed drag experiment case: {case_id}", flush=True)

    payload = {
        "model": {
            "density_model": "single-scale-height exponential educational approximation",
            "reference_altitude_km": ATMOSPHERE.reference_altitude_km,
            "reference_density_kg_m3": ATMOSPHERE.reference_density_kg_m3,
            "scale_height_km": ATMOSPHERE.scale_height_km,
            "supported_altitude_km": [ATMOSPHERE.minimum_altitude_km, ATMOSPHERE.maximum_altitude_km],
            "atmosphere_rotation_rate_rad_s": 7.2921150e-5,
            "earth_radius_km": EARTH_J2_REFERENCE_RADIUS,
            "mu_km3_s2": MU_EARTH,
            "j2": J2_EARTH,
            "spacecraft": {
                "mass_kg": DRAG_PROPERTIES.mass_kg,
                "reference_area_m2": DRAG_PROPERTIES.reference_area_m2,
                "drag_coefficient": DRAG_PROPERTIES.drag_coefficient,
            },
            "initial_orbital_elements": ELEMENTS,
            "duration_s": DURATION_S,
            "output_step_s": OUTPUT_STEP_S,
            "limitations": [
                "Density is a fixed exponential approximation and ignores solar and geomagnetic activity.",
                "Atmosphere co-rotates rigidly with Earth; winds and altitude-dependent rotation are omitted.",
                "Spacecraft mass, area, and drag coefficient are constant.",
                "The demonstration duration does not establish long-term orbit-lifetime accuracy.",
            ],
        },
        "cases": result_cases,
    }
    return {"payload": payload, "csv_rows": csv_rows}


def write_outputs(result: dict[str, object]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = result["payload"]
    rows = result["csv_rows"]
    (OUTPUT_DIR / "drag_demo_results.json").write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    with (OUTPUT_DIR / "drag_demo_timeseries.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    figure = make_subplots(rows=3, cols=2, subplot_titles=(
        "Altitude", "Osculating semimajor axis", "Specific energy", "Eccentricity",
        "Density along orbit", "Drag acceleration magnitude",
    ))
    for case in payload["cases"]:
        history = case["history"]
        day = [row["time_s"] / 86400.0 for row in history]
        for row, col, key, label in (
            (1, 1, "altitude_km", "Altitude (km)"),
            (1, 2, "semimajor_axis_km", "a (km)"),
            (2, 1, "specific_total_j2_energy_km2_s2" if case["gravity_model"] == "j2" else "specific_kepler_energy_km2_s2", "Specific energy (km²/s²)"),
            (2, 2, "eccentricity", "Eccentricity"),
            (3, 1, "density_kg_m3", "Density (kg/m³)"),
            (3, 2, "drag_acceleration_km_s2", "Drag acceleration (km/s²)"),
        ):
            figure.add_trace(go.Scatter(x=day, y=[entry[key] for entry in history], mode="lines", name=case["case_id"], legendgroup=case["case_id"], showlegend=(row == 1 and col == 1)), row=row, col=col)
    figure.update_layout(title="Atmospheric drag demonstration: common initial LEO", height=1050, template="plotly_white")
    for row, col in ((1, 1), (1, 2), (2, 1), (2, 2), (3, 1), (3, 2)):
        figure.update_xaxes(title_text="Days", row=row, col=col)
    figure.write_html(OUTPUT_DIR / "drag_demo.html", include_plotlyjs=True)

    report = [
        "# Initial atmospheric-drag demonstration", "",
        "Four runs share the same near-circular 300 km LEO initial condition and solver settings: two-body, two-body + J2, two-body + drag, and two-body + J2 + drag. The density model is an educational exponential approximation, and this short run is not a long-term atmospheric forecast.", "",
        "| Case | Initial altitude (km) | Final altitude (km) | Initial a (km) | Final a (km) | Δ point-mass energy (km²/s²) | Δ total J2 energy (km²/s²) | Initial density (kg/m³) | Initial drag acceleration (km/s²) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for case in payload["cases"]:
        summary = case["summary"]
        j2_energy_change = summary["specific_total_j2_energy_change_km2_s2"]
        report.append(
            f"| {case['case_id']} | {summary['initial_altitude_km']:.3f} | {summary['final_altitude_km']:.3f} | "
            f"{summary['initial_semimajor_axis_km']:.3f} | {summary['final_semimajor_axis_km']:.3f} | "
            f"{summary['specific_kepler_energy_change_km2_s2']:.6g} | "
            f"{'n/a' if j2_energy_change is None else f'{j2_energy_change:.6g}'} | {summary['initial_density_kg_m3']:.6g} | "
            f"{summary['initial_drag_acceleration_km_s2']:.6g} |"
        )
    report.extend(["", "The drag runs use a fixed spacecraft mass of 100 kg, reference area 2 m², and drag coefficient 2.2. The atmosphere rigidly co-rotates with Earth at 7.2921150e-5 rad/s. Density is referenced to 4e-12 kg/m³ at 400 km with a 60 km scale height and is supported only from 100 to 1000 km.", "", "See `drag_demo_results.json` for full configuration and metadata, `drag_demo_timeseries.csv` for sampled values, and `drag_demo.html` for plots. The model omits solar/geomagnetic variability, winds, variable spacecraft properties, and high-fidelity empirical atmosphere effects.", ""])
    (OUTPUT_DIR / "drag_demo_report.md").write_text("\n".join(report), encoding="utf-8")


def main() -> None:
    write_outputs(run_experiment())
    print(f"Wrote drag demonstration artifacts under {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
