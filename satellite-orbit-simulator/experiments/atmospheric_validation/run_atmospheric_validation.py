"""Reproduce the NRLMSISE-00, activity-sensitivity, and decay studies.

Run from the simulator directory:
    python experiments/atmospheric_validation/run_atmospheric_validation.py

All solar and geomagnetic indices are supplied explicitly; this runner does
not download or invent historical space-weather observations.
"""

from __future__ import annotations

import csv
import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulation.atmosphere import (  # noqa: E402
    DragProperties,
    ExponentialAtmosphere,
    NRLMSISE00Atmosphere,
    atmospheric_drag_acceleration,
)
from simulation.integrator import propagate_orbit  # noqa: E402
from simulation.orbital_elements import orbital_elements_to_state  # noqa: E402
from simulation.physics import (  # noqa: E402
    EARTH_J2_REFERENCE_RADIUS,
    J2_EARTH,
    MU_EARTH,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "results"
EPOCH = datetime(2024, 3, 20, 12, 0, tzinfo=timezone.utc)
BASE_ENVIRONMENT = {"f107_sfu": 140.0, "f107a_sfu": 140.0, "ap_daily": 4.0}
SPACECRAFT = DragProperties(mass_kg=100.0, reference_area_m2=2.0, drag_coefficient=2.2)
ALTITUDES_KM = (150.0, 200.0, 250.0, 300.0, 350.0, 400.0, 450.0, 500.0, 600.0, 700.0, 800.0)
DECAY_ALTITUDES_KM = (200.0, 300.0, 400.0, 500.0, 600.0)
DECAY_DAYS_BY_ALTITUDE = {200.0: 14.0, 300.0: 30.0, 400.0: 30.0, 500.0: 30.0, 600.0: 30.0}
DECAY_OUTPUT_STEP_S = 1800.0
DECAY_MAX_STEP_S = 1800.0
STOP_ALTITUDE_KM = 120.0
SOLAR_CASES = {
    "lower_solar": {"f107_sfu": 70.0, "f107a_sfu": 70.0, "ap_daily": 4.0},
    "baseline": BASE_ENVIRONMENT,
    "higher_solar": {"f107_sfu": 200.0, "f107a_sfu": 200.0, "ap_daily": 4.0},
}
GEOMAGNETIC_CASES = {
    "quiet_ap": BASE_ENVIRONMENT,
    "elevated_ap": {"f107_sfu": 140.0, "f107a_sfu": 140.0, "ap_daily": 50.0},
}


def msis_model(**environment: float) -> NRLMSISE00Atmosphere:
    return NRLMSISE00Atmosphere(epoch_utc=EPOCH, **environment)


def sample_density_comparison() -> list[dict[str, object]]:
    exponential = ExponentialAtmosphere()
    empirical = msis_model(**BASE_ENVIRONMENT)
    records = []
    for altitude in ALTITUDES_KM:
        rho_exp = exponential.density_kg_m3(altitude)
        rho_msis = empirical.density_kg_m3(
            altitude, latitude_deg=0.0, longitude_deg=0.0, datetime_utc=EPOCH,
        )
        records.append({
            "altitude_km": altitude,
            "latitude_geodetic_deg": 0.0,
            "longitude_geodetic_deg": 0.0,
            "epoch_utc": EPOCH.isoformat(),
            **BASE_ENVIRONMENT,
            "exponential_density_kg_m3": rho_exp,
            "nrlmsise00_total_mass_density_kg_m3": rho_msis,
            "absolute_difference_kg_m3": abs(rho_exp - rho_msis),
            "density_ratio_msis_to_exponential": rho_msis / rho_exp,
            "relative_difference_percent_vs_msis": 100.0 * (rho_exp - rho_msis) / rho_msis,
        })
    return records


def sample_activity_sensitivity() -> list[dict[str, object]]:
    scenarios = {**SOLAR_CASES, **GEOMAGNETIC_CASES}
    records = []
    for label, environment in scenarios.items():
        model = msis_model(**environment)
        for altitude in ALTITUDES_KM:
            density = model.density_kg_m3(
                altitude, latitude_deg=0.0, longitude_deg=0.0, datetime_utc=EPOCH,
            )
            # Controlled drag consequence at a fixed 7.5 km/s relative speed.
            relative_speed_m_s = 7500.0
            acceleration_m_s2 = (
                0.5 * density * SPACECRAFT.drag_coefficient
                * SPACECRAFT.reference_area_m2 / SPACECRAFT.mass_kg
                * relative_speed_m_s**2
            )
            records.append({
                "scenario": label,
                "altitude_km": altitude,
                **environment,
                "density_kg_m3": density,
                "drag_acceleration_magnitude_km_s2_at_7_5_km_s": acceleration_m_s2 / 1000.0,
                "scenario_is_hypothetical_controlled_input": True,
            })
    return records


def orbital_state(altitude_km: float) -> np.ndarray:
    return orbital_elements_to_state(
        EARTH_J2_REFERENCE_RADIUS + altitude_km,
        0.001,
        51.6,
        25.0,
        40.0,
        10.0,
    )


def state_metrics(
    state: np.ndarray,
    time_s: float,
    selected_atmosphere: ExponentialAtmosphere | NRLMSISE00Atmosphere | None,
    j2_enabled: bool,
    drag_enabled: bool,
) -> dict[str, float | None]:
    position, velocity = state[:3], state[3:]
    radius = float(np.linalg.norm(position))
    speed2 = float(np.dot(velocity, velocity))
    point_mass_energy = 0.5 * speed2 - MU_EARTH / radius
    semi_major = -MU_EARTH / (2.0 * point_mass_energy) if point_mass_energy < 0.0 else float("nan")
    eccentricity_vector = np.cross(velocity, np.cross(position, velocity)) / MU_EARTH - position / radius
    eccentricity = float(np.linalg.norm(eccentricity_vector))
    period_s = 2.0 * np.pi * np.sqrt(semi_major**3 / MU_EARTH) if semi_major > 0.0 else float("nan")
    altitude_geocentric = radius - EARTH_J2_REFERENCE_RADIUS
    j2_potential = (
        J2_EARTH * MU_EARTH * EARTH_J2_REFERENCE_RADIUS**2
        * (3.0 * position[2] ** 2 - radius**2) / (2.0 * radius**5)
    )
    if isinstance(selected_atmosphere, NRLMSISE00Atmosphere):
        density = selected_atmosphere.density_from_eci(position, time_s)
    elif isinstance(selected_atmosphere, ExponentialAtmosphere):
        density = selected_atmosphere.density_kg_m3(altitude_geocentric)
    else:
        density = None
    drag_acceleration = (
        float(np.linalg.norm(atmospheric_drag_acceleration(
            position, velocity, SPACECRAFT, selected_atmosphere, time_s=time_s,
        )))
        if drag_enabled else 0.0
    )
    return {
        "altitude_geocentric_km": altitude_geocentric,
        "semimajor_axis_osculating_km": semi_major,
        "eccentricity_osculating": eccentricity,
        "orbital_period_osculating_s": period_s,
        "specific_point_mass_energy_km2_s2": point_mass_energy,
        "specific_total_j2_energy_km2_s2": point_mass_energy + j2_potential if j2_enabled else None,
        "density_used_kg_m3": density,
        "drag_acceleration_magnitude_km_s2": drag_acceleration,
    }


def fitted_rate(times_s: np.ndarray, values: np.ndarray) -> float:
    return float(np.polyfit(times_s / 86400.0, values, 1)[0])


def run_decay_cases() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    exp_model = ExponentialAtmosphere()
    empirical_model = msis_model(**BASE_ENVIRONMENT)
    cases = []
    history_rows = []
    for altitude in DECAY_ALTITUDES_KM:
        duration_s = DECAY_DAYS_BY_ALTITUDE[altitude] * 86400.0
        initial_state = orbital_state(altitude)
        scenarios = (
            ("two_body", "two_body", None, False),
            ("two_body_j2", "j2", None, False),
            ("two_body_exponential_drag", "two_body", exp_model, True),
            ("two_body_nrlmsise00_drag", "two_body", empirical_model, True),
            ("j2_exponential_drag", "j2", exp_model, True),
            ("j2_nrlmsise00_drag", "j2", empirical_model, True),
        )
        for scenario_id, force_model, atmosphere, drag_enabled in scenarios:
            times, states = propagate_orbit(
                initial_state,
                duration_s,
                DECAY_OUTPUT_STEP_S,
                force_model=force_model,
                rtol=1e-8,
                atol=np.array([1e-7] * 3 + [1e-10] * 3),
                max_step=DECAY_MAX_STEP_S,
                drag_properties=SPACECRAFT if drag_enabled else None,
                atmosphere_model=atmosphere,
                stop_altitude_km=STOP_ALTITUDE_KM,
            )
            if not np.all(np.isfinite(states)):
                raise RuntimeError(f"non-finite states in decay case {scenario_id} at {altitude} km")
            metrics = [state_metrics(state, float(time), atmosphere, force_model == "j2", drag_enabled)
                       for time, state in zip(times, states)]
            elapsed = times[-1]
            start, end = metrics[0], metrics[-1]
            energy_key = "specific_total_j2_energy_km2_s2" if force_model == "j2" else "specific_point_mass_energy_km2_s2"
            case = {
                "scenario_id": scenario_id,
                "initial_semimajor_axis_km": float(altitude + EARTH_J2_REFERENCE_RADIUS),
                "initial_eccentricity": 0.001,
                "initial_inclination_deg": 51.6,
                "initial_epoch_utc": EPOCH.isoformat(),
                "initial_geocentric_altitude_km": altitude,
                "gravity_model": force_model,
                "atmosphere_model": "NRLMSISE-00" if isinstance(atmosphere, NRLMSISE00Atmosphere) else ("Exponential" if atmosphere else None),
                "duration_requested_days": duration_s / 86400.0,
                "duration_actual_days": float(elapsed / 86400.0),
                "stop_reason": "120 km study boundary" if elapsed < duration_s - 1e-5 else "requested duration",
                "solver": "SciPy RK45",
                "rtol": 1e-8,
                "atol": [1e-7] * 3 + [1e-10] * 3,
                "max_step_s": DECAY_MAX_STEP_S,
                "spacecraft": {"mass_kg": SPACECRAFT.mass_kg, "reference_area_m2": SPACECRAFT.reference_area_m2, "drag_coefficient": SPACECRAFT.drag_coefficient},
                "environment": BASE_ENVIRONMENT if isinstance(atmosphere, NRLMSISE00Atmosphere) else None,
                "summary": {
                    "final_altitude_geocentric_km": end["altitude_geocentric_km"],
                    "final_semimajor_axis_osculating_km": end["semimajor_axis_osculating_km"],
                    "final_eccentricity_osculating": end["eccentricity_osculating"],
                    "final_orbital_period_s": end["orbital_period_osculating_s"],
                    "specific_energy_change_km2_s2": end[energy_key] - start[energy_key],
                    "altitude_linear_fit_rate_km_day": fitted_rate(times, np.asarray([m["altitude_geocentric_km"] for m in metrics])),
                    "semimajor_axis_linear_fit_rate_km_day": fitted_rate(times, np.asarray([m["semimajor_axis_osculating_km"] for m in metrics])),
                    "initial_density_used_kg_m3": start["density_used_kg_m3"],
                    "final_density_used_kg_m3": end["density_used_kg_m3"],
                    "initial_drag_acceleration_km_s2": start["drag_acceleration_magnitude_km_s2"],
                    "final_drag_acceleration_km_s2": end["drag_acceleration_magnitude_km_s2"],
                },
            }
            cases.append(case)
            for time_s, values in zip(times, metrics):
                history_rows.append({
                    "scenario_id": scenario_id,
                    "initial_altitude_km": altitude,
                    "time_s": float(time_s),
                    **values,
                })
            print(f"Completed decay case {scenario_id} at {altitude:g} km through {elapsed / 86400.0:.2f} days", flush=True)
    return cases, history_rows


def run_activity_decay() -> list[dict[str, object]]:
    altitude = 300.0
    initial_state = orbital_state(altitude)
    cases = []
    for scenario_id, environment in (
        ("baseline", BASE_ENVIRONMENT),
        ("lower_solar", SOLAR_CASES["lower_solar"]),
        ("higher_solar", SOLAR_CASES["higher_solar"]),
        ("elevated_ap", GEOMAGNETIC_CASES["elevated_ap"]),
    ):
        model = msis_model(**environment)
        duration_s = 14.0 * 86400.0
        times, states = propagate_orbit(
            initial_state,
            duration_s,
            1800.0,
            force_model="j2",
            rtol=1e-8,
            atol=np.array([1e-7] * 3 + [1e-10] * 3),
            max_step=1800.0,
            drag_properties=SPACECRAFT,
            atmosphere_model=model,
            stop_altitude_km=STOP_ALTITUDE_KM,
        )
        if not np.isfinite(states).all():
            raise RuntimeError(f"activity decay run {scenario_id} returned a non-finite state")
        energy_start = state_metrics(states[0], float(times[0]), model, True, True)["specific_total_j2_energy_km2_s2"]
        energy_end = state_metrics(states[-1], float(times[-1]), model, True, True)["specific_total_j2_energy_km2_s2"]
        cases.append({
            "scenario_id": scenario_id,
            "environment": environment,
            "inputs_are_hypothetical_controlled_scenarios": True,
            "altitude_start_km": float(np.linalg.norm(states[0, :3]) - EARTH_J2_REFERENCE_RADIUS),
            "altitude_final_km": float(np.linalg.norm(states[-1, :3]) - EARTH_J2_REFERENCE_RADIUS),
            "duration_actual_days": float(times[-1] / 86400.0),
            "specific_total_j2_energy_change_km2_s2": energy_end - energy_start,
            "final_semimajor_axis_osculating_km": state_metrics(states[-1], float(times[-1]), model, True, True)["semimajor_axis_osculating_km"],
        })
        print(f"Completed activity-dependent decay case: {scenario_id}", flush=True)
    return cases


def run_numerical_convergence() -> list[dict[str, object]]:
    initial_state = orbital_state(300.0)
    model = msis_model(**BASE_ENVIRONMENT)
    duration_s = 1.0 * 86400.0
    reference_times, reference_states = propagate_orbit(
        initial_state, duration_s, 300.0, force_model="j2", rtol=1e-11,
        atol=np.array([1e-10] * 3 + [1e-13] * 3), max_step=60.0,
        drag_properties=SPACECRAFT, atmosphere_model=model,
    )
    tight_atol = np.array([1e-9] * 3 + [1e-12] * 3)
    atol_configs = (
        (1e-4, np.array([1e-4] * 3 + [1e-7] * 3)),
        (1e-6, np.array([1e-6] * 3 + [1e-9] * 3)),
        (1e-8, np.array([1e-8] * 3 + [1e-11] * 3)),
    )
    configurations = []
    configurations.extend(("relative_tolerance", f"rtol_{rtol:.0e}", rtol, tight_atol, 600.0)
                          for rtol in (1e-6, 1e-8, 1e-10))
    configurations.extend(("absolute_tolerance", f"atol_{label:.0e}_km", 1e-8, atol, 600.0)
                          for label, atol in atol_configs)
    configurations.extend(("maximum_step", f"max_step_{step:g}s", 1e-8,
                           np.array([1e-7] * 3 + [1e-10] * 3), step)
                          for step in (1800.0, 600.0, 120.0))
    results = []
    for family, label, rtol, atol, max_step in configurations:
        times, states = propagate_orbit(
            initial_state, duration_s, 300.0, force_model="j2", rtol=rtol,
            atol=atol, max_step=max_step, drag_properties=SPACECRAFT,
            atmosphere_model=model,
        )
        position_error = np.linalg.norm(states[:, :3] - reference_states[:, :3], axis=1)
        velocity_error = np.linalg.norm(states[:, 3:] - reference_states[:, 3:], axis=1)
        energy = np.asarray([state_metrics(state, float(time), model, True, True)["specific_total_j2_energy_km2_s2"] for time, state in zip(times, states)])
        results.append({
            "family": family,
            "configuration": label,
            "rtol": rtol,
            "atol": atol.tolist(),
            "max_step_s": max_step,
            "output_step_s": 300.0,
            "position_max_difference_vs_reference_km": float(position_error.max()),
            "velocity_max_difference_vs_reference_km_s": float(velocity_error.max()),
            "maximum_relative_total_j2_energy_drift": float(np.max(np.abs((energy - energy[0]) / abs(energy[0])))),
        })
    # Sampling sensitivity: identical solver settings, only t_eval interval changes.
    fine_times, fine_states = propagate_orbit(
        initial_state, duration_s, 300.0, force_model="j2", rtol=1e-8,
        atol=np.array([1e-7] * 3 + [1e-10] * 3), max_step=600.0,
        drag_properties=SPACECRAFT, atmosphere_model=model,
    )
    coarse_times, coarse_states = propagate_orbit(
        initial_state, duration_s, 1800.0, force_model="j2", rtol=1e-8,
        atol=np.array([1e-7] * 3 + [1e-10] * 3), max_step=600.0,
        drag_properties=SPACECRAFT, atmosphere_model=model,
    )
    common_idx = np.arange(0, len(fine_times), 6)
    common_count = min(len(common_idx), len(coarse_times))
    results.append({
        "family": "output_sampling",
        "configuration": "output_sampling_only",
        "rtol": 1e-8,
        "atol": [1e-7] * 3 + [1e-10] * 3,
        "max_step_s": 600.0,
        "output_steps_compared_s": [300.0, 1800.0],
        "position_max_difference_common_times_km": float(np.max(np.linalg.norm(fine_states[common_idx[:common_count], :3] - coarse_states[:common_count, :3], axis=1))),
        "velocity_max_difference_common_times_km_s": float(np.max(np.linalg.norm(fine_states[common_idx[:common_count], 3:] - coarse_states[:common_count, 3:], axis=1))),
        "reference_method": "same RK45 settings with only requested output sampling changed",
    })
    return results


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _write_plots(
    density_rows: list[dict[str, object]],
    activity_rows: list[dict[str, object]],
    decay_rows: list[dict[str, object]],
    convergence_rows: list[dict[str, object]],
) -> None:
    alt = [row["altitude_km"] for row in density_rows]
    rho_exp = [row["exponential_density_kg_m3"] for row in density_rows]
    rho_msis = [row["nrlmsise00_total_mass_density_kg_m3"] for row in density_rows]
    density_fig = make_subplots(rows=2, cols=2, subplot_titles=(
        "Total mass density vs altitude", "(Exponential − NRLMSISE-00) / NRLMSISE-00",
        "NRLMSISE-00 / exponential density", "Absolute density difference",
    ))
    density_fig.add_trace(go.Scatter(x=alt, y=rho_exp, name="Exponential", mode="lines+markers"), row=1, col=1)
    density_fig.add_trace(go.Scatter(x=alt, y=rho_msis, name="NRLMSISE-00", mode="lines+markers"), row=1, col=1)
    density_fig.update_yaxes(type="log", title_text="Density (kg/m³)", row=1, col=1)
    density_fig.add_trace(go.Scatter(x=alt, y=[r["relative_difference_percent_vs_msis"] for r in density_rows], name="Relative difference", mode="lines+markers"), row=1, col=2)
    density_fig.add_trace(go.Scatter(x=alt, y=[r["density_ratio_msis_to_exponential"] for r in density_rows], name="MSIS / exponential", mode="lines+markers"), row=2, col=1)
    density_fig.add_trace(go.Scatter(x=alt, y=[r["absolute_difference_kg_m3"] for r in density_rows], name="Absolute difference", mode="lines+markers"), row=2, col=2)
    density_fig.update_xaxes(title_text="Geodetic/model input altitude (km)")
    density_fig.update_layout(title="NRLMSISE-00 and fixed exponential atmosphere comparison", height=850, template="plotly_white")
    density_fig.write_html(OUTPUT_DIR / "atmosphere_model_comparison.html", include_plotlyjs=True)

    activity_fig = make_subplots(rows=1, cols=2, subplot_titles=("Solar flux sensitivity (Ap=4)", "Geomagnetic sensitivity (F10.7=140)"))
    for scenario in ("lower_solar", "baseline", "higher_solar"):
        subset = [row for row in activity_rows if row["scenario"] == scenario]
        activity_fig.add_trace(go.Scatter(x=[r["altitude_km"] for r in subset], y=[r["density_kg_m3"] for r in subset], name=scenario, mode="lines+markers"), row=1, col=1)
    for scenario in ("quiet_ap", "elevated_ap"):
        subset = [row for row in activity_rows if row["scenario"] == scenario]
        activity_fig.add_trace(go.Scatter(x=[r["altitude_km"] for r in subset], y=[r["density_kg_m3"] for r in subset], name=scenario, mode="lines+markers"), row=1, col=2)
    activity_fig.update_yaxes(type="log", title_text="Total mass density (kg/m³)")
    activity_fig.update_xaxes(title_text="Geodetic altitude (km)")
    activity_fig.update_layout(title="Controlled hypothetical solar and geomagnetic sensitivity", height=500, template="plotly_white")
    activity_fig.write_html(OUTPUT_DIR / "environmental_sensitivity.html", include_plotlyjs=True)

    decay_fig = make_subplots(rows=4, cols=1, shared_xaxes=True, subplot_titles=(
        "Geocentric altitude", "Osculating semimajor axis", "Specific energy using each model's potential",
        "Drag acceleration magnitude",
    ))
    colors = {200.0: "#d62728", 300.0: "#ff7f0e", 400.0: "#2ca02c", 500.0: "#1f77b4", 600.0: "#9467bd"}
    grouped_decay: dict[tuple[float, str], list[dict[str, object]]] = {}
    for row in decay_rows:
        grouped_decay.setdefault((float(row["initial_altitude_km"]), str(row["scenario_id"])), []).append(row)
    for (initial_altitude, scenario_id), mask in grouped_decay.items():
        x = [r["time_s"] / 86400.0 for r in mask]
        name = f"{initial_altitude:.0f} km {scenario_id}"
        decay_fig.add_trace(go.Scatter(x=x, y=[r["altitude_geocentric_km"] for r in mask], name=name, legendgroup=name, mode="lines", line={"color": colors[initial_altitude]}), row=1, col=1)
        decay_fig.add_trace(go.Scatter(x=x, y=[r["semimajor_axis_osculating_km"] for r in mask], name=name, legendgroup=name, showlegend=False, mode="lines", line={"color": colors[initial_altitude]}), row=2, col=1)
        energy_values = [r["specific_total_j2_energy_km2_s2"] if r["specific_total_j2_energy_km2_s2"] is not None else r["specific_point_mass_energy_km2_s2"] for r in mask]
        decay_fig.add_trace(go.Scatter(x=x, y=energy_values, name=name, legendgroup=name, showlegend=False, mode="lines", line={"color": colors[initial_altitude]}), row=3, col=1)
        decay_fig.add_trace(go.Scatter(x=x, y=[r["drag_acceleration_magnitude_km_s2"] for r in mask], name=name, legendgroup=name, showlegend=False, mode="lines", line={"color": colors[initial_altitude]}), row=4, col=1)
    decay_fig.update_xaxes(title_text="Elapsed time (days)", row=4, col=1)
    decay_fig.update_yaxes(title_text="Altitude (km)", row=1, col=1)
    decay_fig.update_yaxes(title_text="a (km)", row=2, col=1)
    decay_fig.update_yaxes(title_text="Specific energy (km²/s²)", row=3, col=1)
    decay_fig.update_yaxes(title_text="Drag acceleration (km/s²)", row=4, col=1)
    decay_fig.update_layout(title="Orbital decay runs (color identifies initial altitude)", height=1350, template="plotly_white")
    decay_fig.write_html(OUTPUT_DIR / "orbital_decay.html", include_plotlyjs=True)

    convergence_fig = go.Figure()
    trajectory_rows = [r for r in convergence_rows if r["configuration"] != "output_sampling_only"]
    convergence_fig.add_trace(go.Bar(x=[r["configuration"] for r in trajectory_rows], y=[r["position_max_difference_vs_reference_km"] for r in trajectory_rows], name="Position max difference (km)"))
    convergence_fig.add_trace(go.Bar(x=[r["configuration"] for r in trajectory_rows], y=[r["velocity_max_difference_vs_reference_km_s"] for r in trajectory_rows], name="Velocity max difference (km/s)", yaxis="y2"))
    convergence_fig.update_layout(title="One-day J2 + NRLMSISE-00 integration convergence", template="plotly_white", yaxis={"title": "Position difference (km)"}, yaxis2={"title": "Velocity difference (km/s)", "overlaying": "y", "side": "right"}, barmode="group")
    convergence_fig.write_html(OUTPUT_DIR / "numerical_convergence.html", include_plotlyjs=True)

    # Static PNGs use Matplotlib, already part of the project's requirements.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    axes[0].semilogy(alt, rho_exp, "o-", label="Exponential")
    axes[0].semilogy(alt, rho_msis, "s-", label="NRLMSISE-00")
    axes[0].set(xlabel="Model input altitude (km)", ylabel="Total mass density (kg/m³)", title="Density")
    axes[0].legend()
    axes[1].plot(alt, [r["relative_difference_percent_vs_msis"] for r in density_rows], "o-")
    axes[1].axhline(0.0, color="black", linewidth=0.7)
    axes[1].set(xlabel="Model input altitude (km)", ylabel="Difference vs MSIS (%)", title="Relative disagreement")
    axes[2].plot(alt, [r["density_ratio_msis_to_exponential"] for r in density_rows], "o-")
    axes[2].axhline(1.0, color="black", linewidth=0.7)
    axes[2].set(xlabel="Model input altitude (km)", ylabel="MSIS / exponential", title="Density ratio")
    fig.suptitle("Fixed exponential vs NRLMSISE-00 at equator, equinox 2024")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "atmosphere_model_comparison.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for scenario in ("lower_solar", "baseline", "higher_solar", "quiet_ap", "elevated_ap"):
        subset = [r for r in activity_rows if r["scenario"] == scenario]
        ax.semilogy([r["altitude_km"] for r in subset], [r["density_kg_m3"] for r in subset], "o-", label=scenario)
    ax.set(xlabel="Geodetic altitude (km)", ylabel="Total mass density (kg/m³)", title="NRLMSISE-00 controlled activity sensitivity")
    ax.legend()
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "environmental_sensitivity.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(4, 1, figsize=(10, 14), sharex=True)
    for altitude in DECAY_ALTITUDES_KM:
        for scenario_id in ("two_body_nrlmsise00_drag", "j2_nrlmsise00_drag", "two_body_exponential_drag", "j2_exponential_drag"):
            curve = grouped_decay.get((altitude, scenario_id), [])
            if not curve:
                continue
            days = [r["time_s"] / 86400.0 for r in curve]
            suffix = "MSIS" if "nrlmsise00" in scenario_id else "exp"
            axes[0].plot(days, [r["altitude_geocentric_km"] for r in curve], label=f"{altitude:.0f} km {suffix} {scenario_id.startswith('j2_')}")
            axes[1].plot(days, [r["semimajor_axis_osculating_km"] for r in curve])
            energy_key = "specific_total_j2_energy_km2_s2" if scenario_id.startswith("j2_") else "specific_point_mass_energy_km2_s2"
            axes[2].plot(days, [r[energy_key] for r in curve])
            axes[3].plot(days, [r["drag_acceleration_magnitude_km_s2"] for r in curve])
    axes[0].set_ylabel("Altitude (km)")
    axes[1].set_ylabel("Osculating a (km)")
    axes[2].set_ylabel("Specific energy (km²/s²)")
    axes[3].set_ylabel("Drag acceleration (km/s²)")
    axes[3].set_xlabel("Elapsed time (days)")
    axes[0].set_title("Atmospheric orbital decay; panels share elapsed days")
    axes[0].legend(ncol=2, fontsize=7)
    for axis in axes:
        axis.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "orbital_decay.png", dpi=180)
    plt.close(fig)


def write_report(
    metadata: dict[str, object],
    density_rows: list[dict[str, object]],
    activity_rows: list[dict[str, object]],
    decay_cases: list[dict[str, object]],
    activity_decay: list[dict[str, object]],
    convergence_rows: list[dict[str, object]],
) -> None:
    lines = [
        "# Atmospheric Model Validation and Orbital Decay Research Report", "",
        f"Generated {metadata['execution_timestamp_utc']} with Python {metadata['software']['python']} and PyMSIS {metadata['software']['pymsis']}. All values below are generated by the reproducible experiment runner.", "",
        "## Abstract", "",
        f"This study integrated NRLMSISE-00 (PyMSIS version 0) into the simulator's density interface, compared it to the fixed exponential model at {len(density_rows)} altitudes, swept controlled solar and geomagnetic inputs, and propagated {len(decay_cases)} long-duration model/altitude combinations. The controlled sensitivity experiments are hypothetical; no historical space-weather series was fetched.", "",
        "## 1. Introduction and model background", "",
        "Neutral atmospheric drag is a major source of LEO orbital energy loss. NRLMSISE-00 is an empirical global model; its inputs include UTC date, geodetic location, geodetic altitude, previous-day F10.7, centered 81-day F10.7a, and daily Ap. The implementation selects PyMSIS `version=0` and reads `Variable.MASS_DENSITY`, the total mass density in kg/m³. The legacy exponential model remains available and unchanged.", "",
        "The drag acceleration is $\\mathbf a_D=-\\frac12\\rho C_D(A/m)|\\mathbf v_{rel}|\\mathbf v_{rel}$. Earth rotation is used separately to form $\\mathbf v_{rel}=\\mathbf v_{ECI}-(\\boldsymbol\\omega_E\\times\\mathbf r)$.", "",
        "## 2. Coordinate and environmental methodology", "",
        "The simulator's ECI state is rotated to ECEF using the IERS Earth Rotation Angle relation, with UT1 approximated by UTC. Polar motion, precession-nutation, and the small UT1−UTC correction are omitted. ECEF coordinates are converted to WGS84 geodetic latitude, east longitude, and altitude using the ellipsoid semi-major axis 6378.137 km and flattening 1/298.257223563. The simplified z-axis convention follows the simulator. This is a controlled educational transformation, not a full IERS frame chain.", "",
        f"The atmosphere epoch is {EPOCH.isoformat()}; baseline inputs are F10.7={BASE_ENVIRONMENT['f107_sfu']} sfu, F10.7a={BASE_ENVIRONMENT['f107a_sfu']} sfu, and daily Ap={BASE_ENVIRONMENT['ap_daily']}. Explicit inputs prevent PyMSIS historical-data retrieval and make calls repeatable without network access. PyMSIS documentation defines its first output as total mass density and requires geodetic WGS84 longitude, latitude, and altitude.", "",
        "## 3. Exponential versus empirical density", "",
        "| Altitude (km) | Exponential (kg/m³) | NRLMSISE-00 (kg/m³) | MSIS / exponential | Relative difference vs MSIS (%) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in density_rows:
        lines.append(f"| {row['altitude_km']:.0f} | {row['exponential_density_kg_m3']:.6e} | {row['nrlmsise00_total_mass_density_kg_m3']:.6e} | {row['density_ratio_msis_to_exponential']:.5g} | {row['relative_difference_percent_vs_msis']:.3f} |")
    max_difference = max(abs(row["relative_difference_percent_vs_msis"]) for row in density_rows)
    lines.extend(["", f"The largest absolute relative disagreement in this grid is {max_difference:.2f}% (computed relative to NRLMSISE-00). This measures disagreement between two models under the stated inputs; it is not an independently established error of either model. The exponential curve has one fixed scale height and cannot express location, local-time, seasonal, or activity-driven density changes.", "",
        "## 4. Solar and geomagnetic sensitivity", "",
        "| Altitude (km) | Lower solar 70/70 Ap4 | Baseline 140/140 Ap4 | Higher solar 200/200 Ap4 | Quiet Ap4 | Elevated Ap50 |",
        "|---:|---:|---:|---:|---:|---:|"])
    for altitude in ALTITUDES_KM:
        values = {}
        for row in activity_rows:
            if row["altitude_km"] == altitude:
                values[row["scenario"]] = row["density_kg_m3"]
        lines.append(f"| {altitude:.0f} | {values['lower_solar']:.4e} | {values['baseline']:.4e} | {values['higher_solar']:.4e} | {values['quiet_ap']:.4e} | {values['elevated_ap']:.4e} |")
    lines.extend(["", "Solar cases vary both daily and 81-day F10.7 together; geomagnetic cases vary daily Ap while holding solar inputs at 140/140. These are plausible controlled sensitivity inputs, not claimed observations for the selected date. The generated CSV includes the corresponding drag acceleration at a fixed 7.5 km/s relative speed. Density is time/location dependent within the orbital runs.", "",
        "## 5. Orbital decay experiments", "",
        f"The decay matrix contains {len(decay_cases)} cases at initial semimajor axes corresponding to 200, 300, 400, 500, and 600 km geocentric altitude; $e=0.001$, inclination 51.6°, RAAN 25°, argument of periapsis 40°, and true anomaly 10°. Each case uses the same 100 kg, 2 m², Cd=2.2 spacecraft, baseline controlled environment, RK45 with rtol 1e-8 and component atol [1e-7 km, 1e-10 km/s], maximum step 1800 s. A descending geocentric altitude event at 120 km terminates a run. Requested durations are recorded per altitude and actual stop times are reported per run.", "",
        "| Initial h (km) | Scenario | Actual days | Final h (km) | Final a (km) | Energy change (km²/s²) | Fitted altitude rate (km/day) | Stop |",
        "|---:|---|---:|---:|---:|---:|---:|---|"])
    for case in decay_cases:
        summary = case["summary"]
        lines.append(f"| {case['initial_geocentric_altitude_km']:.0f} | {case['scenario_id']} | {case['duration_actual_days']:.3f} | {summary['final_altitude_geocentric_km']:.3f} | {summary['final_semimajor_axis_osculating_km']:.3f} | {summary['specific_energy_change_km2_s2']:.6e} | {summary['altitude_linear_fit_rate_km_day']:.5g} | {case['stop_reason']} |")
    lines.extend(["", "Energy change uses the matching potential: point-mass energy for two-body cases and point mass plus J2 potential for J2 cases. The tabulated `a` and altitude are osculating quantities; short-period J2 terms are present. The study demonstrates relative model behavior over the simulated spans and does not predict complete lifetime.", "",
        "### Controlled activity-dependent decay at 300 km", "",
        "| Scenario | Environment inputs | Actual days | Final altitude (km) | Final a (km) | Δ total J2 energy (km²/s²) |",
        "|---|---|---:|---:|---:|---:|"])
    for case in activity_decay:
        env = case["environment"]
        lines.append(f"| {case['scenario_id']} | F10.7={env['f107_sfu']}, F10.7a={env['f107a_sfu']}, Ap={env['ap_daily']} | {case['duration_actual_days']:.3f} | {case['altitude_final_km']:.3f} | {case['final_semimajor_axis_osculating_km']:.3f} | {case['specific_total_j2_energy_change_km2_s2']:.6e} |")
    lines.extend(["", "## 6. Numerical validation", "",
        "The one-day 300 km J2 + NRLMSISE-00 convergence runs vary relative tolerance, absolute tolerance, and maximum step in separate families against a tighter RK45 reference using the same model and environment. Output-sampling sensitivity is also isolated. This is a numerical convergence check, not an independent atmosphere validation.", "",
        "| Configuration | rtol | max step (s) | Position max difference (km) | Velocity max difference (km/s) | Max relative change from initial total energy |",
        "|---|---:|---:|---:|---:|---:|"])
    for row in convergence_rows:
        if row["configuration"] == "output_sampling_only":
            continue
        lines.append(f"| {row['configuration']} | {row['rtol']:.1e} | {row['max_step_s']:.0f} | {row['position_max_difference_vs_reference_km']:.6e} | {row['velocity_max_difference_vs_reference_km_s']:.6e} | {row['maximum_relative_total_j2_energy_drift']:.6e} |")
    sampling = next(row for row in convergence_rows if row["configuration"] == "output_sampling_only")
    lines.extend(["", f"Changing output sampling from 300 s to 1800 s with the same integration tolerances and maximum step changes states at common timestamps by at most {sampling['position_max_difference_common_times_km']:.3e} km and {sampling['velocity_max_difference_common_times_km_s']:.3e} km/s. `t_eval` controls reporting samples, not RK45's internal maximum step.", "",
        "## 7. Discussion and limitations", "",
        "NRLMSISE-00 is empirical and inherits the representativeness and uncertainty of its observations and indices. Fixed F10.7/Ap scenarios omit real time-varying space weather. F10.7 uncertainty, geomagnetic-index uncertainty, Cd and projected area uncertainty, attitude-dependent geometry, winds, EOP errors, and the Earth-frame approximation all affect drag. The selected decay matrix uses a constant ballistic geometry and limited periods. It is not flight-qualified and does not support operational orbit determination.", "",
        "The exponential/MSIS difference is model disagreement, not a truth comparison. The numerical reference uses the same PyMSIS model and constants, so convergence only measures integrator sensitivity. No independent tracking-derived density or orbit solution is used here. The fixed exponential model can be matched at one altitude by construction, but this study does not recalibrate it.", "",
        "## 8. Conclusions and next work", "",
        "The simulator now has a network-independent, explicit-input NRLMSISE-00 path coupled to ECI states through a documented Earth-rotation and WGS84 conversion. Controlled experiments quantify model disagreement, solar/geomagnetic sensitivity, drag response, and finite-span orbit decay. The results support using empirical density in research simulations when its inputs are documented; they do not support lifetime certainty.", "",
        "Next validation should compare against an independently sourced historical density or precise-orbit-determination product, include formal density/drag uncertainty ensembles, improve Earth orientation with UT1-UTC and polar motion, and benchmark more than one published empirical atmosphere model.", "",
        "## Reproduction and files", "",
        "Run `python experiments/atmospheric_validation/run_atmospheric_validation.py` from `satellite-orbit-simulator/`. Inputs, package versions, output data, and configuration are in `results/atmospheric_validation_results.json`; rows are in the accompanying CSV files. Static figures are PNG and interactive plots are HTML.", "",
        "## References", "",
        "- Picone et al. (2002), NRLMSISE-00: [NASA NTRS paper](https://ntrs.nasa.gov/archive/nasa/casi.ntrs.nasa.gov/20020038771.pdf).",
        "- PyMSIS API, calculate inputs and total mass density output: [official project documentation](https://swxtrec.github.io/pymsis/reference/generated/pymsis.msis.calculate.html) and [Variable enum](https://swxtrec.github.io/pymsis/reference/generated/pymsis.Variable.html).",
        "- IERS Conventions 2010, Earth Rotation Angle relation: [Technical Note 32](https://www.iers.org/SharedDocs/Publikationen/EN/IERS/Publications/tn/TechnNote32/tn32.pdf).", ""])
    (OUTPUT_DIR.parent / "ATMOSPHERIC_MODEL_VALIDATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-computed-json", action="store_true", help="Regenerate CSV, plots, and report from existing JSON without re-running decay cases.")
    parser.add_argument("--recompute-convergence-only", action="store_true", help="Reuse existing experiment data and replace only the short numerical convergence study.")
    args = parser.parse_args()
    results_path = OUTPUT_DIR / "atmospheric_validation_results.json"
    if args.reuse_computed_json or args.recompute_convergence_only:
        payload = json.loads(results_path.read_text(encoding="utf-8"))
        if args.recompute_convergence_only:
            payload["numerical_convergence"] = run_numerical_convergence()
            payload["metadata"]["convergence_study"] = "isolated rtol, atol, max_step sweeps; one-day duration; tighter RK45 reference"
        write_outputs(payload)
        return
    metadata = {
        "execution_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "software": {
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "scipy": version("scipy"),
            "pymsis": version("pymsis"),
        },
        "model": "NRLMSISE-00 via PyMSIS version=0; Variable.MASS_DENSITY total mass density kg/m^3",
        "earth_orientation": "IERS ERA relation, UT1 approximated by UTC; no polar motion or precession/nutation",
        "wgs84": {"semi_major_axis_km": 6378.137, "flattening": 1.0 / 298.257223563},
        "epoch_utc": EPOCH.isoformat(),
        "baseline_environment": BASE_ENVIRONMENT,
        "controlled_activity_inputs_hypothetical": True,
        "spacecraft": {"mass_kg": SPACECRAFT.mass_kg, "reference_area_m2": SPACECRAFT.reference_area_m2, "drag_coefficient": SPACECRAFT.drag_coefficient},
        "stop_altitude_geocentric_km": STOP_ALTITUDE_KM,
        "density_comparison_altitudes_geodetic_km": list(ALTITUDES_KM),
        "decay_altitudes_geocentric_km": list(DECAY_ALTITUDES_KM),
        "decay_requested_days_by_altitude": {str(key): value for key, value in DECAY_DAYS_BY_ALTITUDE.items()},
    }
    density_rows = sample_density_comparison()
    activity_rows = sample_activity_sensitivity()
    decay_cases, decay_rows = run_decay_cases()
    activity_decay = run_activity_decay()
    convergence_rows = run_numerical_convergence()
    payload = {
        "metadata": metadata,
        "density_comparison": density_rows,
        "activity_sensitivity": activity_rows,
        "orbital_decay_cases": decay_cases,
        "activity_dependent_decay": activity_decay,
        "numerical_convergence": convergence_rows,
    }
    write_outputs(payload)


def write_outputs(payload: dict[str, object]) -> None:
    metadata = payload["metadata"]
    density_rows = payload["density_comparison"]
    activity_rows = payload["activity_sensitivity"]
    decay_cases = payload["orbital_decay_cases"]
    activity_decay = payload["activity_dependent_decay"]
    convergence_rows = payload["numerical_convergence"]
    decay_rows = payload.get("orbital_decay_timeseries")
    if decay_rows is None:
        # The summary JSON is compact; recover the already generated timeseries
        # CSV so figures can be rebuilt without repeating expensive integrations.
        with (OUTPUT_DIR / "orbital_decay_timeseries.csv").open(newline="", encoding="utf-8") as stream:
            decay_rows = list(csv.DictReader(stream))
        for row in decay_rows:
            for key in ("time_s", "initial_altitude_km", "altitude_geocentric_km", "semimajor_axis_osculating_km", "eccentricity_osculating", "orbital_period_osculating_s", "specific_point_mass_energy_km2_s2", "specific_total_j2_energy_km2_s2", "density_used_kg_m3", "drag_acceleration_magnitude_km_s2"):
                value = row.get(key)
                row[key] = None if value in ("", "None") else float(value)
    results_path = OUTPUT_DIR / "atmospheric_validation_results.json"
    results_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    _write_csv(OUTPUT_DIR / "density_comparison.csv", density_rows)
    _write_csv(OUTPUT_DIR / "activity_sensitivity.csv", activity_rows)
    _write_csv(OUTPUT_DIR / "orbital_decay_summary.csv", [
        {**case, "summary": json.dumps(case["summary"]), "spacecraft": json.dumps(case["spacecraft"]), "environment": json.dumps(case["environment"])}
        for case in decay_cases
    ])
    _write_csv(OUTPUT_DIR / "orbital_decay_timeseries.csv", decay_rows)
    _write_csv(OUTPUT_DIR / "activity_decay_summary.csv", activity_decay)
    _write_csv(OUTPUT_DIR / "numerical_convergence.csv", convergence_rows)
    _write_plots(density_rows, activity_rows, decay_rows, convergence_rows)
    write_report(metadata, density_rows, activity_rows, decay_cases, activity_decay, convergence_rows)
    print(f"Wrote atmospheric validation artifacts under {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
