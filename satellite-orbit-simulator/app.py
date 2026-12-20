from __future__ import annotations

from datetime import date, datetime, time, timezone
import os
from pathlib import Path
import time as wall_time

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from simulation.atmosphere import (
    DragProperties,
    ExponentialAtmosphere,
    NRLMSISE00Atmosphere,
)
from simulation.analysis import (
    compare_trajectories,
    export_payload,
    records_to_csv,
    trajectory_diagnostics,
    trajectory_records,
)
from simulation.configuration import EARTH_RADIUS_KM, validate_orbit_inputs as _validate_orbit_inputs
from simulation.integrator import propagate_orbit
from simulation.orbital_elements import orbital_elements_to_state
from simulation.physics import J2_EARTH, MU_EARTH
from simulation.visualization import (
    orbit_scene_figure,
    trajectory_history_figures,
    trajectory_separation_figure,
)

PLAYBACK_SPEEDS = {
    "0.5x": 2000,
    "1x": 1000,
    "2x": 500,
    "4x": 250,
}


def _orbital_period(a_km: float) -> float:
    """Return the orbital period in seconds using the Kepler relation."""
    return 2.0 * np.pi * np.sqrt(a_km**3 / MU_EARTH)


def plot_chart(figure, *, width):
    """Use line patterns as well as luminance to distinguish data series."""
    patterns = ("solid", "dash", "dot", "dashdot", "longdash", "longdashdot")
    for index, trace in enumerate(figure.data):
        if trace.type == "scatter":
            trace.line.dash = patterns[index % len(patterns)]
    st.plotly_chart(figure, width=width)


st.set_page_config(page_title="Satellite Orbit Simulator", layout="wide")
# Keep embedded Plotly controls and Streamlit status colors achromatic.
st.html("""
<style>
[data-testid='stAlert'], iframe, [data-testid='stPlotlyChart'] {filter:grayscale(1)}
[data-testid='stMainBlockContainer'] {padding:3.7rem clamp(1rem,3vw,3.25rem) 2rem}
[data-testid='stSidebarUserContent'] {padding-top:3.5rem}
[data-testid='stMetricValue'] {font:500 1.2rem ui-monospace,Consolas,monospace}
[data-testid='stExpander'] details {border:0;border-top:1px solid #363636;border-radius:0}
.run-heading {display:flex;align-items:baseline;justify-content:space-between;
              flex-wrap:wrap;gap:.4rem;border-bottom:1px solid #444;padding-bottom:.65rem}
.run-heading strong {font-size:1.25rem;font-weight:550;letter-spacing:-.02em}
.run-heading span,.reading small {color:#aaa;font-size:.82rem}
.reading {display:flex;align-items:baseline;justify-content:space-between;
          gap:.5rem;border-bottom:1px solid #303030;padding:.56rem 0;flex-wrap:wrap}
.reading span {color:#ccc;font-size:.88rem}
.reading b {font:500 1rem ui-monospace,Consolas,monospace;white-space:nowrap}
</style>
""")
PROJECT = Path(__file__).resolve().parent
workspace_view = st.sidebar.selectbox("Workspace", ["Orbit Simulator", "Mission Analytics", "Mission Health / Anomaly Detection"])
if workspace_view == "Mission Health / Anomaly Detection":
    import json

    import pyarrow.parquet as pq
    from anomaly_detection.evaluation import METHODS

    st.title("Mission Health / Anomaly Detection")
    st.caption("Synthetic anomaly benchmark only; highlighted intervals are injected observations, not real satellite faults.")
    result_root = Path(os.environ.get(
        "SATELLITE_ANOMALY_RESULTS_ROOT", str(PROJECT / "experiments/anomaly_detection/results")
    )).expanduser()
    manifest_path = result_root / "experiment_manifest.json"
    if not manifest_path.exists():
        st.info("No completed anomaly experiment found. Run `python -m anomaly_detection.cli run` from the project root.")
    else:
        experiment = json.loads(manifest_path.read_text(encoding="utf-8"))
        metrics = json.loads((result_root / "metrics.json").read_text(encoding="utf-8"))
        predictions = pq.read_table(result_root / "predictions.parquet").to_pylist()
        events_path = Path(experiment["artifacts"]["dataset"]["events"].replace(chr(92), "/"))
        if not events_path.is_absolute():
            output_relative = result_root / events_path
            project_relative = Path(__file__).resolve().parent / events_path
            events_path = output_relative if output_relative.exists() else project_relative
        events = pq.read_table(events_path).to_pylist()
        test_runs = [s for s in experiment["scenarios"] if s["dataset_split"] == "test"]
        simulation_ids = [s["simulation_id"] for s in test_runs]
        selected_simulation = st.selectbox("Held-out simulation run", simulation_ids)
        run_predictions = [r for r in predictions if r["simulation_id"] == selected_simulation]
        variants = sorted({r["variant_id"] for r in run_predictions})
        selected_variant = st.selectbox("Observation sequence", variants)
        method = st.selectbox("Detector", METHODS, index=METHODS.index("random_forest"))
        selected_rows = sorted([r for r in run_predictions if r["variant_id"] == selected_variant], key=lambda r: r["elapsed_time_s"])
        selected_events = [e for e in events if e["simulation_id"] == selected_simulation and e["variant_id"] == selected_variant]
        overview, scores_tab, evaluation_tab, provenance_tab = st.tabs(["Telemetry", "Scores and events", "Evaluation", "Provenance"])
        with overview:
            if selected_rows:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=[r["elapsed_time_s"] for r in selected_rows], y=[r["truth_altitude_km"] for r in selected_rows], name="Physical truth (audit only)", mode="lines"))
                fig.add_trace(go.Scatter(x=[r["elapsed_time_s"] for r in selected_rows], y=[r["altitude_observed_km"] for r in selected_rows], name="Observed altitude", mode="lines+markers"))
                fig.update_layout(title="Measured and physical-reference altitude", xaxis_title="Elapsed time (s)", yaxis_title="Altitude (km)", template="plotly_white")
                for event in selected_events:
                    fig.add_vrect(x0=event["start_time_s"], x1=event["end_time_s"], fillcolor="#bbbbbb", opacity=.18, line_width=0,
                                  annotation_text=f"Injected: {event['anomaly_type']}", annotation_position="top left")
                plot_chart(fig, width="stretch")
                st.metric("Point recall", f"{metrics['point_level'][method]['recall']:.3f}")
                st.metric("False-positive rate", f"{metrics['point_level'][method]['false_positive_rate']:.3f}")
                st.dataframe(selected_rows, width="stretch")
        with scores_tab:
            if selected_rows:
                score_fig = go.Figure()
                score_fig.add_trace(go.Scatter(x=[r["elapsed_time_s"] for r in selected_rows],
                    y=[r[f"anomaly_score_{method}"] for r in selected_rows], name=f"{method} score", mode="lines"))
                score_fig.add_trace(go.Scatter(x=[r["elapsed_time_s"] for r in selected_rows],
                    y=[float(r[f"predicted_anomaly_{method}"]) for r in selected_rows], name="Predicted alarm", yaxis="y2", mode="lines"))
                score_fig.update_layout(title="Detector score and predicted alarms (score is not a probability)",
                    xaxis_title="Elapsed time (s)", yaxis_title="Anomaly score", yaxis2={"title":"Alarm", "overlaying":"y", "side":"right", "range":[-0.05,1.05]})
                for event in selected_events:
                    score_fig.add_vrect(x0=event["start_time_s"], x1=event["end_time_s"], fillcolor="#bbbbbb", opacity=.18, line_width=0)
                plot_chart(score_fig, width="stretch")
            st.subheader("Injected event ground truth")
            st.dataframe(selected_events, width="stretch")
        with evaluation_tab:
            metrics_rows = [{"detector": key, **value,
                             "event_recall": metrics["event_level"][key]["event_recall"],
                             "mean_detection_delay_s": metrics["event_level"][key]["mean_detection_delay_s"]}
                            for key, value in metrics["point_level"].items()]
            st.dataframe(metrics_rows, width="stretch")
            cm = metrics["point_level"][method]["confusion_matrix"]
            cm_fig = go.Figure(data=go.Heatmap(z=cm, x=["Predicted normal", "Predicted anomaly"],
                y=["True normal", "True anomaly"], text=cm, texttemplate="%{text}", colorscale="Greys"))
            cm_fig.update_layout(title=f"{method} held-out confusion matrix")
            plot_chart(cm_fig, width="stretch")
            st.dataframe([{"anomaly_family": family, **value}
                for family, value in metrics["by_anomaly_family"][method].items()], width="stretch")
        with provenance_tab:
            st.json({"dataset_id": experiment["dataset_id"], "dataset_schema_version": experiment["dataset_schema_version"],
                     "seed": experiment["seed"], "simulation_count": experiment["simulation_count"],
                     "observation_count": experiment["observation_count"], "event_count": experiment["event_count"],
                     "split_check": experiment["split_check"], "software_versions": experiment["software_versions"],
                     "model": experiment["model_configuration"]["model_results"].get(method),
                     "threshold_policy": experiment["model_configuration"]["threshold_policy"],
                     "feature_names": experiment["model_configuration"]["feature_names"]})
    st.stop()
if workspace_view == "Mission Analytics":
    import json

    from telemetry.analytics import run_analytics, run_detail
    from telemetry.pipeline import completed_runs

    st.title("Mission Analytics")
    st.caption("Inspect completed local simulation telemetry. Incomplete and failed runs are not presented as valid telemetry.")
    analytics_root = Path(os.environ.get(
        "SATELLITE_MISSION_ANALYTICS_ROOT", str(PROJECT / "experiments/mission_analytics/results")
    )).expanduser()
    runs = completed_runs(analytics_root)
    if not runs:
        st.info("No completed telemetry runs found. Run `python experiments/mission_analytics/run_demo.py` to generate the demonstration data.")
    else:
        labels = {r["run_id"]: f"{r['force_model']} | drag={r['drag_enabled']} | {r['run_id']}" for r in runs}
        selected = st.multiselect("Compare completed runs", list(labels), default=list(labels))
        records_by_run = {run_id: run_detail(analytics_root / "mission_analytics.duckdb", run_id) for run_id in selected}
        plot_tab, metrics_tab, quality_tab, operations_tab = st.tabs(["Telemetry plots", "Run parameters", "Data quality", "SQL & execution"])
        with plot_tab:
            metric = st.selectbox("Telemetry quantity", ["altitude_km", "speed_km_s", "semimajor_axis_km", "eccentricity", "inclination_deg", "atmospheric_density_kg_m3"])
            fig = go.Figure()
            for run_id, records in records_by_run.items():
                fig.add_trace(go.Scatter(x=[r["elapsed_time_s"] / 3600 for r in records], y=[r[metric] for r in records], mode="lines", name=labels[run_id]))
            fig.update_layout(xaxis_title="Elapsed time (hours)", yaxis_title=metric, legend_title="Configuration")
            plot_chart(fig, width="stretch")
            st.dataframe([{ "run_id": run_id, "rows": len(rows), "initial_altitude_km": rows[0]["altitude_km"], "final_altitude_km": rows[-1]["altitude_km"], "specific_energy_change_km2_s2": rows[-1]["specific_energy_km2_s2"]-rows[0]["specific_energy_km2_s2"] } for run_id, rows in records_by_run.items()], width="stretch")
            if selected:
                st.dataframe(records_by_run[selected[0]], width="stretch")
        with metrics_tab:
            chosen = st.selectbox("Inspect configuration", selected or list(labels))
            metadata = next(r for r in runs if r["run_id"] == chosen)
            config_json = metadata["config_json"]
            st.json(json.loads(config_json) if isinstance(config_json, str) else config_json)
            st.caption(f"Parquet: {metadata['telemetry_path']}")
        with quality_tab:
            chosen = st.selectbox("Validation result", selected or list(labels), key="validation_run")
            validation = next(r for r in runs if r["run_id"] == chosen)["validation_json"]
            st.json(json.loads(validation) if isinstance(validation, str) else validation)
        with operations_tab:
            st.json(run_analytics(analytics_root / "mission_analytics.duckdb"))
            failures_dir = analytics_root / "failures"
            failures = sorted(failures_dir.glob("*.json")) if failures_dir.exists() else []
            st.subheader("Failed attempts")
            if failures:
                for failure in failures:
                    with st.expander(failure.name):
                        st.json(json.loads(failure.read_text(encoding="utf-8")))
            else:
                st.write("No recorded failed runs.")
    st.stop()
if "orbit_cache" not in st.session_state:
    st.session_state.orbit_cache = None
if "timeline_index" not in st.session_state:
    st.session_state.timeline_index = 0
if "playback_speed" not in st.session_state:
    st.session_state.playback_speed = "1x"

with st.sidebar:
    with st.expander("Initial orbit", expanded=True):
        a_km = st.number_input("Semi-major axis (km)", value=7000.0, min_value=1000.0, step=100.0)
        e_value = st.number_input("Eccentricity", value=0.001, format="%.6f", min_value=0.0, max_value=0.999999, step=0.001)
        i_deg = st.number_input("Inclination (deg)", value=51.6, min_value=0.0, max_value=180.0, step=0.1)
    with st.expander("Orientation & phase"):
        raan_deg = st.number_input("RAAN (deg)", value=0.0, min_value=0.0, max_value=360.0, step=1.0)
        omega_deg = st.number_input("Argument of periapsis (deg)", value=0.0, min_value=0.0, max_value=360.0, step=1.0)
        nu_deg = st.number_input("True anomaly (deg)", value=0.0, min_value=0.0, max_value=360.0, step=1.0)
    with st.expander("Propagation", expanded=True):
        duration = st.number_input("Simulation duration (s)", value=5400.0, min_value=1.0, step=10.0)
        time_step = st.number_input("Maximum output interval (s)", value=30.0, min_value=0.1, step=1.0)
        force_model = st.selectbox(
            "Gravity model",
            options=["two_body", "j2"],
            format_func=lambda value: "Two body" if value == "two_body" else "Two body + J2",
            help="J2 assumes an Earth-centered inertial frame whose z axis follows Earth's symmetry axis.",
        )
    with st.expander("Solver settings"):
        method = st.selectbox("Integration method", ["RK45", "DOP853", "Radau"], index=0)
        rtol = st.selectbox("Relative tolerance", [1e-6, 1e-8, 1e-9, 1e-10, 1e-12], index=2,
                            format_func=lambda value: f"{value:.0e}",
                            help="solve_ivp relative error tolerance")
        atol = st.selectbox("Absolute tolerance", [1e-9, 1e-12, 1e-13, 1e-14], index=1,
                            format_func=lambda value: f"{value:.0e}",
                            help="Scalar tolerance applied to km and km/s state components")
        constrain_max_step = st.checkbox("Limit internal integration step", value=False)
        max_step_s = (st.number_input("Maximum internal step (s)", value=120.0,
                                       min_value=0.1, step=10.0) if constrain_max_step else None)
    with st.expander("Perturbations", expanded=True):
        comparison_mode = st.selectbox(
            "Matched comparison",
            ["None", "Two-body vs J2", "Drag enabled vs disabled"],
            help="The alternative run shares the same state, output grid, epoch, and solver controls.",
        )
        drag_enabled = st.checkbox("Include atmospheric drag", value=False)
        drag_controls_enabled = drag_enabled or comparison_mode == "Drag enabled vs disabled"
        if drag_controls_enabled:
            atmosphere_choice = st.selectbox("Atmosphere model", options=["Exponential", "NRLMSISE-00"])
            drag_mass_kg = st.number_input("Spacecraft mass (kg)", value=100.0, min_value=0.001, step=1.0)
            drag_area_m2 = st.number_input("Reference area (m²)", value=2.0, min_value=0.001, step=0.1)
            drag_coefficient = st.number_input("Drag coefficient", value=2.2, min_value=0.001, step=0.1)
            if atmosphere_choice == "NRLMSISE-00":
                st.caption("Use explicit environmental indices for a repeatable, offline NRLMSISE-00 run.")
                epoch_date = st.date_input("Atmosphere epoch (UTC)", value=date(2024, 3, 20))
                epoch_time = st.time_input("Epoch time (UTC)", value=time(12, 0))
                f107_sfu = st.number_input("Previous-day F10.7 (sfu)", value=140.0, min_value=0.001, max_value=500.0, step=1.0)
                f107a_sfu = st.number_input("81-day mean F10.7a (sfu)", value=140.0, min_value=0.001, max_value=500.0, step=1.0)
                ap_daily = st.number_input("Daily Ap index", value=4.0, min_value=0.0, max_value=400.0, step=1.0)

    submitted = st.button("Generate Orbit", type="primary", width="stretch")

if submitted or st.session_state.orbit_cache is None:
    errors = _validate_orbit_inputs(a_km, e_value, i_deg, raan_deg, omega_deg, nu_deg, duration, time_step)
    if errors:
        st.error("Input validation failed:")
        for error in errors:
            st.write(f"- {error}")
        st.stop()

    if drag_controls_enabled and atmosphere_choice == "Exponential":
        initial_perigee_altitude_km = a_km * (1.0 - e_value) - EARTH_RADIUS_KM
        initial_apogee_altitude_km = a_km * (1.0 + e_value) - EARTH_RADIUS_KM
        if initial_perigee_altitude_km < 100.0 or initial_apogee_altitude_km > 1000.0:
            st.error("The initial orbit's full altitude range must remain within the exponential model's 100–1000 km domain.")
            st.stop()

    try:
        initial_state = orbital_elements_to_state(a_km, e_value, i_deg, raan_deg, omega_deg, nu_deg)
        comparison_drag_properties = None
        comparison_atmosphere_model = None
        epoch_utc = None
        if drag_controls_enabled:
            comparison_drag_properties = DragProperties(
                mass_kg=drag_mass_kg,
                reference_area_m2=drag_area_m2,
                drag_coefficient=drag_coefficient,
            )
            if atmosphere_choice == "NRLMSISE-00":
                epoch_utc = datetime.combine(epoch_date, epoch_time, tzinfo=timezone.utc)
                comparison_atmosphere_model = NRLMSISE00Atmosphere(
                    epoch_utc=epoch_utc,
                    f107_sfu=f107_sfu,
                    f107a_sfu=f107a_sfu,
                    ap_daily=ap_daily,
                )
            else:
                comparison_atmosphere_model = ExponentialAtmosphere()
        drag_properties = comparison_drag_properties if drag_enabled else None
        atmosphere_model = comparison_atmosphere_model if drag_enabled else None
        solver_configuration = {
            "force_model": force_model,
            "method": method,
            "rtol": float(rtol),
            "atol": float(atol),
            "max_step": float(max_step_s) if max_step_s is not None else float("inf"),
            "drag_properties": drag_properties,
            "atmosphere_model": atmosphere_model,
        }
        propagation_started = wall_time.perf_counter()
        times, states = propagate_orbit(
            initial_state,
            duration,
            time_step,
            **solver_configuration,
        )
        propagation_runtime_s = wall_time.perf_counter() - propagation_started
        comparison_states = None
        comparison = None
        if comparison_mode != "None":
            comparison_force_model = force_model
            comparison_drag_enabled = drag_enabled
            comparison_props = drag_properties
            comparison_atmosphere = atmosphere_model
            if comparison_mode == "Two-body vs J2":
                comparison_force_model = "j2" if force_model == "two_body" else "two_body"
            else:
                comparison_drag_enabled = not drag_enabled
                comparison_props = comparison_drag_properties if comparison_drag_enabled else None
                comparison_atmosphere = comparison_atmosphere_model if comparison_drag_enabled else None
            if comparison_mode == "Two-body vs J2":
                comparison_props = drag_properties
                comparison_atmosphere = atmosphere_model
            comparison_started = wall_time.perf_counter()
            comparison_times, comparison_states = propagate_orbit(
                initial_state, duration, time_step,
                **{**solver_configuration, "force_model": comparison_force_model,
                   "drag_properties": comparison_props, "atmosphere_model": comparison_atmosphere},
            )
            if not np.array_equal(times, comparison_times):
                raise RuntimeError("matched comparison returned different output timestamps")
            comparison = compare_trajectories(times, states, comparison_states)
            comparison.update({
                "mode": comparison_mode,
                "reference_force_model": force_model,
                "comparison_force_model": comparison_force_model,
                "reference_drag_enabled": bool(drag_enabled),
                "comparison_drag_enabled": bool(comparison_drag_enabled),
                "description": (f"{force_model} gravity, drag={drag_enabled} versus "
                                f"{comparison_force_model} gravity, drag={comparison_drag_enabled}"),
                "runtime_s": wall_time.perf_counter() - comparison_started,
            })
        configuration = {
            "actual_output_step_s": float(times[1] - times[0]),
            "comparison_atmosphere": type(comparison_atmosphere_model).__name__ if comparison_atmosphere_model else None,
            "space_weather": ({"f107_sfu": f107_sfu, "f107a_sfu": f107a_sfu,
                               "ap_daily": ap_daily} if epoch_utc else None),
            "initial_orbital_elements": {
                "semimajor_axis_km": float(a_km), "eccentricity": float(e_value),
                "inclination_deg": float(i_deg), "raan_deg": float(raan_deg),
                "argument_of_periapsis_deg": float(omega_deg), "true_anomaly_deg": float(nu_deg),
            },
            "force_model": force_model, "drag_enabled": bool(drag_enabled),
            "atmosphere_model": type(atmosphere_model).__name__ if atmosphere_model else None,
            "spacecraft": ({"mass_kg": float(drag_mass_kg), "reference_area_m2": float(drag_area_m2),
                            "drag_coefficient": float(drag_coefficient)} if comparison_drag_properties else None),
            "epoch_utc": epoch_utc.isoformat() if epoch_utc else None,
            "duration_s": float(duration), "output_step_s": float(time_step),
            "method": method, "rtol": float(rtol), "atol": float(atol),
            "max_step_s": float(max_step_s) if max_step_s is not None else None,
            "comparison_mode": comparison_mode,
            "earth_constants": {"mu_km3_s2": MU_EARTH, "j2": J2_EARTH,
                                "reference_radius_km": EARTH_RADIUS_KM},
            "runtime_s": propagation_runtime_s,
            "comparison": comparison,
        }
        records = trajectory_records(
            times, states, force_model=force_model,
            drag_properties=drag_properties, atmosphere_model=atmosphere_model,
        )
        diagnostics = trajectory_diagnostics(
            records, force_model=force_model, drag_enabled=drag_enabled,
        )
    except Exception as exc:  # pragma: no cover - UI error handling path
        st.error(f"Simulation failed: {exc}")
        st.stop()

    st.session_state.orbit_cache = {
        "configuration": configuration,
        "a_km": float(a_km),
        "initial_state": initial_state.copy(),
        "times": times.copy(),
        "states": states.copy(),
        "duration": float(duration),
        "time_step": float(time_step),
        "force_model": force_model,
        "drag_properties": drag_properties,
        "atmosphere_model": atmosphere_model,
        "comparison_states": comparison_states.copy() if comparison_states is not None else None,
        "comparison": comparison,
        "records": records,
        "diagnostics": diagnostics,
    }
    st.session_state.timeline_index = 0
    st.session_state.playback_speed = "1x"

orbit_cache = st.session_state.orbit_cache
if orbit_cache is None:
    st.info("Configure the orbit and click Generate Orbit to view the propagated trajectory.")
    st.stop()

initial_state = orbit_cache["initial_state"]
times = orbit_cache["times"]
states = orbit_cache["states"]
final_state = states[-1]
orbital_period = _orbital_period(orbit_cache["a_km"])
submitted_config = orbit_cache["configuration"]
gravity = "Two-body" if orbit_cache["force_model"] == "two_body" else "Two-body + J₂"
if orbit_cache["drag_properties"] is not None:
    gravity += " + drag"
st.html(
    '<div class="run-heading"><strong>Orbit propagation</strong>'
    f'<span>{gravity} &nbsp; / &nbsp; {submitted_config["method"]} &nbsp; / &nbsp; '
    f'{times[-1]:,.1f} s &nbsp; / &nbsp; {len(times):,} samples</span></div>'
)


def reset_timeline():
    st.session_state.timeline_index = 0


scene, controls = st.columns([2.4, 1], gap="medium")
current = orbit_cache["records"][st.session_state.timeline_index]
controls.metric("Snapshot", f"{current['elapsed_time_s']:,.1f} s")
readings = [
    ("Altitude", f"{current['altitude_km']:,.2f}", "km"),
    ("Speed", f"{current['speed_km_s']:.4f}", "km/s"),
    ("Initial period", f"{orbital_period/60:.2f}", "min"),
    ("Specific energy", f"{current['specific_energy_km2_s2']:.4f}", "km²/s²"),
]
if orbit_cache["comparison"] is not None:
    peak = orbit_cache["comparison"]["max_position_separation_km"]
    readings.append(("Peak separation", f"{peak:.4g}", "km"))
controls.html("".join(
    f'<div class="reading"><span>{label}</span><b>{value} <small>{unit}</small></b></div>'
    for label, value, unit in readings
))

timeline_index = controls.slider(
    "Timeline",
    min_value=0,
    max_value=max(len(times) - 1, 0),
    key="timeline_index",
    help="Select the propagated sample used for the snapshot metrics.",
)

playback_speed_label = controls.selectbox(
    "Playback speed", options=list(PLAYBACK_SPEEDS), key="playback_speed",
)
controls.button("Reset animation", on_click=reset_timeline)
controls.caption("Play moves the marker. Timeline selects the sample shown here.")
current_state = states[timeline_index]
current_position = current_state[:3]
current_distance = float(np.linalg.norm(current_position))

fig = orbit_scene_figure(
    states,
    times,
    initial_state,
    speed_ms=PLAYBACK_SPEEDS[playback_speed_label],
    selected_frame=timeline_index,
)
with scene:
    # Embed Plotly with frame registration and offline JavaScript.
    st.iframe(fig.to_html(include_plotlyjs=True, full_html=False, auto_play=False,
                                config={"displaylogo": False, "responsive": True}), height=550)

st.markdown("**State vectors** &nbsp; · &nbsp; Earth-centered inertial frame")
st.dataframe([
    {"State": label, **dict(zip(("x (km)", "y (km)", "z (km)", "vx (km/s)", "vy (km/s)", "vz (km/s)"), row))}
    for label, row in [("Initial", initial_state), ("Snapshot", current_state), ("Final", final_state)]
], hide_index=True, width="stretch")
st.caption(
    f"Radius {current_distance:,.3f} km · Initial period {orbital_period:,.2f} s · "
    f"rtol {submitted_config['rtol']:.1e} · atol {submitted_config['atol']:.1e}"
)

current_record = orbit_cache["records"][timeline_index]
if orbit_cache["drag_properties"] is not None:
    st.subheader("Atmospheric drag at selected sample")
    metric1, metric2 = st.columns(2)
    metric1.metric("Density", f"{current_record['atmospheric_density_kg_m3']:.4e} kg/m³")
    metric2.metric("Drag acceleration", f"{current_record['drag_acceleration_km_s2']:.4e} km/s²")

diagnostics = orbit_cache["diagnostics"]
diagnostic_tabs = st.tabs(["Time histories", "Orbital elements", "Conservation diagnostics", "Comparison and export"])
history_figures = trajectory_history_figures(
    orbit_cache["records"], drag_enabled=orbit_cache["drag_properties"] is not None
)
with diagnostic_tabs[0]:
    plot_chart(history_figures["altitude"], width="stretch")
    plot_chart(history_figures["speed"], width="stretch")
    if orbit_cache["drag_properties"] is not None:
        plot_chart(history_figures["density"], width="stretch")
        plot_chart(history_figures["drag_acceleration"], width="stretch")
    plot_chart(history_figures["radius"], width="stretch")
with diagnostic_tabs[1]:
    st.caption("Classical elements are osculating values computed from each Cartesian sample; undefined angles remain null.")
    plot_chart(history_figures["semimajor_axis"], width="stretch")
    plot_chart(history_figures["eccentricity"], width="stretch")
    plot_chart(history_figures["inclination"], width="stretch")
    plot_chart(history_figures["raan"], width="stretch")
    plot_chart(history_figures["argument_of_periapsis"], width="stretch")
    plot_chart(history_figures["periapsis_altitude"], width="stretch")
    plot_chart(history_figures["apoapsis_altitude"], width="stretch")
    plot_chart(history_figures["period"], width="stretch")
with diagnostic_tabs[2]:
    st.write(diagnostics["energy_interpretation"])
    st.write(diagnostics["hz_interpretation"])
    st.write(diagnostics["h_magnitude_interpretation"])
    diagnostic_columns = st.columns(3)
    diagnostic_columns[0].metric("Maximum |Δ specific energy|", f"{diagnostics['max_absolute_energy_change_km2_s2']:.3e} km²/s²")
    energy_relative = diagnostics["max_relative_energy_change"]
    diagnostic_columns[1].metric("Max relative energy change", "undefined" if energy_relative is None else f"{energy_relative:.3e}")
    hz_relative = diagnostics["max_relative_hz_change"]
    diagnostic_columns[2].metric("Max relative h_z change", "undefined" if hz_relative is None else f"{hz_relative:.3e}")
    plot_chart(history_figures["energy_change"], width="stretch")
    plot_chart(history_figures["axial_momentum_change"], width="stretch")
with diagnostic_tabs[3]:
    if orbit_cache["comparison_states"] is not None:
        comparison = orbit_cache["comparison"]
        st.subheader("Matched configuration comparison")
        st.caption("Signed differences use comparison minus reference. Both runs share the initial state, grid, epoch and solver settings.")
        st.dataframe([comparison], width="stretch")
        comparison_figure = trajectory_separation_figure(
            times, states, orbit_cache["comparison_states"],
            reference_name=f"{comparison['reference_force_model']} / drag={comparison['reference_drag_enabled']}",
            comparison_name=f"{comparison['comparison_force_model']} / drag={comparison['comparison_drag_enabled']}",
        )
        plot_chart(comparison_figure, width="stretch")
    else:
        st.info("Choose a matched comparison in the sidebar and rerun to calculate configuration differences.")
    st.download_button(
        "Download trajectory CSV", records_to_csv(orbit_cache["records"]),
        file_name="orbit_trajectory.csv", mime="text/csv",
    )
    st.download_button(
        "Download configuration and diagnostics JSON",
        export_payload(submitted_config, orbit_cache["records"], diagnostics, orbit_cache["comparison"]),
        file_name="orbit_simulation.json", mime="application/json",
    )
