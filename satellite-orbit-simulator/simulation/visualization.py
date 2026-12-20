"""Plotly time-history builders kept separate from the Streamlit interface."""
from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import numpy as np


def earth_surface_mesh(radius_km: float = 6371.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not np.isfinite(radius_km) or radius_km <= 0.0:
        raise ValueError("radius_km must be positive and finite")
    u, v = np.mgrid[0 : 2 * np.pi : 60j, 0 : np.pi : 40j]
    return (radius_km * np.cos(u) * np.sin(v),
            radius_km * np.sin(u) * np.sin(v), radius_km * np.cos(v))


def orbit_scene_figure(states: np.ndarray, times_s: np.ndarray, initial_state: np.ndarray, *,
                       speed_ms: int, selected_frame: int = 0,
                       earth_radius_km: float = 6371.0, max_frames: int = 240) -> go.Figure:
    """Build the 3D orbit scene and sampled animation while honoring selected state."""
    state_values = np.asarray(states, dtype=float)
    times = np.asarray(times_s, dtype=float)
    initial = np.asarray(initial_state, dtype=float)
    if state_values.ndim != 2 or state_values.shape[1] != 6 or len(times) != len(state_values) or not len(times):
        raise ValueError("states and times must have matching nonempty samples")
    if initial.shape != (6,) or not np.all(np.isfinite(state_values)) or not np.all(np.isfinite(times)) or not np.all(np.isfinite(initial)):
        raise ValueError("orbit scene states and timestamps must be finite and well shaped")
    if not isinstance(max_frames, int) or max_frames < 1:
        raise ValueError("max_frames must be a positive integer")
    selected = max(0, min(int(selected_frame), len(times) - 1))
    positions = state_values[:, :3]
    radius = np.linalg.norm(positions, axis=1)
    extent = max(earth_radius_km * 1.5, float(np.max(radius)) * 1.25)
    x_surface, y_surface, z_surface = earth_surface_mesh(earth_radius_km)
    x, y, z = positions.T
    earth = go.Surface(x=x_surface, y=y_surface, z=z_surface, opacity=0.76,
                       colorscale=[[0, "#999999"], [1, "#303030"]],
                       showscale=False, hoverinfo="skip", name="Earth")
    orbit = go.Scatter3d(x=x, y=y, z=z, mode="lines", line={"color": "#bbbbbb", "width": 4, "dash": "dash"}, name="Orbit")
    start = go.Scatter3d(x=[initial[0]], y=[initial[1]], z=[initial[2]], mode="markers",
                         marker={"size": 7, "symbol": "diamond-open", "color": "#eeeeee"}, name="Initial")
    trail = go.Scatter3d(x=x[:selected + 1], y=y[:selected + 1], z=z[:selected + 1], mode="lines",
                         line={"color": "#ffffff", "width": 4}, name="Track")
    marker = go.Scatter3d(x=[x[selected]], y=[y[selected]], z=[z[selected]], mode="markers",
                          marker={"size": 9, "color": "#ffffff", "line": {"color": "#111111", "width": 2}}, name="Satellite")
    frame_indices = np.unique(np.linspace(0, len(times) - 1, min(len(times), max_frames), dtype=int))
    frames = []
    steps = []
    for raw_index in frame_indices:
        index = int(raw_index)
        frames.append(go.Frame(data=[
            go.Scatter3d(x=x[:index + 1], y=y[:index + 1], z=z[:index + 1], mode="lines",
                          line={"color": "#ffffff", "width": 4}),
            go.Scatter3d(x=[x[index]], y=[y[index]], z=[z[index]], mode="markers",
                          marker={"size": 9, "color": "#ffffff", "line": {"color": "#111111", "width": 2}}),
        ], traces=[3, 4], name=str(index)))
        steps.append({"method": "animate", "args": [[str(index)], {"mode": "immediate",
            "frame": {"duration": speed_ms, "redraw": True}, "transition": {"duration": 0}}],
            "label": f"{times[index]:g}"})
    active = int(np.argmin(np.abs(frame_indices - selected)))
    figure = go.Figure(data=[earth, orbit, start, trail, marker], frames=frames)
    figure.update_layout(
        height=530, paper_bgcolor="#080808", font={"color": "#f0f0f0"},
        template="plotly_dark", scene_camera={"eye": {"x": 0.85, "y": -1.25, "z": 1.06}},
        scene={"xaxis_title": "ECI x (km)", "yaxis_title": "ECI y (km)",
               "zaxis_title": "ECI z (km)", "aspectmode": "cube",
               "xaxis": {"range": [-extent, extent], "showbackground": False, "gridcolor": "#313131", "zerolinecolor": "#777777"}, "yaxis": {"range": [-extent, extent], "showbackground": False, "gridcolor": "#313131", "zerolinecolor": "#777777"},
               "zaxis": {"range": [-extent, extent], "showbackground": False, "gridcolor": "#313131", "zerolinecolor": "#777777"}},
        margin={"l": 24, "r": 28, "b": 34, "t": 86},
        legend={"orientation": "h", "yanchor": "bottom", "font": {"size": 11}, "y": 1.0, "xanchor": "left", "x": 0},
        updatemenus=[{"type": "buttons", "showactive": False, "x": 1.0, "y": 1.23, "direction": "left", "bgcolor": "#202020", "bordercolor": "#555555",
                      "buttons": [{"label": "Play", "method": "animate", "args": [None, {
                          "fromcurrent": True, "frame": {"duration": speed_ms, "redraw": True},
                          "transition": {"duration": 0}, "mode": "immediate"}]},
                                 {"label": "Pause", "method": "animate", "args": [[None], {
                                     "mode": "immediate", "frame": {"duration": 0, "redraw": True},
                                     "transition": {"duration": 0}}]}]}],
        sliders=[{"active": active, "bgcolor": "#aaaaaa", "activebgcolor": "#ffffff", "bordercolor": "#888888", "pad": {"t": 30},
                  "currentvalue": { "prefix": "t = ", "suffix": " s"}, "steps": steps}],
    )
    return figure


def _history(records: list[dict[str, Any]], field: str, *, title: str,
             y_title: str, unit: str, reference: float = 0.0) -> go.Figure:
    times_h = [float(row["elapsed_time_s"]) / 3600.0 for row in records]
    values = [None if row.get(field) is None else float(row[field]) - reference for row in records]
    figure = go.Figure(go.Scatter(x=times_h, y=values, mode="lines", name=y_title))
    figure.update_layout(title=title, xaxis_title="Elapsed time (h)",
                         yaxis_title=f"{y_title} ({unit})", template="plotly_white")
    figure.update_xaxes(showgrid=True)
    figure.update_yaxes(showgrid=True)
    return figure


def _unwrapped_angle_history(records: list[dict[str, Any]], field: str, *, title: str) -> go.Figure:
    times_h = [float(row["elapsed_time_s"]) / 3600.0 for row in records]
    raw = [row.get(field) for row in records]
    values: list[float | None] = [None] * len(raw)
    index = 0
    while index < len(raw):
        while index < len(raw) and raw[index] is None:
            index += 1
        start = index
        while index < len(raw) and raw[index] is not None:
            index += 1
        if start < index:
            radians = np.deg2rad([float(value) for value in raw[start:index]])
            values[start:index] = np.rad2deg(np.unwrap(radians)).tolist()
    figure = go.Figure(go.Scatter(x=times_h, y=values, mode="lines", name=title))
    figure.update_layout(title=title, xaxis_title="Elapsed time (h)",
                         yaxis_title="Unwrapped osculating angle (deg)", template="plotly_white")
    return figure


def trajectory_history_figures(records: list[dict[str, Any]], *, drag_enabled: bool) -> dict[str, go.Figure]:
    """Create labeled plots for radius, speed, osculating elements, and diagnostics."""
    if not records:
        raise ValueError("records must not be empty")
    figures = {
        "altitude": _history(records, "altitude_km", title="Altitude history", y_title="Geocentric altitude", unit="km"),
        "radius": _history(records, "radius_km", title="Orbital radius history", y_title="Geocentric radius", unit="km"),
        "speed": _history(records, "speed_km_s", title="Velocity magnitude history", y_title="Speed", unit="km/s"),
        "semimajor_axis": _history(records, "semimajor_axis_km", title="Osculating semimajor axis", y_title="Semimajor axis", unit="km"),
        "eccentricity": _history(records, "eccentricity", title="Osculating eccentricity", y_title="Eccentricity", unit="dimensionless"),
        "inclination": _history(records, "inclination_deg", title="Osculating inclination", y_title="Inclination", unit="deg"),
        "periapsis_altitude": _history(records, "periapsis_altitude_km", title="Osculating periapsis altitude", y_title="Periapsis altitude", unit="km"),
        "apoapsis_altitude": _history(records, "apoapsis_altitude_km", title="Osculating apoapsis altitude", y_title="Apoapsis altitude", unit="km"),
        "raan": _unwrapped_angle_history(records, "raan_deg", title="Unwrapped osculating RAAN"),
        "argument_of_periapsis": _unwrapped_angle_history(records, "argument_of_periapsis_deg", title="Unwrapped osculating argument of periapsis"),
        "period": _history(records, "orbital_period_s", title="Osculating Keplerian period", y_title="Period", unit="s"),
        "energy_change": _history(records, "specific_energy_km2_s2", title="Specific energy change from initial", y_title="Δ specific energy", unit="km²/s²", reference=float(records[0]["specific_energy_km2_s2"])),
        "axial_momentum_change": _history(records, "specific_angular_momentum_z_km2_s", title="Axial angular momentum change from initial", y_title="Δ specific angular momentum z", unit="km²/s", reference=float(records[0]["specific_angular_momentum_z_km2_s"])),
    }
    if drag_enabled:
        figures["density"] = _history(records, "atmospheric_density_kg_m3", title="Atmospheric mass density", y_title="Density", unit="kg/m³")
        figures["drag_acceleration"] = _history(records, "drag_acceleration_km_s2", title="Drag acceleration magnitude", y_title="Drag acceleration", unit="km/s²")
        figures["density"].update_yaxes(type="log")
        figures["drag_acceleration"].update_yaxes(type="log")
    return figures


def trajectory_separation_figure(times_s: np.ndarray, reference_states: np.ndarray,
                                 comparison_states: np.ndarray, *, reference_name: str,
                                 comparison_name: str) -> go.Figure:
    """Plot common-sample position and velocity separation for two runs."""
    times = np.asarray(times_s, dtype=float)
    reference = np.asarray(reference_states, dtype=float)
    comparison = np.asarray(comparison_states, dtype=float)
    if times.ndim != 1 or len(times) == 0 or reference.shape != (len(times), 6) or comparison.shape != reference.shape:
        raise ValueError("comparison inputs must share a nonempty common sample grid")
    if not np.all(np.isfinite(times)) or not np.all(np.isfinite(reference)) or not np.all(np.isfinite(comparison)):
        raise ValueError("comparison inputs must be finite")
    position = np.linalg.norm(reference[:, :3] - comparison[:, :3], axis=1)
    velocity = np.linalg.norm(reference[:, 3:] - comparison[:, 3:], axis=1)
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=times / 3600.0, y=position, name="Position separation", mode="lines"))
    figure.add_trace(go.Scatter(x=times / 3600.0, y=velocity, name="Velocity separation", mode="lines", yaxis="y2"))
    figure.update_layout(
        title=f"Matched trajectory separation: {reference_name} vs {comparison_name}",
        xaxis_title="Elapsed time (h)", yaxis_title="Position separation (km)",
        yaxis2={"title": "Velocity separation (km/s)", "overlaying": "y", "side": "right"},
        legend_title="State component", template="plotly_white",
    )
    return figure
