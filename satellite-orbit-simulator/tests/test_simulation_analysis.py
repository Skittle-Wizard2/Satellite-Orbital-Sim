import csv
import io
import json

import numpy as np
import pytest

from simulation.analysis import (
    compare_trajectories,
    export_payload,
    records_to_csv,
    trajectory_diagnostics,
    trajectory_records,
)
from simulation.integrator import propagate_orbit
from simulation.orbital_elements import orbital_elements_to_state
from simulation.configuration import validate_orbit_inputs
from simulation.visualization import (
    orbit_scene_figure,
    trajectory_history_figures,
    trajectory_separation_figure,
)


def _history(force_model="two_body"):
    state = orbital_elements_to_state(7000.0, 0.01, 45.0, 20.0, 30.0, 0.0)
    times, states = propagate_orbit(state, 900.0, 60.0, force_model=force_model, rtol=1e-10)
    return times, states


def test_trajectory_diagnostics_reuse_physics_appropriate_invariants():
    times, states = _history()
    records = trajectory_records(times, states, force_model="two_body")
    result = trajectory_diagnostics(records, force_model="two_body", drag_enabled=False)
    assert result["max_relative_energy_change"] < 1e-8
    assert result["max_relative_hz_change"] < 1e-8
    assert "central two-body" in result["h_magnitude_interpretation"]

    j2_records = trajectory_records(times, states, force_model="j2")
    drag_diagnostic = trajectory_diagnostics(j2_records, force_model="j2", drag_enabled=True)
    assert "non-conservative with drag" in drag_diagnostic["energy_interpretation"]
    assert "may physically vary" in drag_diagnostic["h_magnitude_interpretation"]


def test_matched_trajectory_comparison_reports_expected_zero_and_nonzero_separation():
    times, states = _history()
    same = compare_trajectories(times, states, states.copy())
    assert same["max_position_separation_km"] == 0.0
    assert same["final_velocity_separation_km_s"] == 0.0

    j2_times, j2_states = _history("j2")
    assert np.array_equal(times, j2_times)
    different = compare_trajectories(times, states, j2_states)
    assert different["max_position_separation_km"] > 0.0
    assert different["sample_count"] == len(times)
    assert different["final_inclination_difference_deg"] is not None
    assert different["final_raan_difference_deg"] is not None
    assert -180.0 <= different["final_raan_difference_deg"] < 180.0


def test_comparison_marks_classical_angles_undefined_for_circular_equatorial_state():
    state = orbital_elements_to_state(7000.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    times = np.array([0.0, 60.0])
    states = np.vstack([state, state])
    comparison = compare_trajectories(times, states, states.copy())
    assert comparison["final_raan_difference_deg"] is None
    assert comparison["final_argument_of_periapsis_difference_deg"] is None
    assert comparison["final_mean_anomaly_difference_deg"] is None


def test_exports_round_trip_configuration_and_exact_time_series_values():
    times, states = _history()
    rows = trajectory_records(times, states, force_model="two_body")
    serialized = records_to_csv(rows)
    parsed = list(csv.DictReader(io.StringIO(serialized)))
    assert len(parsed) == len(rows)
    assert float(parsed[-1]["elapsed_time_s"]) == pytest.approx(times[-1])
    assert float(parsed[-1]["position_x_km"]) == pytest.approx(states[-1, 0])

    configuration = {"force_model": "two_body", "rtol": 1e-10, "max_step_s": None}
    diagnostics = trajectory_diagnostics(rows, force_model="two_body", drag_enabled=False)
    payload = json.loads(export_payload(configuration, rows, diagnostics))
    assert payload["configuration"] == configuration
    assert payload["units"]["position"] == "km"
    assert payload["trajectory"][-1]["velocity_y_km_s"] == pytest.approx(states[-1, 4])


def test_visualization_builders_use_labeled_data_and_common_samples():
    times, states = _history("j2")
    records = trajectory_records(times, states, force_model="j2")
    figures = trajectory_history_figures(records, drag_enabled=False)
    assert {"altitude", "radius", "speed", "semimajor_axis", "eccentricity", "inclination",
            "periapsis_altitude", "apoapsis_altitude", "raan", "argument_of_periapsis",
            "period", "energy_change", "axial_momentum_change"} == set(figures)
    assert figures["semimajor_axis"].layout.yaxis.title.text == "Semimajor axis (km)"
    assert len(figures["altitude"].data[0].x) == len(times)

    difference = trajectory_separation_figure(
        times, states, states, reference_name="two-body", comparison_name="J2"
    )
    assert len(difference.data) == 2
    assert "Matched trajectory separation" in difference.layout.title.text


def test_orbit_scene_marker_matches_selected_sample_and_animation_is_bounded():
    _, states = _history()
    times = np.arange(len(states), dtype=float) * 60.0
    figure = orbit_scene_figure(states, times, states[0], speed_ms=500, selected_frame=5)
    marker = figure.data[4]
    trail = figure.data[3]
    np.testing.assert_allclose([marker.x[0], marker.y[0], marker.z[0]], states[5, :3])
    assert len(trail.x) == 6
    assert figure.layout.sliders[0].active == 5

    long_states = np.tile(states, (30, 1))
    long_times = np.arange(len(long_states), dtype=float)
    bounded = orbit_scene_figure(long_states, long_times, long_states[0], speed_ms=500)
    assert len(bounded.frames) <= 240


def test_analysis_rejects_bad_grids_and_incompatible_drag_arguments():
    times, states = _history()
    with pytest.raises(ValueError, match="strictly increasing"):
        trajectory_records(np.array([0.0, 0.0]), states[:2], force_model="two_body")
    with pytest.raises(ValueError, match="requires drag_properties"):
        trajectory_records(times, states, force_model="two_body", atmosphere_model=object())
    with pytest.raises(ValueError, match="share a nonempty"):
        compare_trajectories(times[:-1], states, states)


def test_dashboard_configuration_validation_covers_boundaries_and_output_budget():
    valid = validate_orbit_inputs(7000, 0, 0, 0, 0, 0, 5400, 30)
    assert valid == []
    assert any("perigee" in error for error in validate_orbit_inputs(
        6400, .01, 45, 0, 0, 0, 60, 10
    ))
    assert any("10,000 samples" in error for error in validate_orbit_inputs(
        7000, .1, 90, 0, 0, 0, 100_001, 10
    ))
    assert any("10,000 samples" in error for error in validate_orbit_inputs(
        7000, .1, 90, 0, 0, 0, 10_000, 1
    ))
    assert validate_orbit_inputs(7000, .01, 90, 0, 0, 0, 9_999, 1) == []
    assert any("finite" in error for error in validate_orbit_inputs(
        float("nan"), .1, 90, 0, 0, 0, 60, 10
    ))
