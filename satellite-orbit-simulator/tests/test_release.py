import numpy as np
import pytest
from pathlib import Path
from streamlit.testing.v1 import AppTest

from experiments.release_validation import measure
from simulation.analysis import trajectory_diagnostics, trajectory_records
from simulation.orbital_elements import orbital_elements_to_state
from telemetry.features import orbital_features


@pytest.mark.parametrize("inc", [1e-7, 179.9999999])
def test_nearly_equatorial_plane(inc):
    state = orbital_elements_to_state(9000, .1, inc, 256, 300, 0)
    row = orbital_features(state)
    assert row["inclination_deg"] == pytest.approx(inc, abs=1e-12)
    assert row["raan_deg"] == pytest.approx(256)
    assert row["argument_of_periapsis_deg"] == pytest.approx(300)


def test_polar_drift_has_no_relative_denominator():
    state = orbital_elements_to_state(7000, 0, 90, 0, 0, 0)
    rows = trajectory_records(np.array([0]), state[None, :], force_model="j2")
    assert trajectory_diagnostics(rows, force_model="j2", drag_enabled=False)["max_relative_hz_change"] is None


def test_reference_and_drag_work():
    results = measure()
    assert np.isfinite(list(results.values())).all()
    assert results["Peak position error (m), rtol 1e-11"] < .01
    assert results["J2 rate disagreement (%)"] < .5
    assert results["Drag energy change (km²/s²)"] < 0
    assert results["Relative drag work residual"] < 1e-5


def widget(group, label):
    return next(w for w in group if w.label == label)


def test_dashboard_controls():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run()
    assert not app.exception
    widget(app.slider, "Timeline").set_value(5).run()
    assert widget(app.metric, "Snapshot").value == "150.0 s"
    widget(app.button, "Reset animation").click().run()
    assert widget(app.metric, "Snapshot").value == "0.0 s"
    widget(app.number_input, "Simulation duration (s)").set_value(90.)
    widget(app.selectbox, "Integration method").select("DOP853")
    widget(app.selectbox, "Matched comparison").select("Two-body vs J2")
    widget(app.button, "Generate Orbit").click().run()
    assert not app.exception and not app.error
    assert app.session_state["orbit_cache"]["comparison"]["max_position_separation_km"] > 0
    widget(app.selectbox, "Matched comparison").select("Drag enabled vs disabled").run()
    widget(app.selectbox, "Atmosphere model").select("NRLMSISE-00").run()
    widget(app.checkbox, "Include atmospheric drag").check()
    widget(app.button, "Generate Orbit").click().run()
    assert not app.exception and not app.error
    assert app.session_state["orbit_cache"]["configuration"]["space_weather"]["ap_daily"] == 4
    widget(app.number_input, "Eccentricity").set_value(.8)
    widget(app.button, "Generate Orbit").click().run()
    assert app.error and not app.exception



def test_signed_differences_are_comparison_minus_reference():
    from simulation.analysis import compare_trajectories

    left = orbital_elements_to_state(8000, .05, 35, 359, 30, 0)
    right = orbital_elements_to_state(8100, .06, 36, 1, 30, 0)
    delta = compare_trajectories([0], [left], [right])
    assert delta["final_semimajor_axis_difference_km"] == pytest.approx(100)
    assert delta["final_eccentricity_difference"] == pytest.approx(.01)
    assert delta["final_raan_difference_deg"] == pytest.approx(2)
    with pytest.raises(ValueError, match="timestamps"):
        compare_trajectories([0, 0], [left, left], [right, right])
