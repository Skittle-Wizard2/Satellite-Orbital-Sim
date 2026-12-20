"""Deterministic tests for the optional Orekit benchmark utilities."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.orekit_benchmark.metrics import (
    invariant_drift,
    summarize_state_comparison,
    wrap_angle_difference_rad,
)
from experiments.orekit_benchmark.run_orekit_benchmark import read_states, write_csv
from simulation.orbital_elements import orbital_elements_to_state
from simulation.physics import EARTH_J2_REFERENCE_RADIUS
from tests.reference.j2 import specific_mechanical_energy


ROOT = Path(__file__).resolve().parents[1]


def test_config_has_representative_matched_cases_with_valid_perigees():
    config = json.loads((ROOT / "experiments/orekit_benchmark/benchmark_cases.json").read_text())
    cases = config["cases"]
    assert {case["force_model"] for case in cases} == {"two_body", "j2"}
    assert sum(case["force_model"] == "two_body" for case in cases) >= 3
    j2_inclinations = [case["i_deg"] for case in cases if case["force_model"] == "j2"]
    assert any(40.0 <= inclination <= 60.0 for inclination in j2_inclinations)
    assert any(85.0 <= inclination <= 90.0 for inclination in j2_inclinations)
    assert any(inclination > 90.0 for inclination in j2_inclinations)
    assert len({case["case_id"] for case in cases}) == len(cases)
    for case in cases:
        perigee = case["a_km"] * (1.0 - case["e"])
        assert perigee >= EARTH_J2_REFERENCE_RADIUS + 25.0
        assert case["e"] >= 0.001
        assert 0.0 < case["i_deg"] < 180.0


def test_angle_difference_unwraps_across_branch_cut():
    assert wrap_angle_difference_rad(np.deg2rad(359.0), np.deg2rad(1.0)) == pytest.approx(np.deg2rad(-2.0))
    assert wrap_angle_difference_rad(np.deg2rad(1.0), np.deg2rad(359.0)) == pytest.approx(np.deg2rad(2.0))


def test_identical_matched_states_have_zero_disagreement_and_valid_element_metrics():
    state = orbital_elements_to_state(7200.0, 0.02, 50.0, 35.0, 70.0, 15.0)
    states = np.vstack([state, state])
    summary, history = summarize_state_comparison(np.array([0.0, 60.0]), states, states, "j2")
    assert summary["position_error_km_max"] == 0.0
    assert summary["velocity_error_km_s_rms"] == 0.0
    assert summary["element_difference_statistics"]["raan_rad"]["max_abs"] == pytest.approx(0.0)
    assert history[-1]["specific_energy_difference_km2_s2"] == pytest.approx(0.0)
    assert history[-1]["hz_difference_km2_s"] == pytest.approx(0.0)


def test_two_body_and_j2_conserved_quantity_diagnostics_are_finite():
    state = orbital_elements_to_state(7200.0, 0.02, 50.0, 35.0, 70.0, 15.0)
    states = np.vstack([state, state])
    for model in ("two_body", "j2"):
        drift = invariant_drift(states, model)
        assert drift["relative_energy_drift"] == pytest.approx(0.0)
        assert drift["relative_hz_drift"] == pytest.approx(0.0)
    j2_energy = invariant_drift(states, "j2")["relative_energy_drift"]
    reference_energies = np.array([specific_mechanical_energy(state) for state in states])
    assert j2_energy == pytest.approx(
        (reference_energies[-1] - reference_energies[0]) / abs(reference_energies[0])
    )


def test_orekit_result_csv_round_trips_machine_readable_values(tmp_path):
    target = tmp_path / "orekit_states.csv"
    rows = [{"case_id": "sample", "time_s": 0.0, "x_km": 7000.0,
             "y_km": 0.0, "z_km": 0.0, "vx_km_s": 0.0,
             "vy_km_s": 7.5, "vz_km_s": 0.0}]
    write_csv(target, rows)
    loaded = read_states(target)
    times, states = loaded["sample"]
    assert times.tolist() == [0.0]
    np.testing.assert_allclose(states[0], [7000.0, 0.0, 0.0, 0.0, 7.5, 0.0])
