"""Focused mathematical and serialization checks for the J2 parameter sweep."""

import json

import numpy as np
import pytest

from experiments.run_j2_validation import (
    ELEMENT_ECCENTRICITY_FLOOR,
    SWEEP_CASES,
    analytical_secular_rates,
    element_history,
    run_parameter_convergence,
    run_single_sweep_case,
    state_for_sweep_case,
    unwrap_angle_degrees,
    validate_sweep_cases,
    write_sweep_outputs,
)
from simulation.physics import j2_acceleration
from tests.reference.j2 import j2_acceleration as independent_j2_acceleration


def _case(case_id):
    return next(case for case in SWEEP_CASES if case["case_id"] == case_id)


def test_sweep_definitions_cover_requested_orbital_regimes_and_perigee_margin():
    validate_sweep_cases()
    assert len(SWEEP_CASES) == 16
    assert any(case["i_deg"] == 0.0 for case in SWEEP_CASES)
    assert any(case["i_deg"] == 90.0 for case in SWEEP_CASES)
    assert any(case["i_deg"] == pytest.approx(63.4349488, abs=1e-5) for case in SWEEP_CASES)
    assert any(case["i_deg"] > 90.0 for case in SWEEP_CASES)
    assert any(case["e"] == 0.0 for case in SWEEP_CASES)
    assert max(float(case["e"]) for case in SWEEP_CASES) >= 0.4
    assert len({float(case["a_km"]) for case in SWEEP_CASES}) >= 4

    with pytest.raises(ValueError, match="perigee"):
        validate_sweep_cases(({
            "case_id": "unsafe", "a_km": 7000.0, "e": 0.2, "i_deg": 45.0,
        },))
    with pytest.raises(ValueError, match="invalid elliptic"):
        validate_sweep_cases(({
            "case_id": "unbound", "a_km": 8000.0, "e": 1.0, "i_deg": 45.0,
        },))


def test_first_order_rate_equations_have_expected_polar_critical_and_retrograde_limits():
    equatorial = analytical_secular_rates(8000.0, 0.1, 0.0)
    prograde = analytical_secular_rates(8000.0, 0.1, 50.0)
    polar = analytical_secular_rates(8000.0, 0.1, 90.0)
    critical = analytical_secular_rates(8000.0, 0.1, np.degrees(np.arccos(np.sqrt(1.0 / 5.0))))
    retrograde = analytical_secular_rates(8000.0, 0.1, 120.0)

    assert equatorial["raan_deg_day"] < 0.0
    assert prograde["raan_deg_day"] < 0.0
    assert retrograde["raan_deg_day"] > 0.0
    assert abs(polar["raan_deg_day"]) < 1e-12
    assert abs(critical["argp_deg_day"]) < 1e-12

    a, e, inclination_deg = 8000.0, 0.1, 50.0
    inclination = np.deg2rad(inclination_deg)
    semilatus_rectum = a * (1.0 - e**2)
    mean_motion = np.sqrt(398600.4418 / a**3)
    scale = mean_motion * 1.08262668e-3 * (6371.0 / semilatus_rectum)**2
    expected_raan = np.rad2deg(-1.5 * scale * np.cos(inclination)) * 86400.0
    expected_argp = np.rad2deg(0.75 * scale * (5.0 * np.cos(inclination)**2 - 1.0)) * 86400.0
    np.testing.assert_allclose(
        [prograde["raan_deg_day"], prograde["argp_deg_day"]],
        [expected_raan, expected_argp], rtol=1e-14, atol=1e-14,
    )
    with pytest.raises(ValueError):
        analytical_secular_rates(8000.0, 1.0, 45.0)


def test_classical_element_singularities_are_marked_unavailable():
    equatorial = element_history(state_for_sweep_case(_case("equatorial_prograde"))[None, :])
    assert np.isnan(equatorial["raan_deg"][0])
    assert np.isnan(equatorial["argp_deg"][0])
    assert np.isfinite(equatorial["longitude_periapsis_deg"][0])

    circular = element_history(state_for_sweep_case(_case("circular_moderate_inclination"))[None, :])
    assert np.isfinite(circular["raan_deg"][0])
    assert np.isnan(circular["argp_deg"][0])
    assert circular["e"][0] <= ELEMENT_ECCENTRICITY_FLOOR

    nonsingular = run_single_sweep_case(_case("equatorial_prograde"), duration_days=5)
    assert nonsingular["raan"]["measured_deg_day"] is None
    assert nonsingular["argp"]["measured_deg_day"] is None
    assert nonsingular["longitude_periapsis"]["measured_deg_day"] is not None
    assert nonsingular["longitude_periapsis"]["relative_error"] < 0.02


def test_independent_force_reference_matches_for_initial_positions_in_the_sweep():
    for case in SWEEP_CASES:
        position = state_for_sweep_case(case)[:3]
        np.testing.assert_allclose(
            j2_acceleration(position), independent_j2_acceleration(position),
            rtol=3e-14, atol=2e-14,
        )


def test_relative_absolute_tolerance_and_step_convergence_are_separate():
    rows = run_parameter_convergence(
        case_ids=("moderate_inclination",), duration_days=3,
    )
    assert {row["family"] for row in rows} == {
        "relative_tolerance", "absolute_tolerance", "max_step",
    }
    for family, sort_key, reverse in (
        ("relative_tolerance", "rtol", True),
        ("absolute_tolerance", "atol", True),
        ("max_step", "max_step_s", True),
    ):
        subset = [row for row in rows if row["family"] == family]
        if family == "absolute_tolerance":
            subset.sort(key=lambda row: row[sort_key][0], reverse=reverse)
        else:
            subset.sort(key=lambda row: row[sort_key], reverse=reverse)
        assert subset[-1]["position_max_km"] < subset[0]["position_max_km"]
        assert subset[-1]["velocity_max_km_s"] < subset[0]["velocity_max_km_s"]


def test_wrapped_angles_are_unwrapped_without_crossing_invalid_gaps():
    wrapped = np.array([170.0, 179.0, -179.0, -170.0, np.nan, -175.0, 175.0])
    actual = unwrap_angle_degrees(wrapped)
    np.testing.assert_allclose(actual[:4], [170.0, 179.0, 181.0, 190.0])
    assert np.isnan(actual[4])
    np.testing.assert_allclose(actual[5:], [-175.0, -185.0])


@pytest.mark.parametrize(
    "case_id,raan_sign",
    [
        ("moderate_inclination", -1),
        ("polar", 0),
        ("critical_inclination", -1),
        ("retrograde", 1),
    ],
)
def test_representative_inclinations_propagate_finitely_and_preserve_j2_invariants(case_id, raan_sign):
    result = run_single_sweep_case(_case(case_id), duration_days=5)
    assert result["all_states_finite"]
    assert result["perigee_margin_above_reference_radius_km"] >= 200.0
    assert result["max_relative_j2_energy_drift"] < 1e-6
    if case_id == "polar":
        assert result["max_relative_hz_drift"] is None
        assert result["max_absolute_hz_drift_km2_s"] < 1e-6
        assert abs(result["raan"]["measured_deg_day"]) < 0.02
    else:
        assert result["max_relative_hz_drift"] < 1e-6
    if raan_sign:
        assert np.sign(result["raan"]["measured_deg_day"]) == raan_sign
    if case_id == "critical_inclination":
        assert result["argp"]["relative_error"] is None
        assert result["argp"]["absolute_error_deg_day"] < 0.02


def test_sweep_serialization_writes_strict_json_csv_and_reports_unavailable_metrics(tmp_path):
    result = {
        "case_id": "singular_example", "family": "inclination", "a_km": 8000.0,
        "e": 0.1, "i_deg": 0.0, "perigee_margin_above_reference_radius_km": 829.0,
        "raan_theory_deg_day": None, "raan_status": "undefined for equatorial orbit",
        "argp_theory_deg_day": None, "argp_status": "undefined for equatorial orbit",
        "longitude_periapsis_theory_deg_day": 0.099,
        "longitude_periapsis_status": "nonsingular equatorial limit",
        "max_relative_j2_energy_drift": 1e-10, "max_relative_hz_drift": 1e-10,
        "raan": {"measured_deg_day": None, "absolute_error_deg_day": None,
                 "relative_error": None, "fit_residual_rms_deg": None},
        "argp": {"measured_deg_day": None, "absolute_error_deg_day": None,
                 "relative_error": None, "fit_residual_rms_deg": None},
        "longitude_periapsis": {"measured_deg_day": 0.1, "absolute_error_deg_day": 0.001,
                                "relative_error": 0.01, "fit_residual_rms_deg": 0.02},
    }
    convergence = {
        "case_id": "singular_example", "family": "relative_tolerance", "rtol": 1e-9,
        "atol": [1e-8] * 3 + [1e-11] * 3,
        "max_step_s": None, "position_max_km": 1e-5, "velocity_max_km_s": 1e-8,
        "raan_rate_abs_error_vs_reference_deg_day": None,
        "argp_rate_abs_error_vs_reference_deg_day": None,
    }
    write_sweep_outputs(tmp_path, [result], [convergence])

    payload = json.loads((tmp_path / "parameter_sweep_results.json").read_text(encoding="utf-8"))
    assert payload["cases"][0]["raan"]["measured_deg_day"] is None
    assert (tmp_path / "parameter_sweep_summary.csv").is_file()
    assert (tmp_path / "parameter_sweep_convergence.csv").is_file()
    assert (tmp_path / "parameter_sweep.html").is_file()
    assert (tmp_path / "parameter_sweep_convergence.html").is_file()
    report = (tmp_path / "parameter_sweep_report.md").read_text(encoding="utf-8")
    assert "equatorial" in report.lower()
