"""Regression checks for the reproducible J2 validation experiments."""

import numpy as np
import pytest

from experiments.run_j2_validation import (
    initial_state,
    run_apsidal_experiment,
    run_long_duration_experiment,
    run_step_experiment,
    run_tolerance_experiment,
    theoretical_rates,
)
from simulation.integrator import propagate_orbit
def test_apsidal_precession_matches_first_order_theory_with_unwrapped_elements():
    result = run_apsidal_experiment()
    expected = theoretical_rates()["argp_deg_day"]

    assert result["theory_first_order_deg_day"] == pytest.approx(expected, rel=1e-14)
    assert result["measured_linear_fit_deg_day"] > 0.0
    assert result["absolute_error_deg_day"] < 0.01
    assert result["relative_error"] < 0.01


def test_tolerance_sweep_reduces_trajectory_and_invariant_errors():
    rows = run_tolerance_experiment()
    assert [row["rtol"] for row in rows] == [1e-7, 1e-9, 1e-11, 1e-12, 3e-14, 2.3e-14]

    for metric in (
        "position_max_km", "velocity_max_km_s",
        "max_relative_j2_energy_drift", "max_relative_lz_drift",
    ):
        values = [row[metric] for row in rows]
        assert all(np.isfinite(values))
        assert all(later < earlier for earlier, later in zip(values, values[1:]))

    # Tightening from 1e-12 to 3e-14 helps substantially. Tightening again
    # near SciPy's 100*epsilon relative-tolerance floor yields much smaller
    # incremental absolute error reduction.
    prior_gain = rows[3]["position_max_km"] - rows[4]["position_max_km"]
    floor_gain = rows[4]["position_max_km"] - rows[5]["position_max_km"]
    assert floor_gain < 0.1 * prior_gain


def test_maximum_step_sweep_separates_nonbinding_caps_from_convergence():
    rows = run_step_experiment()
    assert [row["max_step_s"] for row in rows] == [600.0, 300.0, 150.0, 75.0, 37.5, 18.75]

    # The first three ceilings do not bind RK45's adaptive error controller;
    # smaller ceilings constrain its internal steps and converge toward DOP853.
    for metric in ("position_max_km", "velocity_max_km_s"):
        assert rows[0][metric] == pytest.approx(rows[1][metric], rel=0.0, abs=1e-12)
        assert rows[1][metric] == pytest.approx(rows[2][metric], rel=0.0, abs=1e-12)
        assert rows[3][metric] < rows[2][metric]
        assert rows[4][metric] < rows[3][metric]
        assert rows[5][metric] < rows[4][metric]


def test_long_duration_j2_stays_stable_and_tight_tolerances_reduce_drift():
    summaries, history = run_long_duration_experiment(durations_days=(5, 30))
    assert len(history) > 1000
    rows_30 = [row for row in summaries if row["duration_days"] == 30]
    default, tight = rows_30
    assert default["configuration"] == "default"
    assert tight["configuration"] == "tight"
    for key in ("max_relative_j2_energy_drift", "max_relative_lz_drift"):
        assert tight[key] < default[key]
        assert tight[key] < 1e-8
    assert abs(tight["raan_rate_deg_day"] - theoretical_rates()["raan_deg_day"]) < 0.02
    assert abs(tight["argp_rate_deg_day"] - theoretical_rates()["argp_deg_day"]) < 0.02
    assert all(np.isfinite(value) for row in rows_30 for value in row.values()
               if isinstance(value, (int, float)))


def test_default_propagator_remains_two_body_and_max_step_default_is_unbounded():
    state = initial_state()
    default = propagate_orbit(state, 3600.0, 30.0)
    explicit = propagate_orbit(state, 3600.0, 30.0, force_model="two_body")
    np.testing.assert_array_equal(default[0], explicit[0])
    np.testing.assert_array_equal(default[1], explicit[1])

    constrained = propagate_orbit(state, 3600.0, 30.0, force_model="two_body", max_step=np.inf)
    np.testing.assert_array_equal(default[1], constrained[1])


@pytest.mark.parametrize("max_step", [0.0, -1.0, np.nan])
def test_nonpositive_or_nan_maximum_step_is_rejected(max_step):
    with pytest.raises(ValueError, match="max_step"):
        propagate_orbit(initial_state(), 100.0, 10.0, max_step=max_step)
