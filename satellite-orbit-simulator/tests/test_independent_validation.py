import numpy as np
import pytest

from experiments.independent_validation.reference import (
    independent_j2_acceleration,
    keplerian_state,
    secular_j2_rates,
    state_to_elements,
)
from experiments.independent_validation.run_independent_validation import (
    ScaledExponentialAtmosphere,
    distribution_summary,
)
from simulation.integrator import propagate_orbit
from simulation.physics import j2_acceleration


def test_independent_cartesian_element_conversion_recovers_orbit():
    expected = {"a_km": 9000.0, "e": 0.22, "i_rad": np.deg2rad(63.4),
                "raan_rad": np.deg2rad(135.0), "argp_rad": np.deg2rad(275.0), "nu_rad": np.deg2rad(210.0)}
    state = keplerian_state(expected["a_km"], expected["e"], expected["i_rad"],
                            expected["raan_rad"], expected["argp_rad"], expected["nu_rad"])
    actual = state_to_elements(state)
    for key in expected:
        delta = (actual[key] - expected[key] + np.pi) % (2*np.pi) - np.pi if key.endswith("_rad") else actual[key]-expected[key]
        assert delta == pytest.approx(0.0, abs=1e-11)


def test_spherical_potential_j2_reference_matches_production_acceleration():
    for position in (np.array([7000.0, 1000.0, 2000.0]), np.array([-12000.0, 4000.0, 8000.0])):
        np.testing.assert_allclose(independent_j2_acceleration(position), j2_acceleration(position), rtol=2e-14, atol=1e-16)


def test_first_order_secular_rate_limits_and_retrograde_sign():
    prograde = secular_j2_rates(8000.0, 0.1, np.deg2rad(45.0))
    retrograde = secular_j2_rates(8000.0, 0.1, np.deg2rad(135.0))
    polar = secular_j2_rates(8000.0, 0.1, np.deg2rad(90.0))
    critical = secular_j2_rates(8000.0, 0.1, np.arccos(np.sqrt(1/5)))
    assert prograde["raan_rad_s"] < 0.0 < retrograde["raan_rad_s"]
    assert abs(polar["raan_rad_s"]) < 1e-20
    assert abs(critical["argp_rad_s"]) < 1e-20


def test_integrator_method_is_backward_compatible_and_validated():
    state = keplerian_state(7000.0, 0.01, 0.4, 0.2, 0.5, 0.1)
    default_t, default_y = propagate_orbit(state, 600.0, 60.0)
    explicit_t, explicit_y = propagate_orbit(state, 600.0, 60.0, method="RK45")
    np.testing.assert_array_equal(default_t, explicit_t)
    np.testing.assert_array_equal(default_y, explicit_y)
    with pytest.raises(ValueError, match="method"):
        propagate_orbit(state, 600.0, 60.0, method="Euler")


@pytest.mark.parametrize("method", ["DOP853", "Radau"])
def test_alternative_integrators_return_matching_output_grid(method):
    state = keplerian_state(7000.0, 0.01, 0.4, 0.2, 0.5, 0.1)
    times, states = propagate_orbit(state, 1200.0, 100.0, method=method, rtol=1e-9,
                                    atol=np.array([1e-8]*3+[1e-11]*3), max_step=100.0)
    np.testing.assert_allclose(times, np.linspace(0.0, 1200.0, 13), rtol=0.0, atol=0.0)
    assert states.shape == (13, 6)
    assert np.isfinite(states).all()


def test_uncertainty_summary_statistics_and_density_scale_validation():
    result = distribution_summary(np.array([1.0, 2.0, 3.0, 4.0]))
    assert result["mean"] == pytest.approx(2.5)
    assert result["std_sample"] == pytest.approx(np.std([1.0, 2.0, 3.0, 4.0], ddof=1))
    assert result["median"] == pytest.approx(2.5)
    with pytest.raises(ValueError, match="finite one-dimensional"):
        distribution_summary(np.array([1.0, np.nan]))
    with pytest.raises(ValueError, match="density_scale"):
        ScaledExponentialAtmosphere(0.0)
