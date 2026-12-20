from __future__ import annotations

import csv

import numpy as np

from anomaly_detection.generalization import expanded_scenarios, protocol_assignments, validate_scenario_partition
from anomaly_detection.injection import build_noisy_observations, inject_fault
from experiments.validation_generalization.run_atmospheric_benchmark import (
    common_window_decay, density_comparison, geodetic_to_geocentric_altitude_km,
)


def test_expanded_scenarios_are_50_unique_valid_and_reproducible():
    first = expanded_scenarios(seed=17)
    second = expanded_scenarios(seed=17)
    assert len(first) == 50
    assert [row["config_json"] for row in first] == [row["config_json"] for row in second]
    assert len({repr(row["config_json"]) for row in first}) == 50
    assert min(row["perigee_altitude_km"] for row in first) >= 200.0
    assert {row["force_model"] for row in first} == {"two_body", "j2"}
    assert {row["drag_enabled"] for row in first} == {True, False}
    assert {row["noise_level"] for row in first} == {"low", "nominal", "high"}


def test_orbit_and_regime_protocols_keep_complete_runs_grouped():
    scenarios = expanded_scenarios(seed=21)
    protocols = protocol_assignments(scenarios, seed=21)
    assert {sum(v == split for v in protocols["A_run_held_out"].values())
            for split in ("train", "validation", "test")} == {10, 30}
    for name, assignment in protocols.items():
        records = []
        for scenario in scenarios:
            for variant in ("clean", "spike"):
                records.append({"simulation_id": scenario["scenario_id"],
                                "scenario_family_id": scenario["scenario_id"],
                                "variant_id": variant,
                                "dataset_split": assignment[scenario["scenario_id"]]})
        checked = validate_scenario_partition(records)
        assert checked["valid"], (name, checked["errors"])
    incl = protocols["B1_unseen_inclination"]
    assert all(incl[s["scenario_id"]] == "test" for s in scenarios if s["inclination_deg"] >= 85)
    ecc = protocols["B2_unseen_eccentricity"]
    assert all(ecc[s["scenario_id"]] == "test" for s in scenarios if s["eccentricity"] == .03)
    drag = protocols["B3_unseen_drag_regime"]
    assert all(drag[s["scenario_id"]] == "test" for s in scenarios if s["drag_enabled"])


def _source_rows(count: int = 24) -> list[dict]:
    output = []
    for i in range(count):
        phase = i * .03
        position = np.array([6800*np.cos(phase), 6800*np.sin(phase), 80*np.sin(phase)])
        velocity = np.array([-7.5*np.sin(phase), 7.5*np.cos(phase), .1*np.cos(phase)])
        output.append({"elapsed_time_s": float(i*60), "timestamp_utc": None,
            "run_id": "sim-duration", "position_x_km": position[0], "position_y_km": position[1],
            "position_z_km": position[2], "velocity_x_km_s": velocity[0],
            "velocity_y_km_s": velocity[1], "velocity_z_km_s": velocity[2],
            "altitude_km": float(np.linalg.norm(position)-6371), "speed_km_s": float(np.linalg.norm(velocity)),
            "force_model": "two_body", "drag_acceleration_km_s2": None})
    return output


def test_controlled_missing_burst_duration_is_labeled_exactly_and_deterministically():
    clean = build_noisy_observations(_source_rows(), simulation_id="sim-duration", config_id="cfg",
        noise_level="nominal", noise_scale=1, noise_seed=8)
    args = dict(dataset_id="d", experiment_id="e", scenario_family_id="orbit-x",
                dataset_split="test", variant_id="missing-25pct", fault_seed=25,
                severity_level="mild", duration_fraction=.25)
    one, event_one = inject_fault(clean, "missing_value", **args)
    two, event_two = inject_fault(clean, "missing_value", **args)
    assert one == two and event_one == event_two
    assert event_one["event_duration_samples"] == 6
    affected = event_one["affected_channels"][0]
    indices = [i for i, row in enumerate(one) if row["is_anomaly"]]
    assert indices == list(range(event_one["start_index"], event_one["end_index"]+1))
    assert all(one[i][affected] is None for i in indices)


def test_geodetic_to_geocentric_conversion_matches_wgs84_equator_radius():
    # At the equator, geodetic height h has radial distance a+h.
    assert abs(geodetic_to_geocentric_altitude_km(300.0, 0.0) - (300.0 + 6378.137 - 6371.0)) < 1e-10
    assert geodetic_to_geocentric_altitude_km(300.0, 80.0) < geodetic_to_geocentric_altitude_km(300.0, 0.0)


def test_density_sweep_is_matched_coordinate_model_disagreement_not_observation_error():
    rows = density_comparison()
    assert len(rows) == 33
    assert {row["geodetic_latitude_deg"] for row in rows} == {0.0, 45.0, 80.0}
    assert all(row["nrlmsise00_density_kg_m3"] > 0 and row["exponential_density_kg_m3"] > 0 for row in rows)
    assert all(row["comparison_kind"].startswith("model-to-model") for row in rows)
    assert all(row["f107_sfu"] == row["f107a_sfu"] == 140.0 and row["ap_daily"] == 4.0 for row in rows)


def test_decay_analysis_uses_common_times_and_matched_two_body_j2_pairs(tmp_path, monkeypatch):
    from experiments.validation_generalization import run_atmospheric_benchmark as benchmark

    # Linear synthetic histories isolate interpolation from the atmospheric models.
    # The first series ends at 60 s. The second brackets that time at 0 and 120 s.
    history = []
    for altitude in range(200, 601, 100):
        for gravity in ("two_body", "j2"):
            for model, end, rate in (("exponential", 60, .001), ("nrlmsise00", 120, .003)):
                for t in (end, 0):
                    radius = 6371 + altitude - rate * t
                    history.append(dict(
                        scenario_id=f"{gravity}_{model}_drag", initial_altitude_km=altitude,
                        time_s=t, altitude_geocentric_km=radius - 6371,
                        semimajor_axis_osculating_km=radius, eccentricity_osculating=0,
                        density_used_kg_m3=1e-12, drag_acceleration_magnitude_km_s2=1e-9,
                        specific_point_mass_energy_km2_s2=-398600.4418 / (2 * radius),
                        specific_total_j2_energy_km2_s2=-398600.4418 / (2 * radius) - .01,
                    ))
    with (tmp_path / "orbital_decay_timeseries.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    monkeypatch.setattr(benchmark, "SOURCE", tmp_path)
    rows = common_window_decay()
    assert len(rows) == 10
    assert {row["gravity_configuration"] for row in rows} == {"two_body", "J2"}
    assert {row["initial_altitude_km"] for row in rows} == {200.0, 300.0, 400.0, 500.0, 600.0}
    assert all(row["common_elapsed_time_days"] > 0 for row in rows)
    assert all(np.isfinite(row["nrlmsise_minus_exp_semimajor_axis_km"]) for row in rows)
    for row in rows:
        assert row["common_elapsed_time_days"] == 60 / 86400
        assert np.isclose(row["nrlmsise_minus_exp_semimajor_axis_km"], -.12, atol=1e-10, rtol=0)
