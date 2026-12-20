"""Run the independent orbit validation and illustrative uncertainty study.

Run from the simulator directory:
    python experiments/independent_validation/run_independent_validation.py

The exact Kepler solution and the independent J2 acceleration are implemented
in the sibling ``reference.py`` module and do not call production dynamics.
Orekit is audited in the report but is not available in this runtime.
"""
from __future__ import annotations

import csv
import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.independent_validation.reference import (  # noqa: E402
    EARTH_RADIUS_KM, J2, MU_KM3_S2, independent_j2_acceleration,
    keplerian_state, secular_j2_rates, state_to_elements,
)
from simulation.atmosphere import DragProperties, ExponentialAtmosphere, atmospheric_drag_acceleration  # noqa: E402
from simulation.integrator import propagate_orbit  # noqa: E402
from tests.reference.kepler import propagate_keplerian_ellipse, orbital_period  # noqa: E402
from tests.reference.j2 import j2_acceleration as independent_test_j2_acceleration  # noqa: E402

OUTPUT = Path(__file__).resolve().parent / "results"
CASES = (
    {"case_id": "near_circular_leo", "a_km": 7000.0, "e": 0.001, "i_deg": 28.5, "raan_deg": 20.0, "argp_deg": 55.0, "nu_deg": 10.0},
    {"case_id": "eccentric_leo", "a_km": 9000.0, "e": 0.22, "i_deg": 63.4, "raan_deg": 135.0, "argp_deg": 275.0, "nu_deg": 210.0},
    {"case_id": "high_eccentricity_earth", "a_km": 22000.0, "e": 0.65, "i_deg": 120.0, "raan_deg": 260.0, "argp_deg": 80.0, "nu_deg": 35.0},
    {"case_id": "inclined_phase_variant", "a_km": 12000.0, "e": 0.08, "i_deg": 97.0, "raan_deg": 12.0, "argp_deg": 175.0, "nu_deg": 155.0},
)
PROPAGATION_RTOL = 1e-10
PROPAGATION_ATOL = np.array([1e-9] * 3 + [1e-12] * 3)
SPACECRAFT = DragProperties(100.0, 2.0, 2.2)
EPOCH = datetime(2024, 3, 20, 12, tzinfo=timezone.utc)


def _csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def two_body_validation() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    summary, histories = [], []
    for case in CASES:
        initial = keplerian_state(
            case["a_km"], case["e"], np.deg2rad(case["i_deg"]),
            np.deg2rad(case["raan_deg"]), np.deg2rad(case["argp_deg"]),
            np.deg2rad(case["nu_deg"]),
        )
        elements = state_to_elements(initial)
        period = orbital_period(elements["a_km"])
        if elements["a_km"] * (1.0 - elements["e"]) <= EARTH_RADIUS_KM + 20.0:
            raise ValueError(f"{case['case_id']} perigee lacks a 20 km surface margin")
        duration = 8.0 * period
        output_step = max(20.0, min(120.0, period / 180.0))
        times, states = propagate_orbit(
            initial, duration, output_step, force_model="two_body",
            rtol=PROPAGATION_RTOL, atol=PROPAGATION_ATOL,
            max_step=period / 80.0,
        )
        _, ref_positions, ref_velocities, ref_states = propagate_keplerian_ellipse(
            elements["a_km"], elements["e"], elements["i_rad"],
            elements["raan_rad"], elements["argp_rad"], elements["nu_rad"], times,
        )
        position_errors = np.linalg.norm(states[:, :3] - ref_positions, axis=1)
        velocity_errors = np.linalg.norm(states[:, 3:] - ref_velocities, axis=1)
        num_elements = [state_to_elements(state) for state in states]
        energy_ref = -MU_KM3_S2 / (2.0 * elements["a_km"])
        h_ref = np.cross(initial[:3], initial[3:])
        energy_errors, h_errors, a_errors, e_errors, i_errors, period_errors = [], [], [], [], [], []
        for state, el in zip(states, num_elements):
            energy_errors.append(abs(el["energy_km2_s2"] - energy_ref))
            h_errors.append(np.linalg.norm(np.cross(state[:3], state[3:]) - h_ref))
            a_errors.append(abs(el["a_km"] - elements["a_km"]))
            e_errors.append(abs(el["e"] - elements["e"]))
            i_errors.append(abs(np.rad2deg(el["i_rad"] - elements["i_rad"])))
            period_errors.append(abs(orbital_period(el["a_km"]) - period))
        for idx, (time_s, state, ref, el) in enumerate(zip(times, states, ref_states, num_elements)):
            histories.append({
                "case_id": case["case_id"], "time_s": float(time_s), "orbits_elapsed": float(time_s / period),
                "position_error_km": float(position_errors[idx]), "velocity_error_km_s": float(velocity_errors[idx]),
                "semimajor_axis_error_km": float(a_errors[idx]), "eccentricity_error": float(e_errors[idx]),
                "inclination_error_deg": float(i_errors[idx]), "specific_energy_error_km2_s2": float(energy_errors[idx]),
                "angular_momentum_vector_error_km2_s": float(h_errors[idx]), "orbital_period_error_s": float(period_errors[idx]),
                "numerical_x_km": float(state[0]), "reference_x_km": float(ref[0]),
            })
        summary.append({
            "case_id": case["case_id"], **case,
            "initial_state_km_km_s": initial.tolist(),
            "recovered_elements": {key: value for key, value in elements.items()},
            "perigee_altitude_km": elements["a_km"] * (1.0 - elements["e"]) - EARTH_RADIUS_KM,
            "period_s": period, "duration_s": duration, "orbits": 8,
            "method": "RK45", "rtol": PROPAGATION_RTOL, "atol": PROPAGATION_ATOL.tolist(),
            "max_step_s": period / 80.0, "output_step_s": output_step,
            "max_position_error_km": float(position_errors.max()), "rms_position_error_km": float(np.sqrt(np.mean(position_errors**2))),
            "max_velocity_error_km_s": float(velocity_errors.max()), "rms_velocity_error_km_s": float(np.sqrt(np.mean(velocity_errors**2))),
            "max_semimajor_axis_error_km": float(max(a_errors)), "max_eccentricity_error": float(max(e_errors)),
            "max_inclination_error_deg": float(max(i_errors)), "max_energy_error_km2_s2": float(max(energy_errors)),
            "max_angular_momentum_vector_error_km2_s": float(max(h_errors)), "max_period_error_s": float(max(period_errors)),
        })
    return summary, histories


def _fit_slope(time_s: np.ndarray, angle_rad: np.ndarray) -> tuple[float, float]:
    unwrapped = np.unwrap(angle_rad)
    slope, intercept = np.polyfit(time_s, unwrapped, 1)
    residual = unwrapped - (slope * time_s + intercept)
    return float(slope), float(np.sqrt(np.mean(residual**2)))


def j2_secular_validation() -> tuple[dict[str, object], list[dict[str, object]]]:
    config = {"a_km": 8000.0, "e": 0.12, "i_deg": 50.0, "raan_deg": 35.0, "argp_deg": 42.0, "nu_deg": 18.0}
    state0 = keplerian_state(config["a_km"], config["e"], np.deg2rad(config["i_deg"]), np.deg2rad(config["raan_deg"]), np.deg2rad(config["argp_deg"]), np.deg2rad(config["nu_deg"]))
    t_end, dt = 20.0 * 86400.0, 600.0
    times, states = propagate_orbit(state0, t_end, dt, force_model="j2", method="DOP853", rtol=2e-12, atol=np.array([1e-10]*3+[1e-13]*3), max_step=120.0)
    elements = [state_to_elements(state) for state in states]
    rates_theory = secular_j2_rates(config["a_km"], config["e"], np.deg2rad(config["i_deg"]))
    measured = {}
    for key, element_key in (("raan_rad_s", "raan_rad"), ("argp_rad_s", "argp_rad"), ("mean_anomaly_rad_s", "mean_anomaly_rad")):
        rate, residual_rms = _fit_slope(times, np.asarray([el[element_key] for el in elements]))
        theory = rates_theory[key]
        measured[key] = {
            "theory_rad_s": theory, "measured_rad_s": rate,
            "absolute_error_rad_s": abs(rate - theory),
            "relative_error_percent": 100.0 * abs(rate-theory) / abs(theory) if abs(theory) > 1e-15 else None,
            "detrended_residual_rms_rad": residual_rms,
        }
    for key in ("a_km", "e", "i_rad"):
        values = np.asarray([el[key] for el in elements])
        slope, intercept = np.polyfit(times, values, 1)
        measured[key] = {
            "linear_slope_per_s": float(slope), "peak_to_peak_osculating_range": float(np.ptp(values)),
            "start_value": float(values[0]), "end_value": float(values[-1]),
        }
    j2_energy=[]
    axial_momentum=[]
    for state in states:
        x,y,z=state[:3]
        r2=x*x+y*y+z*z
        potential=-MU_KM3_S2/np.sqrt(r2)+J2*MU_KM3_S2*EARTH_RADIUS_KM**2*(3*z*z-r2)/(2*r2**2.5)
        j2_energy.append(0.5*float(state[3:]@state[3:])+potential)
        axial_momentum.append(float(x*state[4]-y*state[3]))
    j2_energy=np.asarray(j2_energy);axial_momentum=np.asarray(axial_momentum)
    history = []
    for t, el in zip(times, elements):
        history.append({"time_s": float(t), "time_days": float(t/86400),
                        **{key: float(value) for key, value in el.items() if key in ("a_km", "e", "i_rad", "raan_rad", "argp_rad", "mean_anomaly_rad")}})
    return {
        "initial_elements": config, "epoch_utc": EPOCH.isoformat(), "duration_days": t_end/86400,
        "solver": "DOP853", "rtol": 2e-12, "atol": [1e-10]*3+[1e-13]*3, "max_step_s": 120.0, "output_step_s": dt,
        "reference": "first-order secular J2 rates from averaged disturbing potential; same mu/J2/reference radius",
        "theory_rates_deg_day": {key.replace("_rad_s", "_deg_day"): float(value*86400*180/np.pi) for key, value in rates_theory.items()},
        "measurements": measured,
        "conservation": {
            "maximum_relative_total_j2_energy_drift":float(np.max(np.abs(j2_energy-j2_energy[0]))/abs(j2_energy[0])),
            "maximum_relative_hz_drift":float(np.max(np.abs(axial_momentum-axial_momentum[0]))/abs(axial_momentum[0])),
        },
        "interpretation": "Regression uses unwrapped osculating angles over 20 days; residuals include short-period and higher-order effects.",
    }, history


def _ref_acceleration(position: np.ndarray, velocity: np.ndarray, time_s: float, model: str) -> np.ndarray:
    if model == "two_body":
        acceleration = -MU_KM3_S2 * position / np.linalg.norm(position)**3
    else:
        acceleration = independent_j2_acceleration(position)
    if model.endswith("_drag"):
        alt = np.linalg.norm(position) - EARTH_RADIUS_KM
        rho = 4.0e-12 * np.exp(-(alt - 400.0) / 60.0)
        omega_cross_r = np.cross(np.array([0.0, 0.0, 7.2921150e-5]), position)
        v_rel = (velocity - omega_cross_r) * 1000.0
        drag_si = -0.5 * rho * 2.2 * (2.0/100.0) * np.linalg.norm(v_rel) * v_rel
        acceleration = acceleration + drag_si / 1000.0
    return acceleration


def independent_derivative(model: str):
    def derivative(t: float, state: np.ndarray) -> np.ndarray:
        return np.r_[state[3:], _ref_acceleration(state[:3], state[3:], t, model)]
    return derivative


def method_comparison() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    state0 = keplerian_state(6671.0, 0.001, np.deg2rad(51.6), np.deg2rad(25), np.deg2rad(40), np.deg2rad(10))
    cases = (("two_body", "two_body"), ("j2", "j2"), ("j2_drag", "j2"))
    summaries, histories = [], []
    for model, production_force in cases:
        days = 0.5 if model == "j2_drag" else 2.0
        end = days * 86400.0
        output = 600.0
        times = np.arange(0.0, end + output/2, output)
        ref = solve_ivp(independent_derivative(model), (0.0, end), state0, method="DOP853", t_eval=times, rtol=2e-13, atol=np.array([1e-11]*3+[1e-14]*3), max_step=60.0)
        if not ref.success:
            raise RuntimeError(ref.message)
        reference_states = ref.y.T
        method_settings = [
            ("RK45_step120", "RK45", 120.0, np.array([1e-8]*3+[1e-11]*3)),
            ("RK45_step300", "RK45", 300.0, np.array([1e-8]*3+[1e-11]*3)),
            ("RK45_step900", "RK45", 900.0, np.array([1e-8]*3+[1e-11]*3)),
            ("RK45_scalar_atol", "RK45", 300.0, np.array(1e-9)),
            ("RK45_component_atol", "RK45", 300.0, np.array([1e-8]*3+[1e-11]*3)),
            ("DOP853", "DOP853", 300.0, np.array([1e-8]*3+[1e-11]*3)),
            ("Radau", "Radau", 300.0, np.array([1e-8]*3+[1e-11]*3)),
        ]
        for label, method, max_step, atol in method_settings:
            props = SPACECRAFT if model == "j2_drag" else None
            atmosphere = ExponentialAtmosphere() if props else None
            actual_t, actual = propagate_orbit(state0, end, output, force_model=production_force, method=method,
                rtol=1e-9, atol=atol, max_step=max_step,
                drag_properties=props, atmosphere_model=atmosphere)
            pos = np.linalg.norm(actual[:,:3]-reference_states[:,:3], axis=1)
            vel = np.linalg.norm(actual[:,3:]-reference_states[:,3:], axis=1)
            phase_error=[]
            for actual_state,reference_state in zip(actual,reference_states):
                actual_nu=state_to_elements(actual_state)["nu_rad"]
                reference_nu=state_to_elements(reference_state)["nu_rad"]
                phase_error.append(abs((actual_nu-reference_nu+np.pi)%(2.0*np.pi)-np.pi))
            phase_error=np.asarray(phase_error)
            tag = f"{model}_{label}"
            summaries.append({"case": model, "method": label, "scipy_method": method, "duration_days": days, "rtol": 1e-9,
                "atol": atol.tolist(),"max_step_s":max_step,
                "reference_method":"DOP853 independent acceleration, rtol=2e-13, max_step=60s",
                "max_position_disagreement_km":float(pos.max()),"max_velocity_disagreement_km_s":float(vel.max()),
                "max_true_anomaly_phase_disagreement_rad":float(phase_error.max()),
                "final_position_disagreement_km":float(pos[-1]),"final_velocity_disagreement_km_s":float(vel[-1]),"final_true_anomaly_phase_disagreement_rad":float(phase_error[-1])})
            for t, pe, ve, phase in zip(actual_t, pos, vel, phase_error):
                histories.append({"case":model,"method":method,"series":tag,"time_s":float(t),"position_disagreement_km":float(pe),"velocity_disagreement_km_s":float(ve),"true_anomaly_phase_disagreement_rad":float(phase)})
    return summaries, histories


class ScaledExponentialAtmosphere:
    def __init__(self, density_scale: float):
        if not np.isfinite(density_scale) or density_scale <= 0.0:
            raise ValueError("density_scale must be positive and finite")
        self.scale = float(density_scale)
        self.base = ExponentialAtmosphere()

    def density_kg_m3(self, altitude_km: float) -> float:
        return self.scale * self.base.density_kg_m3(altitude_km)


def _run_decay(properties: DragProperties, density_scale: float) -> dict[str, object]:
    initial = keplerian_state(6671.0, 0.001, np.deg2rad(51.6), np.deg2rad(25), np.deg2rad(40), np.deg2rad(10))
    duration = 3.0 * 86400.0
    times, states = propagate_orbit(initial, duration, 900.0, force_model="j2", method="RK45",
        rtol=2e-9, atol=np.array([1e-7]*3+[1e-10]*3), max_step=300.0,
        drag_properties=properties, atmosphere_model=ScaledExponentialAtmosphere(density_scale), stop_altitude_km=120.0)
    start, finish = state_to_elements(states[0]), state_to_elements(states[-1])
    energies = np.array([0.5*(state[3:]@state[3:]) - MU_KM3_S2/np.linalg.norm(state[:3]) for state in states])
    j2_energies = []
    for state in states:
        x,y,z=state[:3]
        r2=x*x+y*y+z*z
        j2_phi=J2*MU_KM3_S2*EARTH_RADIUS_KM**2*(3.0*z*z-r2)/(2.0*r2**2.5)
        j2_energies.append(0.5*float(state[3:]@state[3:])-MU_KM3_S2/np.sqrt(r2)+j2_phi)
    work = 0.0
    atmosphere = ScaledExponentialAtmosphere(density_scale)
    for index in range(len(times)-1):
        p0, v0 = states[index,:3], states[index,3:]
        p1, v1 = states[index+1,:3], states[index+1,3:]
        a0 = atmospheric_drag_acceleration(p0, v0, properties, atmosphere, time_s=times[index])
        a1 = atmospheric_drag_acceleration(p1, v1, properties, atmosphere, time_s=times[index+1])
        work += 0.5 * (v0@a0 + v1@a1) * (times[index+1]-times[index])
    return {"duration_actual_days":float(times[-1]/86400), "stop_reason":"120 km boundary" if times[-1] < duration else "requested duration",
        "initial_altitude_km":float(np.linalg.norm(states[0,:3])-EARTH_RADIUS_KM),"final_altitude_km":float(np.linalg.norm(states[-1,:3])-EARTH_RADIUS_KM),
        "initial_semimajor_axis_km":start["a_km"],"final_semimajor_axis_km":finish["a_km"],"semimajor_axis_change_km":finish["a_km"]-start["a_km"],
        "point_mass_energy_change_km2_s2":float(energies[-1]-energies[0]),"total_j2_energy_change_km2_s2":float(j2_energies[-1]-j2_energies[0]),"integrated_drag_work_km2_s2":float(work),
        "samples":len(times)}


def distribution_summary(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
        raise ValueError("values must be a finite one-dimensional sample with at least two entries")
    return {"mean":float(values.mean()),"std_sample":float(values.std(ddof=1)),
        "p05":float(np.quantile(values,0.05)),"median":float(np.median(values),),
        "p95":float(np.quantile(values,0.95)),"minimum":float(values.min()),"maximum":float(values.max())}


def uncertainty_analysis() -> tuple[list[dict[str, object]], dict[str, object], list[dict[str, object]]]:
    base = {"mass_kg":100.0,"area_m2":2.0,"cd":2.2,"density_scale":1.0}
    configurations = []
    for param, values, key in (("mass_kg",[80.0,100.0,120.0],"mass_kg"),("area_m2",[1.6,2.0,2.4],"reference_area_m2"),("cd",[1.8,2.2,2.6],"drag_coefficient"),("density_scale",[0.5,1.0,2.0],"density_scale")):
        for value in values:
            item = dict(base); item[param] = value
            props = DragProperties(item["mass_kg"],item["area_m2"],item["cd"])
            result = _run_decay(props,item["density_scale"])
            configurations.append({"study":"one_at_a_time","parameter":param,"value":value,**item,**result})
        print(f"Completed one-at-a-time range for {param}",flush=True)

    # Illustrative independent-uniform input envelope. It is not a probability
    # model inferred from spacecraft or atmospheric observations.
    rng = np.random.default_rng(20261205)
    n = 128
    draws = {
        "mass_kg":rng.uniform(80.0,120.0,n), "reference_area_m2":rng.uniform(1.6,2.4,n),
        "drag_coefficient":rng.uniform(1.8,2.6,n), "density_scale":rng.uniform(0.5,2.0,n),
    }
    mc_rows = []
    for idx in range(n):
        props = DragProperties(float(draws["mass_kg"][idx]),float(draws["reference_area_m2"][idx]),float(draws["drag_coefficient"][idx]))
        result = _run_decay(props,float(draws["density_scale"][idx]))
        mc_rows.append({"sample_id":idx,"seed":20261205,"distribution":"independent uniform illustrative ranges",
            **{key:float(values[idx]) for key,values in draws.items()},**result})
        if (idx+1) % 16 == 0:
            print(f"Completed uncertainty sample {idx+1}/{n}",flush=True)
    fields = ["final_altitude_km","semimajor_axis_change_km","total_j2_energy_change_km2_s2","integrated_drag_work_km2_s2"]
    stats = {}
    for field in fields:
        values = np.asarray([row[field] for row in mc_rows])
        stats[field] = distribution_summary(values)
    corr = np.corrcoef(np.column_stack([draws[k] for k in draws] + [np.asarray([row["final_altitude_km"] for row in mc_rows])]),rowvar=False)
    correlations = {key:float(corr[i,-1]) for i,key in enumerate(draws)}
    envelope = {"seed":20261205,"samples":n,"duration_requested_days":3.0,"initial_orbit":{"a_km":6671.0,"e":0.001,"i_deg":51.6,"raan_deg":25.0,"argp_deg":40.0,"nu_deg":10.0},
        "solver":{"method":"RK45","rtol":2e-9,"atol":[1e-7]*3+[1e-10]*3,"max_step_s":300.0,"output_step_s":900.0},
        "distributions":{"mass_kg":"Uniform(80,120)","reference_area_m2":"Uniform(1.6,2.4)","drag_coefficient":"Uniform(1.8,2.6)","density_scale":"Uniform(0.5,2.0)"},
        "assumption":"Independent uniform ranges are illustrative engineering scenarios, not calibrated PDFs or confidence intervals.","output_statistics":stats,"pearson_correlation_with_final_altitude":correlations}
    return configurations,envelope,mc_rows


def atmosphere_context() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Sample spatial/time dependence; literature statistics are separate."""
    from simulation.atmosphere import NRLMSISE00Atmosphere
    rows=[]
    for altitude in (200.0,300.0,400.0,600.0):
        for latitude in (-60.0,0.0,60.0):
            for local_time in (0.0,6.0,12.0,18.0):
                longitude=((local_time-12.0)*15.0+180.0)%360.0-180.0
                model=NRLMSISE00Atmosphere(EPOCH,f107_sfu=140.0,f107a_sfu=140.0,ap_daily=4.0)
                rho=model.density_kg_m3(altitude,latitude_deg=latitude,longitude_deg=longitude,datetime_utc=EPOCH)
                rows.append({"altitude_geodetic_km":altitude,"latitude_deg":latitude,"local_solar_time_h_approx":local_time,"longitude_deg":longitude,"epoch_utc":EPOCH.isoformat(),"f107_sfu":140.0,"f107a_sfu":140.0,"ap_daily":4.0,"total_mass_density_kg_m3":rho,"interpretation":"model response, not independent validation"})
    for altitude in (200.0,300.0,400.0,600.0):
        scenarios = [(f"solar_{flux}", flux, flux, 4.0) for flux in (70.0,140.0,200.0)]
        scenarios += [(f"ap_{ap:g}",140.0,140.0,ap) for ap in (4.0,20.0,50.0)]
        for scenario, f107, f107a, ap in scenarios:
            model=NRLMSISE00Atmosphere(EPOCH,f107_sfu=f107,f107a_sfu=f107a,ap_daily=ap)
            rho=model.density_kg_m3(altitude,latitude_deg=0.0,longitude_deg=0.0,datetime_utc=EPOCH)
            speed_m_s=7500.0
            drag_accel=0.5*rho*2.2*(2.0/100.0)*speed_m_s**2/1000.0
            rows.append({"scenario":scenario,"altitude_geodetic_km":altitude,"latitude_deg":0.0,"local_solar_time_h_approx":12.0,"longitude_deg":0.0,"epoch_utc":EPOCH.isoformat(),"f107_sfu":f107,"f107a_sfu":f107a,"ap_daily":ap,"total_mass_density_kg_m3":rho,"drag_acceleration_magnitude_km_s2_at_7_5_km_s":drag_accel,"interpretation":"controlled model response; not independent validation"})
    # Published model-to-data log-density residual statistics (Picone et al.,
    # 2002), transcribed rather than recreated; subsets are not our epoch.
    literature=[
        {"subset":"summer, high latitude, 600-900 km","dataset_points":1085,"beta_mean_log_ratio":-0.08,"sigma_log_residual":0.25,"reference":"Picone et al. 2002, JGR, section 4.1"},
        {"subset":"winter, high latitude, 600-900 km","dataset_points":1449,"beta_mean_log_ratio":-0.14,"sigma_log_residual":0.19,"reference":"Picone et al. 2002, JGR, section 4.1"},
    ]
    return rows,literature


def write_plots(two_body: list[dict[str,object]], two_history: list[dict[str,object]], j2_history: list[dict[str,object]], methods: list[dict[str,object]], method_history: list[dict[str,object]], mc: list[dict[str,object]], sensitivity: list[dict[str,object]], atmosphere: list[dict[str,object]], published: list[dict[str,object]]) -> None:
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for case in two_body:
        subset=[r for r in two_history if r["case_id"]==case["case_id"]]
        axes[0,0].plot([r["orbits_elapsed"] for r in subset],[r["position_error_km"] for r in subset],label=case["case_id"])
        axes[0,1].plot([r["orbits_elapsed"] for r in subset],[r["velocity_error_km_s"] for r in subset],label=case["case_id"])
        axes[1,0].plot([r["orbits_elapsed"] for r in subset],[r["specific_energy_error_km2_s2"] for r in subset])
        axes[1,1].plot([r["orbits_elapsed"] for r in subset],[r["angular_momentum_vector_error_km2_s"] for r in subset])
    axes[0,0].set(ylabel="Position error (km)",xlabel="Elapsed orbital periods",title="Cartesian position vs analytical Kepler")
    axes[0,1].set(ylabel="Velocity error (km/s)",xlabel="Elapsed orbital periods",title="Cartesian velocity vs analytical Kepler")
    axes[1,0].set(ylabel="Specific energy error (km²/s²)",xlabel="Elapsed orbital periods",title="Two-body energy error")
    axes[1,1].set(ylabel="Angular momentum-vector error (km²/s)",xlabel="Elapsed orbital periods",title="Two-body angular momentum error")
    axes[0,0].legend(fontsize=8); axes[0,1].legend(fontsize=8)
    for ax in axes.flat: ax.grid(True,alpha=.25)
    fig.tight_layout(); fig.savefig(OUTPUT/"two_body_analytical_errors.png",dpi=180); plt.close(fig)

    fig,axes=plt.subplots(3,1,figsize=(10,11),sharex=True)
    days=np.array([row["time_days"] for row in j2_history])
    for key,label in (("raan_rad","RAAN"),("argp_rad","Argument of periapsis"),("mean_anomaly_rad","Mean anomaly")):
        angles=np.unwrap(np.array([row[key] for row in j2_history]))
        if label=="RAAN": theory=secular_j2_rates(8000,.12,np.deg2rad(50))["raan_rad_s"]
        elif label=="Argument of periapsis": theory=secular_j2_rates(8000,.12,np.deg2rad(50))["argp_rad_s"]
        else: theory=secular_j2_rates(8000,.12,np.deg2rad(50))["mean_anomaly_rad_s"]
        axes[0 if label=="RAAN" else 1 if label=="Argument of periapsis" else 2].plot(days,np.rad2deg(angles-angles[0]),label="Numerical osculating")
        axes[0 if label=="RAAN" else 1 if label=="Argument of periapsis" else 2].plot(days,np.rad2deg(theory*days*86400),"--",label="First-order secular")
    for ax,label in zip(axes,("ΔRAAN (deg)","Δω (deg)","ΔM (deg)")):
        ax.set_ylabel(label);ax.grid(True,alpha=.25);ax.legend()
    axes[-1].set_xlabel("Elapsed time (days)");fig.suptitle("J2 secular rates overlaid on osculating histories")
    fig.tight_layout();fig.savefig(OUTPUT/"j2_secular_rates.png",dpi=180);plt.close(fig)

    fig,ax=plt.subplots(figsize=(12,6.5))
    for row in method_history:
        if row["case"]=="j2": ax.semilogy(row["time_s"]/86400,row["position_disagreement_km"],label=f"{row['method']} vs DOP853 ref")
    ax.set(xlabel="Time (days)",ylabel="Position disagreement (km)",title="Integrator-method comparison under J2")
    ax.grid(True,which="both",alpha=.25);ax.legend(loc="center left",bbox_to_anchor=(1.02,.5),fontsize=8)
    fig.subplots_adjust(right=.76);fig.savefig(OUTPUT/"integrator_method_comparison.png",dpi=180);plt.close(fig)

    fig,ax=plt.subplots(figsize=(8,5));ax.hist([r["final_altitude_km"] for r in mc],bins=20,color="#2f74a8",alpha=.85)
    ax.set(xlabel="Final altitude after 3 days (km)",ylabel="Count",title="Illustrative independent-uniform ballistic/atmosphere envelope")
    ax.grid(True,axis="y",alpha=.25);fig.tight_layout();fig.savefig(OUTPUT/"uncertainty_final_altitude.png",dpi=180);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12,5))
    local=[r for r in atmosphere if "scenario" not in r]
    for local_time in (0.0,6.0,12.0,18.0):
        curve=sorted([r for r in local if r["latitude_deg"]==0.0 and r["local_solar_time_h_approx"]==local_time],key=lambda r:r["altitude_geodetic_km"])
        axes[0].semilogy([r["altitude_geodetic_km"] for r in curve],[r["total_mass_density_kg_m3"] for r in curve],"o-",label=f"LST {local_time:.0f} h")
    env=[r for r in atmosphere if "scenario" in r and r["altitude_geodetic_km"]==300.0]
    axes[1].bar([r["scenario"] for r in env],[r["total_mass_density_kg_m3"] for r in env],color="#397da8")
    axes[0].set(xlabel="Geodetic altitude (km)",ylabel="Density (kg/m³)",title="Latitude 0°, varying approximate local solar time")
    axes[1].set(xlabel="Controlled scenario",ylabel="Density at 300 km (kg/m³)",title="F10.7 / Ap model sensitivity")
    axes[0].legend();axes[1].tick_params(axis="x",rotation=35)
    for ax in axes: ax.grid(True,axis="y",which="both",alpha=.25)
    fig.suptitle("NRLMSISE-00 model response; not an independent density validation")
    fig.tight_layout();fig.savefig(OUTPUT/"atmospheric_density_sensitivity.png",dpi=180);plt.close(fig)

    params=("mass_kg","area_m2","cd","density_scale")
    titles=("Spacecraft mass (kg)","Reference area (m²)","Drag coefficient","Density scale factor")
    fig,axes=plt.subplots(2,2,figsize=(10,8))
    for ax,param,title in zip(axes.flat,params,titles):
        rows=sorted([r for r in sensitivity if r["parameter"]==param],key=lambda r:float(r["value"]))
        ax.plot([float(r["value"]) for r in rows],[float(r["final_altitude_km"]) for r in rows],"o-")
        ax.set(xlabel=title,ylabel="Final altitude after 3 days (km)",title=title);ax.grid(True,alpha=.25)
    fig.suptitle("One-at-a-time drag parameter sensitivity (illustrative ranges)")
    fig.tight_layout();fig.savefig(OUTPUT/"one_at_a_time_sensitivity.png",dpi=180);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(14,5))
    selected=[r for r in methods if r["case"] in ("two_body","j2")]
    labels=[]
    for case in ("two_body","j2"):
        current=[r for r in selected if r["case"]==case]
        labels=[r["method"] for r in current]
        axes[0].semilogy(labels,[r["max_position_disagreement_km"] for r in current],"o-",label=case)
        axes[1].semilogy(labels,[r["max_velocity_disagreement_km_s"] for r in current],"o-",label=case)
    axes[0].set(ylabel="Maximum position disagreement (km)",title="Method / tolerance / step comparison")
    axes[1].set(ylabel="Maximum velocity disagreement (km/s)",title="Method / tolerance / step comparison")
    for ax in axes: ax.tick_params(axis="x",rotation=55);ax.grid(True,which="both",alpha=.25);ax.legend()
    fig.tight_layout();fig.savefig(OUTPUT/"numerical_convergence.png",dpi=180);plt.close(fig)

    labels=[row["subset"] for row in published]
    beta=[float(row["beta_mean_log_ratio"]) for row in published]
    sigma=[float(row["sigma_log_residual"]) for row in published]
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    positions=np.arange(len(labels))
    axes[0].plot(positions,beta,"o",color="#286f9c");axes[0].axhline(0.0,color="black",linewidth=.8)
    axes[0].set(ylabel="β: fractional mean density residual",title="Published β")
    axes[1].plot(positions,sigma,"s",color="#c05a37")
    axes[1].set(ylabel="σ: SD of log-density residual",title="Published σ")
    for ax in axes:
        ax.set_xticks(positions,labels,rotation=20,ha="right");ax.grid(True,axis="y",alpha=.25)
        ax.text(.01,.02,"Historical subset; not matched to this run.",transform=ax.transAxes,fontsize=8)
    fig.suptitle("Picone et al. (2002) NRLMSISE-00 density comparison statistics")
    fig.tight_layout();fig.savefig(OUTPUT/"published_atmosphere_reference.png",dpi=180);plt.close(fig)
    pubfig=go.Figure()
    pubfig.add_trace(go.Scatter(x=labels,y=beta,mode="markers",name="β fractional mean residual"))
    pubfig.add_trace(go.Scatter(x=labels,y=sigma,mode="markers",name="σ log-residual SD",yaxis="y2"))
    pubfig.add_hline(y=0.0,line_color="black")
    pubfig.update_layout(title="Published historical NRLMSISE density statistics (not matched to this run)",xaxis_title="Picone et al. (2002) data subset",yaxis={"title":"β fractional mean residual"},yaxis2={"title":"σ log-residual SD","overlaying":"y","side":"right"},template="plotly_white")
    pubfig.write_html(OUTPUT/"published_atmosphere_reference.html",include_plotlyjs=True)

    for title, xkey, ykey, xlab, ylab, filename in (
        ("Position disagreement by case and integrator","time_s","position_disagreement_km","Time (s)","Position disagreement (km)","integrator_position_disagreement.html"),
        ("Velocity disagreement by case and integrator","time_s","velocity_disagreement_km_s","Time (s)","Velocity disagreement (km/s)","integrator_velocity_disagreement.html"),
        ("True-anomaly phase disagreement by case and integrator","time_s","true_anomaly_phase_disagreement_rad","Time (s)","Phase disagreement (rad)","integrator_phase_disagreement.html"),
    ):
        figp=go.Figure()
        for row in methods:
            selected=[r for r in method_history if r["case"]==row["case"] and r["method"]==row["method"]]
            if row["case"]!="j2": continue
            figp.add_trace(go.Scatter(x=[r[xkey]/86400 for r in selected],y=[r[ykey] for r in selected],name=row["method"]))
        figp.update_layout(title=title,xaxis_title="Elapsed time (days)",yaxis_title=ylab,yaxis_type="log",template="plotly_white")
        figp.write_html(OUTPUT/filename,include_plotlyjs=True)


def write_report(payload: dict[str, object]) -> None:
    two_body = payload["two_body_cases"]
    j2 = payload["j2_secular"]
    methods = payload["integrator_method_comparison"]
    uncertainty = payload["uncertainty"]
    atmosphere = payload["atmospheric_spatial_sensitivity"]
    published = payload["published_atmosphere_reference_statistics"]
    env_decay = payload.get("environmental_decay_scenarios_from_prior_experiment", [])
    lines = [
        "# Independent Orbit Validation and Uncertainty Report", "",
        f"Generated {payload['metadata']['generated_utc']} using Python {payload['metadata']['python']}, NumPy {payload['metadata']['numpy']}, and SciPy {payload['metadata']['scipy']}. Every new simulator result below is read from the experiment output generated in the same run.", "",
        "## Abstract", "",
        f"The study compared {len(two_body)} two-body cases with closed-form Kepler propagation over eight periods, measured first-order J2 secular rates against a 20-day numerical trajectory, compared three SciPy methods against a separately written force-model reference, and ran a seeded {uncertainty['samples']}-sample illustrative drag-uncertainty ensemble. An independent Orekit run and a matched-condition independent atmosphere data comparison were not available; those gaps are stated rather than filled with synthetic results.", "",
        "## 1. Simulator architecture audited", "",
        "The production state is inertial Cartesian [x,y,z,vx,vy,vz] in km and km/s, time is seconds, and gravity uses μ=398600.4418 km³/s². Two-body remains the default; J2 adds a fixed-axis zonal acceleration using J2=1.08262668e-3 and reference radius 6371 km. Optional drag is evaluated in SI internally with a co-rotating atmosphere. The empirical density path uses PyMSIS NRLMSISE-00 and WGS84 geodetic inputs. The propagator used SciPy solve_ivp; this milestone adds an optional method selection while retaining RK45 as the default.", "",
        "## 2. Mathematical methods", "",
        "For the two-body reference, the Cartesian initial state is converted independently to (a,e,i,Ω,ω,ν), then ν₀ is converted to E₀ and M₀=E₀−e sin E₀. The Kepler equation M=E−e sin E is solved by Newton iteration, with mean motion n=√(μ/a³); the perifocal position and velocity are rotated to the inertial frame. This closed-form reference does not call the production propagator or its element converter. The element conversion, conic equations, Newton solver, and transformations are in `experiments/independent_validation/reference.py` and `tests/reference/kepler.py`.", "",
        "For J2, first-order mean secular rates are evaluated as Ω̇=−(3/2)J₂ n (R/p)² cos i; ω̇=(3/4)J₂ n (R/p)²(5 cos²i−1); and Ṁ=n+(3/4)J₂ n (R/p)²√(1−e²)(3 cos²i−1), p=a(1−e²). Rates are compared with linear fits to unwrapped osculating angles. Residuals retain short-period terms, higher-order effects, and the distinction between osculating initial elements and mean elements.", "",
        "## 3. Two-body analytical validation", "",
        "All cases use identical initial states for numerical and analytical propagation, common output times, and eight orbital periods. Perigees remain above the project radius by the margins recorded in JSON. The listed errors are maximum over all samples.", "",
        "| Case | a (km) | e | i (deg) | Perigee altitude (km) | Max position error (km) | Max velocity error (km/s) | Max Δa (km) | Max Δe | Max Δi (deg) | Max Δenergy (km²/s²) | Max Δh (km²/s) | Max period error (s) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in two_body:
        lines.append(f"| {row['case_id']} | {row['a_km']:.1f} | {row['e']:.3f} | {row['i_deg']:.1f} | {row['perigee_altitude_km']:.2f} | {row['max_position_error_km']:.6e} | {row['max_velocity_error_km_s']:.6e} | {row['max_semimajor_axis_error_km']:.6e} | {row['max_eccentricity_error']:.6e} | {row['max_inclination_error_deg']:.6e} | {row['max_energy_error_km2_s2']:.6e} | {row['max_angular_momentum_vector_error_km2_s']:.6e} | {row['max_period_error_s']:.6e} |")
    lines.extend(["", "The trajectory and invariant errors measure numerical integration differences from the two-body solution under the same μ. They do not measure uncertainty in Earth constants or unmodeled forces. Angular element extraction is nonsingular for the selected nonzero eccentricities and non-equatorial inclinations.", "",
        "## 4. J2 secular comparison", "",
        f"The representative case used a={j2['initial_elements']['a_km']} km, e={j2['initial_elements']['e']}, i={j2['initial_elements']['i_deg']}°, and a 20-day DOP853 propagation. Regressions used unwrapped osculating angles.", "",
        "| Element rate | First-order theory (deg/day) | Measured (deg/day) | Absolute error (deg/day) | Relative error (%) | Detrended RMS (rad) |", "|---|---:|---:|---:|---:|---:|",
    ])
    for key,label in (("raan_rad_s","RAAN"),("argp_rad_s","Argument of periapsis"),("mean_anomaly_rad_s","Mean anomaly")):
        item=j2["measurements"][key]
        conv=86400*180/np.pi
        rel="n/a" if item["relative_error_percent"] is None else f"{item['relative_error_percent']:.5f}"
        lines.append(f"| {label} | {item['theory_rad_s']*conv:.8f} | {item['measured_rad_s']*conv:.8f} | {item['absolute_error_rad_s']*conv:.8e} | {rel} | {item['detrended_residual_rms_rad']:.6e} |")
    lines.append("")
    lines.append(f"For the same J2 propagation, maximum relative drift was {j2['conservation']['maximum_relative_total_j2_energy_drift']:.3e} in total specific energy and {j2['conservation']['maximum_relative_hz_drift']:.3e} in axial angular momentum. The full angular-momentum vector is not conserved under J2.")
    for key,label in (("a_km","a"),("e","e"),("i_rad","i")):
        item=j2["measurements"][key]
        unit="km" if key=="a_km" else ("" if key=="e" else "rad")
        lines.append("")
        lines.append(f"Osculating {label}: peak-to-peak range {item['peak_to_peak_osculating_range']:.6e} {unit}; regression slope {item['linear_slope_per_s']:.6e} per second. First-order secular theory predicts no first-order drift in a, e, or i for the conservative axisymmetric J2 model; their observed variation is predominantly periodic plus numerical residual.")
    lines.extend(["", "The nonzero angle residuals are expected: first-order averaged theory predicts secular trends, not instantaneous osculating angles. The 20-day angle-fit window suppresses but does not remove periodic effects. Classical RAAN/argument of periapsis are avoided at singular inclinations/eccentricities in this experiment.", "",
        "## 5. Independent numerical-method comparison", "",
        "Orekit was evaluated as the preferred external propagator. The current Python 3.14.6 environment has neither Orekit nor a Java runtime, and no Orekit data files are configured. The available JPype wrapper route requires a Java runtime (or a separately installed bundled-JDK package) and Orekit data; no dependency or large data bundle was added in this run. Therefore no Orekit result is claimed.", "",
        "The executed narrower comparison uses SciPy RK45, DOP853, and Radau with the same Cartesian initial states and a separate reference derivative: point-mass acceleration is written independently, J2 is evaluated by spherical-coordinate potential gradients, and exponential drag is independently evaluated from the stated density and relative-velocity law. The production implementation and the independent numerical reference both use SciPy, so the comparison is independent at the force-code level but not at the software-library level.", "",
        "| Force case | Method/config | Days | Max position disagreement (km) | Max velocity disagreement (km/s) | Max phase disagreement (rad) | Final position disagreement (km) |", "|---|---|---:|---:|---:|---:|---:|",
    ])
    for row in methods:
        if row["method"] in ("RK45_step300","DOP853","Radau"):
            lines.append(f"| {row['case']} | {row['method']} | {row['duration_days']:.1f} | {row['max_position_disagreement_km']:.6e} | {row['max_velocity_disagreement_km_s']:.6e} | {row['max_true_anomaly_phase_disagreement_rad']:.6e} | {row['final_position_disagreement_km']:.6e} |")
    lines.extend(["", "The study also varies RK45 maximum step (120, 300, 900 s) and scalar versus component-specific absolute tolerance; see `integrator_method_summary.csv`. Solver choice changes error at fixed nominal controls; it does not establish one method as universally best. Radau is included as a cross-check, though these smooth orbital ODEs are not stiff problems.", "",
        "## 6. Atmosphere reference context", "",
        "The experiment samples PyMSIS across altitude, latitude, approximate local solar time, and controlled solar/geomagnetic inputs. Those are model-response experiments, not independent validation. The 2002 NRLMSISE-00 paper reports residual statistics for historical Jacchia density subsets. Its published summer/high-latitude 600–900 km subset (1085 points) gives β=−0.08 and σ=0.25; winter/high-latitude 600–900 km (1449 points) gives β=−0.14 and σ=0.19. The paper defines β as exp(weighted mean log(data/model))−1, a fractional mean residual, and σ as the standard deviation of log residuals; the report plots them separately. The paper also notes that density data are filtered differently from instantaneous model variability. These aggregate published results establish external context, but cannot be recomputed or directly matched to our single synthetic epoch/location. The supplementary point-level data were not available to this local experiment.", "",
        "## 7. Uncertainty analysis", "",
        "One-at-a-time (OAT) runs vary mass 80–120 kg, area 1.6–2.4 m², Cd 1.8–2.6, and an explicit exponential-density scale factor 0.5–2.0 around a 100 kg, 2 m², Cd=2.2 baseline. These are illustrative bounded engineering scenarios, not measured spacecraft distributions. Each runs the same 300 km semimajor-axis, e=0.001, i=51.6° orbit for up to three days with J2+drag. The seeded Monte Carlo uses 128 independent uniform draws over these ranges; independence and uniformity are not evidence-based probability claims.", "",
        "| Quantity | Mean | Sample SD | 5th percentile | Median | 95th percentile | Range |", "|---|---:|---:|---:|---:|---:|---:|"])
    for metric,stat in uncertainty["output_statistics"].items():
        lines.append(f"| {metric} | {stat['mean']:.6e} | {stat['std_sample']:.6e} | {stat['p05']:.6e} | {stat['median']:.6e} | {stat['p95']:.6e} | [{stat['minimum']:.6e}, {stat['maximum']:.6e}] |")
    lines.extend(["", "Pearson correlation with final altitude under this illustrative sample:"])
    for name,value in uncertainty["pearson_correlation_with_final_altitude"].items():
        lines.append(f"- `{name}`: {value:.5f}")
    lines.extend(["", "The integrated NRLMSISE-00 environmental scenario results below are loaded from the previous, reproducible atmospheric validation run, with the same epoch, 300 km semimajor-axis initial case, spacecraft parameters, and J2+drag configuration. They are scenario comparisons, not random draws:", "",
        "| Environment case | F10.7/F10.7a (sfu) | Ap | Duration (days) | Final altitude (km) |", "|---|---:|---:|---:|---:|"])
    for case in env_decay:
        env=case["environment"]
        lines.append(f"| {case['scenario_id']} | {env['f107_sfu']:.0f}/{env['f107a_sfu']:.0f} | {env['ap_daily']:.0f} | {case['duration_actual_days']:.3f} | {case['altitude_final_km']:.3f} |")
    lines.extend(["", "These results describe the selected short integrations and chosen input envelopes only. They are not confidence intervals, orbital-lifetime distributions, or validated priors. Density scale and ballistic coefficient enter drag multiplicatively, so their effects are strongly coupled. The new seeded propagation ensemble samples spacecraft properties and an explicit density-scale factor; the PyMSIS F10.7 and Ap values remain controlled scenarios, not random variables.", "",
        "## 8. Numerical error and physical-model error", "",
        "Local truncation error is controlled at each solver step by rtol/atol; global state and phase disagreement accumulate over the propagation. `max_step` is an upper bound, not a fixed interval, and output `t_eval` changes reporting density rather than the adaptive internal trajectory. Energy and angular-momentum drift diagnose numerical/force behavior for conservative models; under drag, mechanical energy changes physically. The method comparison isolates numerical sensitivity while the Kepler comparison isolates two-body integration against an analytical solution. Neither measures gravity-field truncation, atmosphere truth, Earth orientation, or parameter uncertainty.", "",
        "## 9. Limitations and unresolved comparisons", "",
        "- Orekit numerical propagation was not run because Java, Orekit, and Orekit data are absent. The external library comparison remains unfinished.",
        "- Published NRLMSISE statistics are aggregate and regime-specific; no matched pointwise observations were compared with the simulator. Atmospheric empirical validation remains unfinished.",
        "- The Monte Carlo ranges and independent-uniform assumptions are illustrative, not calibrated from spacecraft engineering data or observed model residuals.",
        "- The J2 secular theory is first order and uses mean-element equations compared with fitted osculating elements; short-period terms create fit residuals.",
        "- Earth reference constants are held fixed; drag uses simplified co-rotation and fixed ballistic properties; no winds, attitude, Earth orientation parameters, higher gravity terms, or third-body forces are included.",
        "- The independent force reference shares SciPy, NumPy, constants, and floating-point arithmetic with production. It is a useful code/formulation cross-check but not a third-party software validation.",
        "- No operational, flight-qualified, or orbit-determination accuracy is established.", "",
        "## 10. Conclusions and next research steps", "",
        "The Cartesian two-body implementation tracks the independent Kepler solution over eight periods in the selected circular-to-high-eccentricity set with the errors tabulated above. Measured J2 secular node, periapsis, and mean-anomaly rates are close to the first-order theory for the selected non-singular case; observed a/e/i excursions are periodic at first order. Solver method and physical input envelopes both affect finite-span predictions. The largest uncertainty effect in this experiment must be read from the generated distributions and correlations, not generalized beyond them.", "",
        "Next, enable a configured Orekit runtime and data bundle for exact matched force comparisons; retrieve and archive the cited supplementary atmosphere tables for reproducible point-level matching; then calibrate uncertainty ranges from spacecraft geometry/Cd and published residual data. Preserve the current analytical Kepler benchmark as the baseline regression oracle.", "",
        "## Reproduction", "",
        "From `satellite-orbit-simulator/`, run `python experiments/independent_validation/run_independent_validation.py`. Output settings, software versions, constants, initial states, solver parameters, and actual measurements are saved in `results/independent_validation_results.json`. CSV histories and PNG/HTML plots sit beside the JSON.", "",
        "## References", "",
        "- Picone, J. M., Hedin, A. E., Drob, D. P., and Aikin, A. C. (2002), NRLMSISE-00 empirical model and statistical comparisons, *JGR Space Physics*, [doi:10.1029/2002JA009430](https://doi.org/10.1029/2002JA009430). The paper describes drag/accelerometer inputs and publishes density residuals for historical subsets.",
        "- Orekit project documentation: [propagation architecture](https://www.orekit.org/site-orekit-latest/architecture/propagation.html), [Python wrapper](https://www.orekit.org/forge/projects/orekit-python-wrapper), and [downloads/data files](https://www.orekit.org/download.html).",
        "- SciPy `solve_ivp` official reference: [methods and solver controls](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html).",
        "- First-order secular J2 equations cross-checked against the published [MIT GPS lecture notes](https://ocw.mit.edu/courses/12-540-principles-of-the-global-positioning-system-spring-2012/2e7e22888dd18714ed32cbd3a592c520_MIT12_540S12_lec5.pdf) and standard averaged disturbing-potential results."
    ])
    (OUTPUT.parent / "INDEPENDENT_VALIDATION_REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main() -> None:
    OUTPUT.mkdir(parents=True,exist_ok=True)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-results",action="store_true",help="Rebuild report and plots from the completed JSON/CSV data without rerunning integrations.")
    parser.add_argument("--refresh-numerics",action="store_true",help="Re-run only the J2-rate and numerical-method experiments, then rebuild other outputs from saved data.")
    args=parser.parse_args()
    if args.reuse_results or args.refresh_numerics:
        payload=json.loads((OUTPUT/"independent_validation_results.json").read_text(encoding="utf-8"))
        if args.refresh_numerics:
            print("Refreshing J2 rates and method comparisons",flush=True)
            payload["metadata"]["last_numerical_refresh_utc"]=datetime.now(timezone.utc).isoformat()
            payload["j2_secular"],new_j2_history=j2_secular_validation()
            payload["integrator_method_comparison"],new_method_history=method_comparison()
            _csv(OUTPUT/"j2_secular_timeseries.csv",new_j2_history)
            _csv(OUTPUT/"integrator_method_summary.csv",payload["integrator_method_comparison"])
            _csv(OUTPUT/"integrator_method_timeseries.csv",new_method_history)
            j2_flat={"duration_days":payload["j2_secular"]["duration_days"],"solver":payload["j2_secular"]["solver"],**payload["j2_secular"]["initial_elements"]}
            for key,values in payload["j2_secular"]["measurements"].items():
                for metric,value in values.items(): j2_flat[f"{key}_{metric}"]=value
            j2_flat.update({f"conservation_{key}":value for key,value in payload["j2_secular"]["conservation"].items()})
            _csv(OUTPUT/"j2_secular_summary.csv",[j2_flat])
        previous_path=ROOT/"experiments"/"atmospheric_validation"/"results"/"atmospheric_validation_results.json"
        if previous_path.exists():
            previous=json.loads(previous_path.read_text(encoding="utf-8"))
            payload["environmental_decay_scenarios_from_prior_experiment"]=previous.get("activity_dependent_decay",[])
            payload["metadata"]["environmental_decay_source"]="previous reproducible atmospheric-validation run"
            (OUTPUT/"independent_validation_results.json").write_text(json.dumps(payload,indent=2,allow_nan=False),encoding="utf-8")
        def rows(name: str, numeric: tuple[str,...]) -> list[dict[str,object]]:
            with (OUTPUT/name).open(newline="",encoding="utf-8") as stream: records=list(csv.DictReader(stream))
            for item in records:
                for key in numeric:
                    if item.get(key) not in (None, ""):
                        item[key]=float(item[key])
            return records
        two_history=rows("two_body_analytical_timeseries.csv",("time_s","orbits_elapsed","position_error_km","velocity_error_km_s","semimajor_axis_error_km","eccentricity_error","inclination_error_deg","specific_energy_error_km2_s2","angular_momentum_vector_error_km2_s","orbital_period_error_s","numerical_x_km","reference_x_km"))
        j2_history=rows("j2_secular_timeseries.csv",("time_s","time_days","a_km","e","i_rad","raan_rad","argp_rad","mean_anomaly_rad"))
        method_history=rows("integrator_method_timeseries.csv",("time_s","position_disagreement_km","velocity_disagreement_km_s","true_anomaly_phase_disagreement_rad"))
        mc=rows("monte_carlo_orbital_decay.csv",("final_altitude_km",))
        sensitivity=rows("one_at_a_time_sensitivity.csv",("value","final_altitude_km"))
        atmosphere=rows("atmospheric_spatial_sensitivity.csv",("altitude_geodetic_km","latitude_deg","local_solar_time_h_approx","longitude_deg","f107_sfu","f107a_sfu","ap_daily","total_mass_density_kg_m3"))
        write_plots(payload["two_body_cases"],two_history,j2_history,payload["integrator_method_comparison"],method_history,mc,sensitivity,atmosphere,payload["published_atmosphere_reference_statistics"])
        write_report(payload)
        print(f"Regenerated report and plots in {OUTPUT}")
        return
    print("Running analytical two-body cases",flush=True)
    two_summary,two_history=two_body_validation()
    print("Running J2 secular-rate case",flush=True)
    j2_summary,j2_history=j2_secular_validation()
    print("Comparing numerical methods and independent force reference",flush=True)
    method_summary,method_history=method_comparison()
    print("Running bounded sensitivity and Monte Carlo experiments",flush=True)
    sensitivity,mc_config,mc=uncertainty_analysis()
    print("Sampling NRLMSISE spatial and environmental responses",flush=True)
    atmosphere_rows,literature=atmosphere_context()
    metadata={"generated_utc":datetime.now(timezone.utc).isoformat(),"python":platform.python_version(),"numpy":version("numpy"),"scipy":version("scipy"),
        "mu_km3_s2":MU_KM3_S2,"j2":J2,"earth_reference_radius_km":EARTH_RADIUS_KM,"epoch_utc":EPOCH.isoformat(),
        "external_propagator":{"name":"Orekit","installed":False,"java_runtime_found":False,"comparison_status":"not executed; no Orekit or Java runtime in active environment; data files also absent"},
        "references":{"two_body":"independent Kepler equation solution; Newton iteration and perifocal state equations in tests/reference/kepler.py","j2":"independently coded zonal acceleration and secular averaged-potential formula","numerical":"SciPy solve_ivp methods with separate reference acceleration; same SciPy library means not independent third-party software"}}
    previous_atmosphere_path=ROOT/"experiments"/"atmospheric_validation"/"results"/"atmospheric_validation_results.json"
    prior_environment_decay=[]
    if previous_atmosphere_path.exists():
        previous=json.loads(previous_atmosphere_path.read_text(encoding="utf-8"))
        prior_environment_decay=previous.get("activity_dependent_decay",[])
    metadata["environmental_decay_source"]="previous reproducible atmospheric-validation run" if prior_environment_decay else "not available"
    payload={"metadata":metadata,"two_body_cases":two_summary,"j2_secular":j2_summary,"integrator_method_comparison":method_summary,
        "uncertainty":mc_config,"atmospheric_spatial_sensitivity":atmosphere_rows,"published_atmosphere_reference_statistics":literature,
        "environmental_decay_scenarios_from_prior_experiment":prior_environment_decay}
    (OUTPUT/"independent_validation_results.json").write_text(json.dumps(payload,indent=2,allow_nan=False),encoding="utf-8")
    two_csv=[{**row,"initial_state_km_km_s":json.dumps(row["initial_state_km_km_s"]),"recovered_elements":json.dumps(row["recovered_elements"])} for row in two_summary]
    _csv(OUTPUT/"two_body_analytical_summary.csv",two_csv);_csv(OUTPUT/"two_body_analytical_timeseries.csv",two_history)
    j2_flat={"duration_days":j2_summary["duration_days"],"solver":j2_summary["solver"],**j2_summary["initial_elements"]}
    for key,values in j2_summary["measurements"].items():
        for metric,value in values.items():
            j2_flat[f"{key}_{metric}"]=value
    _csv(OUTPUT/"j2_secular_summary.csv",[j2_flat])
    _csv(OUTPUT/"j2_secular_timeseries.csv",j2_history);_csv(OUTPUT/"integrator_method_summary.csv",method_summary);_csv(OUTPUT/"integrator_method_timeseries.csv",method_history)
    _csv(OUTPUT/"one_at_a_time_sensitivity.csv",sensitivity);_csv(OUTPUT/"monte_carlo_orbital_decay.csv",mc)
    _csv(OUTPUT/"atmospheric_spatial_sensitivity.csv",atmosphere_rows);_csv(OUTPUT/"published_atmosphere_statistics.csv",literature)
    write_plots(two_summary,two_history,j2_history,method_summary,method_history,mc,sensitivity,atmosphere_rows,literature)
    write_report(payload)
    print(f"Generated independent-validation outputs in {OUTPUT}")


if __name__=="__main__": main()
