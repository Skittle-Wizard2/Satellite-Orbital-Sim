"""Matched-coordinate atmosphere comparison and common-window decay analysis.

The local experiment reuses the executed atmospheric-validation trajectories.
It does not claim independent empirical validation when observations are not
available locally.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
from importlib.metadata import version

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from simulation.atmosphere import (  # noqa: E402
    ExponentialAtmosphere, NRLMSISE00Atmosphere, WGS84_ECCENTRICITY_SQUARED,
    WGS84_SEMI_MAJOR_AXIS_KM,
)

OUT = Path(__file__).resolve().parent / "results" / "atmosphere"
SOURCE = ROOT / "experiments" / "atmospheric_validation" / "results"
EPOCH = datetime(2024, 3, 20, 12, 0, tzinfo=timezone.utc)
ENV = {"f107_sfu": 140.0, "f107a_sfu": 140.0, "ap_daily": 4.0}


def csv_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def geodetic_to_geocentric_altitude_km(altitude_km: float, latitude_deg: float) -> float:
    """Convert WGS84 geodetic point height to radius minus simulator R=6371 km."""
    lat = np.radians(latitude_deg)
    a = WGS84_SEMI_MAJOR_AXIS_KM
    e2 = WGS84_ECCENTRICITY_SQUARED
    prime_vertical = a / np.sqrt(1.0 - e2*np.sin(lat)**2)
    x = (prime_vertical + altitude_km) * np.cos(lat)
    z = (prime_vertical*(1.0-e2) + altitude_km) * np.sin(lat)
    return float(np.hypot(x, z) - 6371.0)


def density_comparison() -> list[dict]:
    exp_model = ExponentialAtmosphere()
    msis = NRLMSISE00Atmosphere(EPOCH, **ENV)
    rows = []
    for latitude in (0.0, 45.0, 80.0):
        for altitude in (150., 200., 250., 300., 350., 400., 450., 500., 600., 700., 800.):
            radial_altitude = geodetic_to_geocentric_altitude_km(altitude, latitude)
            rho_exp = exp_model.density_kg_m3(radial_altitude)
            rho_msis = msis.density_kg_m3(altitude, latitude_deg=latitude,
                longitude_deg=0.0, datetime_utc=EPOCH)
            difference = rho_exp-rho_msis
            rows.append({"epoch_utc": EPOCH.isoformat(), "geodetic_altitude_km": altitude,
                "geodetic_latitude_deg": latitude, "longitude_deg": 0.0,
                "geocentric_altitude_for_exponential_km": radial_altitude,
                **ENV, "exponential_density_kg_m3": rho_exp,
                "nrlmsise00_density_kg_m3": rho_msis,
                "absolute_difference_kg_m3": abs(difference),
                "relative_difference_pct_vs_nrlmsise": 100.0*difference/rho_msis,
                "density_ratio_nrlmsise_to_exponential": rho_msis/rho_exp,
                "log_density_error_ln_exp_over_msis": float(np.log(rho_exp/rho_msis)),
                "comparison_kind": "model-to-model disagreement; no observational truth"})
    return rows


def density_activity_sensitivity() -> list[dict]:
    scenarios = {
        "quiet": {"f107_sfu": 70., "f107a_sfu": 70., "ap_daily": 4.},
        "nominal": ENV,
        "high_solar": {"f107_sfu": 200., "f107a_sfu": 200., "ap_daily": 4.},
        "elevated_geomagnetic": {"f107_sfu": 140., "f107a_sfu": 140., "ap_daily": 50.},
    }
    output = []
    for case, indices in scenarios.items():
        model = NRLMSISE00Atmosphere(EPOCH, **indices)
        for alt in (200., 300., 400., 600.):
            value = model.density_kg_m3(alt, latitude_deg=0., longitude_deg=0., datetime_utc=EPOCH)
            output.append({"case": case, "epoch_utc": EPOCH.isoformat(), "altitude_geodetic_km": alt,
                           "latitude_deg": 0., "longitude_deg": 0., **indices,
                           "density_kg_m3": value, "input_case_hypothetical": True})
    return output


def common_window_decay() -> list[dict]:
    history = csv_rows(SOURCE / "orbital_decay_timeseries.csv")
    output = []
    for altitude in (200., 300., 400., 500., 600.):
        for gravity_pair in (("two_body_exponential_drag", "two_body_nrlmsise00_drag"),
                             ("j2_exponential_drag", "j2_nrlmsise00_drag")):
            selected = {}
            for scenario_id in gravity_pair:
                selected[scenario_id] = sorted(
                    [r for r in history if r["scenario_id"] == scenario_id
                     and float(r["initial_altitude_km"]) == altitude], key=lambda r: float(r["time_s"]))
            if not all(selected.values()):
                raise ValueError(f"missing executed trajectories for {altitude} km: {gravity_pair}")
            common_end = min(float(selected[name][-1]["time_s"]) for name in gravity_pair)
            metrics = {}
            for name, rows in selected.items():
                t = np.asarray([float(r["time_s"]) for r in rows])
                metrics[name] = {
                    key: float(np.interp(common_end, t, [float(r[key]) for r in rows]))
                    for key in ("altitude_geocentric_km", "semimajor_axis_osculating_km",
                                "eccentricity_osculating", "density_used_kg_m3",
                                "drag_acceleration_magnitude_km_s2")
                }
                energy_key = ("specific_total_j2_energy_km2_s2" if name.startswith("j2_")
                              else "specific_point_mass_energy_km2_s2")
                metrics[name]["specific_energy_km2_s2"] = float(np.interp(common_end, t,
                    [float(r[energy_key]) for r in rows]))
            exp_name, msis_name = gravity_pair
            exp, msis = metrics[exp_name], metrics[msis_name]
            output.append({"initial_altitude_km": altitude,
                "gravity_configuration": "J2" if exp_name.startswith("j2") else "two_body",
                "common_elapsed_time_days": common_end/86400.,
                "exponential_altitude_km": exp["altitude_geocentric_km"],
                "nrlmsise_altitude_km": msis["altitude_geocentric_km"],
                "nrlmsise_minus_exp_altitude_km": msis["altitude_geocentric_km"]-exp["altitude_geocentric_km"],
                "nrlmsise_minus_exp_semimajor_axis_km": msis["semimajor_axis_osculating_km"]-exp["semimajor_axis_osculating_km"],
                "nrlmsise_minus_exp_eccentricity": msis["eccentricity_osculating"]-exp["eccentricity_osculating"],
                "nrlmsise_minus_exp_density_kg_m3": msis["density_used_kg_m3"]-exp["density_used_kg_m3"],
                "nrlmsise_minus_exp_drag_acceleration_km_s2": msis["drag_acceleration_magnitude_km_s2"]-exp["drag_acceleration_magnitude_km_s2"],
                "nrlmsise_minus_exp_specific_energy_km2_s2": msis["specific_energy_km2_s2"]-exp["specific_energy_km2_s2"],
                "comparison_kind": "matched numerical scenarios; atmosphere models disagree, not measured model error"})
    return output


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    densities = density_comparison()
    activity = density_activity_sensitivity()
    decay = common_window_decay()
    write_csv(OUT / "matched_coordinate_density_comparison.csv", densities)
    write_csv(OUT / "environmental_sensitivity.csv", activity)
    write_csv(OUT / "common_window_orbital_decay.csv", decay)
    ratio = np.asarray([r["density_ratio_nrlmsise_to_exponential"] for r in densities])
    absolute = np.asarray([r["absolute_difference_kg_m3"] for r in densities])
    relative_abs = np.asarray([abs(r["relative_difference_pct_vs_nrlmsise"]) for r in densities])
    log_error = np.asarray([r["log_density_error_ln_exp_over_msis"] for r in densities])
    summary = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_access_date": "2026-12-06", "software": {"python": platform.python_version(),
            "numpy": np.__version__, "pymsis": version("pymsis")},
        "epoch_utc": EPOCH.isoformat(), "environment": ENV,
        "density_comparison_count": len(densities), "altitudes_geodetic_km": [150,200,250,300,350,400,450,500,600,700,800],
        "latitudes_deg": [0,45,80], "density_ratio_range_nrlmsise_to_exponential": [float(np.min(ratio)),float(np.max(ratio))],
        "mean_absolute_relative_model_disagreement_pct": float(np.mean([abs(r["relative_difference_pct_vs_nrlmsise"]) for r in densities])),
        "model_disagreement_statistics": {
            "absolute_density_difference_kg_m3": {"median": float(np.median(absolute)), "p90": float(np.percentile(absolute,90)), "maximum": float(np.max(absolute))},
            "absolute_relative_difference_percent": {"median": float(np.median(relative_abs)), "p90": float(np.percentile(relative_abs,90)), "maximum": float(np.max(relative_abs))},
            "signed_log_ratio_ln_exponential_over_nrlmsise": {"mean": float(np.mean(log_error)), "median": float(np.median(log_error)), "rmse": float(np.sqrt(np.mean(log_error**2))), "p90_absolute": float(np.percentile(np.abs(log_error),90))}},
        "environment_sensitivity_cases": len(activity), "common_window_decay_cases": len(decay),
        "external_observation_data_used": False,
        "external_data_availability_attempt": "TU Delft thermosphere portal identifies density products as CC BY 4.0; local HTTPS request failed because DNS resolution returned 'No such host is known'. No reference values were fabricated or downloaded.",
        "model_details": {"exponential": "4e-12 kg/m^3 at 400 km, H=60 km, 100-1000 km; geocentric altitude relative to 6371 km",
                          "empirical": "PyMSIS NRLMSISE-00; total mass density; WGS84 geodetic lat/lon/alt; UTC; explicit F10.7/F10.7a/Ap; no network lookup"},
        "comparison_interpretation": "Model-to-model differences, not independent empirical error; input assumptions match at the same WGS84 point after converting that point to simulator geocentric altitude for the exponential model.",
        "decay_source": str(SOURCE / "orbital_decay_timeseries.csv"),
        "reference_sources": {
            "NASA CCMC NRLMSIS-00 model page": {"url": "https://ccmc.gsfc.nasa.gov/models/NRLMSIS~00/",
                "accessed": "2026-12-06", "role": "official model inputs and outputs, not observational truth"},
            "Picone et al. 2002": {"url": "https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2002JA009430",
                "accessed": "2026-12-06", "role": "published aggregate model/data residual context; not pointwise validation"},
            "TU Delft thermosphere density portal": {"url": "https://thermosphere.tudelft.nl/data/data/",
                "accessed": "2026-12-06", "announced_dataset": "version_02", "announced_license": "CC BY 4.0",
                "retrieval_status": "not retrieved; local DNS resolution failed"}},
        "decay_provenance": {"source_csv": str(SOURCE / "orbital_decay_timeseries.csv"),
            "earth_mu_km3_s2": 398600.4418, "earth_j2": 1.08262668e-3,
            "earth_reference_radius_km": 6371.0,
            "initial_elements": {"a_km": "R_earth + altitude parameter", "e": 0.001,
                "inclination_deg": 51.6, "raan_deg": 25.0, "argument_of_periapsis_deg": 40.0,
                "true_anomaly_deg": 10.0},
            "epoch_utc": EPOCH.isoformat(), "duration_requested_days": {"200": 14, "300": 30,
                "400": 30, "500": 30, "600": 30}, "solver": "SciPy solve_ivp RK45",
            "rtol": 1e-8, "atol_state": [1e-7,1e-7,1e-7,1e-10,1e-10,1e-10],
            "max_step_s": 1800, "output_step_s": 1800, "stop_altitude_km": 120,
            "spacecraft": {"mass_kg": 100, "reference_area_m2": 2, "drag_coefficient": 2.2},
            "solar_geomagnetic_inputs": ENV}}
    (OUT / "atmosphere_benchmark.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8,5))
    for latitude in (0.,45.,80.):
        rows = sorted([r for r in densities if r["geodetic_latitude_deg"] == latitude], key=lambda r:r["geodetic_altitude_km"])
        ax.semilogy([r["geodetic_altitude_km"] for r in rows], [r["density_ratio_nrlmsise_to_exponential"] for r in rows], marker="o", label=f"{latitude:g}° geodetic")
    ax.axhline(1., color="black", linewidth=.8); ax.set(xlabel="Geodetic altitude (km)", ylabel="NRLMSISE-00 / exponential density", title="Model disagreement at matched WGS84 locations")
    ax.grid(True, which="both", alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(OUT/"density_model_disagreement.png", dpi=180); plt.close(fig)

    fig, axes = plt.subplots(1,2,figsize=(12,5))
    for gravity in ("two_body","J2"):
        rows = [r for r in decay if r["gravity_configuration"] == gravity]
        axes[0].plot([r["initial_altitude_km"] for r in rows], [r["nrlmsise_minus_exp_altitude_km"] for r in rows], "o-", label=gravity)
        axes[1].plot([r["initial_altitude_km"] for r in rows], [r["nrlmsise_minus_exp_semimajor_axis_km"] for r in rows], "o-", label=gravity)
    axes[0].axhline(0,color="black",linewidth=.8); axes[1].axhline(0,color="black",linewidth=.8)
    axes[0].set(xlabel="Initial altitude parameter (km)", ylabel="NRLMSISE − exponential altitude (km)", title="At common stop-window endpoint")
    axes[1].set(xlabel="Initial altitude parameter (km)", ylabel="NRLMSISE − exponential semimajor axis (km)", title="Matched duration differences")
    for ax in axes: ax.grid(alpha=.25); ax.legend()
    fig.suptitle("Drag-model scenario sensitivity; not lifetime validation"); fig.tight_layout(); fig.savefig(OUT/"common_window_decay_disagreement.png",dpi=180); plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
