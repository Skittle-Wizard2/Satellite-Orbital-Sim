"""Pure-Python metrics for the Orekit benchmark (no Orekit import required)."""
from __future__ import annotations

import numpy as np

from experiments.independent_validation.reference import state_to_elements
from simulation.physics import EARTH_J2_REFERENCE_RADIUS, J2_EARTH, MU_EARTH


def wrap_angle_difference_rad(left: float, right: float) -> float:
    """Return signed shortest angular difference in [-pi, pi)."""
    return float((left - right + np.pi) % (2.0 * np.pi) - np.pi)


def summarize_state_comparison(times_s: np.ndarray, production: np.ndarray,
                               reference: np.ndarray, force_model: str) -> tuple[dict, list[dict]]:
    """Summarize aligned Cartesian trajectories and osculating element disagreement."""
    times = np.asarray(times_s, dtype=float)
    left, right = np.asarray(production, dtype=float), np.asarray(reference, dtype=float)
    if left.shape != right.shape or left.shape != (len(times), 6):
        raise ValueError("state histories must have matching shape (len(times), 6)")
    position = np.linalg.norm(left[:, :3] - right[:, :3], axis=1)
    velocity = np.linalg.norm(left[:, 3:] - right[:, 3:], axis=1)
    history = []
    for index, time in enumerate(times):
        a, b = state_to_elements(left[index]), state_to_elements(right[index])
        row = {
            "time_s": float(time), "position_difference_km": float(position[index]),
            "velocity_difference_km_s": float(velocity[index]),
        }
        for key in ("a_km", "e", "i_rad", "raan_rad", "argp_rad", "mean_anomaly_rad"):
            va, vb = a[key], b[key]
            row[f"{key}_production"] = va
            row[f"{key}_orekit"] = vb
            row[f"{key}_difference"] = (
                wrap_angle_difference_rad(va, vb) if key.endswith("_rad")
                else float(va - vb) if np.isfinite(va) and np.isfinite(vb) else float("nan")
            )
        energy_a = a["energy_km2_s2"]
        energy_b = b["energy_km2_s2"]
        if force_model == "j2":
            for state, target in ((left[index], "a"), (right[index], "b")):
                r_vec = state[:3]
                radius = float(np.linalg.norm(r_vec))
                z_fraction = float(r_vec[2] ** 2 / radius**2)
                j2_potential = (MU_EARTH * J2_EARTH * EARTH_J2_REFERENCE_RADIUS**2
                                / (2.0 * radius**3) * (3.0 * z_fraction - 1.0))
                if target == "a":
                    energy_a += j2_potential
                else:
                    energy_b += j2_potential
        row["specific_energy_difference_km2_s2"] = energy_a - energy_b
        row["hz_difference_km2_s"] = a["h_km2_s"] * np.cos(a["i_rad"]) - b["h_km2_s"] * np.cos(b["i_rad"])
        row["angular_momentum_difference_km2_s"] = a["h_km2_s"] - b["h_km2_s"]
        history.append(row)

    element_statistics = {}
    for key in ("a_km", "e", "i_rad", "raan_rad", "argp_rad", "mean_anomaly_rad"):
        values = np.asarray([row[f"{key}_difference"] for row in history], dtype=float)
        values = values[np.isfinite(values)]
        if values.size:
            element_statistics[key] = {
                "max_abs": float(np.max(np.abs(values))),
                "rms": float(np.sqrt(np.mean(values**2))),
                "final": float(history[-1][f"{key}_difference"]),
                "valid_sample_count": int(values.size),
            }
        else:
            element_statistics[key] = {
                "max_abs": float("nan"), "rms": float("nan"),
                "final": float("nan"), "valid_sample_count": 0,
            }

    summary = {
        "force_model": force_model,
        "sample_count": int(len(times)),
        "duration_s": float(times[-1] - times[0]),
        "position_error_km_max": float(np.max(position)),
        "position_error_km_rms": float(np.sqrt(np.mean(position**2))),
        "position_error_km_final": float(position[-1]),
        "velocity_error_km_s_max": float(np.max(velocity)),
        "velocity_error_km_s_rms": float(np.sqrt(np.mean(velocity**2))),
        "velocity_error_km_s_final": float(velocity[-1]),
        "element_difference_final": {key: history[-1][f"{key}_difference"] for key in (
            "a_km", "e", "i_rad", "raan_rad", "argp_rad", "mean_anomaly_rad"
        )},
        "element_difference_statistics": element_statistics,
        "classical_angle_note": "RAAN/argp/mean anomaly are only interpreted for nonsingular cases; configured cases have e>=0.001 and non-equatorial inclination.",
        "j2_conserved_quantity_note": "For J2, compare specific energy including the J2 potential and axial angular momentum; osculating Keplerian energy and full angular momentum are not conserved.",
    }
    return summary, history


def invariant_drift(states: np.ndarray, force_model: str) -> dict[str, float]:
    """Compute endpoint drift of appropriate specific energy and h_z."""
    states = np.asarray(states, dtype=float)
    r, v = states[:, :3], states[:, 3:]
    radius = np.linalg.norm(r, axis=1)
    h_z = np.cross(r, v)[:, 2]
    h_magnitude = np.linalg.norm(np.cross(r, v), axis=1)
    if force_model == "two_body":
        energy = 0.5 * np.sum(v * v, axis=1) - MU_EARTH / radius
    elif force_model == "j2":
        z_fraction = r[:, 2] ** 2 / radius**2
        u_j2 = MU_EARTH * J2_EARTH * EARTH_J2_REFERENCE_RADIUS**2 / (2.0 * radius**3) * (3.0 * z_fraction - 1.0)
        energy = 0.5 * np.sum(v * v, axis=1) - MU_EARTH / radius + u_j2
    else:
        raise ValueError("force_model must be 'two_body' or 'j2'")
    return {
        "relative_energy_drift": float((energy[-1] - energy[0]) / abs(energy[0])),
        "relative_hz_drift": float((h_z[-1] - h_z[0]) / abs(h_z[0])),
        "relative_angular_momentum_drift": float(
            (h_magnitude[-1] - h_magnitude[0]) / abs(h_magnitude[0])
        ),
    }
