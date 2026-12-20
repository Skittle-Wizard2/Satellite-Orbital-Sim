"""Independent classical-element and secular-theory calculations.

This module deliberately avoids imports from ``simulation``. Constants are
shared by value with the simulator configuration so the comparison tests the
equations and integration, not a different Earth model.
"""

from __future__ import annotations

import numpy as np

MU_KM3_S2 = 398600.4418
EARTH_RADIUS_KM = 6371.0
J2 = 1.08262668e-3


def state_to_elements(state: np.ndarray, mu: float = MU_KM3_S2) -> dict[str, float]:
    """Recover classical elliptic elements from one Cartesian state.

    Singular node/periapsis angles are represented as NaN. This study's
    validation cases deliberately use nonzero eccentricity and inclination.
    """
    y = np.asarray(state, dtype=float)
    if y.shape != (6,) or not np.isfinite(y).all():
        raise ValueError("state must be a finite 6-vector")
    r_vec, v_vec = y[:3], y[3:]
    r = float(np.linalg.norm(r_vec))
    h_vec = np.cross(r_vec, v_vec)
    h = float(np.linalg.norm(h_vec))
    if r <= 0.0 or h <= 0.0:
        raise ValueError("state must have nonzero radius and angular momentum")
    energy = 0.5 * float(v_vec @ v_vec) - mu / r
    if energy >= 0.0:
        raise ValueError("reference conversion supports bound elliptic states only")
    a = -mu / (2.0 * energy)
    e_vec = np.cross(v_vec, h_vec) / mu - r_vec / r
    e = float(np.linalg.norm(e_vec))
    inclination = float(np.arccos(np.clip(h_vec[2] / h, -1.0, 1.0)))
    node = np.cross([0.0, 0.0, 1.0], h_vec)
    node_norm = float(np.linalg.norm(node))
    raan = float(np.arctan2(node[1], node[0])) if node_norm > 1e-12 else float("nan")
    if e > 1e-12 and node_norm > 1e-12:
        argp = float(np.arctan2(
            np.dot(np.cross(node, e_vec), h_vec) / (node_norm * e * h),
            np.dot(node, e_vec) / (node_norm * e),
        ))
        nu = float(np.arctan2(
            np.dot(np.cross(e_vec, r_vec), h_vec) / (e * r * h),
            np.dot(e_vec, r_vec) / (e * r),
        ))
    else:
        argp, nu = float("nan"), float("nan")
    if e < 1.0 and np.isfinite(nu):
        ecc_anomaly = 2.0 * np.arctan2(
            np.sqrt(1.0 - e) * np.sin(nu / 2.0),
            np.sqrt(1.0 + e) * np.cos(nu / 2.0),
        )
        mean_anomaly = float(ecc_anomaly - e * np.sin(ecc_anomaly))
    else:
        mean_anomaly = float("nan")
    return {
        "a_km": float(a), "e": e, "i_rad": inclination,
        "raan_rad": raan, "argp_rad": argp, "nu_rad": nu,
        "mean_anomaly_rad": mean_anomaly, "energy_km2_s2": energy,
        "h_km2_s": h,
    }


def keplerian_state(
    a_km: float, e: float, inclination_rad: float, raan_rad: float,
    argp_rad: float, true_anomaly_rad: float,
) -> np.ndarray:
    """Build a Cartesian state from the conic equation and rotation matrix."""
    p = a_km * (1.0 - e * e)
    radius = p / (1.0 + e * np.cos(true_anomaly_rad))
    position_pqw = np.array([
        radius * np.cos(true_anomaly_rad),
        radius * np.sin(true_anomaly_rad), 0.0,
    ])
    velocity_pqw = np.sqrt(MU_KM3_S2 / p) * np.array([
        -np.sin(true_anomaly_rad), e + np.cos(true_anomaly_rad), 0.0,
    ])
    ci, si = np.cos(inclination_rad), np.sin(inclination_rad)
    co, so = np.cos(raan_rad), np.sin(raan_rad)
    cw, sw = np.cos(argp_rad), np.sin(argp_rad)
    rotation = np.array([
        [co*cw-so*sw*ci, -co*sw-so*cw*ci, so*si],
        [so*cw+co*sw*ci, -so*sw+co*cw*ci, -co*si],
        [sw*si, cw*si, ci],
    ])
    return np.r_[rotation @ position_pqw, rotation @ velocity_pqw]


def secular_j2_rates(a_km: float, e: float, inclination_rad: float) -> dict[str, float]:
    """First-order mean-element rates under static axisymmetric J2."""
    p = a_km * (1.0 - e * e)
    n = np.sqrt(MU_KM3_S2 / a_km**3)
    common = J2 * n * (EARTH_RADIUS_KM / p)**2
    cosine = np.cos(inclination_rad)
    raan = -1.5 * common * cosine
    argp = 0.75 * common * (5.0 * cosine**2 - 1.0)
    mean_anomaly = n + 0.75 * common * np.sqrt(1.0 - e * e) * (3.0 * cosine**2 - 1.0)
    return {"raan_rad_s": float(raan), "argp_rad_s": float(argp), "mean_anomaly_rad_s": float(mean_anomaly)}


def independent_j2_acceleration(position_km: np.ndarray) -> np.ndarray:
    """Evaluate J2 acceleration using spherical-coordinate potential gradients."""
    x, y, z = np.asarray(position_km, dtype=float)
    r2 = x*x + y*y + z*z
    if not np.isfinite(r2) or r2 <= 0.0:
        raise ValueError("position must be finite and nonzero")
    r = np.sqrt(r2)
    longitude = np.arctan2(y, x)
    sin_latitude = z / r
    cos_latitude = np.hypot(x, y) / r
    radial_perturbation = (
        1.5 * MU_KM3_S2 * J2 * EARTH_RADIUS_KM**2 / r**4
        * (3.0 * sin_latitude**2 - 1.0)
    )
    latitude_perturbation = (
        -3.0 * MU_KM3_S2 * J2 * EARTH_RADIUS_KM**2 / r**4
        * sin_latitude * cos_latitude
    )
    e_r = np.array([cos_latitude*np.cos(longitude), cos_latitude*np.sin(longitude), sin_latitude])
    e_lat = np.array([-sin_latitude*np.cos(longitude), -sin_latitude*np.sin(longitude), cos_latitude])
    central = -MU_KM3_S2 / r**2 * e_r
    return central + radial_perturbation*e_r + latitude_perturbation*e_lat
