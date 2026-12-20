"""Independent $J_2$ force and potential reference.

This module is independent of all production simulation and Kepler modules.
It implements only Earth point-mass plus $J_2$ acceleration, the matching
specific mechanical energy, and $z$ angular momentum.

Units:
- position: km
- velocity: km/s
- acceleration: km/s^2
- potential and specific energy: km^2/s^2
- angular momentum: km^2/s
- angles: radians
"""

from __future__ import annotations

import numpy as np

MU_EARTH_KM3_S2 = 398600.4418
EARTH_RADIUS_KM = 6371.0
J2_EARTH = 1.08262668e-3


def validate_position(position: np.ndarray) -> np.ndarray:
    position_array = np.asarray(position, dtype=float)
    if position_array.shape != (3,) or not np.all(np.isfinite(position_array)):
        raise ValueError("position must be a finite 3-element vector")
    radius = float(np.linalg.norm(position_array))
    if radius == 0.0:
        raise ValueError("position magnitude cannot be zero")
    return position_array


def validate_state(state: np.ndarray) -> np.ndarray:
    state_array = np.asarray(state, dtype=float)
    if state_array.shape != (6,) or not np.all(np.isfinite(state_array)):
        raise ValueError("state must be a finite 6-element [r,v] vector")
    validate_position(state_array[:3])
    return state_array


def j2_potential(position: np.ndarray,
                 j2: float = J2_EARTH,
                 mu: float = MU_EARTH_KM3_S2,
                 radius_earth: float = EARTH_RADIUS_KM) -> float:
    """Return standard Earth point-mass plus $J_2$ specific potential.

    Phi = -mu/r + J2*mu*Re^2/(2*r^5)*(3*z^2-r^2)
    """
    position_array = validate_position(position)
    j2_value = float(j2)
    mu_value = float(mu)
    earth_radius = float(radius_earth)
    if not np.isfinite(j2_value) or j2_value < 0.0:
        raise ValueError("j2 must be a non-negative finite number")
    if not np.isfinite(mu_value) or mu_value <= 0.0:
        raise ValueError("mu must be a positive finite number")
    if not np.isfinite(earth_radius) or earth_radius <= 0.0:
        raise ValueError("earth radius must be positive and finite")

    x, y, z = position_array
    radius_squared = x*x + y*y + z*z
    radius = np.sqrt(radius_squared)
    return float(
        -mu_value / radius
        + j2_value * mu_value * earth_radius**2 * (3.0*z*z-radius_squared)
        / (2.0 * radius_squared**2.5)
    )


def j2_acceleration(position: np.ndarray,
                    j2: float = J2_EARTH,
                    mu: float = MU_EARTH_KM3_S2,
                    radius_earth: float = EARTH_RADIUS_KM) -> np.ndarray:
    """Return independent Cartesian Earth point-mass + $J_2$ acceleration.

    Units: km/s^2.

    a = -mu*r/r^3 + J2*mu*Re^2/(2*r^5) *
        [x(5z^2/r^2-1), y(5z^2/r^2-1), z(5z^2/r^2-3)].
    """
    position_array = validate_position(position)
    j2_value = float(j2)
    mu_value = float(mu)
    earth_radius = float(radius_earth)
    if not np.isfinite(j2_value) or j2_value < 0.0:
        raise ValueError("j2 must be a non-negative finite number")
    if not np.isfinite(mu_value) or mu_value <= 0.0:
        raise ValueError("mu must be a positive finite number")
    if not np.isfinite(earth_radius) or earth_radius <= 0.0:
        raise ValueError("earth radius must be positive and finite")

    x, y, z = position_array
    radius_squared = x*x + y*y + z*z
    radius = np.sqrt(radius_squared)
    z_fraction = z*z / radius_squared

    point_mass = -mu_value * position_array / radius_squared**1.5
    correction = (
        1.5
        * j2_value
        * mu_value
        * earth_radius**2
        / radius_squared**2.5
    )
    return point_mass + correction * np.array([
        x * (5.0*z_fraction-1.0),
        y * (5.0*z_fraction-1.0),
        z * (5.0*z_fraction-3.0),
    ])


def specific_mechanical_energy(state: np.ndarray,
                               j2: float = J2_EARTH,
                               mu: float = MU_EARTH_KM3_S2,
                               radius_earth: float = EARTH_RADIUS_KM) -> float:
    """Return kinetic plus matching standard J2 potential, in km^2/s^2."""
    state_array = validate_state(state)
    position = state_array[:3]
    velocity = state_array[3:]
    kinetic = 0.5 * float(np.dot(velocity, velocity))
    return float(kinetic + j2_potential(position, j2, mu, radius_earth))


def lz_angular_momentum(state: np.ndarray) -> float:
    """Return z-component angular momentum Lz=x*vy-y*vx, in km^2/s."""
    state_array = validate_state(state)
    x, y, _, vx, vy, _ = state_array
    return float(x*vy-y*vx)


def relative_energy_drift(values: np.ndarray,
                          epsilon_floor: float = 1e-12) -> float:
    """Return maximum relative drift of specific mechanical energy."""
    energy = np.asarray(values, dtype=float)
    if energy.ndim != 1 or energy.size == 0:
        raise ValueError("energy values must be a non-empty 1-D array")
    if not np.all(np.isfinite(energy)):
        raise ValueError("energy values must be finite")
    floor = float(epsilon_floor)
    if not np.isfinite(floor) or floor <= 0.0:
        raise ValueError("epsilon_floor must be positive and finite")
    denominator = max(abs(float(energy[0])), floor)
    return float(np.max(np.abs(energy-energy[0])) / denominator)


def relative_lz_drift(values: np.ndarray,
                      lz_floor_km2_s: float = 1.0) -> tuple[float, float]:
    """Return absolute and relative maximum drift of Lz in native units."""
    lz = np.asarray(values, dtype=float)
    if lz.ndim != 1 or lz.size == 0:
        raise ValueError("Lz values must be a non-empty 1-D array")
    if not np.all(np.isfinite(lz)):
        raise ValueError("Lz values must be finite")
    floor = float(lz_floor_km2_s)
    if not np.isfinite(floor) or floor <= 0.0:
        raise ValueError("lz_floor_km2_s must be positive and finite")
    absolute_drift = float(np.max(np.abs(lz-lz[0])))
    relative_drift = float(absolute_drift / max(abs(float(lz[0])), floor))
    return absolute_drift, relative_drift
