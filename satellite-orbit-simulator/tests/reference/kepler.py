"""Independent closed-form elliptic Keplerian reference solver.

Units:
- distance: km
- time: s
- velocity: km/s
- angles: radians

This module intentionally contains no imports from the production simulation
package.  Its purpose is to provide an analytical oracle for testing the
numerical propagator.
"""

from __future__ import annotations

from collections.abc import Sequence
import numpy as np

MU_EARTH_KM3_S2 = 398600.4418
EARTH_RADIUS_KM = 6371.0

TimeInput = float | np.ndarray | Sequence[float]


def _as_times(times: TimeInput) -> np.ndarray:
    """Return elapsed times as a one-dimensional float array."""
    time_array = np.asarray(times, dtype=float)
    if time_array.ndim == 0:
        time_array = time_array.reshape(1)
    else:
        time_array = time_array.ravel()

    if time_array.size == 0:
        raise ValueError("times must contain at least one elapsed time")
    if not np.all(np.isfinite(time_array)):
        raise ValueError("times must contain only finite values")
    if np.any(time_array < 0.0):
        raise ValueError("elapsed times must be non-negative")
    return time_array


def _validate_elements(a: float, e: float) -> tuple[float, float]:
    a_value = float(a)
    e_value = float(e)
    if not np.isfinite(a_value) or a_value <= 0.0:
        raise ValueError("semi-major axis a must be positive and finite")
    if not np.isfinite(e_value) or not 0.0 <= e_value < 1.0:
        raise ValueError("eccentricity e must satisfy 0 <= e < 1")
    return a_value, e_value


def true_anomaly_to_eccentric_anomaly(nu_rad: float, e: float) -> float:
    """Convert true anomaly to eccentric anomaly for an elliptic orbit."""
    _, e_value = _validate_elements(1.0, e)
    nu_value = float(nu_rad)
    if not np.isfinite(nu_value):
        raise ValueError("true anomaly must be finite")
    return float(np.arctan2(
        np.sqrt(1.0 - e_value**2) * np.sin(nu_value),
        e_value + np.cos(nu_value),
    ))


def solve_kepler_newton(mean_anomaly: float | np.ndarray, e: float) -> np.ndarray:
    """Solve M = E - e sin(E) with Newton-Raphson iteration.

    Mean and eccentric anomalies are in radians.  The mean anomaly is wrapped
    to [-pi, pi] before iteration.  The initial guess is M itself, which is
    adequate for elliptic Kepler equations and avoids importing any production
    anomaly utilities.

    Convergence uses a maximum Newton correction of 1e-13 radians and a maximum
    Kepler residual of 1e-13 radians.  The method is limited to 50 iterations.
    """
    _, e_value = _validate_elements(1.0, e)
    mean_array = np.asarray(mean_anomaly, dtype=float)
    if not np.all(np.isfinite(mean_array)):
        raise ValueError("mean anomaly must contain only finite values")

    mean_wrapped = (np.asarray(mean_array) + np.pi) % (2.0 * np.pi) - np.pi
    eccentric = mean_wrapped.copy()

    for _ in range(50):
        residual = eccentric - e_value * np.sin(eccentric) - mean_wrapped
        derivative = 1.0 - e_value * np.cos(eccentric)
        if np.all(np.abs(derivative) > 1e-15):
            step = residual / derivative
        else:
            raise RuntimeError("Kepler equation derivative became singular")

        eccentric -= step
        new_residual = eccentric - e_value * np.sin(eccentric) - mean_wrapped
        if (
            np.max(np.abs(new_residual)) <= 1e-13
            and np.max(np.abs(step)) <= 1e-13
        ):
            return eccentric

    residual = eccentric - e_value * np.sin(eccentric) - mean_wrapped
    raise RuntimeError(
        "Newton-Raphson Kepler solver did not converge; "
        f"maximum residual={np.max(np.abs(residual)):.3e}"
    )


def perifocal_state(
    a: float,
    e: float,
    eccentric_anomaly: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return closed-form position and velocity in the perifocal PQW frame.

    Position is in km and velocity is in km/s.
    """
    a_value, e_value = _validate_elements(a, e)
    eccentric = np.asarray(eccentric_anomaly, dtype=float)

    if eccentric.ndim == 0:
        eccentric = eccentric.reshape(1)
    else:
        eccentric = eccentric.ravel()
    if not np.all(np.isfinite(eccentric)):
        raise ValueError("eccentric anomaly must contain only finite values")

    sqrt_term = np.sqrt(1.0 - e_value**2)
    position = np.column_stack((
        a_value * (np.cos(eccentric) - e_value),
        a_value * sqrt_term * np.sin(eccentric),
        np.zeros_like(eccentric),
    ))

    denominator = 1.0 - e_value * np.cos(eccentric)
    velocity_scale = np.sqrt(MU_EARTH_KM3_S2 / a_value)
    velocity = np.column_stack((
        -velocity_scale * np.sin(eccentric) / denominator,
        velocity_scale * sqrt_term * np.cos(eccentric) / denominator,
        np.zeros_like(eccentric),
    ))
    return position, velocity


def perifocal_to_inertial_rotation(
    inclination_rad: float,
    raan_rad: float,
    argument_of_periapsis_rad: float,
) -> np.ndarray:
    """Construct R3(RAAN) R1(inclination) R3(argument_of_periapsis)."""
    angles = np.asarray(
        [inclination_rad, raan_rad, argument_of_periapsis_rad], dtype=float
    )
    if not np.all(np.isfinite(angles)):
        raise ValueError("orientation angles must be finite")

    inclination, raan, argument_of_periapsis = angles
    ci, si = np.cos(inclination), np.sin(inclination)
    cr, sr = np.cos(raan), np.sin(raan)
    cw, sw = np.cos(argument_of_periapsis), np.sin(argument_of_periapsis)

    r3_raan = np.array([
        [cr, -sr, 0.0],
        [sr, cr, 0.0],
        [0.0, 0.0, 1.0],
    ])
    r1_inclination = np.array([
        [1.0, 0.0, 0.0],
        [0.0, ci, -si],
        [0.0, si, ci],
    ])
    r3_periapsis = np.array([
        [cw, -sw, 0.0],
        [sw, cw, 0.0],
        [0.0, 0.0, 1.0],
    ])
    return r3_raan @ r1_inclination @ r3_periapsis


def propagate_keplerian_ellipse(
    a: float,
    e: float,
    inclination_rad: float,
    raan_rad: float,
    argument_of_periapsis_rad: float,
    true_anomaly0_rad: float,
    times: TimeInput,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Propagate an elliptic two-body orbit at elapsed output times.

    Parameters use radians for all angles and km/s for velocities implicitly.
    The returned tuple is `(times, positions, velocities, states)`:

    - `times`: 1-D elapsed-time array in seconds
    - `positions`: shape `(N, 3)` in inertial km
    - `velocities`: shape `(N, 3)` in inertial km/s
    - `states`: shape `(N, 6)` with `[r, v]` in inertial units

    The true anomaly `true_anomaly0_rad` applies at elapsed time zero.  Its
    conversion to eccentric anomaly and subsequent Kepler equation evolution
    are independent of the production orbital-element implementation.
    """
    a_value, e_value = _validate_elements(a, e)
    time_array = _as_times(times)

    eccentric0 = true_anomaly_to_eccentric_anomaly(true_anomaly0_rad, e_value)
    mean0 = eccentric0 - e_value * np.sin(eccentric0)
    mean_motion = np.sqrt(MU_EARTH_KM3_S2 / a_value**3)
    mean_anomaly = mean0 + mean_motion * time_array

    eccentric = solve_kepler_newton(mean_anomaly, e_value)
    perifocal_position, perifocal_velocity = perifocal_state(
        a_value, e_value, eccentric
    )

    rotation = perifocal_to_inertial_rotation(
        inclination_rad,
        raan_rad,
        argument_of_periapsis_rad,
    )
    inertial_position = perifocal_position @ rotation.T
    inertial_velocity = perifocal_velocity @ rotation.T

    states = np.column_stack((inertial_position, inertial_velocity))
    return time_array, inertial_position, inertial_velocity, states


def periapsis_radius(a: float, e: float) -> float:
    """Return periapsis radius in km."""
    a_value, e_value = _validate_elements(a, e)
    return a_value * (1.0 - e_value)


def orbital_period(a: float) -> float:
    """Return elliptic orbital period in seconds."""
    a_value, _ = _validate_elements(a, 0.0)
    return float(2.0 * np.pi * np.sqrt(a_value**3 / MU_EARTH_KM3_S2))
