import numpy as np

MU_EARTH = 398600.4418  # km^3 / s^2
EARTH_J2_REFERENCE_RADIUS = 6371.0  # km; matches the project's J2 reference
J2_EARTH = 1.08262668e-3  # dimensionless


def gravitational_acceleration(position: np.ndarray) -> np.ndarray:
    """Return the gravitational acceleration vector due to Earth.

    The acceleration is computed from Newtonian gravity using
    a = -MU_EARTH * r / ||r||^3,
    where r is the position vector in kilometers and the result is in km/s^2.

    Args:
        position: A 3D NumPy array representing the spacecraft position in km.

    Returns:
        A NumPy array of shape (3,) containing the acceleration vector in km/s^2.

    Raises:
        TypeError: If the input is not a NumPy array or is not a 3D vector.
        ValueError: If the vector is zero-length or contains non-finite values.
    """
    position_array = np.asarray(position, dtype=float)

    if position_array.shape != (3,):
        raise ValueError("position must be a 3D NumPy vector with exactly 3 elements.")

    if not np.all(np.isfinite(position_array)):
        raise ValueError("position contains non-finite values.")

    radius = np.linalg.norm(position_array)
    if radius == 0.0:
        raise ValueError("position magnitude cannot be zero.")

    acceleration = -MU_EARTH * position_array / (radius ** 3)
    return acceleration.astype(float, copy=False)


def j2_acceleration(position: np.ndarray) -> np.ndarray:
    """Return Earth point-mass plus zonal J2 acceleration in an ECI frame.

    The z axis is assumed aligned with Earth's rotation/symmetry axis. Units are
    km and seconds. This is a fixed-axis, first-order zonal model; it does not
    include Earth rotation in the coordinates or higher gravity harmonics.
    """
    position_array = np.asarray(position, dtype=float)
    if position_array.shape != (3,) or not np.all(np.isfinite(position_array)):
        raise ValueError("position must be a finite 3D vector.")

    radius_squared = float(np.dot(position_array, position_array))
    if radius_squared == 0.0:
        raise ValueError("position magnitude cannot be zero.")

    x, y, z = position_array
    z_fraction = z * z / radius_squared
    point_mass = -MU_EARTH * position_array / radius_squared**1.5
    correction = (
        1.5 * J2_EARTH * MU_EARTH * EARTH_J2_REFERENCE_RADIUS**2
        / radius_squared**2.5
    )
    return point_mass + correction * np.array(
        [x * (5.0 * z_fraction - 1.0),
         y * (5.0 * z_fraction - 1.0),
         z * (5.0 * z_fraction - 3.0)],
        dtype=float,
    )


def state_derivative(time: float, state: np.ndarray) -> np.ndarray:
    """Return the time derivative of a spacecraft state vector.

    The state is ordered as [x, y, z, vx, vy, vz], where units are km and km/s.
    The derivative returned is [vx, vy, vz, ax, ay, az], with acceleration in km/s^2.

    Args:
        time: Time in seconds. Included to match the ODE signature used by solvers.
        state: Six-element state vector [x, y, z, vx, vy, vz].

    Returns:
        A six-element NumPy array containing the state derivative.

    Raises:
        TypeError: If the state is not a NumPy array-like object.
        ValueError: If the state does not contain six finite elements.
    """
    del time

    state_array = np.asarray(state, dtype=float)

    if state_array.shape != (6,):
        raise ValueError("state must be a six-element vector [x, y, z, vx, vy, vz].")

    if not np.all(np.isfinite(state_array)):
        raise ValueError("state contains non-finite values.")

    position = state_array[:3]
    velocity = state_array[3:]
    acceleration = gravitational_acceleration(position)

    derivative = np.empty(6, dtype=float)
    derivative[:3] = velocity
    derivative[3:] = acceleration
    return derivative


def j2_state_derivative(time: float, state: np.ndarray) -> np.ndarray:
    """State derivative for Earth point-mass plus J2 gravity."""
    del time
    state_array = np.asarray(state, dtype=float)
    if state_array.shape != (6,) or not np.all(np.isfinite(state_array)):
        raise ValueError("state must be a finite six-element [r, v] vector.")
    derivative = np.empty(6, dtype=float)
    derivative[:3] = state_array[3:]
    derivative[3:] = j2_acceleration(state_array[:3])
    return derivative
