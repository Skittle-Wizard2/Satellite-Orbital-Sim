from __future__ import annotations

import numpy as np


def quaternion_normalize(quaternion: np.ndarray) -> np.ndarray:
    """Normalize a quaternion to unit length."""
    q = np.asarray(quaternion, dtype=float)
    if q.shape != (4,):
        raise ValueError("quaternion must have exactly 4 elements [w, x, y, z].")
    if not np.all(np.isfinite(q)):
        raise ValueError("quaternion contains non-finite values.")
    norm = np.linalg.norm(q)
    if norm == 0.0:
        raise ValueError("quaternion norm cannot be zero.")
    return q / norm


def quaternion_multiply(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Return the Hamilton product of two scalar-first quaternions."""
    q1 = np.asarray(first, dtype=float)
    q2 = np.asarray(second, dtype=float)
    if q1.shape != (4,) or q2.shape != (4,):
        raise ValueError("quaternions must each have exactly 4 elements.")
    if not np.all(np.isfinite(q1)) or not np.all(np.isfinite(q2)):
        raise ValueError("quaternion contains non-finite values.")

    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    product = np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=float,
    )
    return product


def quaternion_to_rotation_matrix(quaternion: np.ndarray) -> np.ndarray:
    """Convert a unit quaternion [w, x, y, z] into a rotation matrix."""
    q = quaternion_normalize(quaternion)
    w, x, y, z = q

    rotation = np.array(
        [
            [1.0 - 2.0 * (y**2 + z**2), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x**2 + z**2), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x**2 + y**2)],
        ],
        dtype=float,
    )
    return rotation


def rotate_body_to_inertial(vector: np.ndarray, quaternion: np.ndarray) -> np.ndarray:
    """Rotate a vector from body coordinates into inertial coordinates."""
    v = np.asarray(vector, dtype=float)
    if v.shape != (3,):
        raise ValueError("vector must be a 3-element NumPy array.")
    if not np.all(np.isfinite(v)):
        raise ValueError("vector contains non-finite values.")
    rotation = quaternion_to_rotation_matrix(quaternion)
    return rotation @ v


def rotate_inertial_to_body(vector: np.ndarray, quaternion: np.ndarray) -> np.ndarray:
    """Rotate a vector from inertial coordinates into body coordinates."""
    v = np.asarray(vector, dtype=float)
    if v.shape != (3,):
        raise ValueError("vector must be a 3-element NumPy array.")
    if not np.all(np.isfinite(v)):
        raise ValueError("vector contains non-finite values.")
    rotation = quaternion_to_rotation_matrix(quaternion)
    return rotation.T @ v


def quaternion_derivative(quaternion: np.ndarray, angular_velocity_body: np.ndarray) -> np.ndarray:
    """Return the quaternion time derivative for body angular velocity in rad/s."""
    q = quaternion_normalize(quaternion)
    omega = np.asarray(angular_velocity_body, dtype=float)
    if omega.shape != (3,):
        raise ValueError("angular_velocity_body must be a 3-element NumPy array.")
    if not np.all(np.isfinite(omega)):
        raise ValueError("angular_velocity_body contains non-finite values.")

    q_omega = np.array([0.0, *omega], dtype=float)
    qdot = 0.5 * quaternion_multiply(q, q_omega)
    return qdot
