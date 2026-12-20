from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

from simulation.attitude import quaternion_derivative, quaternion_normalize, quaternion_to_rotation_matrix
from simulation.physics import gravitational_acceleration


@dataclass
class SpacecraftConfig:
    dry_mass_kg: float
    propellant_mass_kg: float = 0.0
    inertia: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=float))
    max_thrust_n: float = 0.0
    isp_s: float = 0.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.dry_mass_kg) or self.dry_mass_kg <= 0.0:
            raise ValueError("dry_mass_kg must be a positive finite number.")
        if not np.isfinite(self.propellant_mass_kg) or self.propellant_mass_kg < 0.0:
            raise ValueError("propellant_mass_kg must be a non-negative finite number.")
        inertia = np.asarray(self.inertia, dtype=float)
        if inertia.shape != (3, 3):
            raise ValueError("inertia must be a 3x3 matrix.")
        if not np.all(np.isfinite(inertia)):
            raise ValueError("inertia contains non-finite values.")
        if not np.allclose(inertia, inertia.T, atol=1e-12):
            raise ValueError("inertia must be symmetric.")
        if np.any(np.linalg.eigvalsh(inertia) <= 0.0):
            raise ValueError("inertia must be positive definite.")
        self.inertia = inertia


@dataclass
class SpacecraftControl:
    throttle: float = 0.0
    body_force_vector: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))
    torque_vector: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))

    def __post_init__(self) -> None:
        self.throttle = float(self.throttle)
        if not np.isfinite(self.throttle) or self.throttle < 0.0 or self.throttle > 1.0:
            raise ValueError("throttle must be in the range [0, 1].")
        force = np.asarray(self.body_force_vector, dtype=float)
        if force.shape != (3,):
            raise ValueError("body_force_vector must be a 3-element vector.")
        if not np.all(np.isfinite(force)):
            raise ValueError("body_force_vector contains non-finite values.")
        torque = np.asarray(self.torque_vector, dtype=float)
        if torque.shape != (3,):
            raise ValueError("torque_vector must be a 3-element vector.")
        if not np.all(np.isfinite(torque)):
            raise ValueError("torque_vector contains non-finite values.")
        self.body_force_vector = force
        self.torque_vector = torque


def _thrust_and_mass_flow(
    config: SpacecraftConfig,
    control: SpacecraftControl,
    current_mass_kg: float,
) -> tuple[np.ndarray, float]:
    if config.max_thrust_n <= 0.0 or config.isp_s <= 0.0 or control.throttle <= 0.0:
        return np.zeros(3, dtype=float), 0.0
    if current_mass_kg <= config.dry_mass_kg:
        return np.zeros(3, dtype=float), 0.0

    body_force = np.asarray(control.body_force_vector, dtype=float)
    if body_force.shape != (3,) or np.allclose(body_force, 0.0):
        return np.zeros(3, dtype=float), 0.0

    force_magnitude = control.throttle * config.max_thrust_n
    force_norm = np.linalg.norm(body_force)
    if force_norm == 0.0:
        return np.zeros(3, dtype=float), 0.0
    thrust_body = (force_magnitude / force_norm) * body_force
    mdot = force_magnitude / (config.isp_s * 9.80665)
    return thrust_body, mdot


def _normalize_quaternion_rows(states: np.ndarray) -> np.ndarray:
    normalized = states.copy()
    for i in range(normalized.shape[0]):
        normalized[i, 6:10] = quaternion_normalize(normalized[i, 6:10])
    return normalized


def spacecraft_state_derivative(
    time: float,
    state: np.ndarray,
    config: SpacecraftConfig,
    control: SpacecraftControl,
) -> np.ndarray:
    """Return the derivative of a 14-element spacecraft state vector.

    State layout: [x, y, z, vx, vy, vz, qw, qx, qy, qz, wx, wy, wz, mass]
    with position in km, velocity in km/s, quaternion [w, x, y, z], angular velocity in rad/s,
    and mass in kg.
    """
    del time

    state_array = np.asarray(state, dtype=float)
    if state_array.shape != (14,):
        raise ValueError("state must be a 14-element vector [r, v, q, omega, mass].")
    if not np.all(np.isfinite(state_array)):
        raise ValueError("state contains non-finite values.")

    position = state_array[:3]
    velocity = state_array[3:6]
    quaternion = quaternion_normalize(state_array[6:10])
    angular_velocity = state_array[10:13]
    mass = float(state_array[13])
    if mass < config.dry_mass_kg:
        raise ValueError("state mass cannot be below dry mass.")

    gravity = gravitational_acceleration(position)

    thrust_body = np.zeros(3, dtype=float)
    mdot = 0.0
    if mass > config.dry_mass_kg:
        thrust_body, mdot = _thrust_and_mass_flow(config, control, mass)

    if np.linalg.norm(thrust_body) > 0.0:
        rotation = quaternion_to_rotation_matrix(quaternion)
        thrust_inertial = rotation @ thrust_body
        thrust_acceleration = thrust_inertial / mass / 1000.0
    else:
        thrust_acceleration = np.zeros(3, dtype=float)

    acceleration = gravity + thrust_acceleration
    qdot = quaternion_derivative(quaternion, angular_velocity)

    inertia_tensor = np.asarray(config.inertia, dtype=float)
    torque = np.asarray(control.torque_vector, dtype=float)
    if torque.shape != (3,):
        raise ValueError("control.torque_vector must be a 3-element vector.")
    angular_acceleration = np.linalg.solve(inertia_tensor, torque - np.cross(angular_velocity, inertia_tensor @ angular_velocity))

    derivative = np.empty(14, dtype=float)
    derivative[:3] = velocity
    derivative[3:6] = acceleration
    derivative[6:10] = qdot
    derivative[10:13] = angular_acceleration
    derivative[13] = -mdot
    return derivative


def propagate_spacecraft(
    initial_state: np.ndarray,
    duration: float,
    time_step: float,
    config: SpacecraftConfig,
    control: SpacecraftControl,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate a spacecraft state through time using a numerical ODE solver."""
    state_array = np.asarray(initial_state, dtype=float)

    if state_array.shape != (14,):
        raise ValueError("initial_state must be a 14-element spacecraft state vector.")
    if not np.all(np.isfinite(state_array)):
        raise ValueError("initial_state contains non-finite values.")
    if not np.isfinite(duration) or duration <= 0.0:
        raise ValueError("duration must be a positive finite number in seconds.")
    if not np.isfinite(time_step) or time_step <= 0.0:
        raise ValueError("time_step must be a positive finite number in seconds.")
    if np.linalg.norm(state_array[:3]) <= 0.0:
        raise ValueError("initial position magnitude must be greater than zero.")
    if state_array[13] < config.dry_mass_kg:
        raise ValueError("initial mass cannot be below dry mass.")

    def _dry_mass_event(t: float, y: np.ndarray) -> float:
        del t
        return float(y[13]) - config.dry_mass_kg

    _dry_mass_event.terminal = True
    _dry_mass_event.direction = -1

    def _rhs(t: float, y: np.ndarray) -> np.ndarray:
        y_norm = np.asarray(y, dtype=float).copy()
        y_norm[6:10] = quaternion_normalize(y_norm[6:10])
        return spacecraft_state_derivative(t, y_norm, config, control)

    num_steps = max(1, int(np.ceil(duration / time_step)))
    output_times = np.linspace(0.0, duration, num_steps + 1)

    solution = solve_ivp(
        _rhs,
        (0.0, duration),
        state_array,
        method="RK45",
        t_eval=output_times,
        events=_dry_mass_event,
        rtol=1e-9,
        atol=1e-12,
    )

    if not solution.success and not solution.t_events[0]:
        raise RuntimeError(f"Spacecraft propagation failed: {solution.message}")
    if not np.all(np.isfinite(solution.y)):
        raise RuntimeError("Spacecraft propagation produced non-finite states.")

    states = _normalize_quaternion_rows(solution.y.T)
    if np.any(states[:, 13] < config.dry_mass_kg - 1e-9):
        raise RuntimeError("Spacecraft mass dropped below dry mass.")

    return solution.t, states
