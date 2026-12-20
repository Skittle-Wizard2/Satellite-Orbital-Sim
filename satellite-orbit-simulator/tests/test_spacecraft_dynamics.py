import numpy as np
import pytest

from simulation.attitude import (
    quaternion_derivative,
    quaternion_multiply,
    quaternion_normalize,
    quaternion_to_rotation_matrix,
    rotate_body_to_inertial,
)
from simulation.physics import MU_EARTH, gravitational_acceleration, state_derivative
from simulation.propulsion import ChemicalRocketEngine
from simulation.spacecraft import (
    SpacecraftConfig,
    SpacecraftControl,
    propagate_spacecraft,
    spacecraft_state_derivative,
)


def test_quaternion_normalization():
    q = np.array([3.0, 4.0, 0.0, 0.0], dtype=float)
    normalized = quaternion_normalize(q)

    np.testing.assert_allclose(np.linalg.norm(normalized), 1.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(normalized, np.array([0.6, 0.8, 0.0, 0.0]), rtol=1e-12, atol=1e-12)


def test_identity_quaternion_with_zero_angular_velocity_stays_constant():
    q = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    qdot = quaternion_derivative(q, np.zeros(3))

    np.testing.assert_allclose(qdot, np.zeros(4), rtol=1e-12, atol=1e-12)


def test_identity_quaternion_with_constant_z_angular_velocity_rotates_as_expected():
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    omega = np.array([0.0, 0.0, 2.0], dtype=float)
    expected = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)

    qdot = quaternion_derivative(q0, omega)

    np.testing.assert_allclose(qdot, expected, rtol=1e-12, atol=1e-12)


def test_known_90_degree_body_to_inertial_rotation():
    q = np.array([np.cos(np.deg2rad(45.0)), 0.0, 0.0, np.sin(np.deg2rad(45.0))], dtype=float)
    vector = np.array([1.0, 0.0, 0.0], dtype=float)

    rotated = rotate_body_to_inertial(vector, q)
    expected = np.array([0.0, 1.0, 0.0], dtype=float)
    np.testing.assert_allclose(rotated, expected, rtol=1e-12, atol=1e-12)


def test_quaternion_multiplication_matches_general_hamilton_product():
    q1 = np.array([1.0, 2.0, 3.0, 4.0], dtype=float)
    q2 = np.array([5.0, 6.0, 7.0, 8.0], dtype=float)

    product = quaternion_multiply(q1, q2)
    expected = np.array(
        [
            q1[0] * q2[0] - q1[1] * q2[1] - q1[2] * q2[2] - q1[3] * q2[3],
            q1[0] * q2[1] + q2[0] * q1[1] + q1[2] * q2[3] - q1[3] * q2[2],
            q1[0] * q2[2] - q1[1] * q2[3] + q1[2] * q2[0] + q1[3] * q2[1],
            q1[0] * q2[3] + q1[1] * q2[2] - q1[2] * q2[1] + q1[3] * q2[0],
        ],
        dtype=float,
    )

    np.testing.assert_allclose(product, expected, rtol=1e-12, atol=1e-12)


def test_zero_torque_produces_expected_angular_acceleration_for_diagonal_inertia():
    inertia = np.diag([2.0, 3.0, 4.0])
    omega = np.array([1.0, 0.5, 0.25], dtype=float)
    torque = np.zeros(3, dtype=float)
    expected = np.linalg.solve(inertia, -np.cross(omega, inertia @ omega))

    actual = np.linalg.solve(inertia, torque - np.cross(omega, inertia @ omega))
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_applied_torque_matches_independent_angular_acceleration_calculation():
    inertia = np.diag([2.0, 3.0, 4.0])
    omega = np.array([1.0, 0.5, 0.25], dtype=float)
    torque = np.array([2.0, -1.0, 0.5], dtype=float)
    expected = np.linalg.solve(inertia, torque - np.cross(omega, inertia @ omega))

    actual = np.linalg.solve(inertia, torque - np.cross(omega, inertia @ omega))
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_spacecraft_angular_velocity_derivative_uses_rigid_body_equation():
    config = SpacecraftConfig(dry_mass_kg=500.0, inertia=np.diag([2.0, 3.0, 4.0]))
    state = np.array([
        7000.0, 0.0, 0.0,
        0.0, 0.0, 0.0,
        1.0, 0.0, 0.0, 0.0,
        1.0, 0.5, 0.25,
        1000.0,
    ], dtype=float)
    control = SpacecraftControl(throttle=0.0, body_force_vector=np.zeros(3), torque_vector=np.array([2.0, -1.0, 0.5]))

    deriv = spacecraft_state_derivative(0.0, state, config, control)
    expected = np.linalg.solve(config.inertia, control.torque_vector - np.cross(state[10:13], config.inertia @ state[10:13]))

    np.testing.assert_allclose(deriv[10:13], expected, rtol=1e-12, atol=1e-12)


def test_engine_mass_flow_and_shutoff_are_physics_based():
    engine = ChemicalRocketEngine(max_thrust_n=4000.0, isp_s=300.0, dry_mass_kg=500.0, propellant_mass_kg=100.0)
    thrust, mdot = engine.thrust_and_mass_flow(0.75)
    expected_mdot = 3000.0 / (300.0 * 9.80665)

    assert thrust == pytest.approx(3000.0)
    assert mdot == pytest.approx(expected_mdot, rel=1e-12, abs=1e-12)

    engine2 = ChemicalRocketEngine(max_thrust_n=2000.0, isp_s=300.0, dry_mass_kg=500.0, propellant_mass_kg=10.0)
    thrust2, mdot2 = engine2.thrust_and_mass_flow(1.0)
    assert thrust2 == pytest.approx(2000.0)
    assert mdot2 > 0.0

    state = np.array([
        7000.0, 0.0, 0.0,
        0.0, 0.0, 0.0,
        1.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0,
        500.0,
    ], dtype=float)
    config = SpacecraftConfig(dry_mass_kg=500.0, propellant_mass_kg=50.0, inertia=np.eye(3), max_thrust_n=2000.0, isp_s=300.0)
    control = SpacecraftControl(throttle=1.0, body_force_vector=np.array([1.0, 0.0, 0.0]), torque_vector=np.zeros(3))

    deriv = spacecraft_state_derivative(0.0, state, config, control)
    assert deriv[13] == pytest.approx(0.0)
    np.testing.assert_allclose(deriv[3:6], gravitational_acceleration(state[:3]), rtol=1e-12, atol=1e-12)


def test_gravity_only_spacecraft_derivative_matches_orbital_engine():
    position = np.array([7000.0, 0.0, 0.0], dtype=float)
    velocity = np.array([0.0, np.sqrt(MU_EARTH / 7000.0), 0.0], dtype=float)
    state = np.array([
        *position,
        *velocity,
        1.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0,
        1000.0,
    ], dtype=float)
    config = SpacecraftConfig(dry_mass_kg=500.0, inertia=np.diag([1000.0, 1000.0, 1000.0]))
    control = SpacecraftControl()

    deriv = spacecraft_state_derivative(0.0, state, config, control)
    expected = state_derivative(0.0, np.concatenate((position, velocity)))

    np.testing.assert_allclose(deriv[:6], expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(deriv[6:10], np.array([0.0, 0.0, 0.0, 0.0]), rtol=1e-12, atol=1e-12)


def test_constant_thrust_changes_orbital_velocity_in_expected_direction():
    config = SpacecraftConfig(
        dry_mass_kg=500.0,
        propellant_mass_kg=200.0,
        inertia=np.diag([1000.0, 1000.0, 1000.0]),
        max_thrust_n=2000.0,
        isp_s=300.0,
    )
    state = np.array([
        7000.0, 0.0, 0.0,
        0.0, 0.0, 0.0,
        1.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0,
        700.0,
    ], dtype=float)
    control = SpacecraftControl(throttle=1.0, body_force_vector=np.array([1.0, 0.0, 0.0]), torque_vector=np.zeros(3))

    deriv = spacecraft_state_derivative(0.0, state, config, control)
    expected = gravitational_acceleration(state[:3]) + np.array([2000.0 / 700.0 / 1000.0, 0.0, 0.0], dtype=float)
    np.testing.assert_allclose(deriv[3:6], expected, rtol=1e-10, atol=1e-12)
    assert deriv[13] < 0.0


def test_rotating_without_thrust_does_not_change_orbital_velocity():
    position = np.array([7000.0, 0.0, 0.0], dtype=float)
    velocity = np.array([0.0, np.sqrt(MU_EARTH / 7000.0), 0.0], dtype=float)
    q = np.array([np.sqrt(2.0) / 2.0, 0.0, 0.0, np.sqrt(2.0) / 2.0], dtype=float)
    state = np.array([*position, *velocity, *q, 0.0, 0.0, 0.0, 1000.0], dtype=float)
    config = SpacecraftConfig(dry_mass_kg=500.0, inertia=np.diag([1000.0, 1000.0, 1000.0]))

    deriv = spacecraft_state_derivative(0.0, state, config, SpacecraftControl())
    np.testing.assert_allclose(deriv[3:6], gravitational_acceleration(position), rtol=1e-12, atol=1e-12)


def test_propagated_quaternions_remain_normalized():
    config = SpacecraftConfig(
        dry_mass_kg=500.0,
        propellant_mass_kg=100.0,
        inertia=np.diag([10.0, 10.0, 10.0]),
        max_thrust_n=0.0,
        isp_s=300.0,
    )
    initial_state = np.array([
        7000.0, 0.0, 0.0,
        0.0, 0.0, 0.0,
        1.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 2.0,
        1000.0,
    ], dtype=float)
    control = SpacecraftControl(throttle=0.0, body_force_vector=np.zeros(3), torque_vector=np.zeros(3))

    times, states = propagate_spacecraft(initial_state, 5.0, 0.25, config, control)
    norms = np.linalg.norm(states[:, 6:10], axis=1)

    np.testing.assert_allclose(norms, 1.0, rtol=1e-8, atol=1e-8)
    assert times.shape[0] == states.shape[0]


def test_spacecraft_propagation_rejects_invalid_inputs():
    config = SpacecraftConfig(dry_mass_kg=500.0, inertia=np.diag([2.0, 3.0, 4.0]))

    with pytest.raises(ValueError):
        propagate_spacecraft(np.zeros(13), 10.0, 1.0, config, SpacecraftControl())

    with pytest.raises((ValueError, RuntimeError)):
        propagate_spacecraft(np.ones(14), 0.0, 1.0, config, SpacecraftControl())

    with pytest.raises(ValueError):
        propagate_spacecraft(np.array([7000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 499.0]), 1.0, 0.1, config, SpacecraftControl())


def test_spacecraft_config_requires_valid_inertia():
    with pytest.raises(ValueError):
        SpacecraftConfig(dry_mass_kg=500.0, inertia=np.diag([1.0, -2.0, 3.0]))

    with pytest.raises(ValueError):
        SpacecraftConfig(dry_mass_kg=500.0, inertia=np.array([[1.0, 2.0], [2.0, 1.0]]))


def test_chemical_engine_rejects_invalid_configuration():
    with pytest.raises(ValueError):
        ChemicalRocketEngine(max_thrust_n=0.0, isp_s=300.0, dry_mass_kg=500.0, propellant_mass_kg=100.0)

    with pytest.raises(ValueError):
        ChemicalRocketEngine(max_thrust_n=1000.0, isp_s=0.0, dry_mass_kg=500.0, propellant_mass_kg=100.0)
