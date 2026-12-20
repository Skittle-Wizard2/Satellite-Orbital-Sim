from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from simulation.atmosphere import (
    AtmosphericDensityModel,
    DragProperties,
    ExponentialAtmosphere,
    atmospheric_drag_acceleration,
)
from simulation.physics import EARTH_J2_REFERENCE_RADIUS, j2_state_derivative, state_derivative


def propagate_orbit(
    initial_state: np.ndarray,
    duration: float,
    time_step: float,
    force_model: str = "two_body",
    rtol: float = 1e-9,
    atol: float | np.ndarray = 1e-12,
    max_step: float = np.inf,
    drag_properties: DragProperties | None = None,
    atmosphere_model: AtmosphericDensityModel | None = None,
    stop_altitude_km: float | None = None,
    method: str = "RK45",
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate a spacecraft state forward in time using a numerical ODE solver.

    The orbit is integrated under Earth-centered gravity using SciPy's solve_ivp with
    RK45 (default), DOP853 or Radau. The state vector is ordered as [x, y, z, vx, vy, vz], with
    position in kilometers, velocity in km/s, and time in seconds.

    Args:
        initial_state: Six-element state vector [x, y, z, vx, vy, vz].
        duration: Total integration time in seconds. Must be positive.
        time_step: Maximum uniform output interval in seconds. Must be positive.
        force_model: ``"two_body"`` or ``"j2"``; defaults to two-body gravity.
        drag_properties: Optional fixed spacecraft mass, reference area, and
            drag coefficient. Supplying it enables atmospheric drag once.
        atmosphere_model: Optional density model in kg/m^3 as a function of
            altitude in km. Defaults to :class:`ExponentialAtmosphere` when
            drag is enabled.
        stop_altitude_km: Optional terminal geocentric-altitude threshold. If
            crossed while descending, propagation returns the sampled history
            plus the interpolated terminal state instead of reaching duration.
        method: SciPy integration method. ``"RK45"`` preserves the existing
            default; ``"DOP853"`` and ``"Radau"`` are also supported for
            accuracy and stiffness comparisons.
        rtol: Positive relative error tolerance passed to SciPy RK45.
        atol: Positive absolute error tolerance (scalar or six-state vector).
        max_step: Positive upper bound for RK45 internal steps in seconds.
            Defaults to infinity, leaving adaptive step selection unconstrained.

    Returns:
        A tuple (times, states), where times is a 1D array of output times and states
        is a 2D array of shape (len(times), 6) containing the propagated state at each
        time.

    Raises:
        ValueError: If the state vector or time inputs are invalid.
        RuntimeError: If the numerical integration fails.
    """
    state_array = np.asarray(initial_state, dtype=float)

    if state_array.shape != (6,):
        raise ValueError("initial_state must be a six-element NumPy array [x, y, z, vx, vy, vz].")

    if not np.all(np.isfinite(state_array)):
        raise ValueError("initial_state contains non-finite values.")

    if not np.isfinite(duration) or duration <= 0.0:
        raise ValueError("duration must be a positive finite number in seconds.")

    if not np.isfinite(time_step) or time_step <= 0.0:
        raise ValueError("time_step must be a positive finite number in seconds.")

    if force_model not in ("two_body", "j2"):
        raise ValueError("force_model must be 'two_body' or 'j2'.")
    if method not in ("RK45", "DOP853", "Radau"):
        raise ValueError("method must be 'RK45', 'DOP853', or 'Radau'.")
    if drag_properties is not None and not isinstance(drag_properties, DragProperties):
        raise TypeError("drag_properties must be a DragProperties instance or None.")
    if atmosphere_model is not None and drag_properties is None:
        raise ValueError("atmosphere_model requires drag_properties to enable drag.")
    if stop_altitude_km is not None:
        if not np.isfinite(stop_altitude_km) or stop_altitude_km < 0.0:
            raise ValueError("stop_altitude_km must be a nonnegative finite number or None.")
        initial_altitude = float(np.linalg.norm(state_array[:3]) - EARTH_J2_REFERENCE_RADIUS)
        if initial_altitude <= stop_altitude_km:
            raise ValueError("initial altitude must be above stop_altitude_km.")

    if not np.isfinite(rtol) or rtol <= 0.0:
        raise ValueError("rtol must be a positive finite number.")
    atol_array = np.asarray(atol, dtype=float)
    if atol_array.shape not in ((), (6,)) or not np.all(np.isfinite(atol_array)) or np.any(atol_array <= 0.0):
        raise ValueError("atol must be a positive finite scalar or six-element vector.")
    if np.isnan(max_step) or max_step <= 0.0:
        raise ValueError("max_step must be a positive number of seconds.")

    if np.linalg.norm(state_array[:3]) <= 0.0:
        raise ValueError("initial position magnitude must be greater than zero.")

    num_steps = max(1, int(np.ceil(duration / time_step)))
    output_times = np.linspace(0.0, duration, num_steps + 1)

    gravity_derivative = state_derivative if force_model == "two_body" else j2_state_derivative
    if drag_properties is None:
        # Keep the original exact derivative path when drag is not requested.
        derivative_function = gravity_derivative
    else:
        selected_atmosphere = atmosphere_model if atmosphere_model is not None else ExponentialAtmosphere()

        def derivative_function(time: float, state: np.ndarray) -> np.ndarray:
            derivative = gravity_derivative(time, state)
            derivative[3:] += atmospheric_drag_acceleration(
                state[:3], state[3:], drag_properties, selected_atmosphere,
                time_s=time,
            )
            return derivative

    events = None
    if stop_altitude_km is not None:
        def _altitude_event(time: float, state: np.ndarray) -> float:
            del time
            return float(np.linalg.norm(state[:3]) - EARTH_J2_REFERENCE_RADIUS - stop_altitude_km)

        _altitude_event.terminal = True
        _altitude_event.direction = -1
        events = _altitude_event

    solution = solve_ivp(
        derivative_function,
        (0.0, duration),
        state_array,
        method=method,
        t_eval=output_times,
        rtol=rtol,
        atol=atol_array,
        max_step=max_step,
        events=events,
    )

    if not solution.success:
        raise RuntimeError(f"Orbit propagation failed: {solution.message}")

    altitude_event_occurred = bool(solution.t_events and len(solution.t_events[0]) > 0)
    if len(solution.t) != len(output_times) and not altitude_event_occurred:
        raise RuntimeError(
            "Orbit propagation did not return all requested output samples and did not reach the requested final time. "
            f"Expected {len(output_times)} samples but solver returned {len(solution.t)}."
        )

    times = solution.t
    states = solution.y.T
    if altitude_event_occurred:
        event_time = float(solution.t_events[0][0])
        event_state = solution.y_events[0][0]
        if not len(times) or not np.isclose(times[-1], event_time, rtol=0.0, atol=1e-9):
            times = np.append(times, event_time)
            states = np.vstack((states, event_state))
    return times, states
