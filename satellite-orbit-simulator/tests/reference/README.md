# Independent Keplerian Reference

This module provides a closed-form reference for elliptic two-body Earth orbits.
It is separate from `simulation.orbital_elements`, `simulation.physics`, and
`simulation.integrator`; it must not import those production modules.

## Units and coordinate conventions

- Length: kilometres (km)
- Time: seconds (s)
- Velocity: kilometres per second (km/s)
- Angles: radians for API values and intermediate calculations
- Earth gravitational parameter: `398600.4418 km^3/s^2`
- Earth reference radius: `6371.0 km`

A state is `[x, y, z, vx, vy, vz]` in an Earth-centered inertial Cartesian frame.
The perifocal PQW frame has:

- P along eccentricity/periapsis
- Q in the orbital plane 90 degrees from P
- W normal to the orbital plane

The inertial state is formed with
`R3(RAAN) @ R1(inclination) @ R3(argument_of_periapsis)`, where
`R1` is a positive right-hand rotation about the x-axis and `R3` is a positive
right-hand rotation about the z-axis.

## Elliptic anomaly equations

For semi-major axis `a > 0` and eccentricity `0 <= e < 1`, mean motion is

`n = sqrt(mu / a^3)`.

The eccentric anomaly `E` is found from Kepler's equation:

`M = E - e sin(E)`.

For a chosen time `t` relative to the initial epoch,

`M = M0 + n * t`.

Mean anomaly is reduced to `[-pi, pi]` for numerical conditioning. Newton-Raphson
iteration uses

`E_new = E_old - (E_old - e sin(E_old) - M) /
                 (1 - e cos(E_old))`.

The implementation starts with `M` and accepts convergence when the residual is
below `1e-13 radians` or the Newton step is below `1e-13 radians`, with an upper
bound of 50 iterations. The residual criterion is stronger near `e` close to 1,
provided floating-point evaluation remains finite.

## Perifocal state

Given eccentric anomaly:

`rp = [a(cos(E) - e), a sqrt(1-e^2) sin(E), 0]`

`vp = sqrt(mu/a) / (1-e cos(E)) *
      [-sin(E), sqrt(1-e^2) cos(E), 0]`

Position and velocity are subsequently multiplied by the independent inertial
rotation matrix. Initial conditions may also be represented directly by true
anomaly; that true anomaly is converted to eccentric anomaly for the reference.

## Numerical assumptions

- These equations describe an ideal Keplerian point-mass Earth orbit.
- No $J_2$, drag, third-body gravity, relativity, or thrust is included.
- `t` is elapsed time from the epoch where `nu0` is evaluated, not absolute UTC.
- Benchmark periapses should be checked separately against Earth surface radius.
- This module is intentionally independent of production orbital-element and
  propagation code so that these closed-form equations provide a scientific oracle.
