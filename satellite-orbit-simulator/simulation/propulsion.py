from __future__ import annotations

import numpy as np


class ChemicalRocketEngine:
    """A simple ideal rocket model for spacecraft propulsion."""

    def __init__(
        self,
        max_thrust_n: float,
        isp_s: float,
        dry_mass_kg: float,
        propellant_mass_kg: float,
    ) -> None:
        if not np.isfinite(max_thrust_n) or max_thrust_n <= 0.0:
            raise ValueError("max_thrust_n must be a positive finite number.")
        if not np.isfinite(isp_s) or isp_s <= 0.0:
            raise ValueError("isp_s must be a positive finite number.")
        if not np.isfinite(dry_mass_kg) or dry_mass_kg <= 0.0:
            raise ValueError("dry_mass_kg must be a positive finite number.")
        if not np.isfinite(propellant_mass_kg) or propellant_mass_kg < 0.0:
            raise ValueError("propellant_mass_kg must be a non-negative finite number.")

        self.max_thrust_n = float(max_thrust_n)
        self.isp_s = float(isp_s)
        self.dry_mass_kg = float(dry_mass_kg)
        self.propellant_mass_kg = float(propellant_mass_kg)

    def thrust_and_mass_flow(self, throttle: float) -> tuple[float, float]:
        """Return thrust (N) and mass flow rate (kg/s) for a throttle command."""
        throttle = float(throttle)
        if not np.isfinite(throttle) or throttle < 0.0 or throttle > 1.0:
            raise ValueError("throttle must be in the range [0, 1].")

        if self.propellant_mass_kg <= 0.0 or throttle == 0.0:
            return 0.0, 0.0

        thrust_n = throttle * self.max_thrust_n
        mass_flow_kg_s = thrust_n / (self.isp_s * 9.80665)
        return thrust_n, mass_flow_kg_s

    def consume_propellant(self, current_mass_kg: float, dt: float, throttle: float) -> float:
        """Return the mass remaining after consuming propellant during a timestep."""
        if not np.isfinite(current_mass_kg) or current_mass_kg <= 0.0:
            raise ValueError("current_mass_kg must be a positive finite number.")
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be a positive finite number.")

        thrust_n, mdot = self.thrust_and_mass_flow(throttle)
        if thrust_n <= 0.0:
            return float(current_mass_kg)

        available_mass = current_mass_kg - self.dry_mass_kg
        if available_mass <= 0.0:
            return float(self.dry_mass_kg)

        consumed = min(mdot * dt, available_mass)
        new_mass = current_mass_kg - consumed
        return float(new_mass)
