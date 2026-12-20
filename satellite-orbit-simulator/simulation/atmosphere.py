"""Atmospheric density and drag utilities for the educational orbit model.

Positions and velocities use the simulator's km / s convention. Atmospheric
density uses kg / m^3, area uses m^2, and spacecraft mass uses kg.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Protocol

import numpy as np

from simulation.physics import EARTH_J2_REFERENCE_RADIUS

EARTH_ROTATION_RATE_RAD_S = 7.2921150e-5
METERS_PER_KILOMETER = 1000.0
WGS84_SEMI_MAJOR_AXIS_KM = 6378.137
WGS84_FLATTENING = 1.0 / 298.257223563
WGS84_ECCENTRICITY_SQUARED = WGS84_FLATTENING * (2.0 - WGS84_FLATTENING)
J2000_JULIAN_DATE = 2451545.0


class AtmosphericDensityModel(Protocol):
    """Interface for density models; return mass density in kg / m^3."""

    def density_kg_m3(self, altitude_km: float) -> float:
        """Return density at geocentric altitude in km."""


def _validated_utc_datetime(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("datetime must be timezone-aware.")
    return value.astimezone(timezone.utc)


def eci_to_ecef_position_km(position_eci_km: np.ndarray, datetime_utc: datetime) -> np.ndarray:
    """Rotate ECI to ECEF using the IERS Earth Rotation Angle relation.

    UTC is used as an approximation for UT1. Polar motion, precession-nutation,
    and the small UTC-UT1 correction are not modeled.
    """
    position = np.asarray(position_eci_km, dtype=float)
    if position.shape != (3,) or not np.all(np.isfinite(position)):
        raise ValueError("position_eci_km must be a finite three-element vector.")
    date = _validated_utc_datetime(datetime_utc)
    julian_date_utc = date.timestamp() / 86400.0 + 2440587.5
    days_since_j2000 = julian_date_utc - J2000_JULIAN_DATE
    earth_rotation_angle = 2.0 * np.pi * (
        0.7790572732640 + 1.00273781191135448 * days_since_j2000
    )
    angle = float(np.remainder(earth_rotation_angle, 2.0 * np.pi))
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([
        cosine * position[0] + sine * position[1],
        -sine * position[0] + cosine * position[1],
        position[2],
    ], dtype=float)


def eci_to_geodetic(
    position_eci_km: np.ndarray,
    datetime_utc: datetime,
) -> tuple[float, float, float]:
    """Return WGS84 geodetic latitude (deg), longitude (deg), altitude (km)."""
    ecef = eci_to_ecef_position_km(position_eci_km, datetime_utc)
    x, y, z = ecef
    horizontal_radius = float(np.hypot(x, y))
    longitude_deg = float(np.degrees(np.arctan2(y, x)))
    semi_major = WGS84_SEMI_MAJOR_AXIS_KM
    flattening = WGS84_FLATTENING
    eccentricity_squared = WGS84_ECCENTRICITY_SQUARED
    semi_minor = semi_major * (1.0 - flattening)
    if horizontal_radius < 1e-12:
        latitude_deg = 90.0 if z >= 0.0 else -90.0
        altitude_km = abs(float(z)) - semi_minor
        return latitude_deg, longitude_deg, altitude_km

    second_eccentricity_squared = (semi_major**2 - semi_minor**2) / semi_minor**2
    theta = np.arctan2(z * semi_major, horizontal_radius * semi_minor)
    latitude = np.arctan2(
        z + second_eccentricity_squared * semi_minor * np.sin(theta) ** 3,
        horizontal_radius - eccentricity_squared * semi_major * np.cos(theta) ** 3,
    )
    prime_vertical_radius = semi_major / np.sqrt(1.0 - eccentricity_squared * np.sin(latitude) ** 2)
    altitude_km = horizontal_radius / np.cos(latitude) - prime_vertical_radius
    return float(np.degrees(latitude)), longitude_deg, float(altitude_km)


@dataclass(frozen=True)
class ExponentialAtmosphere:
    """Single-scale-height approximation over a finite altitude range.

    Defaults are an educational LEO approximation referenced to 400 km:
    ``rho_ref=4e-12 kg/m^3`` and ``scale_height=60 km``. The model is only
    defined from 100 to 1000 km. It is not a weather-dependent or operational
    atmosphere model and should not be extrapolated outside that range.
    """

    reference_altitude_km: float = 400.0
    reference_density_kg_m3: float = 4.0e-12
    scale_height_km: float = 60.0
    minimum_altitude_km: float = 100.0
    maximum_altitude_km: float = 1000.0

    def __post_init__(self) -> None:
        values = np.asarray([
            self.reference_altitude_km,
            self.reference_density_kg_m3,
            self.scale_height_km,
            self.minimum_altitude_km,
            self.maximum_altitude_km,
        ], dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError("atmosphere parameters must be finite.")
        if self.reference_density_kg_m3 <= 0.0 or self.scale_height_km <= 0.0:
            raise ValueError("reference density and scale height must be positive.")
        if self.minimum_altitude_km < 0.0 or self.maximum_altitude_km <= self.minimum_altitude_km:
            raise ValueError("atmosphere altitude limits must satisfy 0 <= minimum < maximum.")
        if not self.minimum_altitude_km <= self.reference_altitude_km <= self.maximum_altitude_km:
            raise ValueError("reference altitude must lie within the supported range.")

    def density_kg_m3(self, altitude_km: float) -> float:
        """Evaluate ``rho_ref exp(-(h-h_ref)/H)`` within the declared range."""
        altitude = float(altitude_km)
        if not np.isfinite(altitude):
            raise ValueError("altitude_km must be finite.")
        if not self.minimum_altitude_km <= altitude <= self.maximum_altitude_km:
            raise ValueError(
                f"altitude {altitude:g} km is outside atmosphere model range "
                f"[{self.minimum_altitude_km:g}, {self.maximum_altitude_km:g}] km."
            )
        density = self.reference_density_kg_m3 * np.exp(
            -(altitude - self.reference_altitude_km) / self.scale_height_km
        )
        return max(0.0, float(density))


@dataclass(frozen=True)
class NRLMSISE00Atmosphere:
    """Deterministic wrapper for PyMSIS's NRLMSISE-00 model (version 0).

    The caller must provide UTC epoch and explicit solar/geomagnetic indices,
    so density evaluation never fetches environmental data from the network.
    F10.7 is the previous-day daily flux in solar flux units; F10.7a is the
    centered 81-day average; Ap is daily Ap (or a seven-value Ap history).
    Density returned by PyMSIS ``Variable.MASS_DENSITY`` is total mass density
    in kg/m^3, not a number density.
    """

    epoch_utc: datetime
    f107_sfu: float = 140.0
    f107a_sfu: float = 140.0
    ap_daily: float = 4.0
    ap_history: tuple[float, ...] | None = None
    minimum_altitude_km: float = 0.0
    maximum_altitude_km: float = 1000.0

    def __post_init__(self) -> None:
        epoch = _validated_utc_datetime(self.epoch_utc)
        object.__setattr__(self, "epoch_utc", epoch)
        values = np.asarray([
            self.f107_sfu, self.f107a_sfu, self.ap_daily,
            self.minimum_altitude_km, self.maximum_altitude_km,
        ], dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError("NRLMSISE-00 inputs must be finite.")
        if not 0.0 < self.f107_sfu <= 500.0 or not 0.0 < self.f107a_sfu <= 500.0:
            raise ValueError("F10.7 inputs must be in (0, 500] solar flux units.")
        if not 0.0 <= self.ap_daily <= 400.0:
            raise ValueError("daily Ap must lie in [0, 400].")
        if self.minimum_altitude_km < 0.0 or self.maximum_altitude_km <= self.minimum_altitude_km:
            raise ValueError("altitude limits must satisfy 0 <= minimum < maximum.")
        if self.maximum_altitude_km > 1000.0:
            raise ValueError("NRLMSISE-00 is limited to 1000 km in this interface.")
        if self.ap_history is not None:
            history = tuple(float(value) for value in self.ap_history)
            if len(history) != 7 or not np.all(np.isfinite(history)):
                raise ValueError("ap_history must contain seven finite Ap values.")
            if any(value < 0.0 or value > 400.0 for value in history):
                raise ValueError("Ap history values must lie in [0, 400].")
            object.__setattr__(self, "ap_history", history)

    def density_kg_m3(
        self,
        altitude_km: float,
        *,
        latitude_deg: float | None = None,
        longitude_deg: float | None = None,
        datetime_utc: datetime | None = None,
    ) -> float:
        """Evaluate NRLMSISE-00 at WGS84 geodetic coordinates and UTC epoch."""
        altitude = float(altitude_km)
        if not np.isfinite(altitude) or not self.minimum_altitude_km <= altitude <= self.maximum_altitude_km:
            raise ValueError(
                f"altitude must lie in [{self.minimum_altitude_km:g}, "
                f"{self.maximum_altitude_km:g}] km for NRLMSISE-00."
            )
        if latitude_deg is None or longitude_deg is None or datetime_utc is None:
            raise ValueError("NRLMSISE-00 requires latitude, longitude, and UTC datetime.")
        latitude, longitude = float(latitude_deg), float(longitude_deg)
        if not np.isfinite(latitude) or not -90.0 <= latitude <= 90.0:
            raise ValueError("latitude_deg must be finite and lie in [-90, 90].")
        if not np.isfinite(longitude):
            raise ValueError("longitude_deg must be finite.")
        date = _validated_utc_datetime(datetime_utc).replace(tzinfo=None)
        try:
            import pymsis
        except ImportError as error:
            raise ImportError(
                "NRLMSISE00Atmosphere requires PyMSIS; install project dependencies with "
                "`python -m pip install -r requirements.txt`."
            ) from error

        aps = np.asarray(self.ap_history if self.ap_history is not None else [self.ap_daily], dtype=float)
        output = pymsis.calculate(
            np.asarray([np.datetime64(date, "us")]),
            np.asarray([longitude]),
            np.asarray([latitude]),
            np.asarray([altitude]),
            f107s=np.asarray([self.f107_sfu]),
            f107as=np.asarray([self.f107a_sfu]),
            aps=aps.reshape(1, -1) if aps.size == 7 else aps,
            version=0,
            **({"geomagnetic_activity": -1} if aps.size == 7 else {}),
        )
        density = float(np.asarray(output)[0, pymsis.Variable.MASS_DENSITY])
        if not np.isfinite(density) or density < 0.0:
            raise ValueError("NRLMSISE-00 returned invalid total mass density.")
        return density

    def density_from_eci(self, position_eci_km: np.ndarray, time_s: float) -> float:
        """Evaluate density using the propagator's ECI position and elapsed time."""
        elapsed = float(time_s)
        if not np.isfinite(elapsed):
            raise ValueError("time_s must be finite.")
        date = self.epoch_utc + timedelta(seconds=elapsed)
        latitude, longitude, altitude = eci_to_geodetic(position_eci_km, date)
        return self.density_kg_m3(
            altitude, latitude_deg=latitude, longitude_deg=longitude, datetime_utc=date,
        )


@dataclass(frozen=True)
class DragProperties:
    """Spacecraft properties required by the drag model.

    ``mass_kg`` is the fixed mass for this translational propagator; variable
    mass from propulsion is not coupled to this force model yet.
    """

    mass_kg: float
    reference_area_m2: float
    drag_coefficient: float = 2.2

    def __post_init__(self) -> None:
        values = np.asarray([self.mass_kg, self.reference_area_m2, self.drag_coefficient], dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError("drag properties must be finite.")
        if self.mass_kg <= 0.0:
            raise ValueError("mass_kg must be positive.")
        if self.reference_area_m2 <= 0.0:
            raise ValueError("reference_area_m2 must be positive.")
        if self.drag_coefficient <= 0.0:
            raise ValueError("drag_coefficient must be positive.")


def atmospheric_drag_acceleration(
    position_km: np.ndarray,
    velocity_km_s: np.ndarray,
    properties: DragProperties,
    atmosphere: AtmosphericDensityModel | None = None,
    earth_rotation_rate_rad_s: float = EARTH_ROTATION_RATE_RAD_S,
    time_s: float = 0.0,
) -> np.ndarray:
    """Return drag acceleration in km/s^2 for a co-rotating atmosphere.

    ``v_atmosphere = omega x r`` is evaluated in ECI; ``omega`` is aligned
    with +z. Density is in kg/m^3 and area in m^2. Relative velocity is
    converted from km/s to m/s before applying the SI drag equation, then the
    resulting acceleration is converted from m/s^2 to km/s^2.
    """
    position = np.asarray(position_km, dtype=float)
    velocity = np.asarray(velocity_km_s, dtype=float)
    if position.shape != (3,) or velocity.shape != (3,):
        raise ValueError("position_km and velocity_km_s must be three-element vectors.")
    if not np.all(np.isfinite(position)) or not np.all(np.isfinite(velocity)):
        raise ValueError("position and velocity must be finite.")
    if np.linalg.norm(position) <= 0.0:
        raise ValueError("position magnitude must be positive.")
    rotation_rate = float(earth_rotation_rate_rad_s)
    if not np.isfinite(rotation_rate):
        raise ValueError("earth_rotation_rate_rad_s must be finite.")

    density_model = atmosphere if atmosphere is not None else ExponentialAtmosphere()
    density_from_eci = getattr(density_model, "density_from_eci", None)
    if callable(density_from_eci):
        density_kg_m3 = float(density_from_eci(position, time_s))
    else:
        altitude_km = float(np.linalg.norm(position) - EARTH_J2_REFERENCE_RADIUS)
        density_kg_m3 = float(density_model.density_kg_m3(altitude_km))
    if not np.isfinite(density_kg_m3) or density_kg_m3 < 0.0:
        raise ValueError("atmospheric density must be finite and nonnegative.")

    omega_vector = np.array([0.0, 0.0, rotation_rate], dtype=float)
    atmosphere_velocity_km_s = np.cross(omega_vector, position)
    relative_velocity_m_s = (velocity - atmosphere_velocity_km_s) * METERS_PER_KILOMETER
    relative_speed_m_s = float(np.linalg.norm(relative_velocity_m_s))
    acceleration_m_s2 = (
        -0.5 * density_kg_m3 * properties.drag_coefficient
        * properties.reference_area_m2 / properties.mass_kg
        * relative_speed_m_s * relative_velocity_m_s
    )
    return acceleration_m_s2 / METERS_PER_KILOMETER
