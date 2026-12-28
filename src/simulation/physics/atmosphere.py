"""
atmosphere.py -- U.S. Standard Atmosphere 1976 (USSA-76 / ICAO ISA),
WGS-84 normal gravity, Earth geometry, and Sutherland air viscosity.

WHAT IT DOES
    Given geometric altitude (meters MSL) -- and optionally geodetic latitude
    and an ISA temperature offset -- this module provides:
        - 7-layer USSA-1976 atmosphere from -2 km to 86 km geometric altitude,
          using exact geometric-to-geopotential altitude conversion.
        - Local temperature, static pressure, density, speed of sound, and
          Sutherland dynamic/kinematic viscosity (for Reynolds-number drag).
        - WGS-84 Somigliana normal gravity with inverse-square altitude decay.
        - WGS-84 Earth curvature radii and rotation rate (for Coriolis and
          transport-rate terms in the 6-DoF equations of motion).

WHAT IT OUTPUTS
    - Scalar helpers: `temperature()`, `pressure()`, `density()`,
      `speed_of_sound()`, `dynamic_viscosity()`, `kinematic_viscosity()`,
      `gravity()`, `earth_radii()`.
    - `sample(altitude_m, ...)` -> `AtmosphereSample`.
    - `sample_tuple(altitude_m, ...)` -> zero-allocation 5-tuple
      `(T, P, rho, a, mu)` for inner-loop RK4 evaluation.

WHO CONSUMES IT
    - aerodynamics.py : density, speed of sound, dynamic viscosity (Mach & Re).
    - engine.py       : density, pressure, temperature (turbofan lapse & TSFC).
    - booster.py      : ambient static pressure (nozzle pressure-thrust term).
    - dynamics.py     : gravity, WGS-84 Earth radii & rotation rate, sample_tuple.

This file is the single home for universal physical constants.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


# ----------------------------------------------------------------------
# Universal physical & WGS-84 constants (single source of truth)
# ----------------------------------------------------------------------
G0 = 9.80665              # standard gravity, m/s^2 (matches missile.profile._G)
R_AIR = 287.05287         # specific gas constant for dry air, J/(kg*K)
GAMMA_AIR = 1.4           # ratio of specific heats for dry air (dimensionless)

# ISA sea-level reference values
T0_ISA = 288.15           # sea-level standard temperature, K
P0_ISA = 101325.0         # sea-level standard pressure, Pa
RHO0_ISA = 1.225          # sea-level standard density, kg/m^3

# Legacy / convenience troposphere constants (kept for external compatibility)
LAPSE_RATE = 0.0065       # troposphere temperature lapse magnitude, K/m
H_TROPOPAUSE = 11000.0    # geopotential base of lower stratosphere, m
T_TROPOPAUSE = T0_ISA - LAPSE_RATE * H_TROPOPAUSE  # 216.65 K

# Effective Earth radius for geopotential altitude (USSA-1976 standard)
R0_GEOPOTENTIAL = 6356766.0  # m

# WGS-84 ellipsoid & rotation constants
WGS84_A = 6378137.0                   # semi-major axis, m
WGS84_F = 1.0 / 298.257223563         # flattening
WGS84_B = WGS84_A * (1.0 - WGS84_F)   # semi-minor axis, m
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)  # first eccentricity squared
WGS84_OMEGA = 7.292115e-5             # Earth sidereal rotation rate, rad/s
WGS84_GE = 9.7803253359               # equatorial normal gravity, m/s^2
WGS84_K = 0.00193185265241            # Somigliana gravity formula constant

# Sutherland's law constants for dry air dynamic viscosity
SUTHERLAND_BETA = 1.458e-6   # kg / (m * s * K^0.5)
SUTHERLAND_S = 110.4         # K

# Valid geometric altitude clamp bounds (m MSL)
_MIN_ALT_M = -2000.0
_MAX_ALT_M = 86000.0


# ----------------------------------------------------------------------
# USSA-1976 7-layer geopotential atmosphere table
# Each layer tuple: (h_base_m, T_base_K, lapse_K_per_m, P_base_Pa)
# Note: lapse is signed dT/dH (negative when cooling with altitude).
# ----------------------------------------------------------------------
def _build_ussa76_layers() -> tuple[tuple[float, float, float, float], ...]:
    raw = (
        (0.0,     288.15, -0.0065),  # 0: Troposphere (0 - 11 km)
        (11000.0, 216.65,  0.0000),  # 1: Tropopause  (11 - 20 km)
        (20000.0, 216.65,  0.0010),  # 2: Stratosphere I (20 - 32 km)
        (32000.0, 228.65,  0.0028),  # 3: Stratosphere II (32 - 47 km)
        (47000.0, 270.65,  0.0000),  # 4: Stratopause (47 - 51 km)
        (51000.0, 270.65, -0.0028),  # 5: Mesosphere I (51 - 71 km)
        (71000.0, 214.65, -0.0020),  # 6: Mesosphere II (71 - 84.852 km)
    )
    layers: list[tuple[float, float, float, float]] = []
    p_curr = P0_ISA
    for i, (h_b, t_b, lapse) in enumerate(raw):
        layers.append((h_b, t_b, lapse, p_curr))
        if i + 1 < len(raw):
            dh = raw[i + 1][0] - h_b
            if lapse == 0.0:
                p_curr = p_curr * math.exp(-G0 * dh / (R_AIR * t_b))
            else:
                t_next = t_b + lapse * dh
                p_curr = p_curr * (t_next / t_b) ** (-G0 / (R_AIR * lapse))
    return tuple(layers)


_LAYERS = _build_ussa76_layers()
_P_TROPOPAUSE = _LAYERS[1][3]
_TROP_EXP = G0 / (R_AIR * LAPSE_RATE)       # ~5.255876
_STRAT_DECAY = -G0 / (R_AIR * T_TROPOPAUSE)  # ~-1.57688e-4 / m
_GAMMA_R = GAMMA_AIR * R_AIR                 # ~401.874


@dataclass(frozen=True)
class AtmosphereSample:
    """Bundle of local atmospheric properties at one altitude (SI units)."""
    temperature: float               # K
    pressure: float                  # Pa
    density: float                   # kg/m^3
    speed_of_sound: float            # m/s
    dynamic_viscosity: float = 1.7894e-5   # Pa*s (Sutherland's law)
    kinematic_viscosity: float = 1.4607e-5 # m^2/s
    geopotential_alt: float = 0.0    # m


# ----------------------------------------------------------------------
# Altitude & air-property queries
# ----------------------------------------------------------------------
def geometric_to_geopotential(altitude_m: float) -> float:
    """Convert geometric altitude MSL (m) to geopotential altitude H (m)."""
    h = altitude_m
    if h < _MIN_ALT_M:
        h = _MIN_ALT_M
    elif h > _MAX_ALT_M:
        h = _MAX_ALT_M
    return (R0_GEOPOTENTIAL * h) / (R0_GEOPOTENTIAL + h)


def dynamic_viscosity(temperature_k: float) -> float:
    """Dry-air dynamic viscosity mu (Pa*s) via Sutherland's law."""
    t = temperature_k if temperature_k > 50.0 else 50.0
    return SUTHERLAND_BETA * (t * math.sqrt(t)) / (t + SUTHERLAND_S)


def sample_tuple(
    altitude_m: float,
    isa_delta_t_k: float = 0.0,
) -> tuple[float, float, float, float, float]:
    """
    Zero-allocation hot-path atmosphere evaluator.

    Returns `(temperature_K, pressure_Pa, density_kgm3, speed_of_sound_ms, mu_Pas)`.
    Fast-pathed for the troposphere (0..11 km) where cruise missiles spend >99%
    of their flight, with full 7-layer USSA-76 accuracy up to 86 km.
    """
    h = altitude_m
    if h < _MIN_ALT_M:
        h = _MIN_ALT_M
    elif h > _MAX_ALT_M:
        h = _MAX_ALT_M

    H = (R0_GEOPOTENTIAL * h) / (R0_GEOPOTENTIAL + h)

    if H <= 11000.0:
        # Fast path: troposphere (handles sea level, Caspian -28 m, up to 11 km)
        t_isa = T0_ISA - LAPSE_RATE * H
        pres = P0_ISA * ((t_isa / T0_ISA) ** _TROP_EXP)
    elif H <= 20000.0:
        # Fast path: isothermal lower stratosphere
        t_isa = T_TROPOPAUSE
        pres = _P_TROPOPAUSE * math.exp(_STRAT_DECAY * (H - 11000.0))
    else:
        # Upper layers (20 - 84.852 km geopotential)
        # Find highest layer with h_base <= H
        layer = _LAYERS[6]
        for idx in (2, 3, 4, 5):
            if H < _LAYERS[idx + 1][0]:
                layer = _LAYERS[idx]
                break
        h_b, t_b, lapse, p_b = layer
        dh = H - h_b
        if lapse == 0.0:
            t_isa = t_b
            pres = p_b * math.exp(-G0 * dh / (R_AIR * t_b))
        else:
            t_isa = t_b + lapse * dh
            pres = p_b * ((t_isa / t_b) ** (-G0 / (R_AIR * lapse)))

    temp = t_isa + isa_delta_t_k
    if temp < 100.0:
        temp = 100.0

    rho = pres / (R_AIR * temp)
    a = math.sqrt(_GAMMA_R * temp)
    mu = SUTHERLAND_BETA * (temp * math.sqrt(temp)) / (temp + SUTHERLAND_S)
    return temp, pres, rho, a, mu


def temperature(altitude_m: float, isa_delta_t_k: float = 0.0) -> float:
    """Air temperature (K) at geometric altitude (m MSL), USSA-1976 model."""
    return sample_tuple(altitude_m, isa_delta_t_k)[0]


def pressure(altitude_m: float) -> float:
    """Static air pressure (Pa) at geometric altitude (m MSL), USSA-1976 model."""
    return sample_tuple(altitude_m)[1]


def density(altitude_m: float, isa_delta_t_k: float = 0.0) -> float:
    """Air density (kg/m^3) at geometric altitude (m MSL), USSA-1976 model."""
    return sample_tuple(altitude_m, isa_delta_t_k)[2]


def speed_of_sound(altitude_m: float, isa_delta_t_k: float = 0.0) -> float:
    """Speed of sound (m/s) at geometric altitude (m MSL), USSA-1976 model."""
    return sample_tuple(altitude_m, isa_delta_t_k)[3]


def kinematic_viscosity(altitude_m: float, isa_delta_t_k: float = 0.0) -> float:
    """Kinematic viscosity nu = mu / rho (m^2/s) at geometric altitude (m MSL)."""
    _, _, rho, _, mu = sample_tuple(altitude_m, isa_delta_t_k)
    return mu / rho


def sample(altitude_m: float, isa_delta_t_k: float = 0.0) -> AtmosphereSample:
    """Return all atmospheric properties at once."""
    temp, pres, rho, a, mu = sample_tuple(altitude_m, isa_delta_t_k)
    H = geometric_to_geopotential(altitude_m)
    return AtmosphereSample(
        temperature=temp,
        pressure=pres,
        density=rho,
        speed_of_sound=a,
        dynamic_viscosity=mu,
        kinematic_viscosity=mu / rho,
        geopotential_alt=H,
    )


# ----------------------------------------------------------------------
# WGS-84 Gravity & Ellipsoid Radii
# ----------------------------------------------------------------------
def gravity(altitude_m: float, lat_deg: float = 45.0) -> float:
    """
    Local gravitational acceleration (m/s^2) on the WGS-84 ellipsoid.

    Combines the exact Somigliana normal gravity formula at sea level (varies
    from 9.7803 m/s^2 at the equator to 9.8322 m/s^2 at the poles) with the
    inverse-square free-air decay with altitude.
    """
    sin_lat = math.sin(math.radians(lat_deg))
    sin2 = sin_lat * sin_lat
    g_sl = WGS84_GE * (1.0 + WGS84_K * sin2) / math.sqrt(1.0 - WGS84_E2 * sin2)
    # Local geocentric-equivalent radius at latitude
    r_local = WGS84_A * (1.0 - WGS84_F * sin2)
    h = altitude_m if altitude_m > _MIN_ALT_M else _MIN_ALT_M
    scale = r_local / (r_local + h)
    return g_sl * scale * scale


def earth_radii(lat_deg: float) -> tuple[float, float]:
    """
    Return WGS-84 (R_M, R_N) radii of curvature (m) at geodetic latitude:
        R_M : meridian radius of curvature (north-south)
        R_N : prime-vertical radius of curvature (east-west)
    """
    sin_lat = math.sin(math.radians(lat_deg))
    denom = 1.0 - WGS84_E2 * sin_lat * sin_lat
    sqrt_denom = math.sqrt(denom)
    r_n = WGS84_A / sqrt_denom
    r_m = WGS84_A * (1.0 - WGS84_E2) / (denom * sqrt_denom)
    return r_m, r_n
