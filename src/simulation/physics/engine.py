"""
engine.py -- Williams F107-class small turbofan cruise propulsion model.

WHAT IT DOES
    Models the air-breathing sustainer turbofan of a subsonic cruise missile:
        - Thrust as a function of throttle, altitude (density & temperature
          lapse), Mach number (ram recovery vs inlet momentum drag + transonic
          pitot-intake spillage), and high-AoA inlet flow distortion.
        - Asymmetric rotor spool dynamics (N1 lag: slower spool-up limited by
          compressor surge margin, faster spool-down).
        - Pyro-start ignition spin-up sequence at boost-to-cruise handoff.
        - Realistic flight-idle thrust & idle fuel flow while running.
        - Thrust-Specific Fuel Consumption (TSFC) varying with ambient
          temperature sqrt(T/T0) and Mach number, calibrated so nominal cruise
          reproduces the profile's `fuel_burn_rate_kgps`.

BACKWARDS COMPATIBILITY
    Preserves `SEA_LEVEL_MAX_THRUST`, `THRUST_LAPSE_EXP`, `CRUISE_THROTTLE`,
    `Engine(profile)`, `fuel_capacity_kg`, `fuel_remaining_kg`,
    `thrust(throttle, altitude_m)`, `fuel_burn_rate(throttle)`,
    `consume_fuel(throttle, dt)`, and `is_out_of_fuel`.
"""

from __future__ import annotations

import math

from simulation.physics.atmosphere import RHO0_ISA, T0_ISA, sample_tuple
from missile.profile import MissileProfile


# ----------------------------------------------------------------------
# Engine constants (representative Williams F107-WR-402 small turbofan)
# ----------------------------------------------------------------------
SEA_LEVEL_MAX_THRUST = 3100.0   # max thrust at sea level, full throttle, N
THRUST_LAPSE_EXP = 0.72         # density lapse exponent: (rho/rho0)^exp
CRUISE_THROTTLE = 0.6           # nominal cruise throttle matching profile burn

_REF_MASS_KG = 1315.0
_REF_CRUISE_MS = 880.0 / 3.6    # 244.44 m/s
_REF_CRUISE_MACH = 0.718        # Tomahawk cruise Mach at low altitude

# Rotor spool time constants (s) -- small ~30 cm diameter F107 rotor spools fast
_SPOOL_TAU_UP_S = 0.90          # surge-limited acceleration time constant
_SPOOL_TAU_DOWN_S = 0.65        # deceleration time constant
_IGNITION_RAMP_S = 1.10         # pyro-starter spin-up duration at boost handoff

# Flight-idle fractions while running in cruise
_IDLE_THRUST_FRAC = 0.05        # 5% flight-idle thrust when running
_IDLE_FUEL_FRAC = 0.08          # 8% of cruise burn at flight idle

# Service ceiling / flameout air-density floor (~14-15 km equivalent)
_FLAMEOUT_RHO_MIN = 0.16        # kg/m^3


def _mach_thrust_factor(mach: float) -> float:
    """
    Low-bypass subsonic turbofan thrust variation with Mach number:
    initial momentum-drag dip followed by ram pressure recovery, then pitot
    inlet shock losses above M ~ 0.92.
    """
    m = mach if mach > 0.0 else 0.0
    factor = 1.0 - 0.16 * m + 0.18 * m * m
    if m > 0.92:
        dm = m - 0.92
        factor -= 0.75 * dm * dm
    return factor if factor > 0.15 else 0.15


def _inlet_distortion_factor(total_incidence_rad: float) -> float:
    """Intake pressure-recovery loss at large flow incidence angles (> 12 deg)."""
    excess = abs(total_incidence_rad) - 0.2094395  # 12 deg in rad
    if excess <= 0.0:
        return 1.0
    if excess > 0.785398:  # 45 deg
        excess = 0.785398
    c = math.cos(excess)
    return c * c


class Engine:
    """
    Air-breathing turbofan sustainer for one missile, built from MissileProfile.

    Supports both:
      - Pure thrust queries `thrust(throttle, altitude_m, ...)` inside RK4
        sub-stages (and standalone unit tests).
      - Stateful spool & ignition dynamics via `advance_spool(throttle_cmd, dt)`
        and `start_ignition()`, called once per step by `MissileDynamics`.
    """

    def __init__(
        self,
        profile: MissileProfile,
        *,
        pre_ignited: bool = True,
    ) -> None:
        d = profile.detailed
        self.fuel_capacity_kg = float(d.fuel_capacity_kg)
        self.fuel_remaining_kg = float(d.fuel_capacity_kg)
        self._cruise_burn_kgps = float(d.fuel_burn_rate_kgps)

        # Scale max sea-level thrust smoothly for non-Tomahawk custom profiles
        # while keeping exact SEA_LEVEL_MAX_THRUST (3100 N) for Tomahawk-class.
        mass = float(d.mass_kg)
        v_cr = float(profile.basic.cruise_speed_ms)
        if 1150.0 <= mass <= 1450.0 and 200.0 <= v_cr <= 280.0:
            self.max_thrust_sl = SEA_LEVEL_MAX_THRUST
        else:
            area_scale = (max(mass, 100.0) / _REF_MASS_KG) ** (2.0 / 3.0)
            spd_scale = (max(v_cr, 100.0) / _REF_CRUISE_MS) ** 2
            self.max_thrust_sl = SEA_LEVEL_MAX_THRUST * area_scale * spd_scale

        # Nominal cruise thrust reference (used to anchor TSFC to profile burn)
        self._cruise_thrust_ref = (
            self.max_thrust_sl
            * (_IDLE_THRUST_FRAC + (1.0 - _IDLE_THRUST_FRAC) * CRUISE_THROTTLE)
            * _mach_thrust_factor(_REF_CRUISE_MACH)
        )

        # Rotor spool & ignition state (N1-equivalent 0..1)
        self.ignited = bool(pre_ignited)
        self._ignition_elapsed_s = _IGNITION_RAMP_S if pre_ignited else 0.0
        self.spool_state = CRUISE_THROTTLE if pre_ignited else 0.0

    # --- ignition & spool control (called once per step outside RK4) ----
    def set_cold_for_boost(self) -> None:
        """Place the sustainer in unlit standby during the solid-boost phase."""
        self.ignited = False
        self._ignition_elapsed_s = 0.0
        self.spool_state = 0.0

    def start_ignition(self) -> None:
        """Initiate pyro-start sustainer ignition (at boost-to-cruise handoff)."""
        if not self.ignited and self.fuel_remaining_kg > 0.0:
            self.ignited = True
            self._ignition_elapsed_s = 0.0
            # Windmilling core starts near ~12% N1 as inlet scoop opens
            self.spool_state = max(self.spool_state, 0.12)

    @property
    def ignition_factor(self) -> float:
        """0..1 pyro-start lightoff ramp factor."""
        if not self.ignited or self.fuel_remaining_kg <= 0.0:
            return 0.0
        if self._ignition_elapsed_s >= _IGNITION_RAMP_S:
            return 1.0
        u = self._ignition_elapsed_s / _IGNITION_RAMP_S
        return u * u * (3.0 - 2.0 * u)

    def advance_spool(self, throttle_cmd: float, dt: float) -> float:
        """
        Advance turbofan rotor spool and ignition ramp by `dt` seconds.
        Returns the updated effective spool state (0..1).
        """
        if dt <= 0.0:
            return self.spool_state

        if self.fuel_remaining_kg <= 0.0 or not self.ignited:
            # Flameout / unlit: rotor winds down
            decay = math.exp(-dt / _SPOOL_TAU_DOWN_S)
            self.spool_state *= decay
            return self.spool_state

        if self._ignition_elapsed_s < _IGNITION_RAMP_S:
            self._ignition_elapsed_s = min(_IGNITION_RAMP_S, self._ignition_elapsed_s + dt)

        cmd = float(throttle_cmd)
        if cmd < 0.0:
            cmd = 0.0
        elif cmd > 1.0:
            cmd = 1.0

        tau = _SPOOL_TAU_UP_S if cmd >= self.spool_state else _SPOOL_TAU_DOWN_S
        a = math.exp(-dt / tau)
        self.spool_state = cmd + (self.spool_state - cmd) * a
        return self.spool_state

    # --- thrust (pure; safe inside RK4 sub-stages) -----------------------
    def thrust_fast(
        self,
        throttle: float,
        rho: float,
        temp_k: float,
        mach: float = 0.0,
        incidence_rad: float = 0.0,
        *,
        use_spool: bool = False,
    ) -> float:
        """
        Zero-allocation thrust evaluator (N) using pre-sampled atmosphere.

        When `use_spool=True`, uses the internal spooled N1 state, ignition
        ramp, and flight-idle floor. When `use_spool=False` (direct API calls),
        evaluates purely from the supplied `throttle`.
        """
        if self.fuel_remaining_kg <= 0.0 or rho <= 0.0:
            return 0.0

        # High-altitude flameout margin
        if rho < _FLAMEOUT_RHO_MIN:
            if rho <= 0.5 * _FLAMEOUT_RHO_MIN:
                return 0.0
            alt_fade = (rho - 0.5 * _FLAMEOUT_RHO_MIN) / (0.5 * _FLAMEOUT_RHO_MIN)
        else:
            alt_fade = 1.0

        if use_spool:
            ign = self.ignition_factor
            if ign <= 0.0:
                return 0.0
            eff = _IDLE_THRUST_FRAC + (1.0 - _IDLE_THRUST_FRAC) * self.spool_state
            eff *= ign
        else:
            t = float(throttle)
            if t <= 0.0:
                return 0.0
            if t > 1.0:
                t = 1.0
            eff = t

        # Altitude density + cold-air inlet density/temperature lapse
        rho_ratio = rho / RHO0_ISA
        temp_ratio = T0_ISA / max(temp_k, 150.0)
        lapse = (rho_ratio ** THRUST_LAPSE_EXP) * (temp_ratio ** 0.15)

        m_fac = _mach_thrust_factor(mach) if mach > 0.0 else 1.0
        inc_fac = _inlet_distortion_factor(incidence_rad) if incidence_rad != 0.0 else 1.0

        return self.max_thrust_sl * eff * lapse * m_fac * inc_fac * alt_fade

    def thrust(
        self,
        throttle: float,
        altitude_m: float,
        *,
        mach: float = 0.0,
        incidence_rad: float = 0.0,
        use_spool: bool = False,
    ) -> float:
        """
        Instantaneous thrust (N) at `(throttle, altitude_m)` (pure function).
        """
        if self.fuel_remaining_kg <= 0.0:
            return 0.0
        temp, _, rho, _, _ = sample_tuple(altitude_m)
        return self.thrust_fast(
            throttle, rho, temp, mach, incidence_rad, use_spool=use_spool
        )

    # --- fuel bookkeeping (TSFC-based, mutates remaining) ----------------
    def fuel_burn_rate(
        self,
        throttle: float,
        *,
        altitude_m: float | None = None,
        mach: float = _REF_CRUISE_MACH,
        use_spool: bool = False,
    ) -> float:
        """
        Fuel mass flow rate (kg/s).

        When `altitude_m` is supplied (6-DoF dynamics path), computes physical
        TSFC = TSFC_ref * sqrt(T/T0) * (1 + 0.25*(M - M_cr)) multiplied by
        actual thrust (plus core flight-idle burn), so flying higher/lighter
        realistically extends range (Breguet cruise effect).
        When called with just `throttle`, reproduces the legacy linear scaling.
        """
        if self.fuel_remaining_kg <= 0.0:
            return 0.0

        if altitude_m is None and not use_spool:
            t = max(0.0, min(float(throttle), 1.0))
            return self._cruise_burn_kgps * (t / CRUISE_THROTTLE)

        alt = 0.0 if altitude_m is None else float(altitude_m)
        temp, _, rho, _, _ = sample_tuple(alt)
        t_now = self.thrust_fast(throttle, rho, temp, mach, 0.0, use_spool=use_spool)
        if t_now <= 0.0 and (not use_spool or not self.ignited):
            return 0.0

        # TSFC temperature & Mach correction (anchored to 1.0 at sea-level cruise)
        tsfc_scale = math.sqrt(max(temp, 150.0) / T0_ISA) * (
            1.0 + 0.25 * (max(mach, 0.0) - _REF_CRUISE_MACH)
        )
        if tsfc_scale < 0.65:
            tsfc_scale = 0.65

        thrust_ratio = t_now / max(self._cruise_thrust_ref, 1.0)
        # Blend core idle flow + thrust-proportional burn so cruise_ratio=1.0
        # reproduces self._cruise_burn_kgps closely.
        burn = self._cruise_burn_kgps * (
            _IDLE_FUEL_FRAC * (rho / RHO0_ISA) ** 0.5
            + (1.0 - _IDLE_FUEL_FRAC) * thrust_ratio * tsfc_scale
        )
        return max(0.0, burn)

    def consume_fuel(
        self,
        throttle: float,
        dt: float,
        *,
        altitude_m: float | None = None,
        mach: float = _REF_CRUISE_MACH,
        use_spool: bool = False,
    ) -> float:
        """Advance fuel state by one step and return fuel burned (kg)."""
        if dt <= 0.0 or self.fuel_remaining_kg <= 0.0:
            return 0.0
        rate = self.fuel_burn_rate(
            throttle, altitude_m=altitude_m, mach=mach, use_spool=use_spool
        )
        burned = min(rate * dt, self.fuel_remaining_kg)
        self.fuel_remaining_kg -= burned
        return burned

    @property
    def is_out_of_fuel(self) -> bool:
        return self.fuel_remaining_kg <= 0.0
