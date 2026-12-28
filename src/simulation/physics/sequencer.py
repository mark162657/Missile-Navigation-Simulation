"""
sequencer.py -- flight-stage sequencer (launch rail, boost staging, wing
deployment, and physical boost attitude envelope).

WHAT IT DOES
    Owns the missile's PHYSICAL vehicle configuration over time:
        1. Launch canister / rail geometry (constrains motion until rail exit).
        2. Solid-rocket booster operation (thrust with altitude pressure gain,
           propellant burn, casing jettison at burnout).
        3. Post-separation wing & inlet deployment ramp (`wing_deploy: 0 -> 1`
           over ~1.5 s after booster separation).
        4. Closed-loop boost attitude guidance delegation (`BoostGuidance`),
           with thrust-limited pitch-over sizing and physical aerodynamic AoA
           limiting so the vehicle never violates structural q*alpha limits or
           desynchronizes pitch wildly from flight-path angle.

STAGE MACHINE (uses FlightStage from missile.state)
    BOOST  --(booster burnt out)-->  CRUISE  (-> TERMINAL / IMPACT later)

BACKWARDS COMPATIBILITY
    Preserves `LaunchMode`, `FlightSequencer`, `stage`, `is_boosting`,
    `booster`, `boost_guidance`, `booster_thrust()`, `attached_booster_mass()`,
    `commanded_attitude(state, dt)`, and `advance(dt)`.
"""

from __future__ import annotations

import math
from enum import Enum, auto
from typing import TYPE_CHECKING

import numpy as np

from simulation.physics.atmosphere import G0
from simulation.physics.booster import SolidBooster
from missile.state import FlightStage, MissileState
from missile.guidance.boost_guidance import BoostGuidance, BoostGuidanceSpecs

if TYPE_CHECKING:
    from missile.profile import MissileProfile
    from terrain.coordinates import CoordinateSystem


class LaunchMode(Enum):
    """How/where the missile is launched -- sets initial rail pitch & length."""
    GROUND = auto()        # TEL / ground inclined launcher
    SURFACE_VLS = auto()   # ship vertical launch canister
    SUBMARINE = auto()     # submarine vertical capsule launch (above-surface)


# Launch (initial rail) pitch angle by mode, radians.
_LAUNCH_PITCH = {
    LaunchMode.GROUND: math.radians(45.0),
    LaunchMode.SURFACE_VLS: math.radians(88.0),
    LaunchMode.SUBMARINE: math.radians(88.0),
}

# Launch canister / rail guided travel length before free flight (m).
_RAIL_LENGTH_M = {
    LaunchMode.GROUND: 4.5,
    LaunchMode.SURFACE_VLS: 6.0,
    LaunchMode.SUBMARINE: 6.0,
}

# Wing & ventral inlet-scoop unfolding duration after booster separation (s).
# Real torsion-spring folding wings unlock on shroud release and lock in ~1.2 s.
_WING_DEPLOY_TIME_S = 1.2

# Physical boost AoA limits:
# - Pitch-over (nose below velocity): allows realistic ~10.5 deg TVC pitch-over
#   at low dynamic pressure after vertical VLS exit so booster impulse builds
#   cruise-ready forward airspeed (~150-160 m/s) instead of stalling high,
#   tightening smoothly to 4.5 deg as dynamic pressure builds and relaxing
#   toward 0 deg during sliver tail-off.
# - Pitch-up (nose above velocity): governed by real structural q*alpha load
#   (q * alpha <= Q_ALPHA_MAX), allowing shallow GROUND launches to hold
#   weight-supporting nose attitude at low speed while tightening at high q.
_BOOST_MAX_AOA_DOWN_RAD = math.radians(10.5)
_BOOST_Q_ALPHA_MAX_PA_RAD = 1800.0
_BOOST_MAX_AOA_UP_LOW_Q_RAD = math.radians(16.0)
_BOOST_MAX_AOA_HIGH_Q_RAD = math.radians(4.5)


def _resolve_launch_mode(profile: "MissileProfile | None") -> LaunchMode:
    """Default launch mode: from the profile's booster spec, else SURFACE_VLS."""
    if profile is None:
        return LaunchMode.SURFACE_VLS
    try:
        return LaunchMode[profile.booster.launch_mode]
    except (KeyError, AttributeError):
        return LaunchMode.SURFACE_VLS


class FlightSequencer:
    """
    Sequences BOOST -> CRUISE staging and physical configuration for one missile.
    Attach to MissileDynamics via its `sequencer=` argument.
    """

    def __init__(
        self,
        launch_mode: LaunchMode | None = None,
        cruise_heading_rad: float = 0.0,
        booster: SolidBooster | None = None,
        profile: "MissileProfile | None" = None,
        handoff_pitch_rad: float = math.radians(4.0),
        coordinate: "CoordinateSystem | None" = None,
        trajectory: np.ndarray | None = None,
    ) -> None:
        if booster is None:
            booster = (SolidBooster(profile.booster) if profile is not None
                       else SolidBooster())
        if launch_mode is None:
            launch_mode = _resolve_launch_mode(profile)

        self.launch_mode = launch_mode
        self.cruise_heading = float(cruise_heading_rad)
        self.booster = booster
        self.handoff_pitch = float(handoff_pitch_rad)

        self.stage = FlightStage.BOOST
        self._launch_pitch = _LAUNCH_PITCH[launch_mode]
        self.rail_length_m = _RAIL_LENGTH_M[launch_mode]
        self._elapsed = 0.0              # time since boost ignition, s
        self._post_sep_elapsed = 0.0     # time since booster separation, s
        self._just_separated = False     # 1-tick edge flag at separation

        eff_handoff, eff_h_pitch = self._thrust_limited_pitchover(profile)

        self.boost_guidance = BoostGuidance(
            specs=BoostGuidanceSpecs(
                gamma_launch=self._launch_pitch,
                gamma_handoff=eff_handoff,
                H_pitch=eff_h_pitch,
            ),
            coordinate=coordinate,
            trajectory=trajectory,
            cruise_heading_rad=self.cruise_heading,
        )

    # ------------------------------------------------------------------
    # Thrust-limited pitch-over sizing
    # ------------------------------------------------------------------
    def _thrust_limited_pitchover(
        self, profile: "MissileProfile | None"
    ) -> tuple[float, float]:
        """
        Size the boost pitch-over target to the booster's thrust-to-weight
        ratio (accounting for mean burn mass and typical boost drag).
        """
        requested = self.handoff_pitch
        default_band = BoostGuidanceSpecs.H_pitch
        if profile is None:
            return requested, default_band

        spec = self.booster.spec
        airframe = float(profile.detailed.mass_kg)
        mean_mass = airframe + spec.casing_mass_kg + 0.5 * spec.propellant_mass_kg
        weight = mean_mass * G0
        # Account for ~1.1 kN average folded-body drag during late boost
        eff_thrust = max(float(spec.booster_thrust_N) - 1100.0, 1.0)

        if eff_thrust <= weight:
            support_pitch = math.radians(80.0)
        else:
            # Equilibrium gravity-turn pitch angle where vertical thrust carries
            # weight without forcing high angle-of-attack sag.
            support_pitch = math.asin(min(1.0, weight / eff_thrust))

        if self.launch_mode == LaunchMode.GROUND:
            # Shallow 45 deg launch starts at 0 m AGL with no vertical cushion:
            # keep handoff above weight-support so the missile climbs cleanly
            # away from terrain before sliver tail-off.
            floor = support_pitch + math.radians(2.0)
            band = default_band * 1.50
        else:
            # Vertical VLS / submarine launch gains ~300-500 m altitude first;
            # pitching over slightly below steady-hover angle converts booster
            # impulse into cruise-ready airspeed (~160-170 m/s, well above stall)
            # at ~500 m AGL with a gentle +12..18 deg handoff climb.
            floor = support_pitch * 0.78
            band = default_band * 1.35

        gamma_handoff = max(requested, floor)
        return gamma_handoff, band

    # ------------------------------------------------------------------
    # Queries (read-only; called by dynamics at the start of a step)
    # ------------------------------------------------------------------
    @property
    def is_boosting(self) -> bool:
        return self.stage == FlightStage.BOOST

    @property
    def launch_pitch(self) -> float:
        """Initial launch canister / rail pitch angle (rad)."""
        return self._launch_pitch

    @property
    def wing_deploy(self) -> float:
        """Wing & inlet-scoop deployment fraction in [0.0, 1.0]."""
        if self.stage == FlightStage.BOOST:
            return 0.0
        if self._post_sep_elapsed >= _WING_DEPLOY_TIME_S:
            return 1.0
        u = max(0.0, self._post_sep_elapsed / _WING_DEPLOY_TIME_S)
        s = u * u * (3.0 - 2.0 * u)
        return 0.20 + 0.80 * s

    @property
    def time_since_separation(self) -> float:
        """Seconds elapsed since booster jettison (0 while boosting)."""
        return self._post_sep_elapsed

    def consume_separation_event(self) -> bool:
        """Return True on the single step immediately following separation."""
        if self._just_separated:
            self._just_separated = False
            return True
        return False

    def booster_thrust(
        self,
        altitude_m: float = 0.0,
        pressure_pa: float | None = None,
    ) -> float:
        """Booster thrust this step (N); 0 outside the BOOST stage."""
        if not self.is_boosting:
            return 0.0
        return self.booster.thrust(altitude_m=altitude_m, pressure_pa=pressure_pa)

    def attached_booster_mass(self) -> float:
        """Mass the booster still adds to the vehicle (kg); 0 after separation."""
        return self.booster.total_mass

    def commanded_attitude(
        self,
        state: MissileState,
        dt: float,
        *,
        true_gamma_rad: float | None = None,
        true_speed_ms: float | None = None,
        dynamic_pressure_pa: float = 0.0,
    ) -> tuple[float, float, float] | None:
        """
        Commanded (roll, pitch, yaw) during BOOST, else None.

        Delegates to closed-loop BoostGuidance, then enforces the physical
        boost aerodynamic q*alpha / TVC AoA envelope around the actual flight-
        path angle so pitch and flight-path angle remain physically aligned
        even if the guidance law demands an aggressive pitch-over step.
        """
        if not self.is_boosting:
            return None

        roll_cmd, pitch_cmd, yaw_cmd = self.boost_guidance.commanded_attitude(state, dt)

        # Never pitch steeper than the initial launch rail angle
        if pitch_cmd > self._launch_pitch:
            pitch_cmd = self._launch_pitch

        # Enforce physical q*alpha envelope once airborne at flying speed
        if true_gamma_rad is not None and true_speed_ms is not None and true_speed_ms >= 15.0:
            # Structural q*alpha upper bound on pitch-up AoA (loose at low q so
            # shallow GROUND launches maintain climb thrust; tight at high q).
            q_safe = max(dynamic_pressure_pa, 100.0)
            aoa_up_q = _BOOST_Q_ALPHA_MAX_PA_RAD / q_safe
            max_aoa_up = min(_BOOST_MAX_AOA_UP_LOW_Q_RAD, max(_BOOST_MAX_AOA_HIGH_Q_RAD, aoa_up_q))

            q_frac = min(1.0, max(0.0, (dynamic_pressure_pa - 800.0) / 8000.0))
            max_aoa_dn = (
                _BOOST_MAX_AOA_DOWN_RAD * (1.0 - q_frac)
                + _BOOST_MAX_AOA_HIGH_Q_RAD * q_frac
            )

            # During booster sliver tail-off (last ~15% of burn, ~2.2 s), thrust
            # decays rapidly; smoothly transition to a zero-AoA gravity turn
            # aligned with flight-path angle so the nose never pulls back up
            # right before separation and enters cruise smoothly.
            burn_t = float(self.booster.spec.burn_time_s)
            if burn_t > 0.0:
                tau = self._elapsed / burn_t
                if tau > 0.85:
                    u = min(1.0, (tau - 0.85) / 0.13)
                    tail_scale = 1.0 - u * u * (3.0 - 2.0 * u)
                    max_aoa_up *= tail_scale
                    max_aoa_dn *= tail_scale

            lo = true_gamma_rad - max_aoa_dn
            hi = true_gamma_rad + max_aoa_up
            if pitch_cmd < lo:
                pitch_cmd = lo
            elif pitch_cmd > hi:
                pitch_cmd = hi

        return (roll_cmd, pitch_cmd, yaw_cmd)

    # ------------------------------------------------------------------
    # Advance (mutating; called once per step after integration)
    # ------------------------------------------------------------------
    def advance(self, dt: float) -> None:
        """
        Step the boost clock, burn propellant, jettison booster at burnout,
        and advance post-separation wing deployment in CRUISE.
        """
        if self.stage == FlightStage.BOOST:
            self._elapsed += dt
            self.booster.consume(dt)

            if self.booster.is_burnt_out or self._elapsed >= self.booster.spec.burn_time_s:
                self.booster.separate()
                self.stage = FlightStage.CRUISE
                self._post_sep_elapsed = 0.0
                self._just_separated = True
        else:
            self._post_sep_elapsed += dt
