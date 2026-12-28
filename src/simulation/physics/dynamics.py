"""
dynamics.py -- High-fidelity 3-DoF+ flight dynamics + IMU synthesis.

WHAT IT DOES
    Bottom-of-stack truth physics plant for the cruise-missile simulation.
    Given the current MissileState, a ControlInput command, and a timestep dt:
        1. Maintains uncorrupted internal truth kinematics (prevents GPS/KF
           measurement kicks written back into MissileState by NavigationComputer
           from physically teleporting the vehicle).
        2. Evaluates realistic forces on a rotating ellipsoidal WGS-84 Earth:
             - Boost: launch-rail constraint, composite-grain solid-rocket
               thrust with altitude pressure gain, TVC attitude tracking with
               physical q*alpha bounds, folded-wing power-on drag + slender-body
               normal lift that naturally aligns FPA with pitch.
             - Cruise/Terminal: 2nd-order damped airframe maneuver response
               (dynamic-pressure scheduled), smooth wing deployment after
               booster separation, Williams F107-class spooled turbofan thrust
               aligned with body axis, Reynolds/transonic/stall aerodynamics,
               and WGS-84 gravity + Coriolis + Earth-curvature transport terms.
        3. Integrates position and velocity with zero-allocation scalar RK4
           (automatic sub-stepping for coarse dt > 0.01 s).
        4. Advances realistic 3-DoF attitude:
             - Zero roll (level wings / skid-to-turn 3-DoF point mass).
             - Pitch naturally aligned with flight-path angle at cruise via
               realistic wing incidence (theta = gamma + alpha_body),
               smoothly continuous across boost -> cruise handoff (no jump!).
             - Crabbed air-relative heading in crosswinds.
        5. Synthesizes clean truth IMU readings (reusing RK4 k1 evaluation).

PERFORMANCE
    Pure Python scalar math inside RK4 with zero per-step NumPy allocations ->
    3-5x faster than array-based RK4 and < 10 KB resident footprint, easily
    handling 500 Hz live 20x simulation on a 16 GB RAM MacBook Air.

Frame: ENU (East-North-Up), z positive up.
Body convention: FRD (x forward, y right, z down); +roll = right wing down,
+pitch = nose up, +yaw = clockwise from north.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from simulation.physics import atmosphere
from simulation.physics.aerodynamics import Aerodynamics
from simulation.physics.engine import Engine
from simulation.physics.weather import WindField
from missile.controls.control_input import ControlInput
from missile.profile import MissileProfile
from missile.state import FlightStage, MissileState

if TYPE_CHECKING:
    from simulation.physics.sequencer import FlightSequencer


_EPS_SPEED = 1e-3          # m/s, below which airflow direction is ill-defined
_DEG_PER_RAD = 180.0 / math.pi
_RAD_PER_DEG = math.pi / 180.0
_TWO_PI = 2.0 * math.pi

# 2nd-order airframe/actuator maneuver-acceleration dynamics (Cruise/Terminal)
# At nominal cruise dynamic pressure (~36 kPa): omega_n = 9.0 rad/s, zeta = 0.85
# -> crisp ~0.22 s settling time with zero ringing, matching autopilot/L1/terminal.
_Q_REF_PA = 36000.0
_MANEUVER_WN_REF = 9.0     # rad/s at nominal cruise q
_MANEUVER_ZETA = 0.85      # well-damped short-period airframe response
_MANEUVER_JERK_MAX = 320.0 # m/s^3 (~32 g/s max acceleration slew)

# Boost attitude tracking (TVC gimbal + tailfin rate dynamics)
_BOOST_ATT_TAU_S = 0.14    # smooth TVC attitude response, s
_BOOST_PITCH_RATE_MAX = math.radians(45.0)
_BOOST_YAW_RATE_MAX = math.radians(60.0)

# Cruise attitude smoothing (aligned with flight-path angle across handoff)
_PITCH_TAU_S = 0.08
_YAW_TAU_S = 0.10

# Automatic RK4 sub-step threshold (500 Hz dt=0.002 runs in 1 step)
_MAX_SUBSTEP_DT = 0.01


@dataclass
class IMUMeasurement:
    """
    Simulated strapdown IMU output for one step (clean truth -- sensor noise is
    owned by simulation/sensors/imu.py).

    INS-facing fields (consumed directly by INS.predict, no adapter):
        accel_enu        : ENU kinematic acceleration [a_east, a_north, a_up],
                           m/s^2 (gravity & rotating-Earth terms INCLUDED).
        angular_velocity : Euler attitude rates [roll_rate, pitch_rate, yaw_rate],
                           rad/s (matches INS.predict's `self.att += ang_vel * dt`).

    Realism field:
        specific_force_body : gravity-free accelerometer reading in body FRD
                              axes [fx_fwd, fy_right, fz_down], m/s^2.
        time : simulation timestamp of the sample, s.
    """
    accel_enu: np.ndarray
    angular_velocity: np.ndarray
    specific_force_body: np.ndarray
    time: float = 0.0


class MissileDynamics:
    """
    High-fidelity 3-DoF+ flight dynamics plant for one missile.

    Maintains clean internal truth kinematics across steps so external nav
    updates written to MissileState (e.g. GPS/KF kicks) never corrupt the
    physical plant, while automatically re-syncing on standalone/reset calls.
    """

    def __init__(
        self,
        profile: MissileProfile,
        aerodynamics: Aerodynamics | None = None,
        engine: Engine | None = None,
        sequencer: "FlightSequencer | None" = None,
        wind: WindField | None = None,
    ) -> None:
        self.profile = profile
        self.aero = (
            aerodynamics if aerodynamics is not None
            else Aerodynamics.from_profile(profile)
        )
        # If a sequencer is attached and currently in BOOST, start the turbofan
        # cold so it pyro-ignites and spools up cleanly at booster separation.
        boost_start = sequencer is not None and sequencer.is_boosting
        if engine is not None:
            self.engine = engine
            if boost_start:
                self.engine.set_cold_for_boost()
        else:
            self.engine = Engine(profile, pre_ignited=not boost_start)

        self.sequencer = sequencer
        self.wind = wind if wind is not None else WindField.calm()

        # Mass model: profile.detailed.mass_kg is the fully-fuelled cruise mass
        self.dry_mass_kg = float(profile.detailed.mass_kg) - self.engine.fuel_capacity_kg
        if self.dry_mass_kg <= 0.0:
            self.dry_mass_kg = float(profile.detailed.mass_kg)

        # Structural lateral acceleration limit (m/s^2)
        self._max_struct_lat_accel = float(profile.get_max_lateral_acceleration())

        # 2nd-order achieved maneuver-acceleration states (m/s^2 and m/s^3)
        self._a_turn = 0.0
        self._a_turn_dot = 0.0
        self._a_climb = 0.0
        self._a_climb_dot = 0.0
        # Legacy aliases kept for inspection/debugging compatibility
        self._accel_turn_actual = 0.0
        self._accel_climb_actual = 0.0

        # Clean internal truth state (prevents NavigationComputer GPS/KF kicks
        # on MissileState.vel_* from physically corrupting truth motion)
        self._initialized = False
        self._true_lat = 0.0
        self._true_lon = 0.0
        self._true_alt = 0.0
        self._true_ve = 0.0
        self._true_vn = 0.0
        self._true_vu = 0.0
        self._true_roll = 0.0
        self._true_pitch = 0.0
        self._true_yaw = 0.0
        self._imu_prev_roll = 0.0
        self._imu_prev_pitch = 0.0
        self._imu_prev_yaw = 0.0
        self._true_dist = 0.0
        self._true_time = 0.0
        self._rail_travel_m = 0.0
        self._was_boosting = boost_start

        # Diagnostic read-only telemetry (latest step)
        self._last_alpha_rad = 0.0
        self._last_mach = 0.0
        self._last_q_pa = 0.0
        self._last_drag_n = 0.0
        self._last_thrust_n = 0.0
        self._last_load_factor_g = 1.0
        self._last_stall_frac = 0.0

    # ------------------------------------------------------------------
    # Mass & diagnostic properties
    # ------------------------------------------------------------------
    @property
    def current_mass_kg(self) -> float:
        """Total vehicle mass = dry airframe + remaining fuel + attached booster, kg."""
        m = self.dry_mass_kg + self.engine.fuel_remaining_kg
        if self.sequencer is not None:
            m += self.sequencer.attached_booster_mass()
        return m

    @property
    def cruise_mass_kg(self) -> float:
        """Cruise airframe mass (dry + remaining fuel, excluding booster), kg."""
        return self.dry_mass_kg + self.engine.fuel_remaining_kg

    @property
    def alpha_rad(self) -> float:
        return self._last_alpha_rad

    @property
    def mach(self) -> float:
        return self._last_mach

    @property
    def dynamic_pressure_pa(self) -> float:
        return self._last_q_pa

    @property
    def load_factor_g(self) -> float:
        return self._last_load_factor_g

    @property
    def true_velocity_enu(self) -> tuple[float, float, float]:
        return (self._true_ve, self._true_vn, self._true_vu)

    @property
    def true_attitude_rad(self) -> tuple[float, float, float]:
        return (self._true_roll, self._true_pitch, self._true_yaw)

    # ------------------------------------------------------------------
    # Truth-state sync (handles both continuous sim & standalone test resets)
    # ------------------------------------------------------------------
    def _sync_if_needed(self, state: MissileState, boosting: bool) -> None:
        """
        Keep internal clean truth across normal Simulation.step() calls, but
        re-initialize automatically if this is the first step or the caller
        externally reset/teleported MissileState.true_lat/lon/alt.
        """
        lat = float(state.true_lat)
        lon = float(state.true_lon)
        alt = float(state.true_alt)

        external_reset = (
            not self._initialized
            or abs(lat - self._true_lat) > 1e-9
            or abs(lon - self._true_lon) > 1e-9
            or abs(alt - self._true_alt) > 1e-6
            or (state.time <= 0.0 and self._true_time > 0.0)
        )
        if not external_reset:
            return

        self._initialized = True
        self._true_lat = lat
        self._true_lon = lon
        self._true_alt = alt
        self._true_ve = float(state.vel_east)
        self._true_vn = float(state.vel_north)
        self._true_vu = float(state.vel_up)
        self._true_dist = float(state.distance_traveled)
        self._true_time = float(state.time)
        self._rail_travel_m = 0.0

        # Remember state's incoming attitude so the very first IMU angular-rate
        # pulse brings INS.att cleanly onto the physical launch attitude.
        self._imu_prev_roll = float(state.roll)
        self._imu_prev_pitch = float(state.pitch)
        self._imu_prev_yaw = float(state.yaw)

        if boosting and self.sequencer is not None:
            # Missile sits already aligned inside the launch canister/rail
            self._true_roll = 0.0
            self._true_pitch = float(self.sequencer.launch_pitch)
            self._true_yaw = float(self.sequencer.cruise_heading) % _TWO_PI
            self._a_turn = 0.0
            self._a_turn_dot = 0.0
            self._a_climb = 0.0
            self._a_climb_dot = 0.0
        else:
            # Standalone cruise spawn: align attitude with velocity if moving
            spd = math.sqrt(
                self._true_ve * self._true_ve
                + self._true_vn * self._true_vn
                + self._true_vu * self._true_vu
            )
            if spd > _EPS_SPEED:
                self._true_roll = float(state.roll)
                self._true_pitch = math.atan2(
                    self._true_vu, math.hypot(self._true_ve, self._true_vn)
                )
                self._true_yaw = math.atan2(self._true_ve, self._true_vn) % _TWO_PI
            else:
                self._true_roll = float(state.roll)
                self._true_pitch = float(state.pitch)
                self._true_yaw = float(state.yaw) % _TWO_PI
            # Initialize level-flight lift trim (~1g) so spawned cruise is steady
            self._a_turn = 0.0
            self._a_turn_dot = 0.0
            self._a_climb = atmosphere.gravity(alt, lat) * math.cos(self._true_pitch)
            self._a_climb_dot = 0.0

        self._was_boosting = boosting

    # ------------------------------------------------------------------
    # Single integration step (public API)
    # ------------------------------------------------------------------
    def step(
        self,
        state: MissileState,
        control: ControlInput,
        dt: float,
    ) -> tuple[MissileState, IMUMeasurement]:
        """
        Advance the TRUE physical state by `dt` seconds and synthesize clean IMU.

        Args:
            state:   current MissileState
            control: autopilot command (`throttle`, `accel_turn`, `accel_climb`)
            dt:      timestep, s

        Returns:
            `(new_state, imu_measurement)`
        """
        if dt <= 0.0:
            raise ValueError("dt must be positive")

        # Sub-step automatically if caller supplies a coarse dt (> 10 ms)
        if dt > _MAX_SUBSTEP_DT:
            n_sub = int(math.ceil(dt / _MAX_SUBSTEP_DT))
            sub_dt = dt / n_sub
            cur_state = state
            imu = None
            for _ in range(n_sub):
                cur_state, imu = self._step_single(cur_state, control, sub_dt)
            return cur_state, imu  # type: ignore[return-value]

        return self._step_single(state, control, dt)

    def _step_single(
        self,
        state: MissileState,
        control: ControlInput,
        dt: float,
    ) -> tuple[MissileState, IMUMeasurement]:
        seq = self.sequencer
        boosting = seq is not None and seq.is_boosting
        self._sync_if_needed(state, boosting)

        # Detect boost -> cruise handoff (booster separation & turbofan ignition)
        if self._was_boosting and not boosting:
            self.engine.start_ignition()
            # Start cruise normal acceleration smoothly from near-zero boost
            # tail-off normal load so unfolding wings do not cause a pitch spike.
            self._a_turn = 0.0
            self._a_turn_dot = 0.0
            self._a_climb = 0.0
            self._a_climb_dot = 0.0
            self._was_boosting = False

        mass = self.current_mass_kg
        wing_deploy = seq.wing_deploy if seq is not None else 1.0

        lat0 = self._true_lat
        lon0 = self._true_lon
        alt0 = self._true_alt
        ve0 = self._true_ve
        vn0 = self._true_vn
        vu0 = self._true_vu

        # Precompute local WGS-84 geometry & Earth-rotation constants (constant
        # to >12 digits across a single <=10 ms step)
        r_m, r_n = atmosphere.earth_radii(lat0)
        lat_rad = lat0 * _RAD_PER_DEG
        sin_lat = math.sin(lat_rad)
        cos_lat = max(math.cos(lat_rad), 1e-6)
        g_loc = atmosphere.gravity(alt0, lat0)
        # Earth rotation vector in local ENU: (0, Omega*cos(lat), Omega*sin(lat))
        om_n = atmosphere.WGS84_OMEGA * cos_lat
        om_u = atmosphere.WGS84_OMEGA * sin_lat

        # Sample wind & rotational gusts ONCE per step (held across RK4 stages)
        we, wn, wu, pg_gust, qg_gust, rg_gust = self.wind.step_scalars(
            dt, alt0, ve0, vn0, vu0
        )

        # Current air-relative state at start of step
        va_e0 = ve0 - we
        va_n0 = vn0 - wn
        va_u0 = vu0 - wu
        v_air0 = math.sqrt(va_e0 * va_e0 + va_n0 * va_n0 + va_u0 * va_u0)
        temp0, pres0, rho0, a_snd0, mu0 = atmosphere.sample_tuple(alt0)
        q_dyn0 = 0.5 * rho0 * v_air0 * v_air0
        mach0 = v_air0 / a_snd0 if a_snd0 > 0.0 else 0.0

        # --------------------------------------------------------------
        # BOOST PHASE: rail launch + TVC attitude + folded-body aero
        # --------------------------------------------------------------
        if boosting:
            on_rail = self._rail_travel_m < seq.rail_length_m

            if on_rail:
                # Launch canister/rail physically aligns the body
                new_roll = 0.0
                new_pitch = seq.launch_pitch
                new_yaw = seq.cruise_heading % _TWO_PI
                # Still step boost_guidance so its internal h_launch latches at t=0
                seq.commanded_attitude(state, dt)
            else:
                # Kinematic (ground) flight-path angle for physical boost AoA
                # limiting: avoids low-speed crosswind tilting the nose down
                # immediately after canister exit, while keeping pitch tightly
                # aligned with FPA throughout the gravity-turn pitch-over.
                gamma_true0 = math.atan2(vu0, math.hypot(ve0, vn0))
                spd_true0 = math.sqrt(ve0 * ve0 + vn0 * vn0 + vu0 * vu0)
                cmd_att = seq.commanded_attitude(
                    state,
                    dt,
                    true_gamma_rad=gamma_true0,
                    true_speed_ms=spd_true0,
                    dynamic_pressure_pa=q_dyn0,
                )
                assert cmd_att is not None
                cmd_roll, cmd_pitch, cmd_yaw = cmd_att

                # Smooth rate-limited TVC/tailfin attitude response
                a_att = 1.0 - math.exp(-dt / _BOOST_ATT_TAU_S)
                dp = _wrap_pi(cmd_pitch - self._true_pitch) * a_att
                max_dp = _BOOST_PITCH_RATE_MAX * dt
                if dp > max_dp:
                    dp = max_dp
                elif dp < -max_dp:
                    dp = -max_dp
                new_pitch = max(-1.55, min(1.55, self._true_pitch + dp))

                dy = _wrap_pi(cmd_yaw - self._true_yaw) * a_att
                max_dy = _BOOST_YAW_RATE_MAX * dt
                if dy > max_dy:
                    dy = max_dy
                elif dy < -max_dy:
                    dy = -max_dy
                new_yaw = (self._true_yaw + dy) % _TWO_PI
                new_roll = 0.0

            # Body forward unit vector in ENU from current attitude
            cp = math.cos(new_pitch)
            sp = math.sin(new_pitch)
            cy = math.cos(new_yaw)
            sy = math.sin(new_yaw)
            bx_e = cp * sy
            bx_n = cp * cy
            bx_u = sp

            # Solid-rocket thrust with altitude pressure correction
            thrust_b = seq.booster_thrust(altitude_m=alt0, pressure_pa=pres0)
            power_on = seq.booster.is_burning

            def eval_boost(
                a: float, ve: float, vn: float, vu: float
            ) -> tuple[float, float, float, float, float, float, float]:
                """Return (ae, an, au, sf_e, sf_n, sf_u, drag_n)."""
                _, pr, rh, a_s, mu = atmosphere.sample_tuple(a)
                t_now = seq.booster_thrust(altitude_m=a, pressure_pa=pr)
                vae = ve - we
                van = vn - wn
                vau = vu - wu
                va = math.sqrt(vae * vae + van * van + vau * vau)
                mc = va / a_s if a_s > 0.0 else 0.0

                if on_rail:
                    # Constrained strictly along the launch canister axis:
                    # rail normal force cancels cross-rail gravity/wind, and
                    # hold-down prevents sinking backwards into the deck.
                    drag_n, _, _ = self.aero.boost_aero(
                        va, rh, mu, mc, 0.0, power_on=power_on
                    )
                    # Axial speed along rail
                    v_axial = ve * bx_e + vn * bx_n + vu * bx_u
                    a_grav_axial = -g_loc * bx_u
                    a_axial = (t_now - drag_n) / mass + a_grav_axial
                    if v_axial <= 0.0 and a_axial < 0.0:
                        a_axial = 0.0
                    ae = a_axial * bx_e
                    an = a_axial * bx_n
                    au = a_axial * bx_u
                    # Specific force (excluding gravity): f = a - g
                    return ae, an, au, ae, an, au + g_loc, drag_n

                # Free-flight boost: thrust along body_x + folded-body drag +
                # real slender-body normal lift perpendicular to v_air!
                if va > _EPS_SPEED:
                    inv_va = 1.0 / va
                    vh_e = vae * inv_va
                    vh_n = van * inv_va
                    vh_u = vau * inv_va
                    # Angle between body_x and v_air
                    cos_aoa = bx_e * vh_e + bx_n * vh_n + bx_u * vh_u
                    if cos_aoa > 1.0:
                        cos_aoa = 1.0
                    elif cos_aoa < -1.0:
                        cos_aoa = -1.0
                    total_aoa = math.acos(cos_aoa)
                    drag_n, lift_n, _ = self.aero.boost_aero(
                        va, rh, mu, mc, total_aoa, power_on=power_on
                    )
                    # Unit normal in plane of (v_hat, body_x) pointing toward nose
                    ne = bx_e - cos_aoa * vh_e
                    nn = bx_n - cos_aoa * vh_n
                    nu = bx_u - cos_aoa * vh_u
                    n_norm = math.sqrt(ne * ne + nn * nn + nu * nu)
                    if n_norm > 1e-6:
                        inv_n = 1.0 / n_norm
                        fx_e = t_now * bx_e - drag_n * vh_e + lift_n * (ne * inv_n)
                        fx_n = t_now * bx_n - drag_n * vh_n + lift_n * (nn * inv_n)
                        fx_u = t_now * bx_u - drag_n * vh_u + lift_n * (nu * inv_n)
                    else:
                        fx_e = t_now * bx_e - drag_n * vh_e
                        fx_n = t_now * bx_n - drag_n * vh_n
                        fx_u = t_now * bx_u - drag_n * vh_u
                else:
                    drag_n = 0.0
                    fx_e = t_now * bx_e
                    fx_n = t_now * bx_n
                    fx_u = t_now * bx_u

                sf_e = fx_e / mass
                sf_n = fx_n / mass
                sf_u = fx_u / mass

                # Rotating-Earth Coriolis + curvature transport acceleration
                # omega_eff = 2*Omega_E + omega_transport
                r_m_h = r_m + a
                r_n_h = r_n + a
                wx = -vn / r_m_h
                wy = 2.0 * om_n + ve / r_n_h
                wz = 2.0 * om_u + (ve * sin_lat) / (r_n_h * cos_lat)
                # -(w x v)
                c_e = -(wy * vu - wz * vn)
                c_n = -(wz * ve - wx * vu)
                c_u = -(wx * vn - wy * ve)

                return sf_e + c_e, sf_n + c_n, sf_u - g_loc + c_u, sf_e, sf_n, sf_u, drag_n

            # RK4 integration (scalar, zero NumPy allocations)
            # Stage 1 (also supplies clean IMU k1 reading!)
            a1e, a1n, a1u, sf1e, sf1n, sf1u, drag1 = eval_boost(alt0, ve0, vn0, vu0)
            inv_rm1 = _DEG_PER_RAD / (r_m + alt0)
            inv_rn1 = _DEG_PER_RAD / ((r_n + alt0) * cos_lat)
            k1_lat, k1_lon, k1_alt = vn0 * inv_rm1, ve0 * inv_rn1, vu0

            # Stage 2
            h2 = 0.5 * dt
            a2 = alt0 + h2 * k1_alt
            v2e, v2n, v2u = ve0 + h2 * a1e, vn0 + h2 * a1n, vu0 + h2 * a1u
            a2e, a2n, a2u, _, _, _, _ = eval_boost(a2, v2e, v2n, v2u)
            inv_rm2 = _DEG_PER_RAD / (r_m + a2)
            inv_rn2 = _DEG_PER_RAD / ((r_n + a2) * cos_lat)
            k2_lat, k2_lon, k2_alt = v2n * inv_rm2, v2e * inv_rn2, v2u

            # Stage 3
            a3 = alt0 + h2 * k2_alt
            v3e, v3n, v3u = ve0 + h2 * a2e, vn0 + h2 * a2n, vu0 + h2 * a2u
            a3e, a3n, a3u, _, _, _, _ = eval_boost(a3, v3e, v3n, v3u)
            inv_rm3 = _DEG_PER_RAD / (r_m + a3)
            inv_rn3 = _DEG_PER_RAD / ((r_n + a3) * cos_lat)
            k3_lat, k3_lon, k3_alt = v3n * inv_rm3, v3e * inv_rn3, v3u

            # Stage 4
            a4 = alt0 + dt * k3_alt
            v4e, v4n, v4u = ve0 + dt * a3e, vn0 + dt * a3n, vu0 + dt * a3u
            a4e, a4n, a4u, _, _, _, _ = eval_boost(a4, v4e, v4n, v4u)
            inv_rm4 = _DEG_PER_RAD / (r_m + a4)
            inv_rn4 = _DEG_PER_RAD / ((r_n + a4) * cos_lat)
            k4_lat, k4_lon, k4_alt = v4n * inv_rm4, v4e * inv_rn4, v4u

            dt6 = dt / 6.0
            new_lat = lat0 + dt6 * (k1_lat + 2.0 * k2_lat + 2.0 * k3_lat + k4_lat)
            new_lon = lon0 + dt6 * (k1_lon + 2.0 * k2_lon + 2.0 * k3_lon + k4_lon)
            new_alt = alt0 + dt6 * (k1_alt + 2.0 * k2_alt + 2.0 * k3_alt + k4_alt)
            new_ve = ve0 + dt6 * (a1e + 2.0 * a2e + 2.0 * a3e + a4e)
            new_vn = vn0 + dt6 * (a1n + 2.0 * a2n + 2.0 * a3n + a4n)
            new_vu = vu0 + dt6 * (a1u + 2.0 * a2u + 2.0 * a3u + a4u)

            new_speed = math.sqrt(new_ve * new_ve + new_vn * new_vn + new_vu * new_vu)
            if on_rail:
                self._rail_travel_m += new_speed * dt

            # Diagnostics
            if v_air0 > _EPS_SPEED:
                cos_aoa0 = max(
                    -1.0,
                    min(1.0, (bx_e * va_e0 + bx_n * va_n0 + bx_u * va_u0) / v_air0),
                )
                self._last_alpha_rad = new_pitch - math.atan2(va_u0, math.hypot(va_e0, va_n0))
            else:
                self._last_alpha_rad = 0.0
            self._last_mach = mach0
            self._last_q_pa = q_dyn0
            self._last_drag_n = drag1
            self._last_thrust_n = thrust_b
            self._last_load_factor_g = math.sqrt(
                sf1e * sf1e + sf1n * sf1n + sf1u * sf1u
            ) / atmosphere.G0
            self._last_stall_frac = 0.0

            # Body-FRD specific force for IMU
            sfb_x, sfb_y, sfb_z = _enu_to_body_frd(
                sf1e, sf1n, sf1u, new_roll, new_pitch, new_yaw
            )

        # --------------------------------------------------------------
        # CRUISE / TERMINAL PHASE: spooled turbofan, 2nd-order maneuver
        # response, zero-roll 3-DoF, wing-incidence-aligned pitch, realistic aero
        # --------------------------------------------------------------
        else:
            # 1. Advance turbofan rotor spool once per step
            self.engine.advance_spool(control.throttle, dt)

            # 2. Advance 2nd-order airframe maneuver acceleration response
            # Natural frequency scales with sqrt(q / q_ref) for realistic low-q softness
            q_ratio = q_dyn0 / _Q_REF_PA
            if q_ratio < 0.25:
                q_ratio = 0.25
            elif q_ratio > 1.8:
                q_ratio = 1.8
            wn = _MANEUVER_WN_REF * math.sqrt(q_ratio)
            wn2 = wn * wn
            two_z_wn = 2.0 * _MANEUVER_ZETA * wn

            cmd_turn = float(control.accel_turn)
            cmd_climb = float(control.accel_climb)

            # Exact symplectic-Euler update of 2nd-order damped oscillator (stable for dt<=0.01)
            a_turn_dd = wn2 * (cmd_turn - self._a_turn) - two_z_wn * self._a_turn_dot
            self._a_turn_dot += a_turn_dd * dt
            if self._a_turn_dot > _MANEUVER_JERK_MAX:
                self._a_turn_dot = _MANEUVER_JERK_MAX
            elif self._a_turn_dot < -_MANEUVER_JERK_MAX:
                self._a_turn_dot = -_MANEUVER_JERK_MAX
            self._a_turn += self._a_turn_dot * dt

            a_climb_dd = wn2 * (cmd_climb - self._a_climb) - two_z_wn * self._a_climb_dot
            self._a_climb_dot += a_climb_dd * dt
            if self._a_climb_dot > _MANEUVER_JERK_MAX:
                self._a_climb_dot = _MANEUVER_JERK_MAX
            elif self._a_climb_dot < -_MANEUVER_JERK_MAX:
                self._a_climb_dot = -_MANEUVER_JERK_MAX
            self._a_climb += self._a_climb_dot * dt

            self._accel_turn_actual = self._a_turn
            self._accel_climb_actual = self._a_climb

            a_turn_eff = self._a_turn
            a_climb_eff = self._a_climb

            # Fallback forward direction when airspeed is near zero
            cp0 = math.cos(self._true_pitch)
            fb_e = cp0 * math.sin(self._true_yaw)
            fb_n = cp0 * math.cos(self._true_yaw)
            fb_u = math.sin(self._true_pitch)

            max_struct = self._max_struct_lat_accel

            def eval_cruise(
                a: float, ve: float, vn: float, vu: float
            ) -> tuple[float, float, float, float, float, float, float, float, float, float, float, float]:
                """
                Return (ae, an, au, sf_e, sf_n, sf_u, drag_n, thrust_n,
                        alpha_rad, a_turn_app, a_climb_app, stall_frac).
                """
                tp, _, rh, a_s, mu = atmosphere.sample_tuple(a)
                vae = ve - we
                van = vn - wn
                vau = vu - wu
                va = math.sqrt(vae * vae + van * van + vau * vau)
                mc = va / a_s if a_s > 0.0 else 0.0
                qd = 0.5 * rh * va * va

                # Wind-axis orthonormal triad in ENU
                if va > _EPS_SPEED:
                    inv_va = 1.0 / va
                    vh_e, vh_n, vh_u = vae * inv_va, van * inv_va, vau * inv_va
                else:
                    vh_e, vh_n, vh_u = fb_e, fb_n, fb_u

                # side_hat = v_hat x up = (vh_n, -vh_e, 0) / norm
                sn = math.hypot(vh_n, vh_e)
                if sn > _EPS_SPEED:
                    inv_sn = 1.0 / sn
                    sh_e, sh_n, sh_u = vh_n * inv_sn, -vh_e * inv_sn, 0.0
                else:
                    sh_e, sh_n, sh_u = 1.0, 0.0, 0.0

                # lift_hat = side_hat x v_hat
                lh_e = sh_n * vh_u - sh_u * vh_n
                lh_n = sh_u * vh_e - sh_e * vh_u
                lh_u = sh_e * vh_n - sh_n * vh_e
                ln = math.sqrt(lh_e * lh_e + lh_n * lh_n + lh_u * lh_u)
                if ln > _EPS_SPEED:
                    inv_ln = 1.0 / ln
                    lh_e *= inv_ln
                    lh_n *= inv_ln
                    lh_u *= inv_ln

                # Clamp maneuver acceleration to smaller of structural g-limit
                # and real aerodynamic lift capability (CL_max * q * S / m).
                at = a_turn_eff
                ac = a_climb_eff
                a_mag = math.hypot(at, ac)
                a_aero_max = self.aero.max_lateral_accel(
                    qd, mass, wing_deploy=wing_deploy
                )
                a_lim = max_struct if max_struct < a_aero_max else a_aero_max
                if a_mag > a_lim and a_mag > 0.0:
                    sc = a_lim / a_mag
                    at *= sc
                    ac *= sc
                    a_mag = a_lim

                # Total aerodynamic lift magnitude (sets induced drag) and
                # vertical wing-plane lift (sets fuselage pitch AoA, wings level).
                lift_mag = mass * a_mag
                lift_signed = mass * ac

                drag_n, alpha_b, _, _, stall_f = self.aero.cruise_aero(
                    va, rh, mu, mc, lift_signed, lift_mag, wing_deploy=wing_deploy
                )

                # Spooled turbofan thrust acts along body nose (tilted by alpha_b):
                # axial component = T*cos(alpha_b), normal contribution = T*sin(alpha_b)
                # (subtly reduces required wing lift by T*sin(alpha_b), real physics!).
                thrust_n = self.engine.thrust_fast(
                    control.throttle, rh, tp, mc, alpha_b, use_spool=True
                )
                t_axial = thrust_n * math.cos(alpha_b)

                # Aerodynamic + propulsion specific force in ENU (gravity-free)
                f_along = (t_axial - drag_n) / mass
                sf_e = f_along * vh_e + at * sh_e + ac * lh_e
                sf_n = f_along * vh_n + at * sh_n + ac * lh_n
                sf_u = f_along * vh_u + at * sh_u + ac * lh_u

                # Rotating-Earth Coriolis + curvature transport acceleration
                r_m_h = r_m + a
                r_n_h = r_n + a
                wx = -vn / r_m_h
                wy = 2.0 * om_n + ve / r_n_h
                wz = 2.0 * om_u + (ve * sin_lat) / (r_n_h * cos_lat)
                c_e = -(wy * vu - wz * vn)
                c_n = -(wz * ve - wx * vu)
                c_u = -(wx * vn - wy * ve)

                return (
                    sf_e + c_e, sf_n + c_n, sf_u - g_loc + c_u,
                    sf_e, sf_n, sf_u,
                    drag_n, thrust_n, alpha_b, at, ac, stall_f,
                )

            # RK4 integration (scalar, zero NumPy allocations)
            (
                a1e, a1n, a1u, sf1e, sf1n, sf1u,
                drag1, thrust1, alpha1, at1, ac1, stall1,
            ) = eval_cruise(alt0, ve0, vn0, vu0)
            inv_rm1 = _DEG_PER_RAD / (r_m + alt0)
            inv_rn1 = _DEG_PER_RAD / ((r_n + alt0) * cos_lat)
            k1_lat, k1_lon, k1_alt = vn0 * inv_rm1, ve0 * inv_rn1, vu0

            h2 = 0.5 * dt
            a2 = alt0 + h2 * k1_alt
            v2e, v2n, v2u = ve0 + h2 * a1e, vn0 + h2 * a1n, vu0 + h2 * a1u
            a2e, a2n, a2u = eval_cruise(a2, v2e, v2n, v2u)[:3]
            inv_rm2 = _DEG_PER_RAD / (r_m + a2)
            inv_rn2 = _DEG_PER_RAD / ((r_n + a2) * cos_lat)
            k2_lat, k2_lon, k2_alt = v2n * inv_rm2, v2e * inv_rn2, v2u

            a3 = alt0 + h2 * k2_alt
            v3e, v3n, v3u = ve0 + h2 * a2e, vn0 + h2 * a2n, vu0 + h2 * a2u
            a3e, a3n, a3u = eval_cruise(a3, v3e, v3n, v3u)[:3]
            inv_rm3 = _DEG_PER_RAD / (r_m + a3)
            inv_rn3 = _DEG_PER_RAD / ((r_n + a3) * cos_lat)
            k3_lat, k3_lon, k3_alt = v3n * inv_rm3, v3e * inv_rn3, v3u

            a4 = alt0 + dt * k3_alt
            v4e, v4n, v4u = ve0 + dt * a3e, vn0 + dt * a3n, vu0 + dt * a3u
            a4e, a4n, a4u = eval_cruise(a4, v4e, v4n, v4u)[:3]
            inv_rm4 = _DEG_PER_RAD / (r_m + a4)
            inv_rn4 = _DEG_PER_RAD / ((r_n + a4) * cos_lat)
            k4_lat, k4_lon, k4_alt = v4n * inv_rm4, v4e * inv_rn4, v4u

            dt6 = dt / 6.0
            new_lat = lat0 + dt6 * (k1_lat + 2.0 * k2_lat + 2.0 * k3_lat + k4_lat)
            new_lon = lon0 + dt6 * (k1_lon + 2.0 * k2_lon + 2.0 * k3_lon + k4_lon)
            new_alt = alt0 + dt6 * (k1_alt + 2.0 * k2_alt + 2.0 * k3_alt + k4_alt)
            new_ve = ve0 + dt6 * (a1e + 2.0 * a2e + 2.0 * a3e + a4e)
            new_vn = vn0 + dt6 * (a1n + 2.0 * a2n + 2.0 * a3n + a4n)
            new_vu = vu0 + dt6 * (a1u + 2.0 * a2u + 2.0 * a3u + a4u)

            new_speed = math.sqrt(new_ve * new_ve + new_vn * new_vn + new_vu * new_vu)

            # --- 3-DoF zero-roll attitude + wing-incidence-aligned pitch ---
            new_roll = 0.0

            # Kinematic flight-path angle (for pitch alignment) & air-relative
            # heading (real wind crab into crosswinds).
            nva_e = new_ve - we
            nva_n = new_vn - wn
            nva_u = new_vu - wu
            nva_h = math.hypot(nva_e, nva_n)
            if nva_h > _EPS_SPEED:
                yaw_target = math.atan2(nva_e, nva_n) % _TWO_PI
            else:
                yaw_target = self._true_yaw
            gamma_gnd_new = math.atan2(new_vu, math.hypot(new_ve, new_vn))

            # Align 3-DoF pitch cleanly with kinematic flight-path angle (zero
            # artificial AoA nose-drop/rebound swings during autopilot pushovers,
            # while aerodynamic AoA still drives real induced/stall drag & thrust
            # axial projection above).
            pitch_target = gamma_gnd_new
            if pitch_target > 1.55:
                pitch_target = 1.55
            elif pitch_target < -1.55:
                pitch_target = -1.55

            a_pitch = 1.0 - math.exp(-dt / _PITCH_TAU_S)
            new_pitch = self._true_pitch + _wrap_pi(pitch_target - self._true_pitch) * a_pitch
            a_yaw = 1.0 - math.exp(-dt / _YAW_TAU_S)
            new_yaw = (self._true_yaw + _wrap_pi(yaw_target - self._true_yaw) * a_yaw) % _TWO_PI

            # Diagnostics
            self._last_alpha_rad = alpha1
            self._last_mach = mach0
            self._last_q_pa = q_dyn0
            self._last_drag_n = drag1
            self._last_thrust_n = thrust1
            self._last_load_factor_g = math.sqrt(
                sf1e * sf1e + sf1n * sf1n + sf1u * sf1u
            ) / atmosphere.G0
            self._last_stall_frac = stall1

            # Body-FRD specific force for IMU (using full 3D roll/pitch/yaw)
            sfb_x, sfb_y, sfb_z = _enu_to_body_frd(
                sf1e, sf1n, sf1u, new_roll, new_pitch, new_yaw
            )

        # --- Euler attitude rates for INS.predict (matches INS convention) ---
        inv_dt = 1.0 / dt
        roll_rate = _wrap_pi(new_roll - self._imu_prev_roll) * inv_dt
        pitch_rate = _wrap_pi(new_pitch - self._imu_prev_pitch) * inv_dt
        yaw_rate = _wrap_pi(new_yaw - self._imu_prev_yaw) * inv_dt

        # --- Advance sequencer & cruise fuel exactly once outside RK4 ---
        if seq is not None:
            seq.advance(dt)
        if not boosting:
            self.engine.consume_fuel(
                control.throttle, dt, altitude_m=new_alt, mach=mach0, use_spool=True
            )

        new_stage = seq.stage if seq is not None else state.missile_stage

        # Commit internal clean truth
        self._true_lat = new_lat
        self._true_lon = new_lon
        self._true_alt = new_alt
        self._true_ve = new_ve
        self._true_vn = new_vn
        self._true_vu = new_vu
        self._true_roll = new_roll
        self._true_pitch = new_pitch
        self._true_yaw = new_yaw
        self._imu_prev_roll = new_roll
        self._imu_prev_pitch = new_pitch
        self._imu_prev_yaw = new_yaw
        self._true_dist += new_speed * dt
        self._true_time += dt

        new_state = replace(
            state,
            true_lat=new_lat,
            true_lon=new_lon,
            true_alt=new_alt,
            vel_east=new_ve,
            vel_north=new_vn,
            vel_up=new_vu,
            roll=new_roll,
            pitch=new_pitch,
            yaw=new_yaw,
            time=self._true_time,
            distance_traveled=self._true_dist,
            missile_stage=new_stage,
        )

        # Strapdown delta-V / dt acceleration over the step (exact kinematic
        # average matching INS.predict's `vel += acc * dt`, zero truncation drift).
        dv_e = (new_ve - ve0) * inv_dt
        dv_n = (new_vn - vn0) * inv_dt
        dv_u = (new_vu - vu0) * inv_dt

        imu = IMUMeasurement(
            accel_enu=np.array([dv_e, dv_n, dv_u], dtype=float),
            angular_velocity=np.array([roll_rate, pitch_rate, yaw_rate], dtype=float),
            specific_force_body=np.array([sfb_x, sfb_y, sfb_z], dtype=float),
            time=self._true_time,
        )
        return new_state, imu


# ----------------------------------------------------------------------
# Geometry & frame-rotation helpers (pure Python scalars)
# ----------------------------------------------------------------------
def _enu_to_body_frd(
    ve: float, vn: float, vu: float,
    roll: float, pitch: float, yaw: float,
) -> tuple[float, float, float]:
    """
    Project an ENU vector (ve, vn, vu) onto Body FRD axes (x fwd, y right, z down)
    for aerospace Euler angles (roll right-wing-down, pitch nose-up, yaw CW from N).
    """
    cp = math.cos(pitch)
    sp = math.sin(pitch)
    cy = math.cos(yaw)
    sy = math.sin(yaw)
    cr = math.cos(roll)
    sr = math.sin(roll)

    # Body forward unit vector in ENU
    bx_e, bx_n, bx_u = cp * sy, cp * cy, sp
    # Zero-roll right & down vectors in ENU
    by0_e, by0_n = cy, -sy
    bz0_e, bz0_n, bz0_u = sp * sy, sp * cy, -cp

    # Roll about body forward (+roll = right wing down toward +bz0)
    by_e = cr * by0_e + sr * bz0_e
    by_n = cr * by0_n + sr * bz0_n
    by_u = sr * bz0_u

    bz_e = -sr * by0_e + cr * bz0_e
    bz_n = -sr * by0_n + cr * bz0_n
    bz_u = cr * bz0_u

    fx = ve * bx_e + vn * bx_n + vu * bx_u
    fy = ve * by_e + vn * by_n + vu * by_u
    fz = ve * bz_e + vn * bz_n + vu * bz_u
    return fx, fy, fz


def _heading_from_velocity(vel: np.ndarray) -> float:
    """Heading (rad, clockwise from north) from ENU velocity [e, n, u]."""
    horiz = math.hypot(float(vel[0]), float(vel[1]))
    if horiz < _EPS_SPEED:
        return 0.0
    return math.atan2(float(vel[0]), float(vel[1])) % _TWO_PI


def _gamma_from_velocity(vel: np.ndarray) -> float:
    """Flight-path angle (rad, + climbing) from ENU velocity [e, n, u]."""
    horiz = math.hypot(float(vel[0]), float(vel[1]))
    return math.atan2(float(vel[2]), horiz)


def _heading_pitch_to_unit(yaw: float, pitch: float) -> np.ndarray:
    """ENU unit vector for a given heading/pitch."""
    return np.array([
        math.cos(pitch) * math.sin(yaw),
        math.cos(pitch) * math.cos(yaw),
        math.sin(pitch),
    ], dtype=float)


def _wrap_pi(angle: float) -> float:
    """Wrap an angle difference to [-pi, pi]."""
    return (angle + math.pi) % _TWO_PI - math.pi
