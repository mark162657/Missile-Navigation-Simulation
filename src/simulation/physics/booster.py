"""
booster.py -- solid-rocket boost motor model (Mk 135-class composite grain).

WHAT IT DOES
    Models the jettisonable solid-rocket booster that accelerates a cruise
    missile off the launcher up to turbofan-ignition speed (~Mach 0.45-0.50).

PHYSICAL FEATURES
    1. Normalized composite-grain thrust-time profile f(tau):
         - Liftoff / ignition rise over the first ~2% of burn (starts above
           vehicle weight at liftoff T-0, peaking at ~1.15x nominal thrust).
         - Regressive-neutral sustain plateau across 2%..90% of burn.
         - Sliver tail-off decay across the final 10% of burn down to ~6%
           before separation.
       Normalized to unit integral so total impulse matches T_nom * burn_time_s
       and total propellant consumed equals `spec.propellant_mass_kg`.
    2. Nozzle ambient-pressure thrust correction:
         T(t, P_a) = T_sl(t) + (P_0 - P_a) * A_e
       so solid-motor thrust increases realistically with altitude as ambient
       back-pressure drops.
    3. Chamber-pressure-coupled propellant mass flow mdot(t) = mdot_nom * f(tau).
    4. Mass, CG-offset, and moment-of-inertia contributions while attached
       (dropped abruptly at separation).

BACKWARDS COMPATIBILITY
    Preserves `BoosterSpec`, `SolidBooster`, `spec`, `propellant_remaining_kg`,
    `separated`, `thrust()` (0-arg sea-level default + optional altitude/pressure),
    `burn_rate_kgps()`, `consume(dt)`, `total_mass`, `is_burnt_out`, `separate()`.
"""

from __future__ import annotations

import math

from missile.profile import BoosterSpec
from simulation.physics.atmosphere import P0_ISA, pressure as isa_pressure


# ----------------------------------------------------------------------
# Normalized Mk 135-class solid-motor thrust-time curve f(tau)
# ----------------------------------------------------------------------
_TAU_IGN = 0.02    # end of ignition peak ramp (2% of burn time ~ 0.3 s)
_TAU_TAIL = 0.90   # start of sliver tail-off (last 10% of burn ~ 1.5 s)
_F_START = 0.86    # liftoff thrust ratio at T=0 (above vehicle weight)
_F_PEAK = 1.14     # peak post-ignition thrust ratio
_F_KNEE = 0.95     # thrust ratio at start of tail-off
_F_END = 0.06      # residual thrust ratio right before separation


def _raw_thrust_shape(tau: float) -> float:
    """Unnormalized smooth thrust-time profile for tau in [0, 1]."""
    if tau <= 0.0:
        return _F_START
    if tau >= 1.0:
        return 0.0
    if tau < _TAU_IGN:
        # Smooth raised-cosine ignition peak ramp
        s = 0.5 * (1.0 - math.cos(math.pi * (tau / _TAU_IGN)))
        return _F_START + (_F_PEAK - _F_START) * s
    if tau <= _TAU_TAIL:
        # Gently regressive composite-grain sustain plateau
        u = (tau - _TAU_IGN) / (_TAU_TAIL - _TAU_IGN)
        return _F_PEAK + (_F_KNEE - _F_PEAK) * u
    # Smooth half-cosine sliver tail-off
    u = (tau - _TAU_TAIL) / (1.0 - _TAU_TAIL)
    s = 0.5 * (1.0 + math.cos(math.pi * u))
    return _F_END + (_F_KNEE - _F_END) * s


def _compute_shape_integral() -> float:
    """Exact Simpson integration of _raw_thrust_shape over [0, 1]."""
    n = 400
    h = 1.0 / n
    total = _raw_thrust_shape(0.0) + _raw_thrust_shape(0.999999)
    for i in range(1, n):
        w = 4.0 if (i & 1) else 2.0
        total += w * _raw_thrust_shape(i * h)
    return total * (h / 3.0)


_SHAPE_NORM = _compute_shape_integral()  # ~0.990

# Reference nozzle exit area for Mk 135 (~26.7 kN, sea-level optimum nozzle)
_REF_THRUST_N = 26690.0
_REF_NOZZLE_EXIT_AREA_M2 = 0.045  # ~24 cm nozzle exit diameter

# Aft mounting geometry of the booster relative to the cruise airframe CG
_BOOSTER_CG_AFT_M = 2.65          # booster CG sits ~2.65 m aft of cruise CG
_TVC_NOZZLE_AFT_M = 3.10          # TVC nozzle sits ~3.10 m aft of cruise CG


class SolidBooster:
    """One jettisonable solid-rocket booster with thrust curve & nozzle expansion."""

    def __init__(self, spec: BoosterSpec | None = None) -> None:
        self.spec = spec if spec is not None else BoosterSpec()
        self.propellant_remaining_kg = float(self.spec.propellant_mass_kg)
        self.separated = False
        self.burn_elapsed_s = 0.0

        # Auto-size nozzle exit area linearly with nominal thrust
        self.nozzle_exit_area_m2 = _REF_NOZZLE_EXIT_AREA_M2 * (
            max(float(self.spec.booster_thrust_N), 0.0) / _REF_THRUST_N
        )
        # Moment arm from vehicle CG to TVC gimbal plane (m)
        self.tvc_moment_arm_m = _TVC_NOZZLE_AFT_M
        self.cg_aft_offset_m = _BOOSTER_CG_AFT_M

    # --- thrust curve helper ---------------------------------------------
    def thrust_factor(self) -> float:
        """Normalized thrust/burn-rate multiplier f(tau) at current burn time."""
        if self.separated or self.propellant_remaining_kg <= 0.0:
            return 0.0
        burn_t = float(self.spec.burn_time_s)
        if burn_t <= 0.0:
            return 0.0
        tau = self.burn_elapsed_s / burn_t
        if tau >= 1.0:
            return 0.0
        return _raw_thrust_shape(tau) / _SHAPE_NORM

    # --- thrust (pure) ---------------------------------------------------
    def thrust(
        self,
        altitude_m: float = 0.0,
        pressure_pa: float | None = None,
    ) -> float:
        """
        Current booster thrust (N), including composite burn profile and
        ambient-pressure nozzle thrust gain (P0 - Pa) * Ae.

        Returns 0 once separated or out of propellant.
        """
        if self.separated or self.propellant_remaining_kg <= 0.0:
            return 0.0
        f = self.thrust_factor()
        if f <= 0.0:
            return 0.0

        t_sl = float(self.spec.booster_thrust_N) * f
        if pressure_pa is None:
            pa = P0_ISA if altitude_m == 0.0 else isa_pressure(altitude_m)
        else:
            pa = float(pressure_pa)

        # Pressure-thrust term scales down as chamber depressurizes in tail-off
        pc_scale = 1.0 if f >= 0.25 else (f / 0.25)
        t_press = (P0_ISA - pa) * self.nozzle_exit_area_m2 * pc_scale
        return max(0.0, t_sl + t_press)

    # --- propellant / mass ----------------------------------------------
    def burn_rate_kgps(self) -> float:
        """Instantaneous propellant mass flow (kg/s), proportional to chamber pressure."""
        if self.separated or self.propellant_remaining_kg <= 0.0:
            return 0.0
        f = self.thrust_factor()
        return float(self.spec.burn_rate_kgps) * f

    def consume(self, dt: float) -> float:
        """Burn propellant for one step (dt > 0) and advance burn clock."""
        if self.separated or self.propellant_remaining_kg <= 0.0 or dt <= 0.0:
            return 0.0
        # Midpoint evaluation of burn rate across [t, t+dt] for mass accuracy
        burn_t = float(self.spec.burn_time_s)
        if burn_t <= 0.0:
            self.propellant_remaining_kg = 0.0
            return 0.0
        tau_mid = (self.burn_elapsed_s + 0.5 * dt) / burn_t
        f_mid = (_raw_thrust_shape(tau_mid) / _SHAPE_NORM) if tau_mid < 1.0 else 0.0
        mdot = float(self.spec.burn_rate_kgps) * f_mid
        burned = min(mdot * dt, self.propellant_remaining_kg)
        self.propellant_remaining_kg -= burned
        self.burn_elapsed_s += dt
        if self.burn_elapsed_s >= burn_t:
            # Consume any residual numerical sliver at nominal burnout
            burned += self.propellant_remaining_kg
            self.propellant_remaining_kg = 0.0
        return burned

    @property
    def total_mass(self) -> float:
        """Mass the booster still adds to the vehicle (0 after separation)."""
        if self.separated:
            return 0.0
        return float(self.spec.casing_mass_kg) + self.propellant_remaining_kg

    @property
    def is_burnt_out(self) -> bool:
        return self.propellant_remaining_kg <= 0.0 or (
            self.spec.burn_time_s > 0.0 and self.burn_elapsed_s >= self.spec.burn_time_s
        )

    @property
    def is_burning(self) -> bool:
        return (not self.separated) and (not self.is_burnt_out)

    def inertia_contribution(self) -> tuple[float, float, float]:
        """
        Approximate booster contribution `(dIxx, dIyy, dIzz)` in kg*m^2 about
        the combined vehicle CG while attached (0 after separation).
        """
        m_b = self.total_mass
        if m_b <= 0.0:
            return 0.0, 0.0, 0.0
        # Cylindrical booster (~0.52 m diameter, ~0.7 m long) mounted ~2.65 m aft
        r_cyl = 0.26
        l_cyl = 0.70
        d_ixx = 0.5 * m_b * r_cyl * r_cyl
        # Parallel-axis shift (reduced slightly because combined CG shifts aft ~0.4 m)
        arm = self.cg_aft_offset_m * 0.85
        d_iyy = m_b * ((3.0 * r_cyl * r_cyl + l_cyl * l_cyl) / 12.0 + arm * arm)
        return d_ixx, d_iyy, d_iyy

    def separate(self) -> None:
        """Jettison the booster casing (irreversible)."""
        self.separated = True
