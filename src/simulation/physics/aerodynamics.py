"""
aerodynamics.py -- High-fidelity 3-DoF+ cruise-missile aerodynamics model
(Tomahawk BGM-109 class, folding mid-wing + cruciform tail).

WHAT IT DOES
    Computes physically grounded aerodynamic drag, lift envelope, trim body
    angle of attack (alpha), and boost-phase slender-body normal force for
    3-DoF+ flight dynamics across the full subsonic/transonic envelope.

PHYSICAL FEATURES
    1. Finite-wing compressibility (Lowry-Polhamus / DATCOM lift-curve slope
       C_L_alpha(M)) across subsonic, transonic, and supersonic Mach.
    2. Realistic wing incidence (i_w ~ +2.3 deg -> C_L0 ~ 0.25 at cruise):
       just like a real cruise missile, the wing is mounted at positive
       incidence on the fuselage so the body flies near zero fuselage AoA
       (pitch aligned with flight-path angle) at design cruise speed, while
       high-g maneuvers and low-speed flight produce genuine positive body AoA.
    3. Korn / Lock 4th-power transonic drag divergence (lift-dependent M_dd)
       plus supersonic wave-drag decay (never falsely drops back to subsonic CD0).
    4. Reynolds-number skin-friction drag adjustment via Sutherland viscosity.
    5. Smooth nonlinear stall & post-stall lift ceiling + separation drag rise.
    6. Wing deployment transition (w: 0 -> 1): folded-wing slender-body aero
       with power-on booster base-drag reduction and body normal lift during
       boost, smoothly blending into deployed-wing cruise aerodynamics.
    7. McCormick ground-effect induced-drag reduction when flying very low.

BACKWARDS COMPATIBILITY
    Preserves `S_REF`, `CD0`, `K_INDUCED`, `CD_WAVE_PEAK`, `M_WAVE_CENTER`,
    `M_WAVE_WIDTH`, `CL_MAX`, `BOOST_DRAG_CD`, `drag_coefficient(cl, mach)`,
    `Aerodynamics.drag(q, mach, lift_force)`, and
    `Aerodynamics.max_lateral_accel(q, mass)`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from missile.profile import MissileProfile


# ----------------------------------------------------------------------
# Baseline Tomahawk-class airframe geometry & legacy exported constants
# ----------------------------------------------------------------------
S_REF = 1.30           # deployed aerodynamic reference area, m^2
B_REF = 2.67           # deployed wingspan, m (AR = b^2 / S ~ 5.48)
C_BAR = 0.49           # mean aerodynamic chord, m
FUSELAGE_LENGTH = 5.56 # cruise airframe length, m
FUSELAGE_DIAM = 0.52   # fuselage diameter, m
REF_MASS_KG = 1315.0   # reference launch cruise mass for scaling, kg

# Parabolic drag polar baseline (cruise deployed wings, reference Re)
CD0 = 0.035            # zero-lift parasite drag coefficient
K_INDUCED = 0.059      # induced-drag factor 1 / (pi * e * AR)

# Transonic / wave-drag parameters
CD_WAVE_PEAK = 0.065   # extra CD at the transonic peak (~M = 1.05)
M_WAVE_CENTER = 1.05   # Mach at peak wave drag
M_WAVE_WIDTH = 0.18    # legacy export
M_DD_BASE = 0.78       # zero-lift drag-divergence Mach number

# Stall & wing-incidence lift parameters
CL_MAX = 1.25                         # maximum deployed-wing usable CL
ALPHA_STALL_RAD = math.radians(14.0)  # onset of stall break (body AoA)
# Positive wing mounting incidence (~2.5 deg) gives CL0 ~ 0.26 at alpha_body = 0
# so fuselage pitch aligns with flight-path angle at nominal 1g cruise (CL~0.27).
CL0_CRUISE = 0.26

# Legacy export kept for external callers; 3-DoF+ boost uses folded-body drag below.
BOOST_DRAG_CD = 0.30

# Folded-wing (boost) zero-lift drag referenced to S_REF=1.30 m^2:
# 0.52 m diameter body + folded wing fairings + booster step -> CD_ref_S ~ 0.106;
# rocket exhaust plume reduces base drag by ~0.022 while burning -> 0.084.
FOLDED_CD0_POWER_OFF = 0.106
FOLDED_CD0_BASE_REDUCTION = 0.022
FOLDED_CN_ALPHA = 2.20   # slender-body + cruciform-tail normal-force slope (/rad)
FOLDED_CL_MAX = 0.65     # max lift coefficient with wings folded

# Reference cruise Reynolds number (sea level, 244.4 m/s, c_bar = 0.49 m)
_RE_REF = 1.225 * 244.44 * C_BAR / 1.7894e-5  # ~8.2e6

# Wing quarter/mid-chord sweep for Lowry-Polhamus compressibility correction
_TAN2_SWEEP = math.tan(math.radians(10.0)) ** 2


def transonic_wave_drag(cl: float, mach: float) -> float:
    """
    Korn / Lock transonic drag divergence + realistic supersonic wave-drag decay.

    Higher lift lowers effective drag-divergence Mach (Korn relation), and
    supersonic wave drag decays gradually rather than collapsing back to CD0.
    """
    if mach <= 0.65:
        return 0.0
    m_dd = M_DD_BASE - 0.09 * min(abs(cl), 1.4)
    if mach <= m_dd:
        x = (mach - 0.65) / max(m_dd - 0.65, 0.05)
        return 0.0025 * x * x * x
    if mach <= M_WAVE_CENTER:
        u = (mach - m_dd) / max(M_WAVE_CENTER - m_dd, 0.05)
        u2 = u * u
        u4 = u2 * u2
        return 0.0025 + (CD_WAVE_PEAK - 0.0025) * (u4 / (0.35 + 0.65 * u4))
    dm = mach - M_WAVE_CENTER
    return CD_WAVE_PEAK / (1.0 + 1.15 * (dm ** 1.25))


def drag_coefficient(cl: float, mach: float) -> float:
    """Total cruise drag coefficient at lift coefficient `cl` and `mach`."""
    return CD0 + K_INDUCED * cl * cl + transonic_wave_drag(cl, mach)


def _finite_wing_cl_alpha(aspect_ratio: float, mach: float) -> float:
    """
    Lowry-Polhamus / DATCOM finite-wing lift-curve slope (per rad) with
    subsonic compressibility rise and transonic/supersonic rolloff.
    """
    if mach < 0.88:
        beta2 = max(1.0 - mach * mach, 0.225)
        denom = 2.0 + math.sqrt(4.0 + aspect_ratio * aspect_ratio * (beta2 + _TAN2_SWEEP))
        return (2.0 * math.pi * aspect_ratio) / denom
    if mach < 1.18:
        cl_088 = _finite_wing_cl_alpha(aspect_ratio, 0.88)
        cl_118 = min(cl_088 * 0.92, 4.0 / math.sqrt(1.18 * 1.18 - 1.0))
        t = (mach - 0.88) / 0.30
        s = t * t * (3.0 - 2.0 * t)
        return cl_088 * (1.0 - s) + cl_118 * s
    return min(6.2, 4.0 / math.sqrt(mach * mach - 1.0))


@dataclass(frozen=True)
class AirframeSpec:
    """Geometric and aerodynamic performance parameters for one airframe."""
    reference_area: float = S_REF
    wingspan: float = B_REF
    chord: float = C_BAR
    length: float = FUSELAGE_LENGTH
    diameter: float = FUSELAGE_DIAM

    cd0: float = CD0
    k_induced: float = K_INDUCED
    cl0: float = CL0_CRUISE
    cl_max: float = CL_MAX
    alpha_stall_rad: float = ALPHA_STALL_RAD

    folded_cd0: float = FOLDED_CD0_POWER_OFF
    folded_cn_alpha: float = FOLDED_CN_ALPHA
    folded_cl_max: float = FOLDED_CL_MAX


class Aerodynamics:
    """
    High-fidelity 3-DoF+ aerodynamic model (drag polar, compressibility,
    Reynolds scaling, nonlinear stall, wing deployment, trim AoA, and boost
    slender-body aero). Stateless and lightweight (< 1 KB).
    """

    def __init__(
        self,
        reference_area: float = S_REF,
        spec: AirframeSpec | None = None,
    ) -> None:
        if spec is None:
            if abs(float(reference_area) - S_REF) > 1e-6:
                scale_l = math.sqrt(max(float(reference_area), 0.1) / S_REF)
                spec = AirframeSpec(
                    reference_area=float(reference_area),
                    wingspan=B_REF * scale_l,
                    chord=C_BAR * scale_l,
                    length=FUSELAGE_LENGTH * scale_l,
                    diameter=FUSELAGE_DIAM * scale_l,
                )
            else:
                spec = AirframeSpec()
        self.spec = spec
        self.reference_area = float(spec.reference_area)
        self.wingspan = float(spec.wingspan)
        self.chord = float(spec.chord)
        self.aspect_ratio = (self.wingspan * self.wingspan) / max(self.reference_area, 1e-6)

    @classmethod
    def from_profile(cls, profile: "MissileProfile") -> "Aerodynamics":
        """Build an airframe scaled self-consistently from a MissileProfile."""
        mass = float(profile.detailed.mass_kg)
        if 1150.0 <= mass <= 1450.0:
            return cls(reference_area=S_REF, spec=AirframeSpec())
        scale_l = (max(mass, 100.0) / REF_MASS_KG) ** (1.0 / 3.0)
        scale_s = scale_l * scale_l
        spec = AirframeSpec(
            reference_area=S_REF * scale_s,
            wingspan=B_REF * scale_l,
            chord=C_BAR * scale_l,
            length=FUSELAGE_LENGTH * scale_l,
            diameter=FUSELAGE_DIAM * scale_l,
        )
        return cls(reference_area=spec.reference_area, spec=spec)

    # ------------------------------------------------------------------
    # Legacy 3-DoF API (100% preserved)
    # ------------------------------------------------------------------
    def drag(self, dynamic_pressure: float, mach: float, lift_force: float) -> float:
        """Drag force (N) at the current flight condition and lift."""
        q_s = dynamic_pressure * self.reference_area
        cl = lift_force / q_s if q_s > 0.0 else 0.0
        return q_s * drag_coefficient(cl, mach)

    def max_lateral_accel(
        self,
        dynamic_pressure: float,
        mass: float,
        *,
        wing_deploy: float = 1.0,
    ) -> float:
        """
        Aerodynamically-available normal maneuver acceleration (m/s^2),
        set by usable CL_max (blended with wing deployment).
        """
        if mass <= 0.0 or dynamic_pressure <= 0.0:
            return 0.0
        w = max(0.0, min(1.0, wing_deploy))
        cl_cap = self.spec.folded_cl_max * (1.0 - w) + self.spec.cl_max * w
        return (dynamic_pressure * self.reference_area * cl_cap) / mass

    # ------------------------------------------------------------------
    # Enhanced 3-DoF+ aerodynamic evaluators (zero-allocation scalars)
    # ------------------------------------------------------------------
    def lift_curve_slope(self, mach: float, wing_deploy: float = 1.0) -> float:
        """Effective lift-curve slope dCL/d(alpha) (per rad)."""
        cl_a_wing = _finite_wing_cl_alpha(self.aspect_ratio, mach) + 0.42
        w = wing_deploy
        if w >= 1.0:
            return cl_a_wing
        if w <= 0.0:
            return self.spec.folded_cn_alpha
        return self.spec.folded_cn_alpha * (1.0 - w) + cl_a_wing * w

    def _reynolds_factor(self, rho: float, v_air: float, mu: float) -> float:
        """Turbulent skin-friction Reynolds scaling on parasite drag (~0.88..1.38)."""
        re = (rho * v_air * self.chord) / max(mu, 1e-7)
        re_ratio = _RE_REF / max(re, 1e5)
        f_re = 0.40 + 0.60 * (re_ratio ** 0.18)
        if f_re < 0.88:
            return 0.88
        if f_re > 1.38:
            return 1.38
        return f_re

    def cruise_aero(
        self,
        v_air: float,
        rho: float,
        mu: float,
        mach: float,
        lift_force_signed: float,
        lift_mag: float,
        *,
        wing_deploy: float = 1.0,
        agl_m: float | None = None,
    ) -> tuple[float, float, float, float, float]:
        """
        Compute cruise/terminal drag, trim body angle of attack, CL, CD, and
        stall severity fraction.

        Args:
            v_air:             air-relative speed, m/s
            rho:               air density, kg/m^3
            mu:                air dynamic viscosity, Pa*s
            mach:              air-relative Mach number
            lift_force_signed: signed lift along body-up plane (+ = pull up), N
            lift_mag:          total normal aerodynamic lift magnitude, N
            wing_deploy:       0..1 wing unfolding fraction
            agl_m:             optional height AGL for ground-effect correction

        Returns:
            `(drag_N, alpha_body_rad, cl_mag, cd, stall_frac)`
        """
        if v_air < 0.5 or rho <= 0.0:
            return 0.0, 0.0, 0.0, 0.0, 0.0

        sp = self.spec
        w = wing_deploy
        if w < 0.0:
            w = 0.0
        elif w > 1.0:
            w = 1.0
        one_m_w = 1.0 - w

        q_dyn = 0.5 * rho * v_air * v_air
        q_s = q_dyn * self.reference_area

        cl_cap = sp.folded_cl_max * one_m_w + sp.cl_max * w
        cl_mag = lift_mag / q_s if q_s > 1e-3 else 0.0
        cl_signed = lift_force_signed / q_s if q_s > 1e-3 else 0.0

        # Smooth stall severity indicator when approaching/saturating CL_max
        stall_onset = 0.88 * cl_cap
        if cl_mag <= stall_onset:
            stall_frac = 0.0
        else:
            stall_frac = min(1.0, (cl_mag - stall_onset) / max(0.15 * cl_cap, 0.05))

        # Solve physical trim body angle of attack alpha_body (rad):
        # At nominal 1g cruise (CL ~ 0.25..0.27) with wing incidence CL0 = 0.25,
        # alpha_body is near 0 deg (fuselage aligned with flight path!).
        cl_alpha = self.lift_curve_slope(mach, w)
        cl0 = sp.cl0 * w
        alpha_raw = (cl_signed - cl0) / max(cl_alpha, 0.5)
        # Nonlinear lift-slope softening near stall
        a_max = sp.alpha_stall_rad * 1.15
        if alpha_raw > a_max:
            alpha_body = a_max
        elif alpha_raw < -a_max:
            alpha_body = -a_max
        else:
            alpha_body = alpha_raw

        # Zero-lift drag (Reynolds-scaled, blended with wing deployment)
        f_re = self._reynolds_factor(rho, v_air, mu)
        cd0_base = sp.folded_cd0 * one_m_w + sp.cd0 * w
        cd_parasite = cd0_base * f_re

        # Induced drag (with McCormick ground effect when flying very low)
        k_eff = sp.k_induced
        if agl_m is not None and agl_m < 2.0 * self.wingspan and w > 0.1:
            h_over_b = max(agl_m, 0.5) / self.wingspan
            g_term = (16.0 * h_over_b) ** 2
            ge_factor = g_term / (1.0 + g_term)
            k_eff = sp.k_induced * (one_m_w + w * ge_factor)

        # Effective induced drag (folded wing has higher crossflow drag per unit lift)
        k_folded = 0.28
        cd_induced = (w * k_eff + one_m_w * k_folded) * cl_mag * cl_mag
        cd_wave = transonic_wave_drag(cl_mag, mach)

        # Flow-separation drag penalty near/at stall
        cd_stall = 0.22 * stall_frac * stall_frac

        cd = cd_parasite + cd_induced + cd_wave + cd_stall
        return q_s * cd, alpha_body, cl_mag, cd, stall_frac

    def boost_aero(
        self,
        v_air: float,
        rho: float,
        mu: float,
        mach: float,
        total_aoa_rad: float,
        *,
        power_on: bool = True,
    ) -> tuple[float, float, float]:
        """
        Folded-wing boost-phase aerodynamics: axial/parasite + crossflow drag
        AND real slender-body + cruciform-tail normal lift!

        Adding real body normal lift during boost naturally turns the velocity
        vector toward the nose during pitch-over (reduces pitch-vs-FPA lag).

        Args:
            v_air:         air-relative speed, m/s
            rho:           air density, kg/m^3
            mu:            air dynamic viscosity, Pa*s
            mach:          Mach number
            total_aoa_rad: total angle between body axis and v_air (rad, >= 0)
            power_on:      True while booster exhaust fills base wake

        Returns:
            `(drag_N, normal_lift_N, cd)` where `drag_N` opposes v_air and
            `normal_lift_N` acts perpendicular to v_air toward the body nose.
        """
        if v_air < 0.5 or rho <= 0.0:
            return 0.0, 0.0, 0.0

        sp = self.spec
        q_s = 0.5 * rho * v_air * v_air * self.reference_area
        f_re = self._reynolds_factor(rho, v_air, mu)

        cd0 = sp.folded_cd0 - (FOLDED_CD0_BASE_REDUCTION if power_on else 0.0)
        sin_a = math.sin(total_aoa_rad)
        cos_a = math.cos(total_aoa_rad)

        # Slender-body + cruciform tail normal force (linear + crossflow sine^2)
        cn = sp.folded_cn_alpha * sin_a * cos_a + 1.15 * sin_a * abs(sin_a)
        # Cap extreme AoA coefficient
        if cn > 1.25:
            cn = 1.25

        # Lift perpendicular to velocity + induced/crossflow drag along velocity
        lift_n = q_s * cn * cos_a
        cd_cross = cn * sin_a
        cd_wave = transonic_wave_drag(cn, mach)
        cd = cd0 * f_re + cd_cross + cd_wave
        drag_n = q_s * cd
        return drag_n, lift_n, cd
