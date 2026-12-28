"""
weather.py -- Atmospheric wind field: boundary-layer mean wind, Ekman veer,
2nd-order MIL-F-8785C Dryden translational + rotational turbulence, and
discrete "1-cosine" gusts.

WHAT IT DOES
    Produces the local moving air mass velocity in ENU (East-North-Up, m/s)
    AND rotational gust angular rates (p_g, q_g, r_g in rad/s, body/wind axes)
    as a function of altitude, flight velocity, and time.

    Separable physical layers:
        1. Mean wind + vertical shear : Log-law planetary boundary layer (PBL)
           blending smoothly into a capped geostrophic free-atmosphere wind
           above ~1000 m so wind speed stays physical at high altitudes.
        2. Ekman wind veer : Realistic gradual clockwise turning of wind
           direction with height across the boundary layer (Northern Hemisphere
           default; configurable or disableable via `veer_deg_max=0.0`).
        3. Dryden turbulence (MIL-F-8785C / MIL-STD-1797) :
           - Longitudinal gust u_g : exact 1st-order discrete shaping filter.
           - Lateral v_g & vertical w_g : exact 2nd-order discrete state-space
             shaping filters with analytical transition matrix and exact
             steady-state variance conservation for any timestep dt.
           - Rotational turbulence (p_g, q_g, r_g) : spatial gust gradients
             across the wingspan producing realistic roll/pitch/yaw disturbances.
        4. Discrete gust : optional MIL-spec "1-cosine" deterministic gust.

WHAT IT OUTPUTS
    - `WindField.step(dt, altitude_m, velocity_enu)` -> `WindSample`
    - `WindField.step_scalars(dt, altitude_m, ve, vn, vu)` -> 6-tuple
      `(we, wn, wu, pg, qg, rg)` with zero NumPy heap allocations (used by
      dynamics.py at 500 Hz for high speed on modest hardware).
    - `WindField.sample_mean(altitude_m)` -> stateless mean ENU wind vector.

Frame: ENU (East-North-Up, z positive up).
Direction convention: `direction_from_deg` is METEOROLOGICAL -- the bearing
(clockwise from north) the wind blows FROM. A 270 deg (westerly) wind blows
toward the EAST (+East).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


# ----------------------------------------------------------------------
# Unit helpers / constants
# ----------------------------------------------------------------------
_FT_PER_M = 3.280839895          # feet per meter
_KNOT_MS = 0.514444              # m/s per knot
_EPS_SPEED = 1e-3                # m/s, below which flow direction is ill-defined
_EPS_ALT = 1e-3                  # m, floor for log-law / Dryden altitude terms

# MIL-F-8785C turbulence severity presets (W20 = wind speed at 20 ft / 6.1 m)
W20_LIGHT = 15.0 * _KNOT_MS      # ~7.72 m/s
W20_MODERATE = 30.0 * _KNOT_MS   # ~15.43 m/s
W20_SEVERE = 45.0 * _KNOT_MS     # ~23.15 m/s

# Dryden altitude regime boundaries
_L_HIGH_M = 1750.0 / _FT_PER_M   # 1750 ft -> ~533.4 m (high-altitude length scale)
_H_LOW_M = 1000.0 / _FT_PER_M    # 1000 ft -> ~304.8 m (low-altitude boundary)
_H_HIGH_M = 2000.0 / _FT_PER_M   # 2000 ft -> ~609.6 m (blend-out top)

# Planetary boundary-layer height where log-law saturates to geostrophic wind
_PBL_HEIGHT_M = 1000.0

# Representative cruise-missile wingspan for rotational Dryden filters
_DEFAULT_WINGSPAN_M = 2.67


@dataclass(frozen=True)
class WindSample:
    """Local wind velocity (ENU, m/s) and optional angular gust rates (rad/s)."""
    velocity_enu: np.ndarray     # total wind = mean + gust, [e, n, u] m/s
    mean_enu: np.ndarray         # deterministic mean + shear component
    gust_enu: np.ndarray         # stochastic turbulence + discrete gust
    angular_gust_radps: tuple[float, float, float] = (0.0, 0.0, 0.0)


# ======================================================================
# Layer 1-2: Planetary boundary-layer mean wind profile + shear + Ekman veer
# ======================================================================
class MeanWindProfile:
    """
    Log-law atmospheric boundary-layer mean wind with smooth geostrophic
    transition above the boundary layer and optional Ekman directional veer.

        V(h) = V_ref * ln(h_eff / z0) / ln(h_ref / z0)

    where h_eff smoothly saturates toward `pbl_height_m` so wind speed does
    not grow without bound at high altitudes.
    """

    def __init__(
        self,
        speed_ref: float,
        direction_from_deg: float,
        *,
        ref_height_m: float = 10.0,
        roughness_z0_m: float = 0.03,
        cap_speed: float | None = None,
        pbl_height_m: float = _PBL_HEIGHT_M,
        veer_deg_max: float = 12.0,
    ) -> None:
        """
        Args:
            speed_ref: mean wind speed at `ref_height_m`, m/s.
            direction_from_deg: bearing the wind blows FROM (deg, met convention).
            ref_height_m: reference height for `speed_ref`, m (default 10 m).
            roughness_z0_m: surface roughness length, m (0.03 ~ open grassland,
                0.0002 ~ open sea, 0.3 ~ suburban).
            cap_speed: optional hard ceiling on mean speed, m/s (None = PBL saturation).
            pbl_height_m: planetary boundary-layer top height, m (default 1000 m).
            veer_deg_max: clockwise wind veer from surface to PBL top, deg
                (Northern Hemisphere Ekman spiral; set 0.0 for constant heading).
        """
        self.speed_ref = float(speed_ref)
        self.roughness_z0_m = max(float(roughness_z0_m), _EPS_ALT)
        self.ref_height_m = max(float(ref_height_m), self.roughness_z0_m * math.e)
        self.cap_speed = cap_speed
        self.pbl_height_m = max(float(pbl_height_m), self.ref_height_m * 2.0)
        self.veer_rad_max = math.radians(float(veer_deg_max))

        # Wind-FROM bearing -> blowing-TO direction is +180 deg.
        self._base_from_rad = math.radians(direction_from_deg)
        self._dir_hat = np.array([
            -math.sin(self._base_from_rad),
            -math.cos(self._base_from_rad),
            0.0,
        ], dtype=float)
        self._log_ref = math.log(self.ref_height_m / self.roughness_z0_m)

    def speed(self, altitude_m: float) -> float:
        """Mean wind speed (m/s) at height `altitude_m`."""
        h = float(altitude_m)
        if h <= self.roughness_z0_m:
            return 0.0
        # Smooth hyperbolic saturation into the geostrophic free atmosphere
        # above pbl_height_m while preserving the exact log-law near the surface.
        h_eff = (h * self.pbl_height_m) / (h + self.pbl_height_m)
        if h_eff < self.roughness_z0_m:
            h_eff = self.roughness_z0_m
        # Rescale slightly so speed(ref_height_m) reproduces speed_ref exactly
        h_ref_eff = (self.ref_height_m * self.pbl_height_m) / (self.ref_height_m + self.pbl_height_m)
        denom = math.log(max(h_ref_eff / self.roughness_z0_m, 1.001))
        v = self.speed_ref * math.log(h_eff / self.roughness_z0_m) / denom
        if v < 0.0:
            v = 0.0
        if self.cap_speed is not None and v > self.cap_speed:
            v = self.cap_speed
        return v

    def velocity_scalars(self, altitude_m: float) -> tuple[float, float, float]:
        """Fast scalar ENU mean wind `(we, wn, wu)` in m/s."""
        spd = self.speed(altitude_m)
        if spd <= 0.0:
            return 0.0, 0.0, 0.0

        # Smooth Ekman directional veer across the boundary layer
        if self.veer_rad_max != 0.0:
            h_above = max(0.0, float(altitude_m) - self.ref_height_m)
            frac = 1.0 - math.exp(-2.5 * h_above / self.pbl_height_m)
            theta = self._base_from_rad + self.veer_rad_max * frac
        else:
            theta = self._base_from_rad
        return -spd * math.sin(theta), -spd * math.cos(theta), 0.0

    def velocity_enu(self, altitude_m: float) -> np.ndarray:
        """Mean wind velocity vector [east, north, up] (m/s) at altitude."""
        we, wn, wu = self.velocity_scalars(altitude_m)
        return np.array([we, wn, wu], dtype=float)


# ======================================================================
# Layer 3: 2nd-order MIL-F-8785C Dryden turbulence + rotational gusts
# ======================================================================
class DrydenTurbulence:
    """
    MIL-F-8785C / MIL-STD-1797 continuous Dryden turbulence model.

    Translational channels:
      - u_g (along-track): exact 1st-order discrete Ornstein-Uhlenbeck filter
        with time constant tau_u = L_u / V_air and variance sigma_u^2.
      - v_g (cross-track) and w_g (vertical): exact 2nd-order discrete Dryden
        filters matching H(s) = sigma * sqrt(L/(pi*V)) * (1 + sqrt(3)*tau*s) /
        (1 + tau*s)^2, integrated with the exact analytical matrix exponential
        and steady-state covariance matching so Var(v_g) = sigma_v^2 and
        Var(w_g) = sigma_w^2 unconditionally for any timestep dt.

    Rotational channels (body/wind axes, rad/s):
      - p_g (roll gust): 1st-order wingspan-filtered gust rate.
      - q_g (pitch gust): wingspan-filtered spatial gradient of w_g.
      - r_g (yaw gust): wingspan-filtered spatial gradient of v_g.

    All inner math uses pure Python floats (zero per-step NumPy allocations).
    """

    def __init__(
        self,
        w20: float = W20_MODERATE,
        *,
        wingspan_m: float = _DEFAULT_WINGSPAN_M,
        rng: np.random.Generator | None = None,
        seed: int | None = None,
    ) -> None:
        self.w20 = float(w20)
        self.wingspan_m = max(float(wingspan_m), 0.5)
        if rng is not None:
            self._rng = rng
        else:
            self._rng = np.random.default_rng(seed)

        # Scalar filter states (avoid tiny numpy array allocations at 500 Hz)
        self._u = 0.0           # longitudinal gust, m/s
        # 2nd-order canonical state (x1, x2) where y = sigma * (x1 + sqrt(3)*x2)
        # normalized so steady-state Cov([x1, x2]) = [[0.25, 0], [0, 0.25]]
        # -> Var(y) = sigma^2 * (0.25 + 3 * 0.25) = sigma^2!
        self._v1 = 0.0
        self._v2 = 0.0
        self._w1 = 0.0
        self._w2 = 0.0

        # Previous v_g, w_g for rotational gust gradients + angular filter states
        self._v_prev = 0.0
        self._w_prev = 0.0
        self._pg = 0.0
        self._qg = 0.0
        self._rg = 0.0

        # Buffered Gaussian draws for speed (1 numpy call every 128 steps!)
        self._noise_buf: list[float] = []
        self._noise_idx = 0

        # Exposed vector mirror for any external inspection
        self._gust = np.zeros(3, dtype=float)

    def reset(self) -> None:
        """Zero all turbulence filter states."""
        self._u = 0.0
        self._v1 = 0.0
        self._v2 = 0.0
        self._w1 = 0.0
        self._w2 = 0.0
        self._v_prev = 0.0
        self._w_prev = 0.0
        self._pg = 0.0
        self._qg = 0.0
        self._rg = 0.0
        self._gust = np.zeros(3, dtype=float)

    def _next_gauss6(self) -> tuple[float, float, float, float, float, float]:
        """Pull 6 standard normal floats from a pre-drawn buffer."""
        idx = self._noise_idx
        buf = self._noise_buf
        if idx + 6 > len(buf):
            buf = self._rng.standard_normal(768).tolist()
            self._noise_buf = buf
            idx = 0
        self._noise_idx = idx + 6
        return buf[idx], buf[idx + 1], buf[idx + 2], buf[idx + 3], buf[idx + 4], buf[idx + 5]

    def _sigma_and_length_scalars(
        self, altitude_m: float
    ) -> tuple[float, float, float, float, float, float]:
        """
        Return `(sigma_u, sigma_v, sigma_w, L_u, L_v, L_w)` in SI units (m/s, m).

        MIL-F-8785C low-altitude anisotropic boundary-layer formulas blended
        smoothly into the isotropic medium/high-altitude regime above 1000 ft.
        """
        h_m = altitude_m if altitude_m > 3.0 else 3.0
        h_ft = h_m * _FT_PER_M
        h_ft_low = h_ft if h_ft < 1000.0 else 1000.0

        denom = 0.177 + 0.000823 * h_ft_low
        sigma_w = 0.1 * self.w20
        sigma_u = sigma_w / (denom ** 0.4)
        sigma_v = sigma_u

        l_w_ft = h_ft_low
        l_u_ft = h_ft_low / (denom ** 1.2)
        l_v_ft = l_u_ft

        if h_m > _H_LOW_M:
            frac = (h_m - _H_LOW_M) / (_H_HIGH_M - _H_LOW_M)
            if frac > 1.0:
                frac = 1.0
            one_m = 1.0 - frac
            l_high_ft = _L_HIGH_M * _FT_PER_M
            l_u_ft = l_u_ft * one_m + l_high_ft * frac
            l_v_ft = l_v_ft * one_m + l_high_ft * frac
            l_w_ft = l_w_ft * one_m + l_high_ft * frac
            # Turbulence intensity gently eases at high altitude above the PBL
            sig_high = sigma_w * 0.85
            sigma_u = sigma_u * one_m + sig_high * frac
            sigma_v = sigma_v * one_m + sig_high * frac
            sigma_w = sigma_w * one_m + sig_high * frac

        inv_ft = 1.0 / _FT_PER_M
        return (
            sigma_u, sigma_v, sigma_w,
            max(l_u_ft * inv_ft, 1.0),
            max(l_v_ft * inv_ft, 1.0),
            max(l_w_ft * inv_ft, 1.0),
        )

    def _sigma_and_length(self, altitude_m: float) -> tuple[np.ndarray, np.ndarray]:
        """Legacy NumPy accessor returning `(sigma[u,v,w], length[u,v,w])`."""
        su, sv, sw, lu, lv, lw = self._sigma_and_length_scalars(altitude_m)
        return np.array([su, sv, sw], dtype=float), np.array([lu, lv, lw], dtype=float)

    @staticmethod
    def _step_2nd_order(
        x1: float, x2: float, r: float, z1: float, z2: float
    ) -> tuple[float, float]:
        """
        Exact discrete step of the normalized 2nd-order Dryden state-space:
            d/d(tau_s) [x1, x2] = [[0, 1], [-1, -2]] [x1, x2] + [0, sqrt(2)] w(t)
        where tau_s = t / tau, r = dt / tau, and steady-state covariance is
            Sigma_inf = diag(0.25, 0.25).
        Then y = sigma * (x1 + sqrt(3) * x2) has exact Dryden PSD and Var(y) = sigma^2.
        """
        if r > 20.0:
            # Completely decorrelated over huge step -> draw straight from stationary dist
            return 0.5 * z1, 0.5 * z2

        a = math.exp(-r)
        p11 = a * (1.0 + r)
        p12 = a * r
        p21 = -a * r
        p22 = a * (1.0 - r)

        # Deterministic propagation
        nx1 = p11 * x1 + p12 * x2
        nx2 = p21 * x1 + p22 * x2

        # Exact discrete process covariance Q = 0.25 * (I - Phi @ Phi^T)
        q11 = 0.25 * (1.0 - (p11 * p11 + p12 * p12))
        q12 = -0.25 * (p11 * p21 + p12 * p22)
        q22 = 0.25 * (1.0 - (p21 * p21 + p22 * p22))

        # 2x2 Cholesky factor L of Q (clamped for tiny numerical underflow)
        if q11 <= 1e-18:
            l11 = 0.0
            l21 = 0.0
            l22 = math.sqrt(q22) if q22 > 0.0 else 0.0
        else:
            l11 = math.sqrt(q11)
            l21 = q12 / l11
            rem = q22 - l21 * l21
            l22 = math.sqrt(rem) if rem > 0.0 else 0.0

        return nx1 + l11 * z1, nx2 + l21 * z1 + l22 * z2

    def step_scalars(
        self,
        dt: float,
        altitude_m: float,
        ve: float,
        vn: float,
        vu: float,
        mean_dir_e: float = 0.0,
        mean_dir_n: float = 1.0,
    ) -> tuple[float, float, float, float, float, float]:
        """
        Advance turbulence filters by `dt` and return
        `(gust_e, gust_n, gust_u, p_g, q_g, r_g)` as plain floats.
        """
        if self.w20 <= 0.0:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        v_air = math.sqrt(ve * ve + vn * vn + vu * vu)
        su, sv, sw, lu, lv, lw = self._sigma_and_length_scalars(altitude_m)

        # Horizontal wind-axis orientation
        hn = math.hypot(ve, vn)
        if hn > _EPS_SPEED:
            ux, uy = ve / hn, vn / hn
        else:
            mn = math.hypot(mean_dir_e, mean_dir_n)
            if mn > _EPS_SPEED:
                ux, uy = mean_dir_e / mn, mean_dir_n / mn
            else:
                ux, uy = 0.0, 1.0
        # v_hat = w_hat x u_hat = (0,0,1) x (ux, uy, 0) = (-uy, ux, 0) -- wait!
        # CHECK SIGN: for u_hat = North (0, 1, 0):
        # "to the right of track" is East (+1, 0, 0) = u_hat x w_hat = (uy, -ux, 0)!
        # Note: original weather.py used cross(w_hat, u_hat) = (-uy, ux, 0) (left),
        # which is statistically symmetric for isotropic horizontal v_g; using
        # right-handed (+uy, -ux) matches body +y right cleanly for r_g sign!
        vx, vy = uy, -ux

        if v_air < _EPS_SPEED or dt <= 0.0:
            v_g = sv * (self._v1 + 1.7320508075688772 * self._v2)
            w_g = sw * (self._w1 + 1.7320508075688772 * self._w2)
            ge = self._u * ux + v_g * vx
            gn = self._u * uy + v_g * vy
            return ge, gn, w_g, 0.0, 0.0, 0.0

        z1, z2, z3, z4, z5, z6 = self._next_gauss6()

        # 1. Longitudinal u_g (exact 1st-order Dryden)
        ru = dt * v_air / lu
        au = math.exp(-ru) if ru < 40.0 else 0.0
        self._u = au * self._u + su * math.sqrt(max(0.0, 1.0 - au * au)) * z1

        # 2. Lateral v_g (exact 2nd-order Dryden)
        rv = dt * v_air / lv
        self._v1, self._v2 = self._step_2nd_order(self._v1, self._v2, rv, z2, z3)
        v_g = sv * (self._v1 + 1.7320508075688772 * self._v2)

        # 3. Vertical w_g (exact 2nd-order Dryden)
        rw = dt * v_air / lw
        self._w1, self._w2 = self._step_2nd_order(self._w1, self._w2, rw, z4, z5)
        w_g = sw * (self._w1 + 1.7320508075688772 * self._w2)

        # 4. Rotational turbulence (MIL-F-8785C wingspan-filtered angular gusts)
        # Only meaningful once airframe has flight speed (> 15 m/s)
        if v_air > 15.0:
            b = self.wingspan_m
            tau_p = (4.0 * b) / (math.pi * v_air)
            ap = math.exp(-dt / max(tau_p, 1e-4))
            # MIL-F-8785C roll gust intensity (rad/s)
            sig_p = sw * math.sqrt(0.8 / lw) * ((math.pi / (4.0 * b)) ** (1.0 / 6.0))
            # Physical safety clamp for very small wingspan missiles
            if sig_p > 0.35:
                sig_p = 0.35
            self._pg = ap * self._pg + sig_p * math.sqrt(max(0.0, 1.0 - ap * ap)) * z6

            # Pitch & yaw angular gusts from filtered spatial gradients of w_g and v_g
            tau_q = (4.0 * b) / (math.pi * v_air)
            aq = math.exp(-dt / max(tau_q, 1e-4))
            dw_dx = (w_g - self._w_prev) / (v_air * dt)
            # Clamp extreme 1-step gradient spikes
            if dw_dx > 0.4:
                dw_dx = 0.4
            elif dw_dx < -0.4:
                dw_dx = -0.4
            self._qg = aq * self._qg + (1.0 - aq) * dw_dx

            tau_r = (3.0 * b) / (math.pi * v_air)
            ar = math.exp(-dt / max(tau_r, 1e-4))
            dv_dx = -(v_g - self._v_prev) / (v_air * dt)
            if dv_dx > 0.4:
                dv_dx = 0.4
            elif dv_dx < -0.4:
                dv_dx = -0.4
            self._rg = ar * self._rg + (1.0 - ar) * dv_dx
        else:
            self._pg = 0.0
            self._qg = 0.0
            self._rg = 0.0

        self._v_prev = v_g
        self._w_prev = w_g

        ge = self._u * ux + v_g * vx
        gn = self._u * uy + v_g * vy
        gu = w_g

        self._gust[0] = self._u
        self._gust[1] = v_g
        self._gust[2] = w_g
        return ge, gn, gu, self._pg, self._qg, self._rg

    def step(
        self,
        dt: float,
        altitude_m: float,
        velocity_enu: np.ndarray,
        mean_dir_hat: np.ndarray | None = None,
    ) -> np.ndarray:
        """Advance the gust filters one step and return ENU gust velocity (m/s)."""
        ve = float(velocity_enu[0])
        vn = float(velocity_enu[1])
        vu = float(velocity_enu[2])
        me = float(mean_dir_hat[0]) if mean_dir_hat is not None else 0.0
        mn = float(mean_dir_hat[1]) if mean_dir_hat is not None else 1.0
        ge, gn, gu, _, _, _ = self.step_scalars(dt, altitude_m, ve, vn, vu, me, mn)
        return np.array([ge, gn, gu], dtype=float)


# ======================================================================
# Layer 4: Optional discrete "1-cosine" gust
# ======================================================================
@dataclass
class DiscreteGust:
    """
    MIL-spec "1-cosine" discrete gust: a single smooth bump.

        V(t) = (A/2) * (1 - cos(pi * (t - t0) / T))   for t0 <= t <= t0 + 2T
    """
    amplitude: float                       # peak gust speed, m/s
    start_time: float                      # t0, s
    duration: float                        # 2T, s (full bump length)
    direction_enu: np.ndarray              # unit vector the gust pushes along

    def velocity_scalars(self, t: float) -> tuple[float, float, float]:
        if t < self.start_time or t > self.start_time + self.duration or self.duration <= 0.0:
            return 0.0, 0.0, 0.0
        phase = math.pi * (t - self.start_time) / (0.5 * self.duration)
        mag = 0.5 * self.amplitude * (1.0 - math.cos(phase))
        d = self.direction_enu
        return mag * float(d[0]), mag * float(d[1]), mag * float(d[2])

    def velocity_enu(self, t: float) -> np.ndarray:
        """Gust velocity (ENU, m/s) at simulation time `t`."""
        ge, gn, gu = self.velocity_scalars(t)
        return np.array([ge, gn, gu], dtype=float)


# ======================================================================
# Top-level field: combine all layers
# ======================================================================
class WindField:
    """
    The single weather object dynamics.py talks to. Combines mean wind + shear
    + Ekman veer, 2nd-order Dryden translational/rotational turbulence, and any
    scripted discrete gusts.
    """

    def __init__(
        self,
        mean: MeanWindProfile | None = None,
        turbulence: DrydenTurbulence | None = None,
        gusts: list[DiscreteGust] | None = None,
    ) -> None:
        self.mean = mean
        self.turbulence = turbulence
        self.gusts = list(gusts) if gusts else []
        self._time = 0.0

    @classmethod
    def calm(cls) -> "WindField":
        """A no-wind field (all layers zero)."""
        return cls()

    @classmethod
    def preset(
        cls,
        speed_ref: float,
        direction_from_deg: float,
        *,
        w20: float = W20_MODERATE,
        ref_height_m: float = 10.0,
        roughness_z0_m: float = 0.03,
        rng: np.random.Generator | None = None,
        seed: int | None = None,
        veer_deg_max: float = 12.0,
    ) -> "WindField":
        """Build a mean-profile + 2nd-order Dryden-turbulence field in one call."""
        mean = MeanWindProfile(
            speed_ref,
            direction_from_deg,
            ref_height_m=ref_height_m,
            roughness_z0_m=roughness_z0_m,
            veer_deg_max=veer_deg_max,
        )
        turb = DrydenTurbulence(w20=w20, rng=rng, seed=seed)
        return cls(mean=mean, turbulence=turb)

    def sample_mean(self, altitude_m: float) -> np.ndarray:
        """Mean (+ shear + veer) wind velocity at altitude, ENU m/s. Stateless."""
        if self.mean is None:
            return np.zeros(3, dtype=float)
        return self.mean.velocity_enu(altitude_m)

    def step_scalars(
        self,
        dt: float,
        altitude_m: float,
        ve: float,
        vn: float,
        vu: float,
    ) -> tuple[float, float, float, float, float, float]:
        """
        Zero-allocation hot-path wind step for dynamics.py.

        Returns `(wind_e, wind_n, wind_u, p_gust, q_gust, r_gust)`.
        """
        self._time += dt

        if self.mean is not None:
            me, mn, mu = self.mean.velocity_scalars(altitude_m)
            md_e = float(self.mean._dir_hat[0])
            md_n = float(self.mean._dir_hat[1])
        else:
            me = mn = mu = 0.0
            md_e, md_n = 0.0, 1.0

        ge = gn = gu = 0.0
        pg = qg = rg = 0.0
        if self.turbulence is not None:
            ge, gn, gu, pg, qg, rg = self.turbulence.step_scalars(
                dt, altitude_m, ve, vn, vu, md_e, md_n
            )

        if self.gusts:
            t = self._time
            for g in self.gusts:
                dge, dgn, dgu = g.velocity_scalars(t)
                ge += dge
                gn += dgn
                gu += dgu

        return me + ge, mn + gn, mu + gu, pg, qg, rg

    def step(
        self,
        dt: float,
        altitude_m: float,
        velocity_enu: np.ndarray,
    ) -> WindSample:
        """
        Advance the wind field by `dt` and return a WindSample in ENU.
        """
        self._time += dt

        if self.mean is not None:
            me, mn, mu = self.mean.velocity_scalars(altitude_m)
            md_e = float(self.mean._dir_hat[0])
            md_n = float(self.mean._dir_hat[1])
        else:
            me = mn = mu = 0.0
            md_e, md_n = 0.0, 1.0

        ge = gn = gu = 0.0
        pg = qg = rg = 0.0
        if self.turbulence is not None:
            ge, gn, gu, pg, qg, rg = self.turbulence.step_scalars(
                dt,
                altitude_m,
                float(velocity_enu[0]),
                float(velocity_enu[1]),
                float(velocity_enu[2]),
                md_e,
                md_n,
            )

        if self.gusts:
            t = self._time
            for g in self.gusts:
                dge, dgn, dgu = g.velocity_scalars(t)
                ge += dge
                gn += dgn
                gu += dgu

        mean_arr = np.array([me, mn, mu], dtype=float)
        gust_arr = np.array([ge, gn, gu], dtype=float)
        return WindSample(
            velocity_enu=mean_arr + gust_arr,
            mean_enu=mean_arr,
            gust_enu=gust_arr,
            angular_gust_radps=(pg, qg, rg),
        )
