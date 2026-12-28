"""Drive the real Simulation and yield telemetry frames.

This is the live counterpart to catalog.load_flightlog: instead of replaying a
recorded CSV it steps the actual guidance/physics/navigation loop. It bypasses
Simulation.run()'s interactive `input()` prompts by calling the setup + step
methods directly, and downsamples the 500 Hz tick to a browser-friendly rate.

Live simulation depends on the C++ pathfinder being built and the full loop being
numerically healthy; the WebSocket handler treats any failure here as an error
frame rather than a crash.
"""
from __future__ import annotations

import math
import threading
import time
from typing import Callable, Iterator

from . import bootstrap  # noqa: F401 - puts src/ on sys.path
from .native_backend import DEFAULT_ENGINE, normalize_engine, require_pathfinder_backend


class LiveControl:
    """Thread-safe runtime control handle for an active live simulation stream."""

    def __init__(self, initial_speed: float = 1.0) -> None:
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._paused = False
        self._speed = max(0.05, min(float(initial_speed), 50.0))
        self._generation = 0

    def request_stop(self) -> None:
        self._stop.set()

    def is_stopped(self) -> bool:
        return self._stop.is_set()

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            if self._paused != paused:
                self._paused = paused
                self._generation += 1

    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    def set_speed(self, factor: float) -> float:
        clamped = max(0.05, min(float(factor), 50.0))
        with self._lock:
            if abs(self._speed - clamped) > 1e-6:
                self._speed = clamped
                self._generation += 1
            return self._speed

    def snapshot(self) -> tuple[bool, float, int]:
        with self._lock:
            return self._paused, self._speed, self._generation


def _import_simulation():
    """Import Simulation and SimulationConfig from src/main.py or src/terrain/main.py."""
    try:
        from main import Simulation, SimulationConfig
    except ImportError:
        from terrain.main import Simulation, SimulationConfig
    return Simulation, SimulationConfig


MAX_FLIGHT_TIME_S = 7200.0  # 2 hr hard ceiling (matches SimulationConfig default)


def _pid_dict(
    pid,
    *,
    pid_id: str = "",
    name: str = "",
    subtitle: str = "",
    phase: str = "",
    unit: str = "",
    err_unit: str = "",
) -> dict:
    """Snapshot a PIDController's gains + last-tick components for the UI."""
    d = {
        "kp": pid.Kp, "ki": pid.Ki, "kd": pid.Kd,
        "p": pid.last_p, "i": pid.last_i, "d": pid.last_d,
        "out": pid.last_output, "error": pid.last_error,
        "integral": pid.integral,
        "out_min": pid.out_min, "out_max": pid.out_max,
    }
    if pid_id:
        d["id"] = pid_id
    if name:
        d["name"] = name
    if subtitle:
        d["subtitle"] = subtitle
    if phase:
        d["phase"] = phase
    d["unit"] = unit
    d["err_unit"] = err_unit
    return d


def _live_telemetry(sim, state) -> dict:
    """Build the live-only control / TERCOM / navigation block for a frame.

    Everything here is read from the running Simulation's sub-systems, so it is
    only available on the live stream (recorded CSV replays omit it and the UI
    falls back to a note).
    """
    out: dict = {}

    stage = state.missile_stage.name
    seq = getattr(sim, "sequencer", None)
    bg = getattr(seq, "boost_guidance", None) if seq is not None else None
    fc = getattr(sim, "flight_computer", None)
    ap = getattr(fc, "autopilot", None) if fc is not None else None
    term = getattr(fc, "terminal", None) if fc is not None else None
    ctrl = getattr(sim, "_last_control", None)

    control: dict = {}
    if ctrl is not None:
        control["throttle"] = float(ctrl.throttle)
        control["accel_turn"] = float(ctrl.accel_turn)
        control["accel_climb"] = float(ctrl.accel_climb)

    terminal_latched = bool(fc.terminal_latched) if fc is not None else False
    control["terminal"] = terminal_latched

    # Resolve the active controller phase so the UI always displays the
    # exact PIDs running in the current flight regime (BOOST / CRUISE / TERMINAL).
    if stage == "BOOST" or (stage == "IMPACT" and seq is not None and seq.is_boosting):
        phase = "BOOST"
    elif stage == "TERMINAL" or terminal_latched:
        phase = "TERMINAL"
    elif stage in ("CRUISE", "IMPACT"):
        phase = "CRUISE"
    else:
        phase = "PRE_LAUNCHED"

    pids: list[dict] = []
    if phase == "BOOST":
        guidance_law = "Boost Pitch-Over + Pure Pursuit"
        if bg is not None and getattr(bg, "pitch_pid", None) is not None:
            pitch_d = _pid_dict(
                bg.pitch_pid,
                pid_id="boost_pitch",
                name="Boost Pitch-Over PID",
                subtitle="FPA → AoA (TVC)",
                phase="BOOST",
                unit="rad",
                err_unit="rad",
            )
            control["boost_pitch_pid"] = pitch_d
            pids.append(pitch_d)
    elif phase == "CRUISE":
        guidance_law = "L1 Path Follower + AutoPilot"
        if ap is not None:
            control["target_alt"] = float(ap.last_target_alt)
            control["target_spd"] = float(ap.last_target_spd)
            control["vs_cmd"] = float(ap.last_vs_cmd)
            alt_d = _pid_dict(
                ap.vs_pid,
                pid_id="cruise_vs",
                name="Cruise Altitude PID",
                subtitle="Vertical-Speed Hold",
                phase="CRUISE",
                unit="m/s²",
                err_unit="m/s",
            )
            spd_d = _pid_dict(
                ap.spd_pid,
                pid_id="cruise_spd",
                name="Cruise Speed PID",
                subtitle="Throttle Hold",
                phase="CRUISE",
                unit="",
                err_unit="m/s",
            )
            control["alt_pid"] = alt_d
            control["spd_pid"] = spd_d
            pids.extend([alt_d, spd_d])
    elif phase == "TERMINAL":
        guidance_law = "Impact-Angle Optimal + PN"
        if term is not None:
            if getattr(term, "turn_pid", None) is not None:
                turn_d = _pid_dict(
                    term.turn_pid,
                    pid_id="term_turn",
                    name="Terminal Lateral PID",
                    subtitle="PN Heading Trim",
                    phase="TERMINAL",
                    unit="m/s²",
                    err_unit="rad",
                )
                control["turn_pid"] = turn_d
                pids.append(turn_d)
            if getattr(term, "climb_pid", None) is not None:
                climb_d = _pid_dict(
                    term.climb_pid,
                    pid_id="term_climb",
                    name="Terminal Vertical PID",
                    subtitle="Impact-Angle Trim",
                    phase="TERMINAL",
                    unit="m/s²",
                    err_unit="rad",
                )
                control["climb_pid"] = climb_d
                pids.append(climb_d)
            control["target_spd"] = float(
                term.profile.basic.cruise_speed_ms * term.specs.terminal_speed_factor
            )
        if ap is not None:
            spd_d = _pid_dict(
                ap.spd_pid,
                pid_id="term_spd",
                name="Terminal Speed PID",
                subtitle="Throttle Hold",
                phase="TERMINAL",
                unit="",
                err_unit="m/s",
            )
            control["spd_pid"] = spd_d
            pids.append(spd_d)
    else:
        guidance_law = "Pre-Launch Standby"

    control["phase"] = phase
    control["guidance_law"] = guidance_law
    control["pids"] = pids
    if control:
        out["ctrl"] = control

    nav = getattr(sim, "nav", None)
    if nav is not None:
        tercom = getattr(nav, "tercom", None)
        block = {
            "active": bool(state.tercom_active),
            "roughness_m": float(nav.last_tercom_roughness),
            "threshold_m": float(nav.tercom_roughness_threshold_m),
            "suitable": bool(nav.last_tercom_suitable),
            "fixes": int(nav.tercom_fix_count),
            "period_s": float(nav.tercom_period),
        }
        if tercom is not None:
            block["correlation"] = float(tercom.last_correlation)
            block["match"] = bool(tercom.last_match)
            block["search_size"] = int(tercom.last_search_size)
            block["lateral_acc_m"] = float(tercom.lateral_accuracy)
            if tercom.last_matched_latlon is not None:
                block["matched_lat"] = tercom.last_matched_latlon[0]
                block["matched_lon"] = tercom.last_matched_latlon[1]
        out["tercom"] = block
        out["nav"] = {
            "gps_period_s": float(nav.gps_period),
            "ins_period_s": float(nav.ins_period),
            "gps_fixes": int(nav.gps_fix_count),
        }

        ins = getattr(nav, "ins", None)
        if ins is not None:
            out["nav"]["ins_distance_m"] = float(ins.distance_traveled)

        kf = getattr(nav, "KF", None)
        if kf is not None:
            out["kalman"] = _kalman_dict(kf)

    dyn = getattr(sim, "dynamics", None)
    if dyn is not None:
        eng = getattr(dyn, "engine", None)
        prop: dict = {}
        try:
            prop["mass_kg"] = float(dyn.current_mass_kg)
        except Exception:  # noqa: BLE001
            pass
        if eng is not None:
            prop["fuel_kg"] = float(getattr(eng, "fuel_remaining_kg", 0.0))
            prop["fuel_capacity_kg"] = float(getattr(eng, "fuel_capacity_kg", 0.0))
        spd = math.hypot(state.vel_east, state.vel_north, state.vel_up)
        # Approximate ISA speed of sound at altitude
        temp_k = max(216.65, 288.15 - 0.0065 * max(0.0, float(state.true_alt)))
        a_sound = math.sqrt(1.4 * 287.05 * temp_k)
        prop["mach"] = float(spd / max(1.0, a_sound))
        if prop:
            out["prop"] = prop

    return out


def _kalman_dict(kf) -> dict:
    """Snapshot the Kalman filter's fused estimate and its 1-sigma uncertainty.

    The filter state is ENU position + velocity; the covariance diagonal gives
    the per-axis variance, whose sqrt is the 1-sigma uncertainty the UI shows.
    """
    import numpy as np

    x = np.asarray(kf.x, dtype=float).reshape(-1)
    sigma = np.sqrt(np.clip(np.diag(np.asarray(kf.P, dtype=float)), 0.0, None))
    return {
        "state": {
            "east_m": float(x[0]), "north_m": float(x[1]), "up_m": float(x[2]),
            "vel_east_ms": float(x[3]), "vel_north_ms": float(x[4]), "vel_up_ms": float(x[5]),
        },
        "sigma": {
            "pos_e_m": float(sigma[0]), "pos_n_m": float(sigma[1]), "pos_u_m": float(sigma[2]),
            "vel_e_ms": float(sigma[3]), "vel_n_ms": float(sigma[4]), "vel_u_ms": float(sigma[5]),
        },
        # Combined horizontal + 3-D position uncertainty (1-sigma).
        "pos_sigma_h_m": float(np.hypot(sigma[0], sigma[1])),
        "pos_sigma_3d_m": float(np.sqrt(sigma[0] ** 2 + sigma[1] ** 2 + sigma[2] ** 2)),
        "vel_sigma_3d_ms": float(np.sqrt(sigma[3] ** 2 + sigma[4] ** 2 + sigma[5] ** 2)),
        "process_noise_std": float(getattr(kf, "_process_noise_std", 0.0)),
    }


def _opt_float(value, default: float | None = None) -> float | None:
    """Parse a possibly-blank UI value into a float (or None for 'auto')."""
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return default
    return float(value)


def build_config(cfg: dict):
    """Translate a UI config dict into a SimulationConfig."""
    _, SimulationConfig = _import_simulation()

    # Operator-chosen flight ceiling, clamped to [1, MAX_FLIGHT_TIME_S]; default max.
    max_flight = _opt_float(cfg.get("max_flight_time_s"), MAX_FLIGHT_TIME_S)
    max_flight = max(1.0, min(float(max_flight), MAX_FLIGHT_TIME_S))

    return SimulationConfig(
        dem_name=cfg["dem_name"],
        start_gps=tuple(cfg["start_gps"]),
        target_gps=tuple(cfg["target_gps"]),
        heuristic_weight=_opt_float(cfg.get("heuristic_weight"), 1.1),
        impact_angle_deg=_opt_float(cfg.get("impact_angle_deg"), -30.0),
        detonation_radius_m=_opt_float(cfg.get("detonation_radius_m"), 25.0),
        wind_speed_ref_ms=_opt_float(cfg.get("wind_speed_ref_ms"), 8.0),
        wind_from_deg=_opt_float(cfg.get("wind_from_deg"), None),  # blank => auto
        max_flight_time_s=max_flight,
        realtime_factor=0.0,  # run as fast as possible; the emitter paces output
        missile_id=cfg.get("missile_id", ""),
    )


def iter_frames(
    profile_name: str,
    cfg: dict,
    emit_dt: float = 0.1,
    on_log: Callable[[str], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    control: LiveControl | None = None,
) -> Iterator[dict]:
    """Yield a telemetry frame roughly every `emit_dt` sim-seconds.

    Supports live pause/resume and dynamic speed adjustments via `control`.
    """
    precomputed = cfg.get("trajectory")
    engine_key = normalize_engine(cfg.get("engine", DEFAULT_ENGINE))
    downsample_k = int(_opt_float(cfg.get("downsample_k"), 4) or 4)

    # Check the selected native binary before allocating terrain arrays when
    # live planning will run. Precomputed trajectories skip re-planning.
    if not precomputed:
        require_pathfinder_backend(engine_key)

    from missile.config_store import get_profile
    from missile.profile import MissileProfile

    from . import planning
    from .frames import frame_from_state

    def log(msg: str) -> None:
        if on_log:
            on_log(msg)

    def stopped() -> bool:
        return bool((should_stop and should_stop()) or (control and control.is_stopped()))

    profile: MissileProfile | None = get_profile(profile_name)
    if profile is None:
        raise RuntimeError(f"Unknown missile profile: {profile_name!r}")

    Simulation, _ = _import_simulation()
    from simulation.result import FlightLogger

    config = build_config(cfg)
    sim = Simulation(profile, config)

    # Reuse the route the planning screen already computed, if the UI sent it —
    # re-running pathfinding here would just reproduce the same path and stall launch.
    if precomputed:
        import numpy as np

        sim.trajectory = np.asarray(precomputed, dtype=float)
        log(f"[plan] using route from planner: {len(sim.trajectory):,} waypoints")
    else:
        import numpy as np

        log(f"[plan] pathfinding over {config.dem_name} ({engine_key.upper()}) ...")
        plan = planning.run_plan(
            config.dem_name,
            config.start_gps,
            config.target_gps,
            heuristic_weight=config.heuristic_weight,
            engine=engine_key,
            downsample_k=downsample_k,
        )
        sim.trajectory = np.asarray(plan["trajectory"], dtype=float)
        log(f"[plan] trajectory ready: {len(sim.trajectory):,} waypoints")

    if stopped():
        log("[abort] stopped by operator")
        return

    dem = sim.pathfinding.dem_loader
    # Ensure launch altitude sits cleanly on the launch rail above exact DEM ground
    # so rounding or steep slopes never trigger an immediate t=0.002s CFIT.
    start_lat, start_lon, start_alt = config.start_gps
    pad_ground = dem.get_elevation(start_lat, start_lon)
    if pad_ground is not None and start_alt <= float(pad_ground) + 1.0:
        clamped_alt = float(pad_ground) + 2.0
        log(f"[launch] pad alt adjusted {start_alt:.1f} m → {clamped_alt:.1f} m (ground {pad_ground:.1f} m)")
        start_gps_eff = (start_lat, start_lon, clamped_alt)
    else:
        start_gps_eff = config.start_gps

    sim.state = sim._build_initial_state(start_gps_eff)
    sim._pre_ignition_setup()
    sim._ignite()
    log("[launch] boost ignition")

    # Record the same per-flight CSV that Simulation.run() writes (data/logs/*.csv),
    # sampled at 10 Hz, so a live mission also leaves a replayable flight log behind.
    sim.logger = FlightLogger(interval_s=0.1, missile_id=config.missile_id).open()

    next_emit = 0.0
    csv_path = None

    initial_vf = _opt_float(cfg.get("view_factor"), 1.0) or 1.0
    if control is None:
        control = LiveControl(initial_vf)
    else:
        control.set_speed(initial_vf)

    wall_anchor = time.perf_counter()
    sim_anchor = 0.0
    _, last_speed, last_gen = control.snapshot()

    def pace_to(sim_t: float) -> bool:
        """Throttle emission to live view speed; honors pause/resume/speed changes.
        Returns False if aborted while paused/waiting."""
        nonlocal wall_anchor, sim_anchor, last_speed, last_gen
        while True:
            if stopped():
                return False
            paused, speed, gen = control.snapshot()
            if gen != last_gen:
                wall_anchor = time.perf_counter()
                sim_anchor = sim_t
                last_speed = speed
                last_gen = gen
            if paused:
                time.sleep(0.03)
                wall_anchor = time.perf_counter()
                sim_anchor = sim_t
                continue
            if speed <= 0:
                return True
            target_wall = wall_anchor + (sim_t - sim_anchor) / speed
            delay = target_wall - time.perf_counter()
            if delay <= 0.001:
                return True
            time.sleep(min(delay, 0.04))

    def build_frame() -> dict:
        ground = dem.get_elevation(sim.state.true_lat, sim.state.true_lon)
        to_target = sim.target.direct_ground_distance(sim.state)
        frame = frame_from_state(sim.state, sim.sim_time, ground, to_target)
        frame.update(_live_telemetry(sim, sim.state))
        return frame

    try:
        while sim._alive():
            if stopped():
                log("[abort] stopped by operator")
                sim._log_flight(force=True)
                return
            if control.is_paused():
                if not pace_to(sim.sim_time):
                    log("[abort] stopped by operator")
                    sim._log_flight(force=True)
                    return
                continue
            sim.step()
            sim._log_flight()  # rate-limited internally to interval_s
            if sim.sim_time + 1e-9 >= next_emit:
                if not pace_to(sim.sim_time):
                    log("[abort] stopped by operator")
                    sim._log_flight(force=True)
                    return
                yield {"type": "frame", "frame": build_frame()}
                next_emit += emit_dt

        # Always emit + log the final (impact) tick, ignoring the sample interval.
        sim._log_flight(force=True)
        yield {"type": "frame", "frame": build_frame()}
    finally:
        csv_path = sim.logger.close()

    if csv_path is not None:
        log(f"[log] flight log saved: {csv_path.name} ({sim.logger.rows_written:,} rows)")

    result = sim._finalise_result()
    log(f"[done] {result.summary()}")
    yield {"type": "result", "result": result.to_dict(),
           "flightlog": (csv_path.name if csv_path is not None else None),
           "trajectory": [[float(p[0]), float(p[1]), float(p[2])] for p in sim.trajectory]}
