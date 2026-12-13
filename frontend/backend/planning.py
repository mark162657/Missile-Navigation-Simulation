"""Mission planning: run either the Rust (CFA* / A*) or legacy C++ (A*)
pathfinder followed by trajectory generation.

Returns the planned trajectory as geographic points the UI can draw on the map
and feed to the 3D viewer, plus a structured log for the planning console.
Heavy native/NumPy work runs in a worker thread (see app.py) so it never blocks
the FastAPI event loop.
"""
from __future__ import annotations

import inspect
import math
import threading
import time


def _route_stats(points: list[list[float]], start_gps, target_gps) -> dict:
    """Compute horizontal route length, direct distance, and elevation range."""
    route_len = 0.0
    min_z = float("inf")
    max_z = float("-inf")
    for i, p in enumerate(points):
        z = p[2]
        if z < min_z:
            min_z = z
        if z > max_z:
            max_z = z
        if i > 0:
            prev = points[i - 1]
            m_lat = 111_320.0
            m_lon = 111_320.0 * math.cos(math.radians(prev[0]))
            route_len += math.hypot((p[0] - prev[0]) * m_lat, (p[1] - prev[1]) * m_lon)
    m_lat = 111_320.0
    m_lon = 111_320.0 * math.cos(math.radians(0.5 * (float(start_gps[0]) + float(target_gps[0]))))
    direct = math.hypot(
        (float(target_gps[0]) - float(start_gps[0])) * m_lat,
        (float(target_gps[1]) - float(start_gps[1])) * m_lon,
    )
    return {
        "route_length_m": round(route_len, 1),
        "direct_distance_m": round(direct, 1),
        "min_elev_m": round(min_z, 1) if min_z != float("inf") else 0.0,
        "max_elev_m": round(max_z, 1) if max_z != float("-inf") else 0.0,
    }

from . import bootstrap  # noqa: F401 - side effect: puts src/ on sys.path
from .native_backend import DEFAULT_ENGINE, require_pathfinder_backend

# Single-slot cache for the active Pathfinding instance so repeated plans on
# the same DEM reuse lookup tables and DEMLoader's memoised coarse grids without
# retaining multiple large DEMs in RAM.
_PF_LOCK = threading.Lock()
_PF_CACHE_KEY: tuple[str, str] | None = None
_PF_CACHE_OBJ = None


def _get_pathfinding(engine_key: str, dem_name: str, cls):
    """Return a cached Pathfinding instance for (engine_key, dem_name)."""
    global _PF_CACHE_KEY, _PF_CACHE_OBJ
    key = (engine_key, dem_name)
    with _PF_LOCK:
        if _PF_CACHE_KEY == key and _PF_CACHE_OBJ is not None:
            return _PF_CACHE_OBJ, True
        obj = cls(dem_name)
        _PF_CACHE_KEY = key
        _PF_CACHE_OBJ = obj
        return obj, False


def _call_rust_find_path(
    pf,
    start_rc: tuple[int, int],
    target_rc: tuple[int, int],
    *,
    downsample_k: int,
    heuristic_weight: float,
) -> tuple[list | None, bool]:
    """Invoke Rust `Pathfinding.find_path`, forwarding CFA* params if accepted.

    Returns ``(pixel_path, cfa_used)`` where ``cfa_used`` is True when
    ``downsample_k >= 2`` and the backend accepts ``downsample_k`` or ``k``.
    """
    sig = inspect.signature(pf.find_path)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    kwargs: dict = {}
    supports_k = False
    if "downsample_k" in params or accepts_var_kw:
        kwargs["downsample_k"] = downsample_k
        supports_k = True
    elif "k" in params:
        kwargs["k"] = downsample_k
        supports_k = True

    if "heuristic_weight" in params or accepts_var_kw:
        kwargs["heuristic_weight"] = float(heuristic_weight)

    cfa_used = supports_k and downsample_k >= 2
    return pf.find_path(start_rc, target_rc, **kwargs), cfa_used


def _build_trajectory_generator(gen_cls, pf):
    """Instantiate TrajectoryGenerator whether it expects (engine, dem) or (dem,)."""
    sig = inspect.signature(gen_cls.__init__)
    positional = [
        p for p in list(sig.parameters.values())[1:]  # skip self
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) == 1:
        return gen_cls(pf.dem_loader)

    return gen_cls(getattr(pf, "engine", None), pf.dem_loader)


def run_plan(
    dem_name: str,
    start_gps,
    target_gps,
    heuristic_weight: float = 1.1,
    engine: str = DEFAULT_ENGINE,
    downsample_k: int = 4,
) -> dict:
    """Plan start -> target over a DEM using the selected engine ('rust' or 'cpp')."""
    engine_key = require_pathfinder_backend(engine)

    if engine_key == "rust":
        k = int(downsample_k)
        if k < 1:
            raise ValueError("CFA* downsample factor k must be at least 1.")
        return _run_rust_plan(dem_name, start_gps, target_gps, heuristic_weight, k)

    return _run_cpp_plan(dem_name, start_gps, target_gps, heuristic_weight)


def _run_rust_plan(
    dem_name: str,
    start_gps,
    target_gps,
    heuristic_weight: float,
    downsample_k: int,
) -> dict:
    from missile.pathfinding.pathfinding_backend import Pathfinding
    from missile.pathfinding.trajectory import TrajectoryGenerator

    log: list[str] = []
    t0 = time.time()

    pf, cached = _get_pathfinding("rust", dem_name, Pathfinding)
    log.append(f"[dem] {dem_name} {'cached' if cached else 'loaded'} ({pf.rows:,}×{pf.cols:,} px)")

    start_rc = tuple(int(v) for v in pf.dem_loader.lat_lon_to_pixel(start_gps[0], start_gps[1]))
    target_rc = tuple(int(v) for v in pf.dem_loader.lat_lon_to_pixel(target_gps[0], target_gps[1]))

    t_search = time.time()
    pixel_path, cfa_used = _call_rust_find_path(
        pf,
        start_rc,
        target_rc,
        downsample_k=downsample_k,
        heuristic_weight=heuristic_weight,
    )
    search_s = time.time() - t_search

    tag = "[cfa*]" if cfa_used else "[rust]"
    algo = "CFA*" if cfa_used else "A*"
    if cfa_used:
        coarse_r = -(-pf.rows // downsample_k)
        coarse_c = -(-pf.cols // downsample_k)
        log.append(
            f"{tag} Rust CFA* · k={downsample_k} (coarse {coarse_r:,}×{coarse_c:,}) "
            f"· w={heuristic_weight:.1f}"
        )
    elif downsample_k == 1:
        log.append(f"{tag} Rust A* · k=1 (full resolution) · w={heuristic_weight:.1f}")
    else:
        log.append(
            f"{tag} Rust A* · w={heuristic_weight:.1f} "
            f"(CFA* k={downsample_k} not enabled — running full-res A*)"
        )
    log.append(f"{tag} launch px {start_rc} → target px {target_rc}")

    if not pixel_path:
        raise RuntimeError(f"Rust {algo} pathfinding failed: no route start -> target.")
    log.append(f"{tag} path found: {len(pixel_path):,} cells in {search_s:.2f}s")

    t_traj = time.time()
    gen = _build_trajectory_generator(TrajectoryGenerator, pf)
    traj = gen.get_trajectory(pixel_path)  # (N, 3) [lat, lon, ground_elev]
    if traj is None or len(traj) == 0:
        raise RuntimeError("Trajectory generation returned no waypoints.")
    log.append(f"[traj] generated {len(traj):,} waypoints in {time.time() - t_traj:.2f}s")
    log.append(f"[done] Rust {algo} total {time.time() - t0:.2f}s")

    points = [[float(p[0]), float(p[1]), float(p[2])] for p in traj]
    stats = _route_stats(points, start_gps, target_gps)
    return {
        "dem": dem_name,
        "engine": "rust",
        "algorithm": algo,
        "cfa_active": cfa_used,
        "start_gps": list(map(float, start_gps)),
        "target_gps": list(map(float, target_gps)),
        "heuristic_weight": heuristic_weight,
        "downsample_k": downsample_k if cfa_used else (1 if downsample_k == 1 else None),
        "pixel_cells": len(pixel_path),
        "waypoints": len(points),
        "trajectory": points,
        "log": log,
        "elapsed_s": round(time.time() - t0, 3),
        **stats,
    }


def _run_cpp_plan(
    dem_name: str,
    start_gps,
    target_gps,
    heuristic_weight: float,
) -> dict:
    from missile.planning.pathfinding_backend import Pathfinding
    from missile.planning.trajectory import TrajectoryGenerator

    log: list[str] = []
    t0 = time.time()

    pf, cached = _get_pathfinding("cpp", dem_name, Pathfinding)
    if pf.engine is None:  # Defensive: direct binary import above should catch this.
        raise RuntimeError("C++ pathfinding engine failed to initialise.")
    log.append(f"[dem] {dem_name} {'cached' if cached else 'loaded'} ({pf.rows:,}×{pf.cols:,} px)")

    start_rc = tuple(int(v) for v in pf.dem_loader.lat_lon_to_pixel(start_gps[0], start_gps[1]))
    target_rc = tuple(int(v) for v in pf.dem_loader.lat_lon_to_pixel(target_gps[0], target_gps[1]))
    log.append(f"[a*] C++ A* · w={heuristic_weight:.1f}")
    log.append(f"[a*] launch px {start_rc} → target px {target_rc}")

    t_search = time.time()
    pixel_path = pf.find_path(start_rc, target_rc, heuristic_weight=heuristic_weight)
    if not pixel_path:
        raise RuntimeError("C++ A* pathfinding failed: no route start -> target.")
    log.append(f"[a*] path found: {len(pixel_path):,} cells in {time.time() - t_search:.2f}s")

    t_traj = time.time()
    gen = TrajectoryGenerator(pf.engine, pf.dem_loader)
    traj = gen.get_trajectory(pixel_path)  # (N, 3) [lat, lon, ground_elev]
    if traj is None or len(traj) == 0:
        raise RuntimeError("Trajectory generation returned no waypoints.")
    log.append(f"[traj] generated {len(traj):,} waypoints in {time.time() - t_traj:.2f}s")
    log.append(f"[done] C++ A* total {time.time() - t0:.2f}s")

    points = [[float(p[0]), float(p[1]), float(p[2])] for p in traj]
    stats = _route_stats(points, start_gps, target_gps)
    return {
        "dem": dem_name,
        "engine": "cpp",
        "algorithm": "A*",
        "cfa_active": False,
        "start_gps": list(map(float, start_gps)),
        "target_gps": list(map(float, target_gps)),
        "heuristic_weight": heuristic_weight,
        "downsample_k": None,
        "pixel_cells": len(pixel_path),
        "waypoints": len(points),
        "trajectory": points,
        "log": log,
        "elapsed_s": round(time.time() - t0, 3),
        **stats,
    }
