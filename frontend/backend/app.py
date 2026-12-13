"""FastAPI application for the missile-guidance web control terminal.

Serves the single-page UI (frontend/web) and a small JSON/WebSocket API that
bridges the browser to the simulation stack:

    GET  /api/dems                     list DEM tiles + bounds
    GET  /api/dems/{name}/grid         downsampled elevation grid
    GET  /api/dems/{name}/elevation    point elevation lookup
    GET  /api/engines                  pathfinding engines + availability
    GET  /api/profiles                 missile profiles
    GET  /api/missions                 recorded flights (summaries)
    GET  /api/missions/{id}            full telemetry time series + verdict
    GET  /api/results                  saved mission-result verdicts
    POST /api/plan                     run Rust CFA* or C++ A* + trajectory
    WS   /ws/live                      drive the live simulation, stream frames
"""
from __future__ import annotations

import asyncio
import queue
import threading
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import catalog, dem_service, native_backend
from .bootstrap import PROJECT_ROOT

WEB_DIR = PROJECT_ROOT / "frontend" / "web"

app = FastAPI(title="Missile Guidance — Web Control Terminal", version="1.0.0")


# --------------------------------------------------------------------------- #
# DEM / terrain
# --------------------------------------------------------------------------- #
@app.get("/api/dems")
async def get_dems() -> list[dict]:
    return await asyncio.to_thread(dem_service.list_dems)


@app.get("/api/dems/{name}/grid")
async def get_dem_grid(name: str, max_size: int = 180):
    try:
        return await asyncio.to_thread(
            dem_service.elevation_grid, name, max(32, min(max_size, 512))
        )
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/api/dems/{name}/ensure_cache")
async def post_dem_ensure_cache(name: str):
    try:
        return await asyncio.to_thread(dem_service.ensure_cache, name)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, str(exc)) from exc


@app.get("/api/dems/{name}/elevation")
async def get_dem_elevation(name: str, lat: float, lon: float):
    try:
        elev = await asyncio.to_thread(dem_service.elevation_at, name, lat, lon)
        return {"lat": lat, "lon": lon, "elevation_m": elev}
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc


# --------------------------------------------------------------------------- #
# Catalog: profiles, recorded flights, results
# --------------------------------------------------------------------------- #
@app.get("/api/profiles")
def get_profiles() -> list[dict]:
    return catalog.list_profiles()


class ProfileRequest(BaseModel):
    name: str
    basic: dict
    detailed: dict | None = None
    warhead: dict | None = None


@app.post("/api/profiles")
def post_profile(req: ProfileRequest):
    """Create / overwrite a missile profile (data/missiles/<slug>.json)."""
    from . import bootstrap  # noqa: F401 - ensure src on path

    try:
        from missile.config_store import save_configuration

        config = {"name": req.name, "basic": req.basic, "detailed": req.detailed or {}}
        path = save_configuration(config)
        # config_store validates basic+detailed; preserve a warhead block if supplied.
        if req.warhead:
            import json
            saved = json.loads(path.read_text())
            saved["warhead"] = req.warhead
            path.write_text(json.dumps(saved, indent=2))
        return catalog.list_profiles()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/missions")
async def get_missions() -> list[dict]:
    return await asyncio.to_thread(catalog.list_missions)


@app.get("/api/missions/{mission_id}")
async def get_mission(mission_id: str):
    data = await asyncio.to_thread(catalog.load_flightlog, mission_id)
    if data is None:
        raise HTTPException(404, f"No recorded flight: {mission_id}")
    return data


@app.delete("/api/missions/{mission_id}")
async def delete_mission(mission_id: str):
    ok = await asyncio.to_thread(catalog.delete_mission, mission_id)
    if not ok:
        raise HTTPException(404, f"No recorded flight: {mission_id}")
    return {"deleted": mission_id}


@app.get("/api/results")
async def get_results() -> list[dict]:
    return await asyncio.to_thread(catalog.list_results)


# --------------------------------------------------------------------------- #
# Planning
# --------------------------------------------------------------------------- #
@app.get("/api/engines")
def get_engines() -> dict:
    return native_backend.engine_status()


class PlanRequest(BaseModel):
    dem_name: str
    start_gps: list[float]
    target_gps: list[float]
    engine: Literal["rust", "cpp"] = "rust"
    heuristic_weight: float = 1.1
    downsample_k: int = Field(default=4, ge=1, le=256)


@app.post("/api/plan")
async def post_plan(req: PlanRequest):
    from . import planning

    try:
        # Heavy native/numpy work: keep it off the event loop.
        return await asyncio.to_thread(
            planning.run_plan,
            req.dem_name,
            req.start_gps,
            req.target_gps,
            req.heuristic_weight,
            req.engine,
            req.downsample_k,
        )
    except Exception as exc:  # noqa: BLE001 - report cleanly to the UI
        raise HTTPException(400, str(exc)) from exc


# --------------------------------------------------------------------------- #
# Live simulation stream
# --------------------------------------------------------------------------- #
@app.websocket("/ws/live")
async def ws_live(ws: WebSocket):
    import json

    await ws.accept()
    try:
        spec = await ws.receive_json()
    except (WebSocketDisconnect, ValueError):
        await _safe_close(ws)
        return

    from .live_runner import LiveControl

    profile_name = spec.get("profile")
    config = spec.get("config") or {}
    initial_speed = float(config.get("view_factor") or 1.0)
    ctrl = LiveControl(initial_speed)
    q: "queue.Queue[dict | None]" = queue.Queue(maxsize=256)

    def safe_put(item: dict | None) -> None:
        """Backpressure-safe enqueue from the simulation worker thread."""
        while not ctrl.is_stopped() or item is None:
            try:
                q.put(item, timeout=0.1)
                return
            except queue.Full:
                if item is None:
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        pass
                continue

    def worker() -> None:
        from . import live_runner

        def emit_log(msg: str) -> None:
            safe_put({"type": "log", "line": msg})

        try:
            for item in live_runner.iter_frames(
                profile_name, config, on_log=emit_log, control=ctrl
            ):
                safe_put(item)
        except Exception as exc:  # noqa: BLE001
            safe_put({"type": "error", "message": str(exc)})
        finally:
            safe_put(None)

    thread = threading.Thread(target=worker, name="sim-worker", daemon=True)
    thread.start()

    async def watch_client() -> None:
        """Handle bidirectional commands: pause, resume, speed, stop."""
        try:
            while True:
                raw = await ws.receive_text()
                text = raw.strip()
                if not text:
                    continue
                if text.lower() == "stop":
                    ctrl.request_stop()
                    return
                try:
                    cmd = json.loads(text)
                except ValueError:
                    ctrl.request_stop()
                    return
                action = str(cmd.get("cmd") or "").lower()
                if action == "stop":
                    ctrl.request_stop()
                    return
                elif action == "pause":
                    ctrl.set_paused(True)
                    safe_put({"type": "state", "paused": True})
                elif action == "resume":
                    ctrl.set_paused(False)
                    safe_put({"type": "state", "paused": False})
                elif action == "speed":
                    factor = float(cmd.get("factor", 1.0))
                    applied = ctrl.set_speed(factor)
                    safe_put({"type": "state", "speed": applied})
        except Exception:  # noqa: BLE001
            ctrl.request_stop()

    watcher = asyncio.create_task(watch_client())
    try:
        while True:
            item = await asyncio.to_thread(q.get)
            if item is None:
                break
            try:
                await ws.send_json(item)
            except Exception:  # noqa: BLE001 - client vanished mid-stream
                ctrl.request_stop()
                break
    finally:
        ctrl.request_stop()
        watcher.cancel()
        await _safe_close(ws)


async def _safe_close(ws: WebSocket) -> None:
    """Close a WebSocket without raising if it's already gone.

    Guards against double-close / post-close-send ASGI errors and a websockets
    version quirk that throws AttributeError from inside close().
    """
    try:
        await ws.close()
    except Exception:  # noqa: BLE001
        pass


# --------------------------------------------------------------------------- #
# Static UI (mounted last so /api and /ws win)
# --------------------------------------------------------------------------- #
@app.get("/healthz")
def healthz() -> JSONResponse:
    return JSONResponse({"ok": True})


class _NoCacheStaticFiles(StaticFiles):
    """Static files with revalidation forced.

    Without Cache-Control, browsers heuristically cache ES modules and keep
    serving stale JS after an edit; no-cache makes them revalidate (ETag) on
    every load while still allowing 304s.
    """

    def file_response(self, *args, **kwargs):
        resp = super().file_response(*args, **kwargs)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


if WEB_DIR.exists():
    app.mount("/", _NoCacheStaticFiles(directory=str(WEB_DIR), html=True), name="web")
