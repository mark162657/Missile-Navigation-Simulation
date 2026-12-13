# Missile GNC Studio (Native Rust / wgpu Frontend + Python Simulation Bridge)

A cross-platform (**macOS & Windows**) native desktop workstation for mission planning, live 3D/2D flight control, and post-flight debrief — built with **Pure Rust (`egui` / `eframe` + `wgpu` on Metal / DX12 / Vulkan)** paired with a lightweight local Python simulation bridge (`FastAPI` + `uvicorn`). Zero Electron, zero Node.js.

## Architecture

```text
frontend/
├── run.py                  Unified launcher (native Rust app by default, --backend-only, --web)
├── requirements.txt        Python runtime dependencies for the simulation bridge
├── backend/                Lightweight local FastAPI/WebSocket simulation & pathfinding bridge
│   ├── app.py              REST API + bidirectional /ws/live (pause, resume, live speed, abort)
│   ├── dem_service.py      GeoTIFF metadata & .f32.npy memmap cache builder
│   ├── planning.py         Rust CFA* and C++ A* route planner adapter
│   ├── live_runner.py      500 Hz simulation runner with live pause/speed & propulsion telemetry
│   └── catalog.py          Cached mission summaries & profile persistence
└── app/                    Native Pure Rust desktop application (egui + wgpu)
    ├── Cargo.toml
    └── src/
        ├── dem_mmap.rs     Zero-copy memmap2 reader for .f32.npy DEMs + ocean/Caspian water mask
        ├── tile_cache.rs   Async XYZ basemap tile cache (disk + RAM) & 3D satellite mosaic stitcher
        ├── log_store.rs    Parallel (rayon) native scanner/loader for data/logs/*.csv & data/results/*.json
        ├── viewer3d/       Reversed-Z 4× MSAA wgpu 3D engine (satellite-draped terrain, animated ocean
        │                   Fresnel water, atmospheric sky, PBR Tomahawk, booster separation, ribbons)
        ├── widgets/        GPU 2D tactical map, vector PFD, synchronized egui_plot charts
        └── screens/        Planning, Mission Control, and Final Report workspaces
```

## Quick Start (macOS & Windows)

### 1. Prerequisites
- **Rust toolchain** (`rustup`, Edition 2024 / Cargo 1.85+)
- **Python 3.10+** with `pip install -r frontend/requirements.txt` and compiled native pathfinder(s) (see root [README.md](../README.md))

### 2. Build & Launch

From the project root:

```bash
# Build release binary once (macOS Metal / Windows DX12-Vulkan)
cargo build --release --manifest-path frontend/app/Cargo.toml

# Launch the native app (automatically starts and manages the local Python simulation bridge)
python3 frontend/run.py
```

On Windows PowerShell:

```powershell
cargo build --release --manifest-path frontend\app\Cargo.toml
python frontend\run.py
```

You can also run the Rust app directly:

```bash
cargo run --release --manifest-path frontend/app/Cargo.toml
```

### Additional Launch Modes
- `python3 frontend/run.py --backend-only` — run only the FastAPI simulation bridge (`http://127.0.0.1:8000`)
- `python3 frontend/run.py --web` — serve the legacy browser UI on `http://127.0.0.1:8000`

## Key Capabilities

- **High-Craft 3D Viewer (`wgpu` Reversed-Z + 4× MSAA):**
  - High-resolution focused corridor DEM terrain read directly from `.f32.npy` via `memmap2`.
  - Real Esri **Satellite imagery draped onto 3D terrain** with exact Web Mercator UVs + **animated Fresnel ocean/sea water** (accurately detects sea-level ocean and sub-sea-level basins such as the Caspian Sea — never renders ocean as grass).
  - Switchable terrain styles (`Satellite`, `Hybrid`, `Topo Relief` offline, `Tactical` dark contours), lighting presets (`Daylight`, `Golden Hour`, `Overcast`, `Dusk`), live vertical exaggeration (`1.0×–3.0×`), and 5 cameras (`Chase`, `Orbit`, `Seeker` with HUD reticle, `Overview`, `Free` WASD).
- **Unified GPU 2D Tactical Map:**
  - Blendable Satellite / Topographic / OpenTopo / Dark basemaps + adjustable full-resolution local DEM hillshade & contours overlay (works 100% offline in DEM mode).
  - Draggable Launch/Target pins, instant cursor MSL elevation, metric scale bar, target blast-radius ring, EKF estimated vs. true track, and TERCOM fix markers.
- **Planning, Mission Control & Final Report:**
  - Planning includes interactive **Route Elevation Profile** (hover-synced to 2D & 3D), **3D Preview** before launch, and full Rust CFA\* / C++ A\* controls + profile editor.
  - Mission Control supports **live Pause / Resume** and **dynamic mid-flight speed changes (`0.5×–20×`)**, vector PFD, live Kalman/TERCOM/PID/Propulsion monitor, and 2×2 deviation plots.
  - Final Report indexes all flight logs in parallel (`rayon`), supports **side-by-side 2-flight comparison**, synchronized click-to-scrub debrief charts, and native JSON report export.
