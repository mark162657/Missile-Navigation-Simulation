# Missile Guidance

A Python and Rust simulation and mission-planning suite that models cruise-missile guidance, navigation, and control (GNC) over Digital Elevation Model (DEM) terrain. It combines native **Rust Coarse-to-Fine A\* (CFA\*)** and **C++ A\*** terrain-aware route planning with a 500 Hz 3-DoF flight simulation, noisy sensor models, multi-sensor Kalman navigation, nonlinear L1 path following, PID altitude/speed autopilot control, flight telemetry, and native GPU workstations (**Rust `egui`/`wgpu`** for macOS/Windows, experimental **macOS SwiftUI + Metal**, plus a legacy browser UI).

> **Status: active development.** This is an algorithm, GNC, and pathfinding experimentation project—not production or hardware-fidelity software.
>
> **Current milestone:** Both **Rust CFA\*** (default, recommended for large continental DEMs) and **C++ A\*** are operational, and the native **Missile GNC Studio** desktop frontend (`egui` + `wgpu`) is live alongside an experimental standalone macOS SwiftUI/Metal frontend.

---

## Highlights

- **Memory-mapped GeoTIFF terrain** — streams large GeoTIFF DEMs into a read-only `float32` `.npy` disk cache (`data/dem/cache/*.f32.npy`) on first use for instant memory-mapped startup, elevation/patch queries, coarse block-map downsampling (`min`/`mean`/`max`), and WGS84 / pixel / local ENU coordinate transforms.
- **Dual native pathfinding engines**:
  - **Rust · CFA\* (`pathfinder`, default)** — operational Coarse-to-Fine A\* crate (`PyO3` + `maturin`) that searches a $k\times$ downsampled coarse grid first and refines within the masked corridor at full resolution, scaling cleanly to 500M–1.5B+ pixel merged DEMs (`k = 1` runs full-resolution Rust A\*).
  - **C++ · A\* (`missile_backend`)** — complete weighted 8-connected A\* terrain planner (`pybind11` + CMake) retained for comparison and fallback.
- **3-DoF point-mass flight physics** — 500 Hz RK4 integration, solid-rocket boost phase, air-breathing cruise propulsion, flight stage sequencer, ISA atmosphere, aerodynamic g-envelope with first-order maneuver lag, mean wind shear, and Dryden turbulence gusts.
- **Sensors & navigation fusion** — simulated IMU, GPS receiver, barometric altimeter, and radar altimeter feeding strapdown INS, TERCOM terrain-contour correlation, and Kalman filter state estimation.
- **Multi-phase guidance & control** — boost climb guidance, nonlinear L1 lateral-acceleration path follower (`PathFollower`), terminal dive guidance with configurable impact angle, and cascaded PID autopilot for vertical speed/altitude and throttle.
- **Native Workstations & CLI runner**:
  - **Missile GNC Studio — Rust (`frontend/app/`)**: Cross-platform (`egui` + `wgpu` Reversed-Z 4× MSAA) native desktop app with satellite-draped 3D terrain, animated Fresnel water, GPU 2D tactical map, vector PFD, live pause/speed controls (`0.5×–20×`), and 2-flight comparison debrief.
  - **Missile GNC Studio — macOS (`frontend_macos/`)**: Standalone experimental macOS 26 SwiftUI (Liquid Glass) + Metal + Apple MapKit app communicating over a zero-port NDJSON bridge.
  - **Legacy Web UI (`frontend/web/`) & CLI (`src/terrain/main.py`)**: Browser terminal via `--web` and interactive terminal runner.

---

## Pathfinding Engines & Current State

Both native pathfinding backends are bridged to Python and exposed in the Mission Planning UI (`GET /api/engines`, `POST /api/plan`):

| Engine | Location | Build Tooling | Status | Details |
|---|---|---|---|---|
| **Rust · CFA\*** | `src/missile/pathfinding/` (`pathfinder_backend/`) | Cargo + `PyO3` + `maturin` | **Working (Default)** | Coarse-to-Fine A\* (`rs_cfa_pathfinder`) and full-res A\* (`rs_pathfinder`) with quadratic climb/descent slope costs, `max_grade` cutoff, discrete 45°/90°/135° turn penalties, and corridor-masked fine refinement. |
| **C++ · A\*** | `src/missile/planning/` (`cpp/pathfinder.cpp`) | CMake + `pybind11` | **Working (Legacy / Comparison)** | Full-resolution weighted A\* over fine DEM pixels with terrain grade constraints, turn penalties, and nodata rejection. |

### Active Engineering Focus (In Progress)
- **Route smoothing & corridor refinement**: Adding post-search grade-checked string-pulling / spline smoothing in `TrajectoryGenerator` (and optional coarse-corridor dilation in `cfa.rs` / any-angle `hybrid_cfa.rs`) to eliminate 8-connected grid stair-stepping.
- **Adaptive L1 path following**: Tuning speed-scaled lookahead distance (`L1`), actual-chord-distance scaling, and off-track intercept-angle clamping in `src/missile/guidance/path_follower.py` to prevent overshoot and oscillation after sharp turns.

---

## Supported Platforms & Prerequisites

- **macOS** (Apple Silicon or Intel)
- **Windows 10 / 11** (64-bit)
- **Linux** (64-bit, with standard GCC/Clang and Python dev headers)

Compiled Python extension modules (`.so` on macOS/Linux, `.pyd` on Windows) are specific to both your OS/architecture and Python minor version (e.g., CPython 3.13 vs. 3.14). Always build native modules using the **exact Python interpreter** that launches the simulator.

### Required software
- **Python 3.10+** (64-bit)
- **Rust toolchain supporting Edition 2024** (`rustup`, Rust 1.85+) and **`maturin`** (`pip install maturin`) — required for the default **Rust CFA\*** engine and the native **Rust `egui`/`wgpu`** desktop app.
- **Data files**: at least one GeoTIFF DEM in `data/dem/` and one missile profile JSON in `data/missiles/` (e.g., `tomahawk_block_v.json`).
- **Optional (for legacy C++ A\* backend)**: CMake 3.15+ and a C++14-compatible compiler (`xcode-select --install` + `brew install cmake` on macOS; Visual Studio Build Tools on Windows; `cmake` + `g++`/`clang++` + `python3-dev` on Linux).
- **Optional (for experimental macOS SwiftUI/Metal app)**: macOS 26 SDK / Xcode toolchain (`swift`).

---

## Python Dependencies

Installing `frontend/requirements.txt` provides the direct Python runtime dependencies (Node.js and npm are **not** required):

| Package | Purpose |
|---|---|
| `fastapi` | Local REST API and live simulation WebSocket bridge |
| `pydantic` | Request/configuration validation |
| `uvicorn[standard]` | ASGI server and WebSocket transport |
| `numpy` | Physics, Kalman filter, coordinate arrays, and DEM memmaps |
| `rasterio` | GeoTIFF DEM reading, CRS metadata, and affine transforms |
| `scipy` | Scientific / interpolation utilities |
| `matplotlib` | Terrain colourmap, hillshade, and visualizer utilities |
| `pybind11` | Optional C++ A\* Python bindings and CMake integration |

Optional developer packages:

| Package | When needed |
|---|---|
| `maturin` | Building the Rust `pathfinder` (CFA\*) PyO3 extension |
| `fastplotlib` | GPU DEM visualizer in `tests/fastplotlib_dem_viewer.py` |
| `pytest` | Running unit/integration tests |

---

## Setup & Build Instructions

Run all commands from the **project root**.

### macOS / Linux

#### 1. Create virtual environment and install dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r frontend/requirements.txt maturin
```

#### 2. Build the Rust CFA\* pathfinder (default engine)
```bash
maturin develop --release --manifest-path src/missile/pathfinding/pathfinder_backend/Cargo.toml
```

Verify the Rust module imports cleanly:
```bash
python -c "import pathfinder; print('Rust CFA* ready:', hasattr(pathfinder, 'rs_cfa_pathfinder'))"
```

#### 3. Build the native Rust desktop app (`frontend/app/`)
```bash
cargo build --release --manifest-path frontend/app/Cargo.toml
```

#### 4. (Optional) Build the legacy C++ A\* pathfinder
```bash
python_exe="$(python -c 'import sys; print(sys.executable)')"
cmake -S src/missile/planning/cpp -B src/missile/planning/cpp/build -DPython3_EXECUTABLE="$python_exe"
cmake --build src/missile/planning/cpp/build --config Release
python -c "import sys; sys.path.insert(0, 'src'); from missile.planning import missile_backend; print('C++ A* ready')"
```

---

### Windows (PowerShell)

#### 1. Create virtual environment and install dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r frontend\requirements.txt maturin
```
*(If PowerShell script execution is restricted, omit `Activate.ps1` and invoke `.\.venv\Scripts\python.exe` directly.)*

#### 2. Build the Rust CFA\* pathfinder (default engine)
```powershell
maturin develop --release --manifest-path src\missile\pathfinding\pathfinder_backend\Cargo.toml
python -c "import pathfinder; print('Rust CFA* ready:', hasattr(pathfinder, 'rs_cfa_pathfinder'))"
```

#### 3. Build the native Rust desktop app (`frontend/app/`)
```powershell
cargo build --release --manifest-path frontend\app\Cargo.toml
```

#### 4. (Optional) Build the legacy C++ A\* pathfinder
```powershell
$pythonExe = python -c "import sys; print(sys.executable)"
cmake -S src\missile\planning\cpp -B src\missile\planning\cpp\build "-DPython3_EXECUTABLE=$pythonExe"
cmake --build src\missile\planning\cpp\build --config Release
python -c "import sys; sys.path.insert(0, 'src'); from missile.planning import missile_backend; print('C++ A* ready')"
```
*(If `cmake` or MSVC is not detected, run from the **x64 Native Tools Command Prompt for Visual Studio**.)*

---

## Running the Project

### 1. Native Rust Desktop App — Missile GNC Studio (Recommended)
```bash
python3 frontend/run.py
```
This automatically starts the local Python simulation bridge and opens the native `egui`/`wgpu` workstation:
- **Planning**: Pick a DEM tile and missile profile, place Launch/Target pins, configure **Rust · CFA\*** (`k` downsample factor and heuristic weight `w`) or **C++ · A\***, inspect the hover-synced Route Elevation Profile, and preview in 3D before launch.
- **Mission Control**: Run a live 500 Hz simulation with live Pause/Resume and mid-flight speed changes (`0.5×–20×`), vector PFD, live Kalman/TERCOM/PID/Propulsion diagnostics, and 2D/3D split view.
- **Final Report**: Browse saved flight logs (`data/logs/`), compare two flights side-by-side, scrub synchronized debrief charts, and inspect mission verdicts (`data/results/`).

Additional launcher flags:
- `python3 frontend/run.py --web` — serve the legacy browser Web Control Terminal on `http://127.0.0.1:8000`
- `python3 frontend/run.py --backend-only` — run only the FastAPI/WebSocket bridge on `http://127.0.0.1:8000`

See [frontend/README.md](frontend/README.md) for architecture and control details.

### 2. Experimental Native macOS App (SwiftUI + Metal)
```bash
chmod +x frontend_macos/launch.sh
./frontend_macos/launch.sh
```
Completely standalone macOS-only frontend (`frontend_macos/`) using SwiftUI, Metal (`MTKView`), Apple MapKit, and a zero-port stdin/stdout NDJSON bridge. See [frontend_macos/README.md](frontend_macos/README.md).

### 3. Interactive CLI Simulation
macOS / Linux:
```bash
PYTHONPATH=src python src/terrain/main.py
```
Windows PowerShell:
```powershell
$env:PYTHONPATH = "src"
python src\terrain\main.py
```
Walks interactively through missile profile selection/creation, DEM selection, GPS coordinates, wind conditions, and terminal dive parameters, writing CSV flight logs to `data/logs/` and JSON mission verdicts to `data/results/`.

---

## Terrain Caching & Large DEM Memory

1. **On-disk `float32` memmap cache**: On first load of a GeoTIFF (`data/dem/<tile>.tif`), `DEMLoader` streams the raster in 64 MB strips to build an uncompressed `*.f32.npy` cache under `data/dem/cache/` (`4 bytes` per pixel on disk) and memory-maps it on subsequent runs. Startup is near-instant and the OS pages in only touched regions.
2. **Rust CFA\* vs. C++ A\* on continental tiles**:
   - **Rust CFA\*** searches a $k\times$ downsampled coarse grid first (shrinking the global search space by $k^2$) and then refines only inside the active coarse corridor. On large merged tiles (e.g., 855M–1.57B px), use **Rust CFA\*** with **`k >= 4`** to keep solve times and RAM low.
   - **C++ A\*** searches the full-resolution grid directly (~8 bytes/px per search), which can allocate **12+ GiB of RAM** on billion-pixel merged tiles. Use smaller tiles (such as `srtm_43_02.tif`) when testing C++ A\*.

---

## Comparison & Visualizers (`tests/`)

Scripts for inspecting DEMs and comparing pathfinding backends:
- `tests/compare_pathfinding.py` — side-by-side Rust CFA\* vs. C++ A\* comparison
- `tests/visualise_rust_pathfinding.py` — Rust CFA\* route visualization
- `tests/visualise_cpp_pathfinding.py` — C++ A\* route visualization
- `tests/fastplotlib_dem_viewer.py` — interactive GPU DEM viewer (requires `pip install fastplotlib`)

---

## Project Layout

```text
src/
|-- paths.py                        Project root and data path helpers
|-- terrain/
|   |-- main.py                     Simulation orchestrator & interactive CLI entrypoint
|   |-- dem_loader.py               Memory-mapped GeoTIFF loader & CoarseDEM downsampler
|   |-- coordinates.py              WGS84 <-> local ENU & earth-scale conversions
|   |-- merge_tiles.py              Multi-tile GeoTIFF merging utility
|   `-- fill_nodata.py              DEM void/nodata interpolation utility
|-- missile/
|   |-- profile.py                  Missile aerodynamic, mass, engine & booster parameters
|   |-- config_store.py             JSON profile validation and persistence
|   |-- state.py                    Kinematic truth/estimated state & FlightStage enum
|   |-- pathfinding/                Default Rust CFA* backend (PyO3/maturin) & trajectory adapter
|   |   `-- pathfinder_backend/     Cargo crate (lib.rs, astar.rs, cfa.rs, hybrid_cfa.rs)
|   |-- planning/                   Legacy C++ A* backend (pybind11) & trajectory generator
|   |   `-- cpp/                    CMakeLists.txt and pathfinder.cpp
|   |-- navigation/                 Strapdown INS, GPS, TERCOM, Kalman filter & nav computer
|   |-- guidance/                   Boost, nonlinear L1 path follower, route tracker & terminal dive
|   `-- controls/                   PID controller, autopilot, guidance law & flight computer
`-- simulation/
    |-- clock.py                    Real-time simulation pacer
    |-- physics/                    3-DoF dynamics (RK4), aero, ISA atmosphere, engine, booster, wind
    |-- sensors/                    Noisy IMU, GPS receiver, radar & barometric altimeters
    `-- result/                     10 Hz CSV FlightLogger and JSON MissionResult verdicts

frontend/
|-- run.py                          Unified launcher (native Rust app by default, --web, --backend-only)
|-- requirements.txt                Python dependencies for the simulation bridge
|-- app/                            Native Pure Rust desktop workstation (egui + wgpu)
|-- backend/                        FastAPI/WebSocket simulation & pathfinding bridge
`-- web/                            Legacy browser UI (HTML/CSS/ES-module JS)

frontend_macos/                     Standalone experimental macOS 26 SwiftUI + Metal frontend

data/
|-- dem/                            GeoTIFF terrain tiles (*.tif) and cache/*.f32.npy memmaps
|-- missiles/                       Missile configuration profiles (*.json)
|-- logs/                           Recorded flight telemetry time-series (*.csv)
`-- results/                        Saved mission outcome summaries (*.json)

tests/                              Pathfinding comparison & visualization scripts
```

---

## How the Simulation Loop Works

At each 500 Hz (`dt = 0.002 s`) tick:

1. **Sequencer & Physics (`src/simulation/physics/`)** integrate true 3-DoF point-mass kinematics (RK4) under thrust, drag, gravity, atmospheric density, aerodynamic g-limits with maneuver lag, mean wind, and Dryden turbulence.
2. **Sensors (`src/simulation/sensors/`)** sample true kinematics and DEM elevation with realistic bias, noise, and update rates.
3. **Navigation (`src/missile/navigation/`)** propagates strapdown INS and fuses periodic GPS fixes, barometric/radar altitude, and TERCOM terrain-patch correlations inside a Kalman filter.
4. **Guidance (`src/missile/guidance/`)** computes target speed, target altitude, and nonlinear L1 lateral turn acceleration (`PathFollower`) during cruise, plus boost climb and steep terminal dive guidance.
5. **Control (`src/missile/controls/`)** runs PID loops in the autopilot for vertical speed (climb acceleration) and speed (throttle), while passing L1 lateral acceleration directly into bounded `ControlInput` commands.

Coordinate conventions:
- **Geographic**: WGS84 latitude (deg), longitude (deg), altitude MSL (m).
- **Raster**: DEM `(row, col)` pixel indices via GeoTIFF affine transforms.
- **Local tangent plane**: East-North-Up (**ENU**, metres, `+Up` vertical) for physics, wind, guidance, and Kalman filter state vectors.

---

## Scope & Limitations

- The airframe is modeled as a **3-DoF point mass** with bounded lateral/vertical load factors and first-order maneuver lag rather than full 6-DoF rigid-body attitude and control-surface deflection aerodynamics.
- Planned routes currently output deduplicated 8-connected grid waypoints without post-search smoothing; grade-checked string-pulling / spline smoothing, hybrid search (`hybrid_cfa.rs`), and adaptive L1 guidance tuning are actively in progress.
- Sensor, TERCOM, and propulsion models are simplified engineering approximations intended for GNC visualization and software experimentation.

## Credits

Built with Python, Rust (`egui`, `wgpu`, `PyO3`), SwiftUI/Metal (experimental macOS frontend), FastAPI, NumPy, SciPy, Rasterio, pybind11, CMake, and SRTM/GeoTIFF elevation data.

## License

No license has been specified for this repository yet.
