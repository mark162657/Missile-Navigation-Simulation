#!/usr/bin/env python3
"""Launch Missile GNC Studio (Native Rust/wgpu App) or its Python simulation bridge.

    python3 frontend/run.py                 # launches the native Rust desktop app
    python3 frontend/run.py --backend-only  # runs only the local FastAPI simulation bridge
    python3 frontend/run.py --web           # launches the legacy browser UI on :8000

Run from the project root (or anywhere — paths are resolved absolutely).
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import uvicorn

FRONTEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = FRONTEND_DIR.parent
RUST_APP_DIR = FRONTEND_DIR / "app"


def _find_native_binary() -> Path | None:
    exe_name = "missile-gnc-studio.exe" if os.name == "nt" else "missile-gnc-studio"
    for profile in ("release", "debug"):
        cand = RUST_APP_DIR / "target" / profile / exe_name
        if cand.exists():
            return cand
    return None


def _launch_native_app(build_if_missing: bool = True) -> int:
    binary = _find_native_binary()
    if binary is None and build_if_missing:
        cargo = shutil.which("cargo")
        if cargo is None:
            print(
                "Native Rust binary not found and `cargo` is not on PATH.\n"
                "Build once with: cargo build --release --manifest-path frontend/app/Cargo.toml",
                file=sys.stderr,
            )
            return 1
        print("Building Missile GNC Studio (release) — first compile takes ~1-2 min…")
        res = subprocess.run(
            [cargo, "build", "--release", "--manifest-path", str(RUST_APP_DIR / "Cargo.toml")],
            cwd=str(PROJECT_ROOT),
        )
        if res.returncode != 0:
            return res.returncode
        binary = _find_native_binary()

    if binary is None:
        print("Failed to locate compiled missile-gnc-studio binary.", file=sys.stderr)
        return 1

    env = os.environ.copy()
    env["MISSILE_PYTHON"] = sys.executable
    env["MISSILE_PROJECT_ROOT"] = str(PROJECT_ROOT)
    return subprocess.call([str(binary)], cwd=str(PROJECT_ROOT), env=env)


def main() -> None:
    ap = argparse.ArgumentParser(description="Missile GNC Studio launcher")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--reload", action="store_true", help="auto-reload backend on code changes")
    ap.add_argument(
        "--backend-only",
        action="store_true",
        help="run only the local Python simulation & pathfinding bridge",
    )
    ap.add_argument(
        "--web",
        action="store_true",
        help="serve the legacy browser UI instead of launching the native Rust app",
    )
    args = ap.parse_args()

    if not args.backend_only and not args.web:
        sys.exit(_launch_native_app(build_if_missing=True))

    uvicorn.run(
        "backend.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        app_dir=str(FRONTEND_DIR),
    )


if __name__ == "__main__":
    main()
