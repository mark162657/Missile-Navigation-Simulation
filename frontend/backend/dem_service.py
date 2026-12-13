"""DEM elevation grids for the map underlay and the 3D terrain viewer.

Uses memory-mapped float32 caches (``data/dem/cache/<stem>.f32.npy``) whenever
available so grid sampling and point elevation lookups complete in a few
milliseconds without decompressing multi-gigabyte GeoTIFFs. Falls back to
windowed/strided rasterio reads with a per-key lock so concurrent DEM switches
never stutter or race.
"""
from __future__ import annotations

import math
import threading
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine, rowcol

from .bootstrap import DATA_ROOT

DEM_DIR = DATA_ROOT / "dem"
CACHE_DIR = DEM_DIR / "cache"
_CACHE_SUFFIX = ".f32.npy"

_GRID_LOCK = threading.Lock()
_GRID_CACHE: dict[tuple[str, int, float], dict] = {}
_GRID_CACHE_MAX = 16

_META_LOCK = threading.Lock()
_META_CACHE: dict[tuple[str, float], dict] = {}


def list_dems() -> list[dict]:
    """Return metadata for every DEM tile in data/dem/ (no pixel data)."""
    out: list[dict] = []
    for tif in sorted(DEM_DIR.glob("*.tif")):
        try:
            meta = _dem_meta_cached(tif)
            item = {k: v for k, v in meta.items() if not k.startswith("_")}
            cache_path = CACHE_DIR / (tif.stem + _CACHE_SUFFIX)
            fresh = False
            if cache_path.exists():
                try:
                    fresh = cache_path.stat().st_mtime >= tif.stat().st_mtime
                except OSError:
                    fresh = False
            item["tif_path"] = str(tif.resolve())
            item["cache_path"] = str(cache_path.resolve())
            item["cache_ready"] = fresh
            item["transform"] = list(meta["_transform"])
            out.append(item)
        except Exception as exc:  # noqa: BLE001 - surface a broken tile, keep the rest
            out.append({"name": tif.name, "error": str(exc)})
    return out


def ensure_cache(name: str) -> dict:
    """Build or verify the .f32.npy memmap cache for a DEM tile via DEMLoader."""
    from . import bootstrap  # noqa: F401
    from terrain.dem_loader import DEMLoader

    path = _resolve(name)
    loader = DEMLoader(path)
    meta = _dem_meta_cached(path)
    cache_path = CACHE_DIR / (path.stem + _CACHE_SUFFIX)
    item = {k: v for k, v in meta.items() if not k.startswith("_")}
    item["tif_path"] = str(path.resolve())
    item["cache_path"] = str(cache_path.resolve())
    item["cache_ready"] = cache_path.exists()
    item["transform"] = list(meta["_transform"])
    item["shape"] = [int(loader.shape[0]), int(loader.shape[1])]
    return item


def _dem_meta_cached(path: Path) -> dict:
    mtime = path.stat().st_mtime
    key = (path.name, mtime)
    with _META_LOCK:
        hit = _META_CACHE.get(key)
        if hit is not None:
            return hit
    meta = _dem_meta(path)
    with _META_LOCK:
        _META_CACHE[key] = meta
    return meta


def _dem_meta(path: Path) -> dict:
    with rasterio.Env(GDAL_CACHEMAX=32), rasterio.open(path) as src:
        b = src.bounds
        t = src.transform
        return {
            "name": path.name,
            "width": src.width,
            "height": src.height,
            "crs": str(src.crs),
            "bounds": {"west": b.left, "south": b.bottom, "east": b.right, "north": b.top},
            "resolution_deg": abs(t[0]),
            "nodata": src.nodata,
            "_transform": (t.a, t.b, t.c, t.d, t.e, t.f),
        }


def _open_fresh_mmap(tif_path: Path, expected_shape: tuple[int, int]):
    """Return a read-only float32 memmap if a fresh .f32.npy cache exists."""
    cache_path = CACHE_DIR / (tif_path.stem + _CACHE_SUFFIX)
    if not cache_path.exists():
        return None
    try:
        if cache_path.stat().st_mtime < tif_path.stat().st_mtime:
            return None
        arr = np.load(cache_path, mmap_mode="r")
        if arr.shape == expected_shape and arr.dtype == np.float32:
            return arr
    except Exception:  # noqa: BLE001
        return None
    return None


def _sample_from_mmap(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Fast O(out_h * out_w) sampling from a float32 memmap without loading full DEM."""
    rows, cols = arr.shape
    r_idx = np.linspace(0, rows - 1, out_h, dtype=np.intp)
    c_idx = np.linspace(0, cols - 1, out_w, dtype=np.intp)
    # Row-by-row strided indexing touches only the exact out_h pages on disk.
    out = np.empty((out_h, out_w), dtype=np.float32)
    for i, r in enumerate(r_idx):
        out[i] = arr[r, c_idx]
    return out


def elevation_grid(name: str, max_size: int = 180) -> dict:
    """Downsampled elevation grid for a whole DEM tile.

    Returns row-major elevations (north->south, west->east), the geographic
    bounds, and min/max for colour/height scaling. Thread-safe and cached.
    """
    path = _resolve(name)
    mtime = path.stat().st_mtime
    cache_key = (path.name, max_size, mtime)

    with _GRID_LOCK:
        hit = _GRID_CACHE.get(cache_key)
        if hit is not None:
            return hit

    meta = _dem_meta_cached(path)
    width = int(meta["width"])
    height = int(meta["height"])
    nodata = meta.get("nodata")
    b = meta["bounds"]

    scale = max(1, math.ceil(max(width, height) / max_size))
    out_h = max(2, height // scale)
    out_w = max(2, width // scale)

    mmap_arr = _open_fresh_mmap(path, (height, width))
    if mmap_arr is not None:
        data = _sample_from_mmap(mmap_arr, out_h, out_w)
    else:
        # Use nearest resampling for huge uncached GeoTIFFs so GDAL skips full-tile
        # decompression of every pixel (prevents 10-20s stalls & OOMs).
        resampling = Resampling.nearest if (width * height) > 50_000_000 else Resampling.bilinear
        with rasterio.Env(GDAL_CACHEMAX=64), rasterio.open(path) as src:
            data = src.read(
                1,
                out_shape=(out_h, out_w),
                resampling=resampling,
            ).astype("float32")

    # Replace explicit nodata and common SRTM/GeoTIFF void sentinels (<= -9000)
    mask = ~np.isfinite(data) | (data <= -9000.0)
    if nodata is not None:
        mask |= (data == np.float32(nodata))
    if mask.any():
        valid = data[~mask]
        fill = float(valid.mean()) if valid.size else 0.0
        data = np.where(mask, fill, data)

    finite = data[np.isfinite(data)]
    z_min = float(finite.min()) if finite.size else 0.0
    z_max = float(finite.max()) if finite.size else 0.0

    result = {
        "name": path.name,
        "rows": out_h,
        "cols": out_w,
        "bounds": {"west": b["west"], "south": b["south"], "east": b["east"], "north": b["north"]},
        "z_min": z_min,
        "z_max": z_max,
        "elev": np.round(data).astype("int16").flatten().tolist(),
    }

    with _GRID_LOCK:
        if len(_GRID_CACHE) >= _GRID_CACHE_MAX:
            _GRID_CACHE.pop(next(iter(_GRID_CACHE)))
        _GRID_CACHE[cache_key] = result
    return result


def elevation_at(name: str, lat: float, lon: float) -> float | None:
    """Single-point elevation lookup (used when the UI drops a start/target pin)."""
    path = _resolve(name)
    meta = _dem_meta_cached(path)
    b = meta["bounds"]
    if not (b["west"] <= lon <= b["east"] and b["south"] <= lat <= b["north"]):
        return None

    height = int(meta["height"])
    width = int(meta["width"])
    nodata = meta.get("nodata")

    mmap_arr = _open_fresh_mmap(path, (height, width))
    if mmap_arr is not None:
        # Use rasterio's exact affine rowcol() so pixel selection matches
        # DEMLoader.get_elevation() 1:1 on steep slopes.
        transform = Affine(*meta["_transform"])
        row, col = rowcol(transform, lon, lat)
        row, col = int(row), int(col)
        if not (0 <= row < height and 0 <= col < width):
            return None
        val = float(mmap_arr[row, col])
        if not math.isfinite(val) or val <= -9000.0:
            return None
        if nodata is not None and val == float(nodata):
            return None
        return val

    with rasterio.Env(GDAL_CACHEMAX=32), rasterio.open(path) as src:
        row, col = src.index(lon, lat)
        if not (0 <= row < src.height and 0 <= col < src.width):
            return None
        val = float(src.read(1, window=((row, row + 1), (col, col + 1)))[0, 0])
        if src.nodata is not None and val == src.nodata:
            return None
        if not math.isfinite(val) or val <= -9000.0:
            return None
        return val


def _resolve(name: str) -> Path:
    path = DEM_DIR / Path(name).name
    if not path.exists():
        raise FileNotFoundError(f"DEM not found: {name}")
    return path
