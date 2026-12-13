"""Read-only catalog: missile profiles, recorded flights, and mission results.

A "mission" for the UI is one recorded flight-log CSV (the full time series in
data/logs/). The matching end-of-run verdict JSON in data/results/ is paired by
nearest timestamp, since the two files are stamped at different moments (log at
launch, result at impact) and share no explicit id.
"""
from __future__ import annotations

import csv
import json
import re
import threading
from datetime import datetime
from pathlib import Path

from .bootstrap import DATA_ROOT
from .frames import frame_from_csv_row

MISSILE_DIR = DATA_ROOT / "missiles"
LOG_DIR = DATA_ROOT / "logs"
RESULTS_DIR = DATA_ROOT / "results"

_TS = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2})")
_SUMMARY_LOCK = threading.Lock()
_SUMMARY_CACHE: dict[tuple[str, float, int], dict] = {}


def list_profiles() -> list[dict]:
    """Every missile JSON in data/missiles/, returned verbatim."""
    out = []
    for p in sorted(MISSILE_DIR.glob("*.json")):
        try:
            out.append(json.loads(p.read_text()))
        except Exception:  # noqa: BLE001
            continue
    return out


def _stamp(path: Path) -> datetime | None:
    m = _TS.search(path.name)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%Y-%m-%dT%H-%M-%S")
    except ValueError:
        return None


def _load_results() -> list[tuple[datetime | None, dict, Path]]:
    out = []
    for p in sorted(RESULTS_DIR.glob("*.json")):
        try:
            out.append((_stamp(p), json.loads(p.read_text()), p))
        except Exception:  # noqa: BLE001
            continue
    return out


def _nearest_result(log_stamp: datetime | None, results, max_gap_s: float = 1800.0) -> dict | None:
    """Pair a flight log with the result JSON whose timestamp is closest."""
    if log_stamp is None:
        return None
    best, best_gap = None, max_gap_s
    for stamp, data, _ in results:
        if stamp is None:
            continue
        gap = abs((stamp - log_stamp).total_seconds())
        if gap <= best_gap:
            best, best_gap = data, gap
    return best


def list_missions() -> list[dict]:
    """Summaries of every recorded flight, newest first, each with paired verdict."""
    results = _load_results()
    out = []
    for csv_path in sorted(LOG_DIR.glob("*.csv"), reverse=True):
        summary = _summarise_log(csv_path)
        if summary is None:
            continue
        summary["result"] = _nearest_result(_stamp(csv_path), results)
        out.append(summary)
    return out


def _summarise_log(path: Path) -> dict | None:
    try:
        st = path.stat()
        key = (path.name, st.st_mtime, st.st_size)
    except OSError:
        return None
    with _SUMMARY_LOCK:
        hit = _SUMMARY_CACHE.get(key)
        if hit is not None:
            return dict(hit)
    try:
        with path.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            first = None
            last = None
            samples = 0
            stages = set()
            max_alt = float("-inf")
            max_spd = 0.0
            max_err = 0.0
            for r in reader:
                if first is None:
                    first = r
                last = r
                samples += 1
                st_name = r.get("stage")
                if st_name:
                    stages.add(st_name)
                try:
                    v = float(r.get("true_alt_m") or 0.0)
                    if v > max_alt:
                        max_alt = v
                except (TypeError, ValueError):
                    pass
                try:
                    v = float(r.get("ground_speed_ms") or 0.0)
                    if v > max_spd:
                        max_spd = v
                except (TypeError, ValueError):
                    pass
                try:
                    v = float(r.get("pos_error_m") or 0.0)
                    if v > max_err:
                        max_err = v
                except (TypeError, ValueError):
                    pass
    except Exception:  # noqa: BLE001
        return None
    if first is None or last is None:
        return None

    def f(row, col, default=0.0):
        try:
            return float(row.get(col) or default)
        except (TypeError, ValueError):
            return default

    summary = {
        "id": path.stem,
        "samples": samples,
        "duration_s": f(last, "time_s"),
        "final_stage": last.get("stage"),
        "stages": [s for s in ("BOOST", "CRUISE", "TERMINAL", "IMPACT") if s in stages],
        "start_gps": [f(first, "true_lat"), f(first, "true_lon"), f(first, "true_alt_m")],
        "end_gps": [f(last, "true_lat"), f(last, "true_lon"), f(last, "true_alt_m")],
        "max_alt_m": 0.0 if max_alt == float("-inf") else max_alt,
        "max_speed_ms": max_spd,
        "max_pos_error_m": max_err,
        "distance_flown_m": f(last, "distance_traveled_m"),
    }
    with _SUMMARY_LOCK:
        _SUMMARY_CACHE[key] = summary
    return dict(summary)


def delete_mission(mission_id: str) -> bool:
    """Remove a recorded flight log CSV by id."""
    safe = Path(mission_id).name
    path = LOG_DIR / f"{safe}.csv"
    if not path.exists():
        return False
    path.unlink()
    return True


def load_flightlog(mission_id: str) -> dict | None:
    """Full telemetry time series for one recorded flight, as frames."""
    path = LOG_DIR / f"{Path(mission_id).name}.csv"
    if not path.exists():
        return None
    with path.open(newline="", encoding="utf-8") as fh:
        frames = [frame_from_csv_row(r) for r in csv.DictReader(fh)]
    if not frames:
        return None
    results = _load_results()
    return {
        "id": path.stem,
        "frames": frames,
        "result": _nearest_result(_stamp(path), results),
    }


def list_results() -> list[dict]:
    return [data for _, data, _ in _load_results()]
