use crate::models::{
    Attitude, EstPos, FlightStats, MissionData, MissionResult, MissionSummary, NavError, NavFlags,
    Progress, TelemetryFrame, TruePos, Velocity, compute_flight_stats, fmt_time,
};
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

/// Parse `YYYY-MM-DDTHH-MM-SS` from a flight/mission filename into seconds since epoch-like monotonic value
/// (used strictly for pairing log & result files within 1800s of each other).
fn parse_filename_stamp_secs(name: &str) -> Option<i64> {
    let bytes = name.as_bytes();
    for i in 0..bytes.len().saturating_sub(18) {
        if bytes[i + 4] == b'-'
            && bytes[i + 7] == b'-'
            && bytes[i + 10] == b'T'
            && bytes[i + 13] == b'-'
            && bytes[i + 16] == b'-'
        {
            let s = &name[i..i + 19];
            let yr: i64 = s[0..4].parse().ok()?;
            let mo: i64 = s[5..7].parse().ok()?;
            let dy: i64 = s[8..10].parse().ok()?;
            let hr: i64 = s[11..13].parse().ok()?;
            let mn: i64 = s[14..16].parse().ok()?;
            let sc: i64 = s[17..19].parse().ok()?;
            // Approximate monotonic day count (good to 1s for within-day/adjacent-day pairing)
            let days = civil_days(yr, mo, dy);
            return Some(days * 86_400 + hr * 3600 + mn * 60 + sc);
        }
    }
    None
}

fn civil_days(y: i64, m: i64, d: i64) -> i64 {
    let y = y - if m <= 2 { 1 } else { 0 };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe
}

fn load_all_results(results_dir: &Path) -> Vec<(Option<i64>, MissionResult)> {
    let Ok(rd) = fs::read_dir(results_dir) else {
        return Vec::new();
    };
    let paths: Vec<PathBuf> = rd
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();

    paths
        .par_iter()
        .filter_map(|p| {
            let txt = fs::read_to_string(p).ok()?;
            let res: MissionResult = serde_json::from_str(&txt).ok()?;
            let stamp = p
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(parse_filename_stamp_secs);
            Some((stamp, res))
        })
        .collect()
}

fn nearest_result(
    log_stamp: Option<i64>,
    results: &[(Option<i64>, MissionResult)],
) -> Option<MissionResult> {
    let target = log_stamp?;
    let mut best: Option<&MissionResult> = None;
    let mut best_gap = 1800_i64;
    for (st, r) in results {
        if let Some(s) = st {
            let gap = (s - target).abs();
            if gap <= best_gap {
                best_gap = gap;
                best = Some(r);
            }
        }
    }
    best.cloned()
}

/// Parallel native scan of all CSV logs in `data/logs/` paired with `data/results/*.json`.
/// Processes ~200 files (~86 MB) in ~20-40ms across CPU cores.
pub fn scan_missions(project_root: &Path) -> Vec<MissionSummary> {
    let log_dir = project_root.join("data").join("logs");
    let res_dir = project_root.join("data").join("results");
    let results = load_all_results(&res_dir);

    let Ok(rd) = fs::read_dir(&log_dir) else {
        return Vec::new();
    };
    let mut csv_paths: Vec<PathBuf> = rd
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("csv"))
        .collect();
    csv_paths.sort_by(|a, b| b.file_name().cmp(&a.file_name()));

    let mut summaries: Vec<MissionSummary> = csv_paths
        .par_iter()
        .filter_map(|p| summarise_csv(p, &results))
        .collect();

    summaries.sort_by(|a, b| b.id.cmp(&a.id));
    summaries
}

fn summarise_csv(
    path: &Path,
    results: &[(Option<i64>, MissionResult)],
) -> Option<MissionSummary> {
    let file = File::open(path).ok()?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut header_line = String::new();
    if reader.read_line(&mut header_line).ok()? == 0 {
        return None;
    }
    let cols = index_header(&header_line);
    let idx_t = *cols.get("time_s")?;
    let idx_stage = *cols.get("stage")?;
    let idx_lat = *cols.get("true_lat")?;
    let idx_lon = *cols.get("true_lon")?;
    let idx_alt = *cols.get("true_alt_m")?;
    let idx_spd = cols.get("ground_speed_ms").copied();
    let idx_err = cols.get("pos_error_m").copied();
    let idx_dist = cols.get("distance_traveled_m").copied();

    let mut line = String::new();
    let mut samples = 0usize;
    let mut start_gps = [0.0; 3];
    let mut end_gps = [0.0; 3];
    let mut duration_s = 0.0;
    let mut final_stage = String::new();
    let mut max_alt_m = f64::NEG_INFINITY;
    let mut max_speed_ms = 0.0_f64;
    let mut max_pos_error_m = 0.0_f64;
    let mut distance_flown_m = 0.0_f64;

    loop {
        line.clear();
        let n = reader.read_line(&mut line).ok()?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split(',').collect();
        if parts.len() <= idx_alt.max(idx_stage) {
            continue;
        }
        let lat = parse_f(parts.get(idx_lat).copied());
        let lon = parse_f(parts.get(idx_lon).copied());
        let alt = parse_f(parts.get(idx_alt).copied());
        if samples == 0 {
            start_gps = [lat, lon, alt];
        }
        end_gps = [lat, lon, alt];
        duration_s = parse_f(parts.get(idx_t).copied());
        final_stage.clear();
        final_stage.push_str(parts[idx_stage]);
        if alt > max_alt_m {
            max_alt_m = alt;
        }
        if let Some(i) = idx_spd {
            max_speed_ms = max_speed_ms.max(parse_f(parts.get(i).copied()));
        }
        if let Some(i) = idx_err {
            max_pos_error_m = max_pos_error_m.max(parse_f(parts.get(i).copied()));
        }
        if let Some(i) = idx_dist {
            distance_flown_m = parse_f(parts.get(i).copied());
        }
        samples += 1;
    }

    if samples == 0 {
        return None;
    }
    let id = path.file_stem()?.to_string_lossy().to_string();
    let stamp = path
        .file_name()
        .and_then(|n| n.to_str())
        .and_then(parse_filename_stamp_secs);
    let result = nearest_result(stamp, results);

    Some(MissionSummary {
        id,
        csv_path: path.to_path_buf(),
        samples,
        duration_s,
        final_stage,
        start_gps,
        end_gps,
        max_alt_m: if max_alt_m.is_finite() { max_alt_m } else { 0.0 },
        max_speed_ms,
        max_pos_error_m,
        distance_flown_m,
        result,
    })
}

pub fn load_mission_csv(project_root: &Path, summary: &MissionSummary) -> Result<MissionData, String> {
    let file = File::open(&summary.csv_path).map_err(|e| format!("Failed to open log: {e}"))?;
    let mut reader = BufReader::with_capacity(128 * 1024, file);
    let mut header = String::new();
    reader
        .read_line(&mut header)
        .map_err(|e| format!("Read header error: {e}"))?;
    let cols = index_header(&header);
    let get = |k: &str| cols.get(k).copied();

    let mut frames = Vec::with_capacity(summary.samples);
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.is_empty() {
            continue;
        }
        let p: Vec<&str> = trimmed.split(',').collect();
        let col = |name: &str| get(name).and_then(|i| p.get(i).copied());
        let f_opt = |name: &str| {
            col(name).and_then(|s| {
                if s.is_empty() {
                    None
                } else {
                    s.parse::<f64>().ok()
                }
            })
        };
        let frame = TelemetryFrame {
            t: parse_f(col("time_s")),
            stage: col("stage").unwrap_or("PRE_LAUNCHED").to_string(),
            truth: TruePos {
                lat: parse_f(col("true_lat")),
                lon: parse_f(col("true_lon")),
                alt: parse_f(col("true_alt_m")),
                ground_alt: f_opt("ground_alt_m"),
                agl: f_opt("agl_m"),
            },
            est: EstPos {
                lat: parse_f(col("est_lat")),
                lon: parse_f(col("est_lon")),
                alt: parse_f(col("est_alt_m")),
            },
            err: NavError {
                pos_m: parse_f(col("pos_error_m")),
                alt_m: parse_f(col("alt_error_m")),
            },
            vel: Velocity {
                east: parse_f(col("vel_east_ms")),
                north: parse_f(col("vel_north_ms")),
                up: parse_f(col("vel_up_ms")),
                ground_speed: parse_f(col("ground_speed_ms")),
            },
            att: Attitude {
                roll: wrap180(parse_f(col("roll_deg"))),
                pitch: wrap180(parse_f(col("pitch_deg"))),
                yaw: parse_f(col("yaw_deg")),
                fpa: parse_f(col("flight_path_angle_deg")),
            },
            progress: Progress {
                traveled_m: parse_f(col("distance_traveled_m")),
                to_target_m: f_opt("distance_to_target_m"),
            },
            flags: NavFlags {
                gps: parse_f(col("gps_valid")) >= 0.5,
                tercom: parse_f(col("tercom_active")) >= 0.5,
            },
            ctrl: None,
            tercom: None,
            nav: None,
            kalman: None,
            prop: None,
        };
        frames.push(frame);
    }

    if frames.is_empty() {
        return Err("Flight log contains no telemetry rows".into());
    }

    let _ = project_root;
    Ok(MissionData {
        id: summary.id.clone(),
        frames,
        result: summary.result.clone(),
        trajectory: None,
        dem_name: None,
    })
}

pub fn delete_mission_log(summary: &MissionSummary) -> Result<(), String> {
    fs::remove_file(&summary.csv_path).map_err(|e| format!("Failed to delete log: {e}"))
}

pub fn build_assessment(outcome: &str, r: Option<&MissionResult>, s: &FlightStats) -> String {
    let mut parts = Vec::new();
    let blast = r.and_then(|x| x.blast_radius_m).unwrap_or(40.0);
    match outcome.to_uppercase().as_str() {
        "HIT" => {
            if let Some(miss) = r.and_then(|x| x.miss_distance_m) {
                parts.push(format!(
                    "Target hit — impact {:.1} m from aim point (within {:.0} m lethal radius).",
                    miss, blast
                ));
            } else {
                parts.push("Target hit within lethal blast radius.".to_string());
            }
        }
        "MISS" => {
            if let Some(miss) = r.and_then(|x| x.miss_distance_m) {
                parts.push(format!(
                    "Terminal dive missed lethal radius by {:.1} m (miss {:.1} m vs {:.0} m blast).",
                    (miss - blast).max(0.0),
                    miss,
                    blast
                ));
            } else {
                parts.push("Reached terminal phase but impacted outside lethal radius.".to_string());
            }
        }
        "CFIT" => parts.push(
            "Controlled flight into terrain — vehicle struck ground prior to target. Inspect terrain clearance band and climb limits."
                .to_string(),
        ),
        "TIMEOUT" => parts.push(
            "Flight-time ceiling reached before impact. Increase max duration or verify route distance."
                .to_string(),
        ),
        _ => parts.push("Run terminated before reaching target verdict.".to_string()),
    }
    parts.push(format!(
        "Peak nav error {:.1} m (mean {:.1} m), min cruise AGL {:.1} m, peak speed {:.0} m/s, peak altitude {:.0} m MSL over {}.",
        s.max_pos_error_m,
        s.mean_pos_error_m,
        s.min_agl_m,
        s.max_speed_ms,
        s.max_alt_m,
        fmt_time(s.duration_s),
    ));
    parts.join(" ")
}

pub fn export_report_json(data: &MissionData) -> String {
    let stats = compute_flight_stats(&data.frames);
    let outcome = data
        .result
        .as_ref()
        .and_then(|r| r.outcome.as_deref())
        .unwrap_or("UNKNOWN");
    let obj = serde_json::json!({
        "mission_id": data.id,
        "outcome": outcome,
        "result": data.result,
        "statistics": {
            "duration_s": stats.duration_s,
            "samples": stats.samples,
            "max_pos_error_m": stats.max_pos_error_m,
            "mean_pos_error_m": stats.mean_pos_error_m,
            "max_alt_m": stats.max_alt_m,
            "min_agl_m": stats.min_agl_m,
            "max_agl_m": stats.max_agl_m,
            "max_speed_ms": stats.max_speed_ms,
            "distance_flown_m": stats.distance_flown_m,
            "final_pos_error_m": stats.final_pos_error_m,
        },
        "assessment": build_assessment(outcome, data.result.as_ref(), &stats),
    });
    serde_json::to_string_pretty(&obj).unwrap_or_default()
}

fn index_header(line: &str) -> HashMap<String, usize> {
    line.trim_end_matches(&['\r', '\n'][..])
        .split(',')
        .enumerate()
        .map(|(i, s)| (s.trim().to_string(), i))
        .collect()
}

fn parse_f(opt: Option<&str>) -> f64 {
    opt.and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0)
}

fn wrap180(deg: f64) -> f64 {
    let d = (deg + 180.0).rem_euclid(360.0) - 180.0;
    if (d + 180.0).abs() < 1e-9 { 180.0 } else { d }
}
