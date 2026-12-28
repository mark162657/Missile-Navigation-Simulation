use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;

pub const MAX_FLIGHT_TIME_S: f64 = 7200.0;
pub const MIN_IMPACT_DEG: f64 = 5.0;
pub const RECOMMENDED_IMPACT_DEG: f64 = 45.0;
pub const MAX_IMPACT_DEG: f64 = 55.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Workspace {
    Planning,
    Mission,
    Report,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThemeMode {
    Dark,
    Light,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct GeoBounds {
    pub west: f64,
    pub south: f64,
    pub east: f64,
    pub north: f64,
}

impl GeoBounds {
    pub fn contains(&self, lat: f64, lon: f64) -> bool {
        lat >= self.south && lat <= self.north && lon >= self.west && lon <= self.east
    }
    pub fn center(&self) -> (f64, f64) {
        ((self.south + self.north) * 0.5, (self.west + self.east) * 0.5)
    }
    pub fn padded(&self, frac: f64, min_span_deg: f64) -> Self {
        let d_lat = (self.north - self.south).max(min_span_deg);
        let d_lon = (self.east - self.west).max(min_span_deg);
        let c_lat = (self.south + self.north) * 0.5;
        let c_lon = (self.west + self.east) * 0.5;
        let half_lat = d_lat * (0.5 + frac);
        let half_lon = d_lon * (0.5 + frac);
        Self {
            south: (c_lat - half_lat).max(-85.0),
            north: (c_lat + half_lat).min(85.0),
            west: (c_lon - half_lon).max(-180.0),
            east: (c_lon + half_lon).min(180.0),
        }
    }
    pub fn clamp_to(&self, limit: &GeoBounds) -> Self {
        Self {
            west: self.west.max(limit.west),
            south: self.south.max(limit.south),
            east: self.east.min(limit.east),
            north: self.north.min(limit.north),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DemMeta {
    pub name: String,
    #[serde(default)]
    pub width: usize,
    #[serde(default)]
    pub height: usize,
    #[serde(default)]
    pub crs: String,
    #[serde(default)]
    pub bounds: GeoBounds,
    #[serde(default)]
    pub resolution_deg: f64,
    #[serde(default)]
    pub nodata: Option<f64>,
    #[serde(default)]
    pub tif_path: Option<String>,
    #[serde(default)]
    pub cache_path: Option<String>,
    #[serde(default)]
    pub cache_ready: bool,
    #[serde(default)]
    pub transform: Option<[f64; 6]>,
    #[serde(default)]
    pub error: Option<String>,
}

impl DemMeta {
    pub fn pixel_count(&self) -> u64 {
        (self.width as u64) * (self.height as u64)
    }
    pub fn is_large(&self) -> bool {
        self.pixel_count() >= 500_000_000
    }
    pub fn pretty_name(&self) -> String {
        self.name
            .trim_start_matches("merged_dem_")
            .trim_end_matches(".tif")
            .replace('_', " ")
    }
    pub fn resolved_cache_path(&self, project_root: &std::path::Path) -> PathBuf {
        if let Some(p) = &self.cache_path {
            return PathBuf::from(p);
        }
        let stem = self.name.trim_end_matches(".tif");
        project_root
            .join("data")
            .join("dem")
            .join("cache")
            .join(format!("{stem}.f32.npy"))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineInfo {
    pub id: String,
    pub name: String,
    pub algorithm: String,
    pub label: String,
    pub available: bool,
    #[serde(default)]
    pub cfa_ready: bool,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub supports_downsample_k: bool,
    #[serde(default)]
    pub default_downsample_k: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineStatus {
    pub default: String,
    pub engines: HashMap<String, EngineInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MissileBasic {
    pub cruise_speed: f64,
    pub min_speed: f64,
    pub max_speed: f64,
    #[serde(default = "default_max_accel")]
    pub max_acceleration: f64,
    pub min_altitude: f64,
    pub max_altitude: f64,
    pub max_g_force: f64,
    #[serde(default = "default_boost_g")]
    pub max_longitudinal_g_boost: f64,
    pub sustained_turn_rate: f64,
    #[serde(default = "default_sustained_g")]
    pub sustained_g_force: f64,
    #[serde(default = "default_evasive_turn")]
    pub evasive_turn_rate: f64,
    pub max_range: f64,
    pub cruise_agl_min: f64,
    pub cruise_agl_max: f64,
}

fn default_max_accel() -> f64 { 39.24 }
fn default_boost_g() -> f64 { 20.0 }
fn default_sustained_g() -> f64 { 1.8 }
fn default_evasive_turn() -> f64 { 9.0 }

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MissileDetailed {
    #[serde(default)]
    pub mass_kg: f64,
    #[serde(default)]
    pub imu_grade: String,
    #[serde(default)]
    pub fuel_capacity_kg: f64,
    #[serde(default)]
    pub fuel_burn_rate_kgps: f64,
    #[serde(default)]
    pub ins_update_rate_hz: f64,
    #[serde(default)]
    pub gps_update_rate_hz: f64,
    #[serde(default)]
    pub tercom_update_rate_hz: f64,
    #[serde(flatten)]
    pub extra: HashMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MissileWarhead {
    #[serde(default)]
    pub warhead_name: String,
    #[serde(default)]
    pub blast_radius_m: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MissileProfile {
    pub name: String,
    pub basic: MissileBasic,
    #[serde(default)]
    pub detailed: MissileDetailed,
    #[serde(default)]
    pub warhead: Option<MissileWarhead>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MissionConfig {
    pub engine: String,
    pub downsample_k: u32,
    pub heuristic_weight: f64,
    pub impact_angle_deg: f64,
    pub detonation_radius_m: f64,
    pub wind_speed_ref_ms: f64,
    pub wind_from_deg: Option<f64>,
    pub max_flight_time_s: f64,
}

impl Default for MissionConfig {
    fn default() -> Self {
        Self {
            engine: "rust".to_string(),
            downsample_k: 4,
            heuristic_weight: 1.1,
            impact_angle_deg: -30.0,
            detonation_radius_m: 25.0,
            wind_speed_ref_ms: 8.0,
            wind_from_deg: None,
            max_flight_time_s: MAX_FLIGHT_TIME_S,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanRequest {
    pub dem_name: String,
    pub start_gps: [f64; 3],
    pub target_gps: [f64; 3],
    pub engine: String,
    pub heuristic_weight: f64,
    pub downsample_k: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanResponse {
    pub dem: String,
    pub engine: String,
    pub algorithm: String,
    #[serde(default)]
    pub cfa_active: bool,
    pub start_gps: [f64; 3],
    pub target_gps: [f64; 3],
    pub heuristic_weight: f64,
    pub downsample_k: Option<u32>,
    pub pixel_cells: usize,
    pub waypoints: usize,
    pub trajectory: Vec<[f64; 3]>,
    #[serde(default)]
    pub log: Vec<String>,
    #[serde(default)]
    pub elapsed_s: f64,
    #[serde(default)]
    pub route_length_m: Option<f64>,
    #[serde(default)]
    pub direct_distance_m: Option<f64>,
    #[serde(default)]
    pub min_elev_m: Option<f64>,
    #[serde(default)]
    pub max_elev_m: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct ArmedMission {
    pub dem_name: String,
    pub start_gps: [f64; 3],
    pub target_gps: [f64; 3],
    pub trajectory: Vec<[f64; 3]>,
    pub pullup_gps: Option<[f64; 3]>,
    pub profile: MissileProfile,
    pub config: MissionConfig,
}

// --- Telemetry Frame (shared across live WS and CSV replay) -----------------

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TruePos {
    pub lat: f64,
    pub lon: f64,
    pub alt: f64,
    pub ground_alt: Option<f64>,
    pub agl: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct EstPos {
    pub lat: f64,
    pub lon: f64,
    pub alt: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct NavError {
    pub pos_m: f64,
    pub alt_m: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Velocity {
    pub east: f64,
    pub north: f64,
    pub up: f64,
    pub ground_speed: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Attitude {
    pub roll: f64,
    pub pitch: f64,
    pub yaw: f64,
    pub fpa: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Progress {
    pub traveled_m: f64,
    pub to_target_m: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct NavFlags {
    pub gps: bool,
    pub tercom: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PidSnapshot {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub subtitle: String,
    #[serde(default)]
    pub phase: String,
    #[serde(default)]
    pub unit: String,
    #[serde(default)]
    pub err_unit: String,
    pub kp: f64,
    pub ki: f64,
    pub kd: f64,
    pub p: f64,
    pub i: f64,
    pub d: f64,
    pub out: f64,
    pub error: f64,
    pub integral: f64,
    pub out_min: f64,
    pub out_max: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ControlTelemetry {
    #[serde(default)]
    pub phase: String,
    #[serde(default)]
    pub guidance_law: String,
    #[serde(default)]
    pub throttle: f64,
    #[serde(default)]
    pub accel_turn: f64,
    #[serde(default)]
    pub accel_climb: f64,
    #[serde(default)]
    pub terminal: bool,
    pub target_alt: Option<f64>,
    pub target_spd: Option<f64>,
    pub vs_cmd: Option<f64>,
    #[serde(default)]
    pub pids: Vec<PidSnapshot>,
    pub alt_pid: Option<PidSnapshot>,
    pub spd_pid: Option<PidSnapshot>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TercomTelemetry {
    #[serde(default)]
    pub active: bool,
    #[serde(default)]
    pub roughness_m: f64,
    #[serde(default)]
    pub threshold_m: f64,
    #[serde(default)]
    pub suitable: bool,
    #[serde(default)]
    pub fixes: i64,
    #[serde(default)]
    pub period_s: f64,
    #[serde(default)]
    pub correlation: f64,
    #[serde(default)]
    pub match_found: bool,
    #[serde(default, rename = "match")]
    pub matched: bool,
    #[serde(default)]
    pub search_size: i64,
    pub lateral_acc_m: Option<f64>,
    pub matched_lat: Option<f64>,
    pub matched_lon: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct NavTimingTelemetry {
    #[serde(default)]
    pub gps_period_s: f64,
    #[serde(default)]
    pub ins_period_s: f64,
    #[serde(default)]
    pub gps_fixes: i64,
    pub ins_distance_m: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct KalmanState {
    pub east_m: f64,
    pub north_m: f64,
    pub up_m: f64,
    pub vel_east_ms: f64,
    pub vel_north_ms: f64,
    pub vel_up_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct KalmanSigma {
    pub pos_e_m: f64,
    pub pos_n_m: f64,
    pub pos_u_m: f64,
    pub vel_e_ms: f64,
    pub vel_n_ms: f64,
    pub vel_u_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct KalmanTelemetry {
    pub state: KalmanState,
    pub sigma: KalmanSigma,
    pub pos_sigma_h_m: f64,
    pub pos_sigma_3d_m: f64,
    pub vel_sigma_3d_ms: f64,
    pub process_noise_std: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PropTelemetry {
    pub mass_kg: Option<f64>,
    pub fuel_kg: Option<f64>,
    pub fuel_capacity_kg: Option<f64>,
    pub mach: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TelemetryFrame {
    pub t: f64,
    pub stage: String,
    #[serde(rename = "true")]
    pub truth: TruePos,
    pub est: EstPos,
    pub err: NavError,
    pub vel: Velocity,
    pub att: Attitude,
    pub progress: Progress,
    pub flags: NavFlags,
    #[serde(default)]
    pub ctrl: Option<ControlTelemetry>,
    #[serde(default)]
    pub tercom: Option<TercomTelemetry>,
    #[serde(default)]
    pub nav: Option<NavTimingTelemetry>,
    #[serde(default)]
    pub kalman: Option<KalmanTelemetry>,
    #[serde(default)]
    pub prop: Option<PropTelemetry>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MissionResult {
    pub outcome: Option<String>,
    pub miss_distance_m: Option<f64>,
    pub impact_angle_deg: Option<f64>,
    pub impact_speed_ms: Option<f64>,
    pub impact_gps: Option<[f64; 3]>,
    pub flight_time_s: Option<f64>,
    pub distance_flown_m: Option<f64>,
    pub detonated: Option<bool>,
    pub warhead_name: Option<String>,
    pub blast_radius_m: Option<f64>,
    pub start_gps: Option<[f64; 3]>,
    pub target_gps: Option<[f64; 3]>,
    pub missile_id: Option<String>,
    pub timestamp_utc: Option<String>,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct MissionSummary {
    pub id: String,
    pub csv_path: PathBuf,
    pub samples: usize,
    pub duration_s: f64,
    pub final_stage: String,
    pub start_gps: [f64; 3],
    pub end_gps: [f64; 3],
    pub max_alt_m: f64,
    pub max_speed_ms: f64,
    pub max_pos_error_m: f64,
    pub distance_flown_m: f64,
    pub result: Option<MissionResult>,
}

impl MissionSummary {
    pub fn outcome_label(&self) -> String {
        self.result
            .as_ref()
            .and_then(|r| r.outcome.as_ref())
            .map(|s| s.to_uppercase())
            .unwrap_or_else(|| self.final_stage.to_uppercase())
    }
    pub fn short_label(&self) -> String {
        short_mission_id(&self.id)
    }
}

#[derive(Debug, Clone)]
pub struct MissionData {
    pub id: String,
    pub frames: Vec<TelemetryFrame>,
    pub result: Option<MissionResult>,
    pub trajectory: Option<Vec<[f64; 3]>>,
    pub dem_name: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct FlightStats {
    pub duration_s: f64,
    pub samples: usize,
    pub max_pos_error_m: f64,
    pub mean_pos_error_m: f64,
    pub max_alt_m: f64,
    pub min_agl_m: f64,
    pub max_agl_m: f64,
    pub max_speed_ms: f64,
    pub distance_flown_m: f64,
    pub final_pos_error_m: f64,
}

pub fn compute_flight_stats(frames: &[TelemetryFrame]) -> FlightStats {
    if frames.is_empty() {
        return FlightStats::default();
    }
    let mut s = FlightStats {
        samples: frames.len(),
        min_agl_m: f64::INFINITY,
        ..Default::default()
    };
    let mut err_sum = 0.0;
    for f in frames {
        s.max_pos_error_m = s.max_pos_error_m.max(f.err.pos_m);
        err_sum += f.err.pos_m;
        s.max_alt_m = s.max_alt_m.max(f.truth.alt);
        s.max_speed_ms = s.max_speed_ms.max(f.vel.ground_speed);
        if let Some(agl) = f.truth.agl {
            if f.t > 2.0 && f.stage != "IMPACT" {
                s.min_agl_m = s.min_agl_m.min(agl);
            }
            s.max_agl_m = s.max_agl_m.max(agl);
        }
    }
    let last = frames.last().unwrap();
    s.duration_s = last.t;
    s.distance_flown_m = last.progress.traveled_m;
    s.final_pos_error_m = last.err.pos_m;
    s.mean_pos_error_m = err_sum / frames.len() as f64;
    if !s.min_agl_m.is_finite() {
        s.min_agl_m = 0.0;
    }
    s
}

// --- Guidance Geometry (mirrors src/missile/guidance/terminal_guidance.py) --

pub fn haversine_m(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    const EARTH_R: f64 = 6_371_000.0;
    let d_lat = (lat2 - lat1).to_radians();
    let d_lon = (lon2 - lon1).to_radians();
    let a = (d_lat * 0.5).sin().powi(2)
        + lat1.to_radians().cos() * lat2.to_radians().cos() * (d_lon * 0.5).sin().powi(2);
    2.0 * EARTH_R * a.sqrt().min(1.0).asin()
}

pub fn route_length_m(traj: &[[f64; 3]]) -> f64 {
    let mut total = 0.0;
    for w in traj.windows(2) {
        total += haversine_m(w[0][0], w[0][1], w[1][0], w[1][1]);
    }
    total
}

pub fn terminal_init_range_m(cruise_kmh: f64, max_g: f64, impact_deg: f64) -> Option<f64> {
    const G: f64 = 9.80665;
    const KMH_TO_MS: f64 = 1000.0 / 3600.0;
    const R_SIZE_FACTOR: f64 = 3.0;
    let v = cruise_kmh * KMH_TO_MS;
    let a_max = G * max_g;
    if !(v > 0.0 && a_max > 0.0 && impact_deg.is_finite()) {
        return None;
    }
    let r_min = (2.0 * v * v * impact_deg.to_radians().sin().abs()) / a_max;
    Some(R_SIZE_FACTOR * r_min)
}

pub fn terminal_pullup_gps(
    cruise_kmh: f64,
    max_g: f64,
    impact_deg: f64,
    trajectory: &[[f64; 3]],
    target_gps: [f64; 3],
) -> Option<[f64; 3]> {
    if trajectory.is_empty() {
        return None;
    }
    let range = terminal_init_range_m(cruise_kmh, max_g, impact_deg)?;
    let mut prev: Option<[f64; 3]> = None;
    let mut prev_d = 0.0;
    for &p in trajectory {
        let d = haversine_m(p[0], p[1], target_gps[0], target_gps[1]);
        if d <= range {
            if let Some(pr) = prev {
                let denom = (prev_d - d).max(1e-6);
                let t = ((prev_d - range) / denom).clamp(0.0, 1.0);
                return Some([
                    pr[0] + (p[0] - pr[0]) * t,
                    pr[1] + (p[1] - pr[1]) * t,
                    pr[2] + (p[2] - pr[2]) * t,
                ]);
            }
            return Some(p);
        }
        prev = Some(p);
        prev_d = d;
    }
    None
}

// --- Formatting helpers -----------------------------------------------------

pub fn short_mission_id(id: &str) -> String {
    let s = id.trim_start_matches("flight_");
    let s = s.split('.').next().unwrap_or(s);
    let s = s.trim_end_matches("+00-00");
    if let Some((date, time)) = s.split_once('T') {
        format!("{date} {}", time.replace('-', ":"))
    } else {
        s.to_string()
    }
}

pub fn fmt_dist(m: f64) -> String {
    if !m.is_finite() {
        return "—".into();
    }
    if m.abs() >= 1000.0 {
        format!("{:.2} km", m / 1000.0)
    } else {
        format!("{:.0} m", m)
    }
}

pub fn fmt_time(secs: f64) -> String {
    if !secs.is_finite() {
        return "—".into();
    }
    let sign = if secs < 0.0 { "-" } else { "" };
    let s = secs.abs();
    let mm = (s / 60.0).floor() as u64;
    let rem = s - (mm as f64 * 60.0);
    format!("{sign}{mm:02}:{rem:04.1}")
}

pub fn fmt_lat(v: f64) -> String {
    format!("{:.5}°{}", v.abs(), if v >= 0.0 { 'N' } else { 'S' })
}

pub fn fmt_lon(v: f64) -> String {
    format!("{:.5}°{}", v.abs(), if v >= 0.0 { 'E' } else { 'W' })
}
