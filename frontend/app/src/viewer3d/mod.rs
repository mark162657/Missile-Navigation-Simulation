pub mod gpu;
pub mod mesh_gen;

use crate::dem_mmap::{DemMmap, TerrainPatch};
use crate::models::{GeoBounds, TelemetryFrame, fmt_dist};
use crate::theme::{Palette, seg_button};
use crate::tile_cache::{BasemapProvider, SatelliteMosaic, TileCache};
use crate::viewer3d::gpu::{
    EffectUniforms, Gpu3dResources, MeshUniforms, SkyUniforms, TerrainUniforms,
};
use crate::viewer3d::mesh_gen::{
    BOOST_CENTER_X, EffectVertex, NOSE_X, NOZZLE_X, TAIL_X, TerrainVertex, WING_PIVOT,
    WING_STOWED_RAD, WINGTIP_L, WINGTIP_R, build_terrain_mesh,
};
use eframe::egui::{self, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, Vec2};
use eframe::egui_wgpu;
use eframe::wgpu;
use eframe::wgpu::util::DeviceExt;
use glam::{Mat4, Vec3, Vec4};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraMode {
    Chase,
    Orbit,
    Seeker,
    Overview,
    Free,
}

impl CameraMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Chase => "Chase",
            Self::Orbit => "Orbit",
            Self::Seeker => "Seeker",
            Self::Overview => "Overview",
            Self::Free => "Free",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerrainStyle {
    Satellite = 0,
    Hybrid = 1,
    Topo = 2,
    TacticalDark = 3,
}

impl TerrainStyle {
    pub fn label(self) -> &'static str {
        match self {
            Self::Satellite => "Satellite",
            Self::Hybrid => "Hybrid",
            Self::Topo => "Topo Relief",
            Self::TacticalDark => "Tactical",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LightingPreset {
    Daylight,
    GoldenHour,
    Overcast,
    Dusk,
}

impl LightingPreset {
    pub fn label(self) -> &'static str {
        match self {
            Self::Daylight => "Daylight",
            Self::GoldenHour => "Golden Hour",
            Self::Overcast => "Overcast",
            Self::Dusk => "Dusk",
        }
    }
    fn params(self) -> (Vec3, [f32; 3], [f32; 3], [f32; 3], [f32; 3], f32, f32) {
        // (sun_dir, sun_col, zenith, horizon, sun_tint, sun_intensity, ambient_boost)
        match self {
            Self::Daylight => (
                Vec3::new(-0.58, 0.44, 0.68).normalize(),
                [2.85, 2.70, 2.45],
                [0.08, 0.24, 0.54],
                [0.62, 0.74, 0.86],
                [0.98, 0.86, 0.70],
                1.0,
                0.10,
            ),
            Self::GoldenHour => (
                Vec3::new(-0.78, 0.50, 0.28).normalize(),
                [3.40, 2.15, 1.30],
                [0.07, 0.16, 0.38],
                [0.72, 0.54, 0.44],
                [1.00, 0.66, 0.34],
                1.15,
                0.04,
            ),
            Self::Overcast => (
                Vec3::new(-0.35, 0.35, 0.86).normalize(),
                [1.55, 1.60, 1.66],
                [0.34, 0.40, 0.46],
                [0.58, 0.63, 0.68],
                [0.72, 0.75, 0.78],
                0.35,
                0.30,
            ),
            Self::Dusk => (
                Vec3::new(-0.84, 0.48, 0.14).normalize(),
                [2.20, 1.15, 0.75],
                [0.03, 0.06, 0.18],
                [0.34, 0.28, 0.38],
                [0.95, 0.48, 0.28],
                0.85,
                -0.10,
            ),
        }
    }
}

#[derive(Clone)]
struct SmokePuff {
    pos: Vec3,
    t0: f64,
    size0: f32,
    seed: f32,
}

#[derive(Clone)]
struct ContrailPt {
    pos: Vec3,
    alpha: f32,
}

#[derive(Clone)]
struct BoosterDetach {
    t: f64,
    pos: Vec3,
    f: Vec3,
    r: Vec3,
    u: Vec3,
    vel: Vec3,
}

#[derive(Clone)]
struct BoomPart {
    dir: Vec3,
    spd: f32,
    size: f32,
    hot: bool,
    seed: f32,
}

#[derive(Clone)]
struct ImpactBoom {
    t: f64,
    pos: Vec3,
    parts: Vec<BoomPart>,
}

#[derive(Clone)]
struct PathNode {
    pos: Vec3, // unscaled Z
    stage: String,
}

pub struct Viewer3D {
    pub viewport_id: u64,
    pub label: String,

    // Geographic origin & terrain
    pub origin: Option<(f64, f64)>,
    m_per_lat: f64,
    m_per_lon: f64,
    pub patch: Option<TerrainPatch>,
    terrain_version: u64,
    pending_mesh: Option<Arc<(u64, Vec<TerrainVertex>, Vec<u32>, f32)>>,
    uploaded_terrain_ver: Arc<AtomicU64>,
    active_mosaic_id: u64,
    mosaic_loaded_id: u64,
    pending_mosaic: Option<Arc<SatelliteMosaic>>,
    uploaded_mosaic_id: Arc<AtomicU64>,
    terrain_sig: String,

    // Scene data (stored with unscaled Z meters so v_exag adjusts live!)
    pub start_world: Option<Vec3>,
    pub target_world: Option<Vec3>,
    pub pullup_world: Option<Vec3>,
    pub blast_radius_m: f32,
    pub plan_pts: Vec<Vec3>,
    path_nodes: Vec<PathNode>,
    est_pts: Vec<Vec3>,
    compare_pts: Vec<Vec3>,
    pub hover_marker: Option<[f64; 3]>,
    pub current_frame: Option<TelemetryFrame>,

    // Visual settings
    pub camera_mode: CameraMode,
    pub terrain_style: TerrainStyle,
    pub lighting: LightingPreset,
    pub v_exag: f32,
    pub model_scale: f32,
    pub show_terrain: bool,
    pub show_contours: bool,
    pub show_planned: bool,
    pub show_flown: bool,
    pub show_ekf: bool,
    pub show_curtain: bool,
    pub show_markers: bool,
    pub show_effects: bool,
    pub show_layers: bool,
    pub show_settings: bool,

    // Camera state
    user_az: f32,
    world_az: f32,
    el: f32,
    dist: f32,
    target_pos: Vec3, // scaled world Z

    sm_az: f32,
    sm_el: f32,
    sm_dist: f32,
    sm_chase_yaw: f32,
    sm_target: Vec3,
    sm_eye_lift: f32,
    sm_fov_deg: f32,

    // Interpolated vehicle pose (scaled world Z)
    vis_ready: bool,
    vis_pos: Vec3,
    vis_f: Vec3,
    vis_r: Vec3,
    vis_u: Vec3,
    prev_frame: Option<TelemetryFrame>,
    last_frame_at: Instant,
    frame_interval_s: f32,

    // Effects
    detach: Option<BoosterDetach>,
    boom: Option<ImpactBoom>,
    smoke: Vec<SmokePuff>,
    contrail_l: Vec<ContrailPt>,
    contrail_r: Vec<ContrailPt>,
    rng_state: u32,

    started_at: Instant,
    last_tick: Instant,
    last_vp: Mat4,
    last_eye: Vec3,
}

impl Viewer3D {
    pub fn new(viewport_id: u64) -> Self {
        let now = Instant::now();
        Self {
            viewport_id,
            label: "TLAM-01".to_string(),
            origin: None,
            m_per_lat: 111_320.0,
            m_per_lon: 111_320.0,
            patch: None,
            terrain_version: 0,
            pending_mesh: None,
            uploaded_terrain_ver: Arc::new(AtomicU64::new(0)),
            active_mosaic_id: 0,
            mosaic_loaded_id: 0,
            pending_mosaic: None,
            uploaded_mosaic_id: Arc::new(AtomicU64::new(0)),
            terrain_sig: String::new(),
            start_world: None,
            target_world: None,
            pullup_world: None,
            blast_radius_m: 40.0,
            plan_pts: Vec::new(),
            path_nodes: Vec::new(),
            est_pts: Vec::new(),
            compare_pts: Vec::new(),
            hover_marker: None,
            current_frame: None,
            camera_mode: CameraMode::Chase,
            terrain_style: TerrainStyle::Satellite,
            lighting: LightingPreset::Daylight,
            v_exag: 1.5,
            model_scale: 18.0,
            show_terrain: true,
            show_contours: false,
            show_planned: true,
            show_flown: true,
            show_ekf: true,
            show_curtain: false,
            show_markers: true,
            show_effects: true,
            show_layers: false,
            show_settings: false,
            user_az: -0.36,
            world_az: -0.68,
            el: 0.24,
            dist: 360.0,
            target_pos: Vec3::new(0.0, 0.0, 200.0),
            sm_az: -0.68,
            sm_el: 0.24,
            sm_dist: 360.0,
            sm_chase_yaw: 0.0,
            sm_target: Vec3::new(0.0, 0.0, 200.0),
            sm_eye_lift: 0.0,
            sm_fov_deg: 48.0,
            vis_ready: false,
            vis_pos: Vec3::ZERO,
            vis_f: Vec3::Y,
            vis_r: Vec3::X,
            vis_u: Vec3::Z,
            prev_frame: None,
            last_frame_at: now,
            frame_interval_s: 0.10,
            detach: None,
            boom: None,
            smoke: Vec::new(),
            contrail_l: Vec::new(),
            contrail_r: Vec::new(),
            rng_state: 0x1234_5678,
            started_at: now,
            last_tick: now,
            last_vp: Mat4::IDENTITY,
            last_eye: Vec3::new(0.0, -400.0, 200.0),
        }
    }

    fn next_rand(&mut self) -> f32 {
        self.rng_state = self.rng_state.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.rng_state >> 8) as f32 / (1u32 << 24) as f32
    }

    fn set_origin(&mut self, lat: f64, lon: f64) {
        self.origin = Some((lat, lon));
        self.m_per_lon = 111_320.0 * lat.to_radians().cos();
    }

    fn world_unscaled(&mut self, lat: f64, lon: f64, elev_m: f64) -> Vec3 {
        if self.origin.is_none() {
            self.set_origin(lat, lon);
        }
        let (lat0, lon0) = self.origin.unwrap();
        Vec3::new(
            ((lon - lon0) * self.m_per_lon) as f32,
            ((lat - lat0) * self.m_per_lat) as f32,
            elev_m as f32,
        )
    }

    fn scale_z(&self, p: Vec3) -> Vec3 {
        Vec3::new(p.x, p.y, p.z * self.v_exag)
    }

    fn ground_z_scaled(&self, x: f32, y: f32) -> Option<f32> {
        let (lat0, lon0) = self.origin?;
        let patch = self.patch.as_ref()?;
        let lat = lat0 + (y as f64) / self.m_per_lat;
        let lon = lon0 + (x as f64) / self.m_per_lon;
        patch.ground_m_at(lat, lon).map(|z| z * self.v_exag)
    }

    /// Build or refresh the high-resolution focused 3D terrain mesh from memory-mapped DEM
    /// and trigger async satellite mosaic stitching for exact 3D ground texturing!
    pub fn sync_terrain(
        &mut self,
        dem: &DemMmap,
        focus_bounds: Option<&GeoBounds>,
        tile_cache: &mut TileCache,
        resolution: usize,
    ) {
        let bounds = match focus_bounds {
            Some(fb) => fb.padded(0.38, 0.28).clamp_to(&dem.meta.bounds),
            None => dem.meta.bounds.clone(),
        };
        let sig = format!(
            "{}:{:.3}:{:.3}:{:.3}:{:.3}:{}",
            dem.meta.name, bounds.west, bounds.south, bounds.east, bounds.north, resolution
        );
        if sig == self.terrain_sig && self.patch.is_some() {
            if let Some(m) = tile_cache.take_mosaic(self.active_mosaic_id) {
                self.mosaic_loaded_id = m.id;
                self.pending_mosaic = Some(Arc::new(m));
            }
            return;
        }
        self.terrain_sig = sig;

        let (c_lat, c_lon) = bounds.center();
        if self.origin.is_none() {
            self.set_origin(c_lat, c_lon);
        }
        let (lat0, lon0) = self.origin.unwrap();

        let patch = dem.sample_3d_patch(&bounds, resolution);
        let (verts, indices) = build_terrain_mesh(&patch, lat0, lon0);
        let z_min = patch.z_min;
        self.terrain_version += 1;
        let ver = self.terrain_version;
        self.patch = Some(patch);
        self.pending_mesh = Some(Arc::new((ver, verts, indices, z_min)));
        self.pending_mosaic = None;
        self.mosaic_loaded_id = 0;

        // Request crisp stitched Satellite imagery mosaic for the exact terrain bounds!
        let mosaic_id = (self.viewport_id << 32) ^ ver;
        self.active_mosaic_id = mosaic_id;
        let max_tiles = 8;
        tile_cache.request_mosaic(mosaic_id, BasemapProvider::Satellite, bounds, max_tiles);
    }

    pub fn poll_mosaic(&mut self, tile_cache: &mut TileCache) {
        if self.active_mosaic_id != 0 {
            if let Some(m) = tile_cache.take_mosaic(self.active_mosaic_id) {
                self.mosaic_loaded_id = m.id;
                self.pending_mosaic = Some(Arc::new(m));
            }
        }
    }

    pub fn set_endpoints(
        &mut self,
        start: Option<[f64; 3]>,
        target: Option<[f64; 3]>,
        pullup: Option<[f64; 3]>,
        blast_radius_m: f32,
    ) {
        self.blast_radius_m = blast_radius_m.max(5.0);
        if let Some(s) = start {
            if self.origin.is_none() {
                self.set_origin(s[0], s[1]);
            }
            self.start_world = Some(self.world_unscaled(s[0], s[1], s[2]));
        } else {
            self.start_world = None;
        }
        self.target_world = target.map(|t| self.world_unscaled(t[0], t[1], t[2]));
        self.pullup_world = pullup.map(|p| self.world_unscaled(p[0], p[1], p[2]));
    }

    pub fn set_plan(&mut self, traj: Option<&[[f64; 3]]>) {
        self.plan_pts.clear();
        if let Some(pts) = traj {
            if let Some(first) = pts.first() {
                if self.origin.is_none() {
                    self.set_origin(first[0], first[1]);
                }
            }
            let stride = (pts.len() / 500).max(1);
            for (i, p) in pts.iter().enumerate() {
                if i % stride == 0 || i == pts.len() - 1 {
                    let w = self.world_unscaled(p[0], p[1], p[2]);
                    self.plan_pts.push(w);
                }
            }
        }
    }

    pub fn set_compare_frames(&mut self, frames: Option<&[TelemetryFrame]>) {
        self.compare_pts.clear();
        if let Some(fs) = frames {
            let stride = (fs.len() / 450).max(1);
            for (i, f) in fs.iter().enumerate() {
                if i % stride == 0 || i == fs.len() - 1 {
                    let w = self.world_unscaled(f.truth.lat, f.truth.lon, f.truth.alt);
                    self.compare_pts.push(w);
                }
            }
        }
    }

    pub fn reset_flight(&mut self) {
        self.current_frame = None;
        self.prev_frame = None;
        self.last_frame_at = Instant::now();
        self.frame_interval_s = 0.10;
        self.path_nodes.clear();
        self.est_pts.clear();
        self.detach = None;
        self.boom = None;
        self.smoke.clear();
        self.contrail_l.clear();
        self.contrail_r.clear();
        self.vis_ready = false;
        self.sm_eye_lift = 0.0;
    }

    pub fn clear_origin(&mut self) {
        self.origin = None;
        self.terrain_sig.clear();
    }

    pub fn push_frame(&mut self, frame: &TelemetryFrame) {
        let now = Instant::now();
        let prev = self.current_frame.clone();
        if prev.is_some() {
            let dt_arr = now.saturating_duration_since(self.last_frame_at).as_secs_f32();
            if dt_arr > 0.004 && dt_arr < 0.5 {
                self.frame_interval_s = (self.frame_interval_s * 0.75 + dt_arr * 0.25).clamp(0.016, 0.35);
            }
        } else {
            self.frame_interval_s = 0.10;
        }
        self.prev_frame = prev.clone();
        self.current_frame = Some(frame.clone());
        self.last_frame_at = now;

        let raw = self.world_unscaled(frame.truth.lat, frame.truth.lon, frame.truth.alt);
        self.path_nodes.push(PathNode {
            pos: raw,
            stage: frame.stage.clone(),
        });
        let est = self.world_unscaled(frame.est.lat, frame.est.lon, frame.est.alt);
        self.est_pts.push(est);

        let (pos, f, r, u) = self.vehicle_pose(frame);
        if !self.vis_ready {
            self.vis_ready = true;
            self.vis_pos = pos;
            self.vis_f = f;
            self.vis_r = r;
            self.vis_u = u;
            self.sm_chase_yaw = tail_azimuth(f, frame.att.yaw);
            self.sm_target = pos;
            self.target_pos = pos;
        }

        if frame.stage == "BOOST" {
            self.emit_smoke(prev.as_ref(), frame, pos, f);
        } else if frame.stage == "CRUISE" || frame.stage == "TERMINAL" {
            self.emit_contrails(frame, pos, f, r, u);
        }

        if let Some(p) = &prev {
            if p.stage == "BOOST" && frame.stage != "BOOST" {
                self.mark_detach(frame, pos, f, r, u);
            }
            if p.stage != "IMPACT" && frame.stage == "IMPACT" {
                self.mark_boom(frame);
            }
        }
        if matches!(self.camera_mode, CameraMode::Chase | CameraMode::Orbit | CameraMode::Seeker) {
            self.target_pos = pos;
        }
    }

    pub fn set_replay_frames(&mut self, frames: &[TelemetryFrame]) {
        self.path_nodes.clear();
        self.est_pts.clear();
        self.detach = None;
        self.boom = None;
        self.smoke.clear();
        self.contrail_l.clear();
        self.contrail_r.clear();

        let mut prev: Option<&TelemetryFrame> = None;
        for f in frames {
            self.current_frame = Some(f.clone());
            let raw = self.world_unscaled(f.truth.lat, f.truth.lon, f.truth.alt);
            self.path_nodes.push(PathNode {
                pos: raw,
                stage: f.stage.clone(),
            });
            let est_w = self.world_unscaled(f.est.lat, f.est.lon, f.est.alt);
            self.est_pts.push(est_w);
            let (pos, fv, rv, uv) = self.vehicle_pose(f);
            if f.stage == "BOOST" {
                self.emit_smoke(prev, f, pos, fv);
            } else if f.stage == "CRUISE" || f.stage == "TERMINAL" {
                self.emit_contrails(f, pos, fv, rv, uv);
            }
            if let Some(p) = prev {
                if p.stage == "BOOST" && f.stage != "BOOST" {
                    self.mark_detach(f, pos, fv, rv, uv);
                }
                if p.stage != "IMPACT" && f.stage == "IMPACT" {
                    self.mark_boom(f);
                }
            }
            prev = Some(f);
        }

        if let Some(last) = frames.last() {
            let (pos, fv, rv, uv) = self.vehicle_pose(last);
            self.prev_frame = Some(last.clone());
            self.last_frame_at = Instant::now();
            self.vis_ready = true;
            self.vis_pos = pos;
            self.vis_f = fv;
            self.vis_r = rv;
            self.vis_u = uv;
            if matches!(self.camera_mode, CameraMode::Chase | CameraMode::Orbit | CameraMode::Seeker) {
                self.target_pos = pos;
                self.sm_target = pos;
            }
        } else {
            self.prev_frame = None;
            self.vis_ready = false;
        }
    }

    pub fn set_camera_mode(&mut self, mode: CameraMode) {
        self.camera_mode = mode;
        match mode {
            CameraMode::Overview => self.frame_overview(),
            CameraMode::Chase => {
                self.user_az = -0.36;
                self.el = 0.24;
                self.dist = self.dist.clamp(160.0, 950.0);
                if self.dist > 850.0 {
                    self.dist = 360.0;
                }
                if let Some(f) = self.current_frame.clone() {
                    let (pos, _, _, _) = self.vehicle_pose(&f);
                    self.target_pos = pos;
                }
            }
            CameraMode::Orbit => {
                self.el = self.el.clamp(0.12, 1.25);
                if self.dist > 3000.0 {
                    self.dist = 460.0;
                }
            }
            CameraMode::Seeker | CameraMode::Free => {}
        }
    }

    pub fn frame_overview(&mut self) {
        let mut pts: Vec<Vec3> = Vec::new();
        if !self.plan_pts.is_empty() {
            pts.extend(self.plan_pts.iter().map(|&p| self.scale_z(p)));
        }
        if !self.path_nodes.is_empty() {
            let stride = (self.path_nodes.len() / 80).max(1);
            for (i, n) in self.path_nodes.iter().enumerate() {
                if i % stride == 0 {
                    pts.push(self.scale_z(n.pos));
                }
            }
        }
        if let Some(s) = self.start_world {
            pts.push(self.scale_z(s));
        }
        if let Some(t) = self.target_world {
            pts.push(self.scale_z(t));
        }
        if pts.is_empty() {
            if let Some((c_lat, c_lon, mid_z, span_m)) = self.patch.as_ref().map(|patch| {
                let (la, lo) = patch.bounds.center();
                let z = (patch.z_min + patch.z_max) as f64 * 0.5;
                let span = ((patch.bounds.north - patch.bounds.south) * 111_320.0).max(6000.0) as f32;
                (la, lo, z, span)
            }) {
                let mid = self.world_unscaled(c_lat, c_lon, mid_z);
                self.camera_mode = CameraMode::Overview;
                self.target_pos = self.scale_z(mid);
                self.el = 0.58;
                self.dist = (span_m * 0.95).clamp(2500.0, 420_000.0);
                return;
            }
            return;
        }
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for p in pts {
            lo = lo.min(p);
            hi = hi.max(p);
        }
        let mid = (lo + hi) * 0.5;
        let span = (hi.x - lo.x).hypot(hi.y - lo.y).max(2000.0);
        self.camera_mode = CameraMode::Overview;
        self.target_pos = mid;
        self.el = 0.52;
        self.dist = (span * 1.05).clamp(1800.0, 380_000.0);
    }

    pub fn reset_view(&mut self) {
        if self.current_frame.is_some() {
            self.set_camera_mode(CameraMode::Chase);
            if let Some(f) = self.current_frame.clone() {
                let (pos, fv, _, _) = self.vehicle_pose(&f);
                self.sm_target = pos;
                self.sm_chase_yaw = tail_azimuth(fv, f.att.yaw);
                self.sm_az = self.sm_chase_yaw + self.user_az;
                self.sm_eye_lift = 0.0;
            }
        } else {
            self.frame_overview();
        }
    }

    fn vehicle_pose(&mut self, frame: &TelemetryFrame) -> (Vec3, Vec3, Vec3, Vec3) {
        let yaw = (frame.att.yaw as f32).to_radians();
        let pitch = (frame.att.pitch as f32).to_radians();
        let roll = (frame.att.roll as f32).to_radians();
        let f = Vec3::new(pitch.cos() * yaw.sin(), pitch.cos() * yaw.cos(), pitch.sin()).normalize_or_zero();
        // Derive horizontal right vector directly from yaw so pitch crossing ±90°
        // never triggers a 180°/360° gimbal-lock flip.
        let mut r = Vec3::new(yaw.cos(), -yaw.sin(), 0.0);
        let mut u = r.cross(f).normalize_or_zero();
        if roll.abs() > 1e-4 {
            let (c, s) = (roll.cos(), roll.sin());
            let r2 = r * c + u * s;
            let u2 = u * c - r * s;
            r = r2;
            u = u2;
        }
        let raw = self.world_unscaled(frame.truth.lat, frame.truth.lon, frame.truth.alt);
        let mut pos = self.scale_z(raw);
        let aft = if frame.stage == "BOOST" { -NOZZLE_X } else { -TAIL_X };
        let reach = f.z.max(0.0) * aft + (-f.z).max(0.0) * NOSE_X + (1.0 - f.z.abs()) * 1.15 + 0.2;
        if let Some(gz) = self.ground_z_scaled(pos.x, pos.y) {
            let min_z = gz + self.model_scale * reach;
            if pos.z < min_z {
                pos.z = min_z;
            }
        }
        (pos, f, r, u)
    }

    fn emit_smoke(&mut self, prev: Option<&TelemetryFrame>, frame: &TelemetryFrame, pos: Vec3, f: Vec3) {
        let k = self.model_scale;
        let nozzle = pos + f * (NOZZLE_X * k);
        let p_nozzle = if let Some(p) = prev {
            let (pp, pf, _, _) = self.vehicle_pose(p);
            pp + pf * (NOZZLE_X * k)
        } else {
            nozzle
        };
        let dt = prev.map(|p| (frame.t - p.t).max(0.001)).unwrap_or(0.05);
        let n = ((dt * 26.0).round() as usize).clamp(1, 18);
        for i in 0..n {
            let a = (i + 1) as f32 / n as f32;
            let p = p_nozzle.lerp(nozzle, a);
            let jx = (self.next_rand() - 0.5) * 0.26 * k;
            let jy = (self.next_rand() - 0.5) * 0.26 * k;
            let jz = (self.next_rand() - 0.5) * 0.26 * k;
            let s0 = (0.32 + self.next_rand() * 0.24) * k;
            let seed = self.next_rand();
            self.smoke.push(SmokePuff {
                pos: p + Vec3::new(jx, jy, jz),
                t0: frame.t - dt * (1.0 - a as f64),
                size0: s0,
                seed,
            });
        }
        if self.smoke.len() > 1400 {
            let drain = self.smoke.len() - 1400;
            self.smoke.drain(0..drain);
        }
    }

    fn emit_contrails(&mut self, frame: &TelemetryFrame, pos: Vec3, f: Vec3, r: Vec3, u: Vec3) {
        let deploy = if let Some(d) = &self.detach {
            ((frame.t - d.t - 0.5) / 1.4).clamp(0.0, 1.0)
        } else {
            1.0
        };
        if deploy < 0.75 {
            return;
        }
        let k = self.model_scale;
        let to_w = |pt: Vec3| pos + f * (pt.x * k) + r * (pt.y * k) + u * (pt.z * k);
        let intensity = ((frame.att.roll.abs() as f32 / 30.0)
            + if frame.stage == "TERMINAL" { 0.52 } else { 0.24 })
        .clamp(0.22, 1.0);
        self.contrail_l.push(ContrailPt { pos: to_w(WINGTIP_L), alpha: intensity });
        self.contrail_r.push(ContrailPt { pos: to_w(WINGTIP_R), alpha: intensity });
        if self.contrail_l.len() > 80 {
            self.contrail_l.remove(0);
            self.contrail_r.remove(0);
        }
    }

    fn mark_detach(&mut self, frame: &TelemetryFrame, pos: Vec3, f: Vec3, r: Vec3, u: Vec3) {
        let bpos = pos + f * (BOOST_CENTER_X * self.model_scale);
        let vel = Vec3::new(frame.vel.east as f32, frame.vel.north as f32, frame.vel.up as f32);
        self.detach = Some(BoosterDetach { t: frame.t, pos: bpos, f, r, u, vel });
    }

    fn mark_boom(&mut self, frame: &TelemetryFrame) {
        let gnd = frame.truth.ground_alt.unwrap_or(frame.truth.alt).min(frame.truth.alt);
        let raw = self.world_unscaled(frame.truth.lat, frame.truth.lon, gnd);
        let pos = self.scale_z(raw);
        let mut parts = Vec::with_capacity(48);
        for i in 0..48 {
            let az = self.next_rand() * std::f32::consts::TAU;
            let el = self.next_rand() * 0.92 + 0.12;
            parts.push(BoomPart {
                dir: Vec3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin()),
                spd: 0.45 + self.next_rand() * 1.4,
                size: 0.45 + self.next_rand() * 0.85,
                hot: i < 24,
                seed: self.next_rand(),
            });
        }
        self.boom = Some(ImpactBoom { t: frame.t, pos, parts });
    }

    fn resolve_terrain_collision(&mut self, target: Vec3, ideal_eye: Vec3, dist: f32, dt: f32) -> Vec3 {
        let mut eye = ideal_eye;
        let base_clear = (dist * 0.045).max(24.0);
        let pad = (dist * 0.035).max(20.0);
        let mut max_eye_gz = f32::NEG_INFINITY;
        for (ox, oy) in [(0.0, 0.0), (pad, 0.0), (-pad, 0.0), (0.0, pad), (0.0, -pad)] {
            if let Some(gz) = self.ground_z_scaled(eye.x + ox, eye.y + oy) {
                max_eye_gz = max_eye_gz.max(gz);
            }
        }
        let mut needed_lift = 0.0f32;
        if max_eye_gz.is_finite() {
            needed_lift = needed_lift.max((max_eye_gz + base_clear) - eye.z);
        }
        for i in 2..=12 {
            let frac = i as f32 / 12.0;
            let s = target.lerp(eye, frac);
            if let Some(gz) = self.ground_z_scaled(s.x, s.y) {
                let margin = base_clear * (0.4 + 0.6 * frac);
                let deficit = (gz + margin) - s.z;
                if deficit > 0.0 {
                    needed_lift = needed_lift.max(deficit / frac);
                }
            }
        }
        let rate = if needed_lift > self.sm_eye_lift { 20.0 } else { 4.5 };
        let alpha = 1.0 - (-rate * dt).exp();
        self.sm_eye_lift += (needed_lift - self.sm_eye_lift) * alpha;
        let hard_floor = if max_eye_gz.is_finite() {
            max_eye_gz + base_clear * 0.85
        } else {
            f32::NEG_INFINITY
        };
        eye.z = (eye.z + self.sm_eye_lift).max(hard_floor);
        eye
    }

    fn step_camera(&mut self, dt: f32) -> (Vec3, Vec3, Vec3, Vec3) {
        if let Some(frame) = self.current_frame.clone() {
            let (pos1, f1, r1, u1) = self.vehicle_pose(&frame);
            if let Some(prev) = self.prev_frame.clone() {
                let (pos0, f0, r0, u0) = self.vehicle_pose(&prev);
                if (pos1 - pos0).length() < 8000.0 {
                    // Constant-velocity frame-to-frame interpolation eliminates the 10 Hz
                    // surge-and-brake stutter between incoming telemetry packets.
                    let alpha = (Instant::now()
                        .saturating_duration_since(self.last_frame_at)
                        .as_secs_f32()
                        / self.frame_interval_s.max(0.016))
                    .clamp(0.0, 1.0);
                    let f_interp = f0.lerp(f1, alpha).normalize_or_zero();
                    let r_raw = r0.lerp(r1, alpha).normalize_or_zero();
                    let u_interp = r_raw.cross(f_interp).normalize_or_zero();
                    let r_interp = f_interp.cross(u_interp).normalize_or_zero();
                    self.vis_ready = true;
                    self.vis_pos = pos0.lerp(pos1, alpha);
                    if f_interp.length_squared() > 1e-4 && u_interp.length_squared() > 1e-4 {
                        self.vis_f = f_interp;
                        self.vis_r = r_interp;
                        self.vis_u = u_interp;
                    } else {
                        self.vis_f = f1;
                        self.vis_r = r1;
                        self.vis_u = u1;
                    }
                } else {
                    self.vis_ready = true;
                    self.vis_pos = pos1;
                    self.vis_f = f1;
                    self.vis_r = r1;
                    self.vis_u = u1;
                }
            } else {
                self.vis_ready = true;
                self.vis_pos = pos1;
                self.vis_f = f1;
                self.vis_r = r1;
                self.vis_u = u1;
            }
            if matches!(self.camera_mode, CameraMode::Chase | CameraMode::Orbit | CameraMode::Seeker) {
                self.target_pos = self.vis_pos;
            }
        }

        let cam_a = 1.0 - (-14.0 * dt).exp();
        let tgt_a = 1.0 - (-16.0 * dt).exp();
        if self.camera_mode == CameraMode::Chase && self.vis_ready {
            let yaw_deg = self.current_frame.as_ref().map(|f| f.att.yaw).unwrap_or(0.0);
            let tail_az = tail_azimuth(self.vis_f, yaw_deg);
            let d_yaw = wrap_ang(tail_az - self.sm_chase_yaw);
            self.sm_chase_yaw = wrap_ang(self.sm_chase_yaw + d_yaw * (1.0 - (-4.5 * dt).exp()));
            let want_az = wrap_ang(self.sm_chase_yaw + self.user_az);
            self.sm_az = wrap_ang(self.sm_az + wrap_ang(want_az - self.sm_az) * cam_a);
        } else {
            self.sm_az = wrap_ang(self.sm_az + wrap_ang(self.world_az - self.sm_az) * cam_a);
        }
        self.sm_el += (self.el - self.sm_el) * cam_a;
        self.sm_dist += (self.dist - self.sm_dist) * cam_a;
        let tgt_err = (self.target_pos - self.sm_target).length();
        if tgt_err > 25_000.0 || (self.camera_mode == CameraMode::Chase && tgt_err < 120.0) {
            self.sm_target = self.target_pos;
        } else {
            self.sm_target = self.sm_target.lerp(self.target_pos, tgt_a);
        }

        let spd = self.current_frame.as_ref().map(|f| f.vel.ground_speed as f32).unwrap_or(0.0);
        let want_fov = if matches!(self.camera_mode, CameraMode::Chase | CameraMode::Seeker) {
            (46.0 + (spd / 280.0) * 8.0).clamp(46.0, 56.0)
        } else {
            46.0
        };
        self.sm_fov_deg += (want_fov - self.sm_fov_deg) * (1.0 - (-5.0 * dt).exp());

        if self.camera_mode == CameraMode::Seeker && self.vis_ready {
            let k = self.model_scale;
            let mut eye = self.vis_pos + self.vis_f * ((NOSE_X + 0.5) * k) + self.vis_u * (0.55 * k);
            if let Some(gz) = self.ground_z_scaled(eye.x, eye.y) {
                eye.z = eye.z.max(gz + 8.0);
            }
            return (eye, self.vis_f, self.vis_r, self.vis_u);
        }

        let mut look_target = self.sm_target;
        if self.camera_mode == CameraMode::Chase && self.vis_ready {
            let k = self.model_scale;
            look_target += self.vis_f * (k * 1.25) + Vec3::Z * (k * 0.42);
        }

        let dir = Vec3::new(
            self.sm_el.cos() * self.sm_az.cos(),
            self.sm_el.cos() * self.sm_az.sin(),
            self.sm_el.sin(),
        );
        let ideal_eye = look_target + dir * self.sm_dist;
        let eye = self.resolve_terrain_collision(look_target, ideal_eye, self.sm_dist, dt);
        let forward = (look_target - eye).normalize_or_zero();
        let mut right = forward.cross(Vec3::Z).normalize_or_zero();
        if right.length_squared() < 1e-4 {
            right = Vec3::X;
        }
        let mut up = right.cross(forward).normalize_or_zero();

        if self.camera_mode == CameraMode::Chase {
            if let Some(f) = &self.current_frame {
                let bank = (f.att.roll as f32 * 0.12).clamp(-6.0, 6.0).to_radians();
                if bank.abs() > 1e-4 {
                    let (c, s) = (bank.cos(), bank.sin());
                    let r2 = right * c + up * s;
                    let u2 = up * c - right * s;
                    right = r2;
                    up = u2;
                }
            }
        }
        (eye, forward, right, up)
    }

    /// Render the interactive 3D viewport into `ui` (takes full available rect).
    pub fn show(&mut self, ui: &mut egui::Ui, p: &Palette) {
        let rect = ui.available_rect_before_wrap();
        if rect.width() < 16.0 || rect.height() < 16.0 {
            return;
        }

        let response = ui.allocate_rect(rect, Sense::click_and_drag());

        // Handle smooth camera mouse & keyboard interaction
        if response.dragged_by(egui::PointerButton::Primary) {
            let delta = response.drag_delta();
            if self.camera_mode == CameraMode::Seeker {
                self.set_camera_mode(CameraMode::Chase);
            }
            if self.camera_mode == CameraMode::Chase {
                self.user_az = wrap_ang(self.user_az - delta.x * 0.006);
            } else {
                self.world_az = wrap_ang(self.world_az - delta.x * 0.006);
            }
            self.el = (self.el + delta.y * 0.0055).clamp(0.05, 1.44);
        }
        if response.dragged_by(egui::PointerButton::Secondary)
            || response.dragged_by(egui::PointerButton::Middle)
        {
            let delta = response.drag_delta();
            if matches!(self.camera_mode, CameraMode::Chase | CameraMode::Seeker) {
                self.camera_mode = CameraMode::Free;
            }
            let pan_scale = (self.sm_dist * 0.0014).max(1.0);
            let fwd_xy = Vec3::new(-self.sm_az.cos(), -self.sm_az.sin(), 0.0).normalize_or_zero();
            let right_xy = Vec3::new(fwd_xy.y, -fwd_xy.x, 0.0);
            self.target_pos += right_xy * (-delta.x * pan_scale) + fwd_xy * (delta.y * pan_scale);
        }
        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.1 {
                if self.camera_mode == CameraMode::Seeker {
                    self.set_camera_mode(CameraMode::Chase);
                }
                let factor = (1.0 - scroll * 0.0022).clamp(0.7, 1.35);
                self.dist = (self.dist * factor).clamp(80.0, 520_000.0);
            }
        }
        if self.camera_mode == CameraMode::Free && response.hovered() {
            let step = (self.sm_dist * 0.02).max(12.0);
            let fwd = Vec3::new(-self.sm_az.cos(), -self.sm_az.sin(), 0.0).normalize_or_zero();
            let right = Vec3::new(fwd.y, -fwd.x, 0.0);
            ui.input(|i| {
                if i.key_down(egui::Key::W) { self.target_pos += fwd * step; }
                if i.key_down(egui::Key::S) { self.target_pos -= fwd * step; }
                if i.key_down(egui::Key::D) { self.target_pos += right * step; }
                if i.key_down(egui::Key::A) { self.target_pos -= right * step; }
                if i.key_down(egui::Key::E) { self.target_pos.z += step * 0.6; }
                if i.key_down(egui::Key::Q) { self.target_pos.z -= step * 0.6; }
            });
        }

        let now = Instant::now();
        let dt = (now - self.last_tick).as_secs_f32().clamp(0.001, 0.05);
        self.last_tick = now;
        let elapsed = (now - self.started_at).as_secs_f32();

        let (eye, forward, right, up) = self.step_camera(dt);
        let aspect = (rect.width() / rect.height().max(1.0)).max(0.1);
        let fov_y = self.sm_fov_deg.to_radians();
        let near = (self.sm_dist * 0.0025).clamp(1.0, 180.0);
        // Reversed-Z infinite projection: ZERO Z-fighting from 1m to 1000km!
        let proj = Mat4::perspective_infinite_reverse_rh(fov_y, aspect, near);
        let view = Mat4::look_to_rh(eye, forward, up);
        let vp = proj * view;
        self.last_vp = vp;
        self.last_eye = eye;

        let ppp = ui.ctx().pixels_per_point();
        let vp_px = [
            ((rect.width() * ppp).round() as u32).clamp(2, 4096),
            ((rect.height() * ppp).round() as u32).clamp(2, 2560),
        ];
        let packet = self.build_draw_packet(vp_px, eye, forward, right, up, vp, fov_y, aspect, elapsed);

        // Request continuous smooth repaint for ocean ripples, clouds, and camera damping
        ui.ctx().request_repaint();

        let callback = egui_wgpu::Callback::new_paint_callback(rect, Render3dCallback { packet });
        ui.painter().add(callback);

        // Crisp 2D vector markers, hover sync pin, Seeker HUD
        self.draw_2d_overlay(ui.painter().with_clip_rect(rect), rect, p);

        // Minimal, restrained top-right floating toolbar (Camera + Ground Style + Settings)
        self.draw_controls_overlay(ui, rect, p);
    }

    #[allow(clippy::too_many_arguments)]
    fn build_draw_packet(
        &mut self,
        viewport_px: [u32; 2],
        eye: Vec3,
        forward: Vec3,
        right: Vec3,
        up: Vec3,
        vp: Mat4,
        fov_y: f32,
        aspect: f32,
        elapsed: f32,
    ) -> FramePacket {
        let (sun_dir, sun_col, zenith, horizon, sun_tint, sun_int, amb_boost) = self.lighting.params();
        // Keep zoomed-out / high-altitude views 100% crisp and fog-free;
        // only allow subtle far-horizon atmospheric depth at low grazing angles.
        let zoom_t = ((self.sm_dist - 4_500.0) / 14_000.0).clamp(0.0, 1.0);
        let zoom_fade = 1.0 - zoom_t * zoom_t * (3.0 - 2.0 * zoom_t);
        let pitch_t = ((self.sm_el - 0.16) / 0.28).clamp(0.0, 1.0);
        let pitch_fade = 1.0 - pitch_t * pitch_t * (3.0 - 2.0 * pitch_t);
        let fog_density = (zoom_fade * pitch_fade) / 360_000.0;

        // Dynamic point light (boost flame or impact fireball)
        let mut light_pos_rad = [0.0f32; 4];
        let mut light_col = [0.0f32; 4];
        if let Some(frame) = &self.current_frame {
            if self.vis_ready && self.show_effects {
                if frame.stage == "BOOST" {
                    let flick = 0.86 + 0.14 * (elapsed * 55.0).sin();
                    let lp = self.vis_pos + self.vis_f * (NOZZLE_X * self.model_scale);
                    light_pos_rad = [lp.x, lp.y, lp.z, self.model_scale * 30.0];
                    light_col = [1.85 * flick, 0.94 * flick, 0.36 * flick, 0.0];
                } else if let Some(b) = &self.boom {
                    let bdt = (frame.t - b.t) as f32;
                    if (0.0..2.2).contains(&bdt) {
                        let fade = 1.0 - bdt / 2.2;
                        let lp = b.pos + Vec3::Z * (self.model_scale * 2.0);
                        light_pos_rad = [lp.x, lp.y, lp.z, self.model_scale * (18.0 + bdt * 24.0)];
                        light_col = [3.2 * fade, 1.5 * fade, 0.5 * fade, 0.0];
                    }
                }
            }
        }

        let (z_min, z_max) = self
            .patch
            .as_ref()
            .map(|p| (p.z_min, p.z_max))
            .unwrap_or((0.0, 2000.0));
        let contour_step = ((z_max - z_min.max(0.0)) / 24.0).clamp(40.0, 250.0);

        let sky = SkyUniforms {
            cam_f_tan: [forward.x, forward.y, forward.z, (fov_y * 0.5).tan()],
            cam_r_asp: [right.x, right.y, right.z, aspect],
            cam_u_time: [up.x, up.y, up.z, elapsed],
            sun_int: [sun_dir.x, sun_dir.y, sun_dir.z, sun_int],
            zenith: [zenith[0], zenith[1], zenith[2], 1.0],
            horizon: [horizon[0], horizon[1], horizon[2], 1.0],
            sun_tint: [sun_tint[0], sun_tint[1], sun_tint[2], 1.0],
        };

        let terrain_u = TerrainUniforms {
            vp: vp.to_cols_array_2d(),
            cam_pos_exag: [eye.x, eye.y, eye.z, self.v_exag],
            sun_dir_time: [sun_dir.x, sun_dir.y, sun_dir.z, elapsed],
            fog_col_dens: [horizon[0], horizon[1], horizon[2], fog_density],
            sun_col_amb: [sun_col[0], sun_col[1], sun_col[2], amb_boost],
            light_pos_rad,
            light_col,
            merc_bounds: [0.0, 0.0, 1.0, 1.0], // patched in prepare() from uploaded GPU satellite mosaic
            elev_params: [z_min, z_max, contour_step, 0.0],
            mode_flags: [
                self.terrain_style as u32 as f32,
                if self.show_contours { 1.0 } else { 0.0 },
                0.0,
                0.0,
            ],
        };

        // --- Vehicle mesh draw calls ---
        let mut mesh_draws: Vec<(MeshKind, MeshUniforms)> = Vec::new();
        let mk_mesh_u = |model: Mat4, emissive: f32, alpha: f32, rough: f32, metal: f32| MeshUniforms {
            vp: vp.to_cols_array_2d(),
            model: model.to_cols_array_2d(),
            sun_dir: [sun_dir.x, sun_dir.y, sun_dir.z, 0.0],
            cam_pos: [eye.x, eye.y, eye.z, 0.0],
            fog_col_dens: [horizon[0], horizon[1], horizon[2], fog_density],
            sun_col: [sun_col[0], sun_col[1], sun_col[2], 0.0],
            params: [emissive, alpha, rough, metal],
            light_pos_rad,
            light_col,
        };

        if let Some(frame) = &self.current_frame {
            if self.vis_ready {
                let hide_self = self.camera_mode == CameraMode::Seeker;
                let destroyed = self.boom.as_ref().map_or(false, |b| {
                    frame.t - b.t > 0.1 && frame.stage == "IMPACT"
                });
                let k = self.model_scale;
                let basis = mat4_basis(self.vis_pos, self.vis_f, self.vis_r, self.vis_u, Vec3::splat(k));

                if !destroyed && !hide_self {
                    mesh_draws.push((MeshKind::Airframe, mk_mesh_u(basis, 0.0, 1.0, 0.32, 0.35)));

                    let mut deploy = if frame.stage == "BOOST" || frame.stage == "PRE_LAUNCHED" {
                        0.0f32
                    } else {
                        1.0f32
                    };
                    if let Some(d) = &self.detach {
                        deploy = ((frame.t - d.t - 0.3) / 1.5).clamp(0.0, 1.0) as f32;
                    }
                    let ease = deploy * deploy * (3.0 - 2.0 * deploy);
                    let ang = (1.0 - ease) * WING_STOWED_RAD;
                    let piv_r = WING_PIVOT;
                    let piv_l = Vec3::new(WING_PIVOT.x, -WING_PIVOT.y, WING_PIVOT.z);
                    mesh_draws.push((
                        MeshKind::WingR,
                        mk_mesh_u(basis * mat4_pivot_rot_z(piv_r, ang), 0.0, 1.0, 0.32, 0.35),
                    ));
                    mesh_draws.push((
                        MeshKind::WingL,
                        mk_mesh_u(basis * mat4_pivot_rot_z(piv_l, -ang), 0.0, 1.0, 0.32, 0.35),
                    ));
                    if frame.stage == "BOOST" {
                        mesh_draws.push((MeshKind::Booster, mk_mesh_u(basis, 0.0, 1.0, 0.45, 0.25)));
                    }

                    // Engine plume: solid-rocket booster flame during BOOST only
                    // (post-separation CRUISE/TERMINAL is subsonic turbofan-powered -> no visible flame)
                    if self.show_effects && frame.stage == "BOOST" {
                        let flick = 0.86 + 0.16 * (elapsed * 47.0).sin() + 0.09 * (elapsed * 89.0 + 1.7).sin();
                        let fpos = self.vis_pos + self.vis_f * (NOZZLE_X * k);
                        let m_out = mat4_basis(
                            fpos,
                            self.vis_f * (3.0 * flick),
                            self.vis_r * 0.36,
                            self.vis_u * 0.36,
                            Vec3::splat(k),
                        );
                        let m_in = mat4_basis(
                            fpos,
                            self.vis_f * (1.75 * flick),
                            self.vis_r * 0.22,
                            self.vis_u * 0.22,
                            Vec3::splat(k),
                        );
                        mesh_draws.push((MeshKind::FlameOuter, mk_mesh_u(m_out, 1.0, 0.45, 0.5, 0.0)));
                        mesh_draws.push((MeshKind::FlameInner, mk_mesh_u(m_in, 1.0, 0.88, 0.5, 0.0)));
                    }
                }

                // Separating Mk-111 booster tumbling on ballistic arc
                if let Some(d) = &self.detach {
                    if frame.stage != "BOOST" {
                        let bdt = (frame.t - d.t) as f32;
                        if (0.0..10.0).contains(&bdt) {
                            const G: f32 = 9.80665;
                            const DRAG_TAU: f32 = 2.2;
                            let hf = DRAG_TAU * (1.0 - (-bdt / DRAG_TAU).exp());
                            let bpos = Vec3::new(
                                d.pos.x + d.vel.x * hf,
                                d.pos.y + d.vel.y * hf,
                                d.pos.z + (d.vel.z * bdt - 0.5 * G * bdt * bdt) * self.v_exag,
                            );
                            let ang = 1.8 * bdt;
                            let f2 = d.f * ang.cos() + d.u * ang.sin();
                            let u2 = d.u * ang.cos() - d.f * ang.sin();
                            let recenter = Mat4::from_translation(Vec3::new(-BOOST_CENTER_X, 0.0, 0.0));
                            let m = mat4_basis(bpos, f2, d.r, u2, Vec3::splat(k)) * recenter;
                            let alpha = if bdt < 6.0 { 1.0 } else { (1.0 - (bdt - 6.0) / 4.0).clamp(0.0, 1.0) };
                            mesh_draws.push((MeshKind::BoosterAlpha, mk_mesh_u(m, 0.0, alpha, 0.45, 0.25)));
                        }
                    }
                }
            }
        }

        // --- 3D Ribbons & Volumetric Sprites ---
        let mut ribbons: Vec<EffectVertex> = Vec::new();
        let mut puffs_alpha: Vec<EffectVertex> = Vec::new();
        let mut puffs_add: Vec<EffectVertex> = Vec::new();
        let mut rings_add: Vec<EffectVertex> = Vec::new();

        let dist_w = (self.sm_dist * 0.0046).clamp(2.2, 360.0);

        // 1. Planned route ribbon (solid cobalt 3D trajectory + optional clearance curtain)
        if self.show_planned && self.plan_pts.len() > 1 {
            let mut lifted: Vec<Vec3> = Vec::with_capacity(self.plan_pts.len());
            for &pt in &self.plan_pts {
                let gz = self.ground_z_scaled(pt.x, pt.y).unwrap_or(pt.z * self.v_exag);
                lifted.push(Vec3::new(pt.x, pt.y, (pt.z * self.v_exag).max(gz) + 45.0 * self.v_exag));
            }
            push_ribbon(&mut ribbons, &lifted, eye, |_| dist_w * 0.85, |_| [0.34, 0.58, 0.97, 0.88], false);

            if self.show_curtain {
                for w in lifted.windows(2) {
                    let g0 = self.ground_z_scaled(w[0].x, w[0].y).unwrap_or(w[0].z - 45.0);
                    let g1 = self.ground_z_scaled(w[1].x, w[1].y).unwrap_or(w[1].z - 45.0);
                    let b0 = Vec3::new(w[0].x, w[0].y, g0);
                    let b1 = Vec3::new(w[1].x, w[1].y, g1);
                    let c_top = [0.34, 0.58, 0.97, 0.22];
                    let c_bot = [0.34, 0.58, 0.97, 0.04];
                    push_quad_verts(&mut ribbons, w[0], w[1], b1, b0, c_top, c_top, c_bot, c_bot);
                }
            }
        }

        // 2. Flown stage-colored 3D trajectory ribbon
        if self.show_flown && self.path_nodes.len() > 1 {
            let stride = (self.path_nodes.len() / 600).max(1);
            let mut pts = Vec::new();
            let mut cols = Vec::new();
            for (i, n) in self.path_nodes.iter().enumerate() {
                if i % stride == 0 || i == self.path_nodes.len() - 1 {
                    let mut sp = self.scale_z(n.pos);
                    if let Some(gz) = self.ground_z_scaled(sp.x, sp.y) {
                        sp.z = sp.z.max(gz + 8.0);
                    }
                    pts.push(sp);
                    cols.push(stage_rgb(&n.stage));
                }
            }
            if self.vis_ready {
                pts.push(self.vis_pos);
                cols.push(stage_rgb(
                    self.current_frame.as_ref().map(|f| f.stage.as_str()).unwrap_or("CRUISE"),
                ));
            }
            push_ribbon(&mut ribbons, &pts, eye, |_| dist_w * 1.15, |i| {
                let c = cols[i.min(cols.len() - 1)];
                [c[0], c[1], c[2], 0.95]
            }, false);
        }

        // 3. EKF Estimated 3D track (solid warm amber ribbon, toggleable)
        if self.show_ekf && self.est_pts.len() > 1 {
            let stride = (self.est_pts.len() / 450).max(1);
            let mut pts = Vec::new();
            for (i, &p) in self.est_pts.iter().enumerate() {
                if i % stride == 0 || i == self.est_pts.len() - 1 {
                    let mut sp = self.scale_z(p);
                    if let Some(gz) = self.ground_z_scaled(sp.x, sp.y) {
                        sp.z = sp.z.max(gz + 10.0);
                    }
                    pts.push(sp);
                }
            }
            push_ribbon(&mut ribbons, &pts, eye, |_| dist_w * 0.68, |_| [0.95, 0.72, 0.28, 0.80], false);
        }

        // 4. Secondary comparison flight track (in Final Report comparison mode)
        if self.compare_pts.len() > 1 {
            let pts: Vec<Vec3> = self.compare_pts.iter().map(|&p| self.scale_z(p)).collect();
            push_ribbon(&mut ribbons, &pts, eye, |_| dist_w * 0.85, |_| [0.85, 0.49, 0.88, 0.82], false);
        }

        // 5. Wingtip contrails & vertical AGL drop indicator
        if self.show_effects && self.camera_mode != CameraMode::Seeker {
            for trail in [&self.contrail_l, &self.contrail_r] {
                if trail.len() > 1 {
                    let n = trail.len() as f32;
                    let pts: Vec<Vec3> = trail.iter().map(|c| c.pos).collect();
                    let k = self.model_scale;
                    push_ribbon(
                        &mut ribbons,
                        &pts,
                        eye,
                        |i| k * (0.04 + 0.13 * (1.0 - i as f32 / n)),
                        |i| {
                            let f = i as f32 / (n - 1.0).max(1.0);
                            [0.92, 0.96, 1.0, f * f * 0.34 * trail[i.min(trail.len() - 1)].alpha]
                        },
                        false,
                    );
                }
            }
        }

        // Target blast-radius ring cleanly projected onto ground terrain!
        if self.show_markers {
            if let Some(t) = self.target_world {
                let gz = self.ground_z_scaled(t.x, t.y).unwrap_or(t.z * self.v_exag);
                let r = self.blast_radius_m.max(dist_w * 4.0);
                push_sprite_quad(
                    &mut rings_add,
                    Vec3::new(t.x, t.y, gz + 4.0),
                    Vec3::new(r, 0.0, 0.0),
                    Vec3::new(0.0, r, 0.0),
                    [0.95, 0.36, 0.32, 0.72],
                );
            }
        }

        // Vehicle AGL line, shadow, smoke, detonation
        if let Some(frame) = &self.current_frame {
            if self.vis_ready {
                let destroyed = self.boom.as_ref().map_or(false, |b| {
                    frame.t - b.t > 0.1 && frame.stage == "IMPACT"
                });
                let k = self.model_scale;
                if !destroyed {
                    if let Some(gz) = self.ground_z_scaled(self.vis_pos.x, self.vis_pos.y) {
                        if self.camera_mode != CameraMode::Seeker && self.vis_pos.z > gz + 5.0 {
                            let g_pt = Vec3::new(self.vis_pos.x, self.vis_pos.y, gz + 2.0);
                            push_ribbon(
                                &mut ribbons,
                                &[self.vis_pos, g_pt],
                                eye,
                                |_| (dist_w * 0.25).max(1.0),
                                |i| if i == 0 { [0.42, 0.82, 0.98, 0.50] } else { [0.42, 0.82, 0.98, 0.16] },
                                false,
                            );
                        }
                        let agl_w = ((self.vis_pos.z - gz) / self.v_exag).max(0.0);
                        let srad = k * 1.4 * (1.0 + agl_w / 3600.0);
                        let sa = (0.42 - agl_w / 5400.0).clamp(0.05, 0.42);
                        push_sprite_quad(
                            &mut puffs_alpha,
                            Vec3::new(self.vis_pos.x, self.vis_pos.y, gz + 2.0),
                            Vec3::new(srad, 0.0, 0.0),
                            Vec3::new(0.0, srad * 0.65, 0.0),
                            [0.0, 0.0, 0.0, sa],
                        );
                        let ring_r = k * 1.25;
                        let rcol = if frame.stage == "TERMINAL" {
                            [0.98, 0.36, 0.32, 0.55]
                        } else {
                            [0.36, 0.84, 0.98, 0.40]
                        };
                        push_sprite_quad(
                            &mut rings_add,
                            Vec3::new(self.vis_pos.x, self.vis_pos.y, gz + 3.0),
                            Vec3::new(ring_r, 0.0, 0.0),
                            Vec3::new(0.0, ring_r, 0.0),
                            rcol,
                        );
                    }

                    if self.show_effects && self.camera_mode != CameraMode::Seeker {
                        if frame.stage == "BOOST" {
                            let fpos = self.vis_pos + self.vis_f * (NOZZLE_X * k);
                            let flick = 0.84 + 0.16 * (elapsed * 61.0).sin();
                            push_billboard(&mut puffs_add, fpos, right, up, k * 1.3 * flick, [1.0, 0.56, 0.20, 0.62]);
                            push_billboard(&mut puffs_add, fpos, right, up, k * 0.52, [1.0, 0.95, 0.78, 0.88]);
                        }
                    }
                }

                if self.show_effects {
                    // Booster smoke plume
                    const SMOKE_LIFE: f64 = 11.0;
                    for s in &self.smoke {
                        let age = frame.t - s.t0;
                        if !(0.0..=SMOKE_LIFE).contains(&age) {
                            continue;
                        }
                        let g = (age / SMOKE_LIFE) as f32;
                        let rad = s.size0 * (1.0 + g * 5.6);
                        let rise = 5.5 * age as f32 * self.v_exag * (0.4 + s.seed * 0.5);
                        let drift = 2.8 * age as f32;
                        let a = 0.32 * (1.0 - g) * (1.0 - g);
                        let grey = 0.70 + 0.18 * s.seed;
                        let p = s.pos + Vec3::new(drift * (s.seed - 0.5), drift * (0.5 - s.seed), rise);
                        push_billboard(&mut puffs_alpha, p, right, up, rad, [grey, grey, grey, a]);
                    }

                    // Impact detonation flash + shockwave + fireball + smoke
                    if let Some(b) = &self.boom {
                        let dt_b = (frame.t - b.t) as f32;
                        let gz_e = self.ground_z_scaled(b.pos.x, b.pos.y).unwrap_or(b.pos.z);
                        let bpos = Vec3::new(b.pos.x, b.pos.y, b.pos.z.max(gz_e));
                        if (0.0..4.5).contains(&dt_b) {
                            if dt_b < 0.48 {
                                push_billboard(
                                    &mut puffs_add,
                                    bpos + Vec3::Z * (k * 0.8),
                                    right,
                                    up,
                                    k * (2.4 + 15.0 * dt_b),
                                    [1.0, 0.94, 0.78, 0.92 * (1.0 - dt_b / 0.48)],
                                );
                            }
                            if dt_b < 1.35 {
                                let sg = dt_b / 1.35;
                                let srad = k * (1.5 + 18.0 * sg.powf(0.68));
                                push_sprite_quad(
                                    &mut rings_add,
                                    bpos + Vec3::Z * 4.0,
                                    Vec3::new(srad, 0.0, 0.0),
                                    Vec3::new(0.0, srad, 0.0),
                                    [1.0, 0.78, 0.46, 0.80 * (1.0 - sg)],
                                );
                            }
                            for pt in &b.parts {
                                let reach = 1.0 - (-dt_b * 1.85).exp();
                                let c = bpos + pt.dir * (pt.spd * k * 2.6 * reach);
                                if pt.hot && dt_b < 1.85 {
                                    let g = dt_b / 1.85;
                                    push_billboard(
                                        &mut puffs_add,
                                        c,
                                        right,
                                        up,
                                        k * pt.size * (0.55 + 1.5 * g),
                                        [1.0, 0.48 + 0.42 * (1.0 - g), 0.12, 0.60 * (1.0 - g)],
                                    );
                                } else if !pt.hot {
                                    let g = ((dt_b - 0.14) / 4.2).clamp(0.0, 1.0);
                                    if g < 1.0 {
                                        let dark = 0.16 + 0.22 * pt.seed;
                                        push_billboard(
                                            &mut puffs_alpha,
                                            c + Vec3::Z * (k * dt_b * 1.1),
                                            right,
                                            up,
                                            k * pt.size * (0.75 + 2.6 * g),
                                            [dark, dark, dark, 0.56 * (1.0 - g)],
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Retain CPU-side mesh & satellite mosaic until Render3dCallback::prepare() confirms
        // GPU upload (egui multi-pass layout discards can drop a paint callback before prepare()).
        let gpu_ver = self.uploaded_terrain_ver.load(Ordering::Acquire);
        if self.terrain_version != 0 && gpu_ver == self.terrain_version {
            self.pending_mesh = None;
        }
        let gpu_mos = self.uploaded_mosaic_id.load(Ordering::Acquire);
        if self.mosaic_loaded_id != 0
            && gpu_mos == self.mosaic_loaded_id
            && gpu_ver == self.terrain_version
        {
            self.pending_mosaic = None;
        }

        FramePacket {
            viewport_id: self.viewport_id,
            viewport_px,
            sky,
            terrain_u,
            show_terrain: self.show_terrain,
            pending_mesh: self.pending_mesh.clone(),
            pending_mosaic: self.pending_mosaic.clone(),
            uploaded_terrain_ver: self.uploaded_terrain_ver.clone(),
            uploaded_mosaic_id: self.uploaded_mosaic_id.clone(),
            mesh_draws,
            vp: vp.to_cols_array_2d(),
            ribbons,
            puffs_alpha,
            puffs_add,
            rings_add,
        }
    }

    fn project(&self, w: Vec3, rect: Rect) -> Option<Pos2> {
        let clip = self.last_vp * Vec4::new(w.x, w.y, w.z, 1.0);
        if clip.w <= 0.001 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        if ndc.x < -1.15 || ndc.x > 1.15 || ndc.y < -1.15 || ndc.y > 1.15 {
            return None;
        }
        let x = rect.left() + (ndc.x * 0.5 + 0.5) * rect.width();
        let y = rect.top() + (0.5 - ndc.y * 0.5) * rect.height();
        Some(Pos2::new(x, y))
    }

    fn draw_2d_overlay(&self, painter: egui::Painter, rect: Rect, p: &Palette) {
        let draw_pin = |world_opt: Option<Vec3>, color: Color32, label: &str| {
            let Some(w) = world_opt else { return };
            let gz = self.ground_z_scaled(w.x, w.y).unwrap_or(w.z * self.v_exag);
            let anchor = Vec3::new(w.x, w.y, (w.z * self.v_exag).max(gz));
            let top = anchor + Vec3::Z * (self.sm_dist * 0.035).clamp(18.0, 1200.0);
            if let (Some(p0), Some(p1)) = (self.project(anchor, rect), self.project(top, rect)) {
                painter.line_segment([p0, p1], Stroke::new(1.5, color.gamma_multiply(0.85)));
                painter.circle_filled(p0, 3.5, color);
                painter.circle_filled(p1, 4.5, color);
                painter.circle_stroke(p1, 4.5, Stroke::new(1.5, Color32::from_rgb(16, 20, 26)));
                draw_tag(&painter, p1 + Vec2::new(8.0, -9.0), label, color);
            }
        };

        if self.show_markers {
            draw_pin(self.start_world, p.launch, "Launch");
            draw_pin(self.target_world, p.target, "Target");
            draw_pin(self.pullup_world, p.terminal, "Pull-up");
        }

        // Profile hover-sync marker in 3D space!
        if let Some(hm) = self.hover_marker {
            if let Some((lat0, lon0)) = self.origin {
                let x = ((hm[1] - lon0) * self.m_per_lon) as f32;
                let y = ((hm[0] - lat0) * self.m_per_lat) as f32;
                let gz = self.ground_z_scaled(x, y).unwrap_or(hm[2] as f32 * self.v_exag);
                let w = Vec3::new(x, y, gz + 45.0 * self.v_exag);
                if let Some(sp) = self.project(w, rect) {
                    painter.circle_filled(sp, 5.5, p.warn);
                    painter.circle_stroke(sp, 8.0, Stroke::new(1.5, p.warn));
                }
            }
        }

        // Missile callout tag when zoomed out
        if let Some(frame) = &self.current_frame {
            if self.vis_ready
                && self.camera_mode != CameraMode::Seeker
                && (self.sm_dist > 1100.0 || self.camera_mode == CameraMode::Overview)
            {
                if let Some(sp) = self.project(self.vis_pos, rect) {
                    let col = p.stage_color(&frame.stage);
                    draw_tag(&painter, sp + Vec2::new(12.0, -10.0), &self.label, col);
                }
            }
        }

        // Crisp onboard Seeker HUD reticle
        if self.camera_mode == CameraMode::Seeker {
            self.draw_seeker_hud(&painter, rect, p);
        }

        // Compact bottom-left telemetry pill when flying (clean dark translucent chip)
        if let Some(frame) = &self.current_frame {
            let agl_txt = frame
                .truth
                .agl
                .map(|a| format!("{a:.0} m"))
                .unwrap_or_else(|| "—".into());
            let mach = frame.vel.ground_speed / 340.3;
            let txt = format!(
                "{}  ·  ALT {:.0} m  ·  AGL {}  ·  SPD {:.0} m/s (M {:.2})",
                frame.stage, frame.truth.alt, agl_txt, frame.vel.ground_speed, mach
            );
            let pos = Pos2::new(rect.left() + 10.0, rect.bottom() - 28.0);
            draw_hud_bar(&painter, pos, &txt);
        } else if self.patch.is_none() {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "Select a DEM tile to view 3D terrain",
                FontId::proportional(13.0),
                p.ink_muted,
            );
        }

        // Subtle streaming indicator while high-res satellite texture downloads
        if self.active_mosaic_id != 0
            && self.mosaic_loaded_id != self.active_mosaic_id
            && matches!(self.terrain_style, TerrainStyle::Satellite | TerrainStyle::Hybrid)
        {
            let txt = "Streaming satellite imagery…";
            let galley = painter.layout_no_wrap(txt.to_string(), FontId::monospace(10.5), Color32::from_rgb(200, 212, 228));
            let pos = Pos2::new(rect.right() - galley.size().x - 24.0, rect.bottom() - 28.0);
            draw_hud_bar(&painter, pos, txt);
        }
    }

    fn draw_seeker_hud(&self, painter: &egui::Painter, rect: Rect, p: &Palette) {
        let c = rect.center();
        let stage = self.current_frame.as_ref().map(|f| f.stage.as_str()).unwrap_or("");
        let col = if stage == "TERMINAL" || stage == "IMPACT" {
            p.terminal
        } else {
            Color32::from_rgb(82, 232, 168)
        };
        let st = Stroke::new(1.5, col);
        // Center boresight reticle
        painter.circle_stroke(c, 16.0, st);
        painter.line_segment([c + Vec2::new(-32.0, 0.0), c + Vec2::new(-16.0, 0.0)], st);
        painter.line_segment([c + Vec2::new(16.0, 0.0), c + Vec2::new(32.0, 0.0)], st);
        painter.line_segment([c + Vec2::new(0.0, -28.0), c + Vec2::new(0.0, -16.0)], st);
        painter.line_segment([c + Vec2::new(0.0, 16.0), c + Vec2::new(0.0, 28.0)], st);

        // Target diamond box if visible in seeker FOV
        if let Some(tw) = self.target_world {
            let gz = self.ground_z_scaled(tw.x, tw.y).unwrap_or(tw.z * self.v_exag);
            if let Some(tp) = self.project(Vec3::new(tw.x, tw.y, gz), rect) {
                let d = 11.0;
                let pts = [
                    tp + Vec2::new(0.0, -d),
                    tp + Vec2::new(d, 0.0),
                    tp + Vec2::new(0.0, d),
                    tp + Vec2::new(-d, 0.0),
                    tp + Vec2::new(0.0, -d),
                ];
                painter.add(egui::Shape::line(pts.to_vec(), Stroke::new(1.5, p.target)));
                if let Some(f) = &self.current_frame {
                    if let Some(rem) = f.progress.to_target_m {
                        painter.text(
                            tp + Vec2::new(0.0, d + 10.0),
                            egui::Align2::CENTER_TOP,
                            format!("TGT {}", fmt_dist(rem)),
                            FontId::monospace(10.5),
                            p.target,
                        );
                    }
                }
            }
        }
    }

    fn draw_controls_overlay(&mut self, ui: &mut egui::Ui, rect: Rect, p: &Palette) {
        let hud_p = Palette::for_mode(crate::models::ThemeMode::Dark);
        let bar_rect = Rect::from_min_max(
            Pos2::new(rect.left() + 10.0, rect.top() + 8.0),
            Pos2::new(rect.right() - 10.0, rect.top() + 42.0),
        );
        ui.scope_builder(egui::UiBuilder::new().max_rect(bar_rect), |ui| {
            ui.horizontal(|ui| {
                egui::Frame::new()
                    .fill(Color32::from_rgba_unmultiplied(16, 20, 27, 218))
                    .stroke(Stroke::new(1.0, Color32::from_rgba_unmultiplied(110, 130, 160, 72)))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(egui::Margin::symmetric(5, 3))
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.x = 2.0;
                        for mode in [
                            CameraMode::Chase,
                            CameraMode::Orbit,
                            CameraMode::Seeker,
                            CameraMode::Overview,
                            CameraMode::Free,
                        ] {
                            if seg_button(ui, &hud_p, mode.label(), self.camera_mode == mode).clicked() {
                                self.set_camera_mode(mode);
                            }
                        }
                    });

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    egui::Frame::new()
                        .fill(Color32::from_rgba_unmultiplied(16, 20, 27, 218))
                        .stroke(Stroke::new(1.0, Color32::from_rgba_unmultiplied(110, 130, 160, 72)))
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(egui::Margin::symmetric(5, 3))
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            if seg_button(ui, &hud_p, "Options", self.show_settings).clicked() {
                                self.show_settings = !self.show_settings;
                                if self.show_settings { self.show_layers = false; }
                            }
                            if seg_button(ui, &hud_p, "Layers", self.show_layers).clicked() {
                                self.show_layers = !self.show_layers;
                                if self.show_layers { self.show_settings = false; }
                            }
                            if seg_button(ui, &hud_p, "Reset", false).clicked() {
                                self.reset_view();
                            }
                            for style in [
                                TerrainStyle::TacticalDark,
                                TerrainStyle::Topo,
                                TerrainStyle::Hybrid,
                                TerrainStyle::Satellite,
                            ] {
                                if seg_button(ui, &hud_p, style.label(), self.terrain_style == style).clicked() {
                                    self.terrain_style = style;
                                }
                            }
                        });
                });
            });
        });

        // Dedicated 3D Layers popover (show/hide planned trajectory, flown path, EKF, markers, terrain)
        if self.show_layers {
            let pop_w = 228.0;
            let pop_rect = Rect::from_min_size(
                Pos2::new((rect.right() - pop_w - 10.0).max(rect.left() + 10.0), rect.top() + 46.0),
                Vec2::new(pop_w, 232.0),
            );
            ui.scope_builder(egui::UiBuilder::new().max_rect(pop_rect), |ui| {
                egui::Frame::new()
                    .fill(p.surface)
                    .stroke(Stroke::new(1.0, p.border_strong))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(egui::Margin::same(10))
                    .show(ui, |ui| {
                        ui.label(egui::RichText::new("3D Layers").size(12.0).strong().color(p.ink));
                        ui.add_space(4.0);
                        ui.checkbox(&mut self.show_planned, "Planned trajectory");
                        ui.checkbox(&mut self.show_flown, "Flown flight path");
                        ui.checkbox(&mut self.show_ekf, "EKF estimated track");
                        ui.checkbox(&mut self.show_curtain, "Corridor clearance curtain");
                        ui.checkbox(&mut self.show_markers, "Launch / Target markers");
                        ui.separator();
                        ui.checkbox(&mut self.show_terrain, "Terrain mesh");
                        ui.checkbox(&mut self.show_contours, "Elevation contours");
                        ui.checkbox(&mut self.show_effects, "Plumes & contrails");
                    });
            });
        }

        // Clean compact 3D scene options panel (lighting & scaling)
        if self.show_settings {
            let pop_w = 248.0;
            let pop_rect = Rect::from_min_size(
                Pos2::new((rect.right() - pop_w - 10.0).max(rect.left() + 10.0), rect.top() + 46.0),
                Vec2::new(pop_w, 152.0),
            );
            ui.scope_builder(egui::UiBuilder::new().max_rect(pop_rect), |ui| {
                egui::Frame::new()
                    .fill(p.surface)
                    .stroke(Stroke::new(1.0, p.border_strong))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(egui::Margin::same(10))
                    .show(ui, |ui| {
                        ui.label(egui::RichText::new("3D Scene Options").size(12.0).strong().color(p.ink));
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Lighting").size(11.5).color(p.ink_muted));
                            egui::ComboBox::from_id_salt(("3d_light", self.viewport_id))
                                .selected_text(self.lighting.label())
                                .width(130.0)
                                .show_ui(ui, |ui| {
                                    for l in [
                                        LightingPreset::Daylight,
                                        LightingPreset::GoldenHour,
                                        LightingPreset::Overcast,
                                        LightingPreset::Dusk,
                                    ] {
                                        ui.selectable_value(&mut self.lighting, l, l.label());
                                    }
                                });
                        });
                        ui.add(egui::Slider::new(&mut self.v_exag, 1.0..=3.0).step_by(0.1).text("Relief scale"));
                        ui.add(egui::Slider::new(&mut self.model_scale, 1.0..=35.0).step_by(1.0).text("Missile scale"));
                    });
            });
        }
    }
}

// --- wgpu Callback Implementation -------------------------------------------

#[derive(Clone, Copy)]
enum MeshKind {
    Airframe,
    WingR,
    WingL,
    Booster,
    BoosterAlpha,
    FlameOuter,
    FlameInner,
}

struct FramePacket {
    viewport_id: u64,
    viewport_px: [u32; 2],
    sky: SkyUniforms,
    terrain_u: TerrainUniforms,
    show_terrain: bool,
    pending_mesh: Option<Arc<(u64, Vec<TerrainVertex>, Vec<u32>, f32)>>,
    pending_mosaic: Option<Arc<SatelliteMosaic>>,
    uploaded_terrain_ver: Arc<AtomicU64>,
    uploaded_mosaic_id: Arc<AtomicU64>,
    mesh_draws: Vec<(MeshKind, MeshUniforms)>,
    vp: [[f32; 4]; 4],
    ribbons: Vec<EffectVertex>,
    puffs_alpha: Vec<EffectVertex>,
    puffs_add: Vec<EffectVertex>,
    rings_add: Vec<EffectVertex>,
}

struct Render3dCallback {
    packet: FramePacket,
}

impl egui_wgpu::CallbackTrait for Render3dCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        screen_descriptor: &egui_wgpu::ScreenDescriptor,
        egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(res) = callback_resources.get_mut::<Gpu3dResources>() else {
            return Vec::new();
        };

        let vp_id = self.packet.viewport_id;
        // Upload terrain mesh if newly generated, and acknowledge once on GPU
        if let Some(mesh_arc) = &self.packet.pending_mesh {
            let (ver, verts, indices, z_min) = mesh_arc.as_ref();
            let need = res.terrains.get(&vp_id).map_or(true, |t| t.version != *ver);
            if need {
                res.upload_terrain(
                    device,
                    queue,
                    vp_id,
                    *ver,
                    verts,
                    indices,
                    *z_min,
                    self.packet.pending_mosaic.as_deref(),
                );
                if let Some(m) = &self.packet.pending_mosaic {
                    self.packet.uploaded_mosaic_id.store(m.id, Ordering::Release);
                }
            }
            self.packet.uploaded_terrain_ver.store(*ver, Ordering::Release);
        }
        if let Some(mosaic) = &self.packet.pending_mosaic {
            if res.terrains.contains_key(&vp_id) {
                res.update_satellite_texture(device, queue, vp_id, mosaic);
                self.packet.uploaded_mosaic_id.store(mosaic.id, Ordering::Release);
            }
        }

        // Exact 1:1 HiDPI physical pixels for the 3D viewport pane
        let _ = screen_descriptor;
        let render_w = self.packet.viewport_px[0].clamp(2, 4096);
        let render_h = self.packet.viewport_px[1].clamp(2, 2560);

        // Prepare effect vertex buffer in one single concatenated upload
        let total_eff = self.packet.ribbons.len()
            + self.packet.puffs_alpha.len()
            + self.packet.puffs_add.len()
            + self.packet.rings_add.len();
        if total_eff > 0 {
            res.ensure_effect_buffer(device, total_eff);
            let mut all = Vec::with_capacity(total_eff);
            all.extend_from_slice(&self.packet.ribbons);
            all.extend_from_slice(&self.packet.puffs_alpha);
            all.extend_from_slice(&self.packet.puffs_add);
            all.extend_from_slice(&self.packet.rings_add);
            queue.write_buffer(&res.dyn_effect_vbo, 0, bytemuck::cast_slice(&all));
        }

        // Prepare uniforms
        queue.write_buffer(&res.sky_ubuf, 0, bytemuck::bytes_of(&self.packet.sky));

        let (has_sat, merc_bounds) = res
            .terrains
            .get(&vp_id)
            .map(|t| (t.has_sat, t.merc_bounds))
            .unwrap_or((false, [0.0, 0.0, 1.0, 1.0]));

        let mut tu_main = self.packet.terrain_u;
        tu_main.merc_bounds = merc_bounds;
        tu_main.elev_params[3] = if has_sat { 1.0 } else { 0.0 };
        tu_main.mode_flags[2] = 0.0;
        queue.write_buffer(&res.terrain_ubuf_main, 0, bytemuck::bytes_of(&tu_main));

        let mut tu_apron = tu_main;
        tu_apron.mode_flags[2] = 1.0;
        queue.write_buffer(&res.terrain_ubuf_apron, 0, bytemuck::bytes_of(&tu_apron));

        // Create temporary per-draw mesh bind groups (typically <= 8 draws per frame)
        let mesh_bgs: Vec<(MeshKind, wgpu::BindGroup)> = self
            .packet
            .mesh_draws
            .iter()
            .map(|(kind, u)| {
                let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("mesh_u"),
                    contents: bytemuck::bytes_of(u),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("mesh_bg"),
                    layout: &res.mesh_bgl,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buf.as_entire_binding(),
                    }],
                });
                (*kind, bg)
            })
            .collect();

        let mk_eff_bg = |mode: f32| {
            let eu = EffectUniforms {
                vp: self.packet.vp,
                mode_pad: [mode, 0.0, 0.0, 0.0],
            };
            let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("eff_u"),
                contents: bytemuck::bytes_of(&eu),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("eff_bg"),
                layout: &res.effect_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buf.as_entire_binding(),
                }],
            })
        };
        let eff_bg_ribbon = mk_eff_bg(0.0);
        let eff_bg_puff = mk_eff_bg(1.0);
        let eff_bg_ring = mk_eff_bg(2.0);

        res.ensure_viewport(device, vp_id, render_w, render_h);
        let target = res.viewports.get(&vp_id).unwrap();

        {
            let mut pass = egui_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("viewer3d_offscreen_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.msaa_view,
                    resolve_target: Some(&target.resolve_view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.05, g: 0.07, b: 0.11, a: 1.0 }),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &target.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        // Reversed-Z: clear depth to 0.0 (infinity)
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            // 1. Sky dome
            pass.set_pipeline(&res.sky_pipeline);
            pass.set_bind_group(0, &res.sky_bg, &[]);
            pass.draw(0..3, 0..1);

            // 2. Horizon apron + DEM satellite-draped terrain
            if self.packet.show_terrain {
                if let Some(terr) = res.terrains.get(&vp_id) {
                    pass.set_pipeline(&res.terrain_pipeline);
                    pass.set_bind_group(0, &res.terrain_bg_apron, &[]);
                    pass.set_bind_group(1, &res.fallback_sat_bg, &[]);
                    pass.set_vertex_buffer(0, terr.apron_vbo.slice(..));
                    pass.set_index_buffer(terr.apron_ibo.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..terr.apron_count, 0, 0..1);

                    pass.set_bind_group(0, &res.terrain_bg_main, &[]);
                    pass.set_bind_group(1, &terr.sat_bg, &[]);
                    pass.set_vertex_buffer(0, terr.vbo.slice(..));
                    pass.set_index_buffer(terr.ibo.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..terr.index_count, 0, 0..1);
                }
            }

            // 3. PBR Missile airframe, folding wings, booster & emissive flames
            for (kind, bg) in &mesh_bgs {
                let (pipe, mesh) = match kind {
                    MeshKind::Airframe => (&res.mesh_pipeline_opaque, &res.mesh_airframe),
                    MeshKind::WingR => (&res.mesh_pipeline_opaque, &res.mesh_wing_r),
                    MeshKind::WingL => (&res.mesh_pipeline_opaque, &res.mesh_wing_l),
                    MeshKind::Booster => (&res.mesh_pipeline_opaque, &res.mesh_booster),
                    MeshKind::BoosterAlpha => (&res.mesh_pipeline_alpha, &res.mesh_booster),
                    MeshKind::FlameOuter => (&res.mesh_pipeline_additive, &res.mesh_flame_outer),
                    MeshKind::FlameInner => (&res.mesh_pipeline_additive, &res.mesh_flame_inner),
                };
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, bg, &[]);
                pass.set_vertex_buffer(0, mesh.vbo.slice(..));
                pass.draw(0..mesh.count, 0..1);
            }

            // 4. Depth-tested 3D ribbons, smoke, shockwave & blast rings
            if total_eff > 0 {
                let mut offset = 0u32;
                let n_rib = self.packet.ribbons.len() as u32;
                let n_pa = self.packet.puffs_alpha.len() as u32;
                let n_padd = self.packet.puffs_add.len() as u32;
                let n_ring = self.packet.rings_add.len() as u32;

                pass.set_vertex_buffer(0, res.dyn_effect_vbo.slice(..));
                if n_rib > 0 {
                    pass.set_pipeline(&res.effect_pipeline_alpha);
                    pass.set_bind_group(0, &eff_bg_ribbon, &[]);
                    pass.draw(offset..offset + n_rib, 0..1);
                    offset += n_rib;
                }
                if n_pa > 0 {
                    pass.set_pipeline(&res.effect_pipeline_alpha);
                    pass.set_bind_group(0, &eff_bg_puff, &[]);
                    pass.draw(offset..offset + n_pa, 0..1);
                    offset += n_pa;
                }
                if n_padd > 0 {
                    pass.set_pipeline(&res.effect_pipeline_additive);
                    pass.set_bind_group(0, &eff_bg_puff, &[]);
                    pass.draw(offset..offset + n_padd, 0..1);
                    offset += n_padd;
                }
                if n_ring > 0 {
                    pass.set_pipeline(&res.effect_pipeline_additive);
                    pass.set_bind_group(0, &eff_bg_ring, &[]);
                    pass.draw(offset..offset + n_ring, 0..1);
                }
            }
        }

        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &egui_wgpu::CallbackResources,
    ) {
        let Some(res) = callback_resources.get::<Gpu3dResources>() else {
            return;
        };
        let Some(target) = res.viewports.get(&self.packet.viewport_id) else {
            return;
        };
        render_pass.set_pipeline(&res.blit_pipeline);
        render_pass.set_bind_group(0, &target.blit_bg, &[]);
        render_pass.draw(0..3, 0..1);
    }
}

// --- Geometry & HUD helpers -------------------------------------------------

fn wrap_ang(a: f32) -> f32 {
    a.sin().atan2(a.cos())
}

fn tail_azimuth(f: Vec3, yaw_deg: f64) -> f32 {
    if f.x.hypot(f.y) > 0.25 {
        (-f.y).atan2(-f.x)
    } else {
        let yaw = (yaw_deg as f32).to_radians();
        (-yaw.cos()).atan2(-yaw.sin())
    }
}

fn mat4_basis(pos: Vec3, f: Vec3, r: Vec3, u: Vec3, s: Vec3) -> Mat4 {
    Mat4::from_cols(
        (f * s.x).extend(0.0),
        (r * s.y).extend(0.0),
        (u * s.z).extend(0.0),
        pos.extend(1.0),
    )
}

fn mat4_pivot_rot_z(pivot: Vec3, ang: f32) -> Mat4 {
    Mat4::from_translation(pivot) * Mat4::from_rotation_z(ang) * Mat4::from_translation(-pivot)
}

fn stage_rgb(stage: &str) -> [f32; 3] {
    match stage {
        "BOOST" => [0.65, 0.48, 0.90],
        "TERMINAL" | "IMPACT" => [0.92, 0.37, 0.34],
        _ => [0.16, 0.76, 0.68],
    }
}

fn push_ribbon<FW, FC>(
    out: &mut Vec<EffectVertex>,
    pts: &[Vec3],
    eye: Vec3,
    width_for: FW,
    color_for: FC,
    dashed: bool,
) where
    FW: Fn(usize) -> f32,
    FC: Fn(usize) -> [f32; 4],
{
    if pts.len() < 2 {
        return;
    }
    for i in 0..pts.len() - 1 {
        if dashed && (i % 3 == 2) {
            continue;
        }
        let p0 = pts[i];
        let p1 = pts[i + 1];
        let seg = p1 - p0;
        if seg.length_squared() < 1e-6 {
            continue;
        }
        let side = seg.cross(eye - p0).normalize_or_zero();
        let w0 = width_for(i);
        let w1 = width_for(i + 1);
        let c0 = color_for(i);
        let c1 = color_for(i + 1);
        let a = p0 + side * w0;
        let b = p0 - side * w0;
        let c = p1 + side * w1;
        let d = p1 - side * w1;
        push_quad_verts(out, a, c, d, b, c0, c1, c1, c0);
    }
}

fn push_quad_verts(
    out: &mut Vec<EffectVertex>,
    a: Vec3,
    b: Vec3,
    c: Vec3,
    d: Vec3,
    ca: [f32; 4],
    cb: [f32; 4],
    cc: [f32; 4],
    cd: [f32; 4],
) {
    out.push(EffectVertex { pos: a.to_array(), uv: [0.0, 0.0], col: ca });
    out.push(EffectVertex { pos: b.to_array(), uv: [1.0, 0.0], col: cb });
    out.push(EffectVertex { pos: c.to_array(), uv: [1.0, 1.0], col: cc });
    out.push(EffectVertex { pos: a.to_array(), uv: [0.0, 0.0], col: ca });
    out.push(EffectVertex { pos: c.to_array(), uv: [1.0, 1.0], col: cc });
    out.push(EffectVertex { pos: d.to_array(), uv: [0.0, 1.0], col: cd });
}

fn push_sprite_quad(out: &mut Vec<EffectVertex>, center: Vec3, ex: Vec3, ey: Vec3, col: [f32; 4]) {
    let p00 = center - ex - ey;
    let p10 = center + ex - ey;
    let p11 = center + ex + ey;
    let p01 = center - ex + ey;
    out.push(EffectVertex { pos: p00.to_array(), uv: [0.0, 1.0], col });
    out.push(EffectVertex { pos: p10.to_array(), uv: [1.0, 1.0], col });
    out.push(EffectVertex { pos: p11.to_array(), uv: [1.0, 0.0], col });
    out.push(EffectVertex { pos: p00.to_array(), uv: [0.0, 1.0], col });
    out.push(EffectVertex { pos: p11.to_array(), uv: [1.0, 0.0], col });
    out.push(EffectVertex { pos: p01.to_array(), uv: [0.0, 0.0], col });
}

fn push_billboard(out: &mut Vec<EffectVertex>, center: Vec3, cam_r: Vec3, cam_u: Vec3, rad: f32, col: [f32; 4]) {
    push_sprite_quad(out, center, cam_r * rad, cam_u * rad, col);
}

fn draw_tag(painter: &egui::Painter, pos: Pos2, text: &str, dot_color: Color32) {
    let galley = painter.layout_no_wrap(text.to_string(), FontId::proportional(11.0), Color32::from_rgb(232, 237, 245));
    let sz = galley.size();
    let rect = Rect::from_min_size(pos, Vec2::new(sz.x + 20.0, sz.y + 6.0));
    painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgba_unmultiplied(15, 19, 26, 224));
    painter.rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(120, 140, 168, 90)),
        egui::StrokeKind::Inside,
    );
    painter.circle_filled(Pos2::new(rect.left() + 7.5, rect.center().y), 2.8, dot_color);
    painter.galley(Pos2::new(rect.left() + 14.0, rect.top() + 3.0), galley, Color32::WHITE);
}

fn draw_hud_bar(painter: &egui::Painter, pos: Pos2, text: &str) {
    let galley = painter.layout_no_wrap(text.to_string(), FontId::monospace(11.0), Color32::from_rgb(225, 232, 242));
    let rect = Rect::from_min_size(pos, galley.size() + Vec2::new(14.0, 6.0));
    painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgba_unmultiplied(14, 18, 25, 220));
    painter.rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(110, 130, 160, 72)),
        egui::StrokeKind::Inside,
    );
    painter.galley(Pos2::new(rect.left() + 7.0, rect.top() + 3.0), galley, Color32::WHITE);
}
