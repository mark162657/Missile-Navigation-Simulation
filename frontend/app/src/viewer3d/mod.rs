pub mod gpu;
pub mod mesh_gen;

use crate::dem_mmap::{DemMmap, TerrainPatch};
use crate::models::{GeoBounds, TelemetryFrame};
use crate::theme::{Palette, seg_button};
use crate::tile_cache::{BasemapProvider, SatelliteMosaic, TileCache};
use crate::viewer3d::gpu::{
    BlitUniforms, EffectUniforms, Gpu3dResources, MeshUniforms, SkyUniforms, TerrainUniforms,
};
use crate::viewer3d::mesh_gen::{
    BOOST_CENTER_X, EffectVertex, FIN_HINGE_X, NOSE_X, NOZZLE_X, TAIL_X, TerrainVertex, WING_PIVOT,
    WING_STOWED_RAD, WINGTIP_L, WINGTIP_R, build_terrain_mesh_with_sun,
};
use eframe::egui::{self, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, Vec2};
use eframe::egui_wgpu;
use eframe::wgpu;
use eframe::wgpu::util::DeviceExt;
use glam::{Mat4, Vec3, Vec4};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

const G_ACCEL: f32 = 9.80665;
const SMOKE_LIFE: f64 = 11.5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraMode {
    Chase,
    Seeker,
    Overview,
}

impl CameraMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Chase => "Chase",
            Self::Seeker => "Seeker",
            Self::Overview => "Overview",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerrainStyle {
    Satellite = 0,
    Terrain = 2,
}

impl TerrainStyle {
    pub fn label(self) -> &'static str {
        match self {
            Self::Satellite => "Satellite",
            Self::Terrain => "Terrain",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MissileLivery {
    BlockVbGray,
    BlockVaBlack,
}

impl MissileLivery {
    pub fn label(self) -> &'static str {
        match self {
            Self::BlockVbGray => "Block Vb Haze Gray",
            Self::BlockVaBlack => "Block Va Stealth Black",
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
    pub fn sun_dir(self) -> Vec3 {
        match self {
            Self::Daylight => Vec3::new(-0.62, 0.48, 0.62).normalize(),
            Self::GoldenHour => Vec3::new(-0.78, 0.50, 0.26).normalize(),
            Self::Overcast => Vec3::new(-0.35, 0.35, 0.86).normalize(),
            Self::Dusk => Vec3::new(-0.84, 0.48, 0.14).normalize(),
        }
    }
    fn params(self) -> (Vec3, [f32; 3], [f32; 3], [f32; 3], [f32; 3], f32, f32) {
        // (sun_dir, sun_col, zenith, horizon, sun_tint, sun_intensity, ambient_boost) in linear HDR
        match self {
            Self::Daylight => (
                self.sun_dir(),
                [4.25, 3.62, 2.89],
                [0.018, 0.078, 0.245],
                [0.53, 0.72, 0.99],
                [1.36, 0.99, 0.62],
                1.0,
                0.08,
            ),
            Self::GoldenHour => (
                self.sun_dir(),
                [4.80, 2.65, 1.35],
                [0.020, 0.055, 0.195],
                [0.76, 0.48, 0.34],
                [1.65, 0.84, 0.36],
                1.18,
                0.04,
            ),
            Self::Overcast => (
                self.sun_dir(),
                [2.10, 2.18, 2.28],
                [0.14, 0.19, 0.26],
                [0.46, 0.52, 0.58],
                [0.78, 0.80, 0.84],
                0.32,
                0.28,
            ),
            Self::Dusk => (
                self.sun_dir(),
                [3.10, 1.35, 0.75],
                [0.008, 0.018, 0.078],
                [0.28, 0.22, 0.34],
                [1.35, 0.52, 0.26],
                0.82,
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
    t: f64,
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

#[derive(Clone, Copy)]
struct BoosterSimState {
    world_pos: Vec3,
    f: Vec3,
    r: Vec3,
    u: Vec3,
    alpha: f32,
    impacted: bool,
    impact_age: f32,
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
    started: Instant,
}

#[derive(Clone)]
struct PathNode {
    pos: Vec3, // unscaled Z
    stage: String,
}

/// Cached world-space metric surface matching the rendered terrain triangles for exact
/// near-plane and sightline terrain clearance queries.
struct SurfaceGrid {
    cols: usize,
    rows: usize,
    x0: f32,
    y0: f32,
    dx: f32,
    dy: f32,
    z_floor: f32,
}

pub struct Viewer3D {
    pub viewport_id: u64,
    pub label: String,

    // Geographic origin & terrain
    pub origin: Option<(f64, f64)>,
    m_per_lat: f64,
    m_per_lon: f64,
    pub patch: Option<TerrainPatch>,
    surface_grid: Option<SurfaceGrid>,
    baked_lighting: LightingPreset,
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
    pub missile_livery: MissileLivery,
    pub v_exag: f32,
    pub model_scale: f32,
    pub show_contours: bool,
    pub show_planned: bool,
    pub show_flown: bool,
    pub show_ekf: bool,
    pub show_view_menu: bool,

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
    sm_yaw_rate: f32,
    sm_target: Vec3,
    sm_eye_lift: f32,
    sm_fov_deg: f32,
    sm_bank: f32,
    sm_pitch: f32,
    snap_cam: bool,
    shake: f32,

    // Interpolated vehicle pose (scaled world Z)
    vis_ready: bool,
    vis_pos: Vec3,
    vis_est_pos: Vec3,
    vis_f: Vec3,
    vis_r: Vec3,
    vis_u: Vec3,
    vis_t: f64,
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
    last_forward: Vec3,
    last_right: Vec3,
    last_up: Vec3,
    last_aspect: f32,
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
            surface_grid: None,
            baked_lighting: LightingPreset::Daylight,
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
            missile_livery: MissileLivery::BlockVbGray,
            v_exag: 1.65,
            model_scale: 20.0,
            show_contours: false,
            show_planned: true,
            show_flown: true,
            show_ekf: true,
            show_view_menu: false,
            user_az: -0.34,
            world_az: -0.68,
            el: 0.20,
            dist: 280.0,
            target_pos: Vec3::new(0.0, 0.0, 200.0),
            sm_az: -0.68,
            sm_el: 0.20,
            sm_dist: 280.0,
            sm_chase_yaw: 0.0,
            sm_yaw_rate: 0.0,
            sm_target: Vec3::new(0.0, 0.0, 200.0),
            sm_eye_lift: 0.0,
            sm_fov_deg: 50.0,
            sm_bank: 0.0,
            sm_pitch: 0.0,
            snap_cam: true,
            shake: 0.0,
            vis_ready: false,
            vis_pos: Vec3::ZERO,
            vis_est_pos: Vec3::ZERO,
            vis_f: Vec3::Y,
            vis_r: Vec3::X,
            vis_u: Vec3::Z,
            vis_t: 0.0,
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
            last_forward: Vec3::Y,
            last_right: Vec3::X,
            last_up: Vec3::Z,
            last_aspect: 1.5,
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

    fn rebuild_surface_grid(&mut self) {
        let (Some(patch), Some((lat0, lon0))) = (&self.patch, self.origin) else {
            self.surface_grid = None;
            return;
        };
        let b = &patch.bounds;
        let lat_step = (b.north - b.south) / (patch.rows - 1).max(1) as f64;
        let lon_step = (b.east - b.west) / (patch.cols - 1).max(1) as f64;
        let dx = (lon_step * self.m_per_lon).max(1.0) as f32;
        let dy = (lat_step * self.m_per_lat).max(1.0) as f32;
        let x0 = ((b.west - lon0) * self.m_per_lon) as f32;
        let y0 = ((b.north - lat0) * self.m_per_lat) as f32;
        self.surface_grid = Some(SurfaceGrid {
            cols: patch.cols,
            rows: patch.rows,
            x0,
            y0,
            dx,
            dy,
            z_floor: patch.z_min - 40.0,
        });
    }

    fn grid_uv(&self, x: f32, y: f32) -> Option<(f32, f32)> {
        let sg = self.surface_grid.as_ref()?;
        let u = ((x - sg.x0) / sg.dx).clamp(0.0, (sg.cols - 1) as f32);
        let v = ((sg.y0 - y) / sg.dy).clamp(0.0, (sg.rows - 1) as f32);
        Some((u, v))
    }

    fn ground_z_scaled(&self, x: f32, y: f32) -> Option<f32> {
        let (patch, sg) = (self.patch.as_ref()?, self.surface_grid.as_ref()?);
        let u = (x - sg.x0) / sg.dx;
        let v = (sg.y0 - y) / sg.dy;
        if u < 0.0 || v < 0.0 || u > (sg.cols - 1) as f32 || v > (sg.rows - 1) as f32 {
            return Some(sg.z_floor * self.v_exag);
        }
        let i = (u.floor() as usize).min(sg.cols - 2);
        let j = (v.floor() as usize).min(sg.rows - 2);
        let fx = u - i as f32;
        let fy = v - j as f32;
        let c = sg.cols;
        let a = j * c + i;
        let z00 = patch.elev[a];
        let z01 = patch.elev[a + 1];
        let z10 = patch.elev[a + c];
        let z11 = patch.elev[a + c + 1];
        let z = if fx + fy <= 1.0 {
            z00 + (z01 - z00) * fx + (z10 - z00) * fy
        } else {
            z11 + (z10 - z11) * (1.0 - fx) + (z01 - z11) * (1.0 - fy)
        };
        Some(z * self.v_exag)
    }

    /// Exact affine segment trace over terrain cell boundaries & triangle diagonals.
    fn trace_surface<F>(&self, a: Vec3, b: Vec3, mut visit: F)
    where
        F: FnMut(f32, f32),
    {
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let sample = |t: f32| self.ground_z_scaled(a.x + dx * t, a.y + dy * t);
        if let Some(h0) = sample(0.0) {
            visit(0.0, h0);
        }
        let (Some(sg), Some((su, sv)), Some((eu, ev))) =
            (&self.surface_grid, self.grid_uv(a.x, a.y), self.grid_uv(b.x, b.y))
        else {
            if let Some(h1) = sample(1.0) {
                visit(1.0, h1);
            }
            return;
        };

        let mut cuts = Vec::with_capacity(32);
        cuts.push(1.0f32);
        if dx.abs() > 1e-4 {
            let lo = su.min(eu).ceil() as isize;
            let hi = su.max(eu).floor() as isize;
            let step = ((hi - lo) / 96).max(1);
            let mut i = lo;
            while i <= hi {
                let cx = sg.x0 + i as f32 * sg.dx;
                let t = (cx - a.x) / dx;
                if t > 0.0 && t < 1.0 {
                    cuts.push(t);
                }
                i += step;
            }
        }
        if dy.abs() > 1e-4 {
            let lo = sv.min(ev).ceil() as isize;
            let hi = sv.max(ev).floor() as isize;
            let step = ((hi - lo) / 96).max(1);
            let mut j = lo;
            while j <= hi {
                let cy = sg.y0 - j as f32 * sg.dy;
                let t = (cy - a.y) / dy;
                if t > 0.0 && t < 1.0 {
                    cuts.push(t);
                }
                j += step;
            }
        }
        cuts.sort_by(|x, y| x.total_cmp(y));

        let mut last = 0.0f32;
        let mut sum = su + sv;
        for t in cuts {
            if (t - last) < 1e-6 {
                continue;
            }
            if let Some((nu, nv)) = self.grid_uv(a.x + dx * t, a.y + dy * t) {
                let next = nu + nv;
                let diag = sum.min(next).floor() + 1.0;
                if diag < sum.max(next) && (next - sum).abs() > 1e-5 {
                    let td = last + (t - last) * (diag - sum) / (next - sum);
                    if let Some(hd) = sample(td) {
                        visit(td, hd);
                    }
                }
                sum = next;
            }
            if let Some(ht) = sample(t) {
                visit(t, ht);
            }
            last = t;
        }
    }

    fn near_plane(&self) -> f32 {
        if self.camera_mode == CameraMode::Seeker {
            0.65
        } else {
            (self.sm_dist * 0.0028).clamp(0.55, 160.0)
        }
    }

    /// Exact minimum safe eye Z bounding the entire near-plane frustum footprint above the DEM.
    fn eye_floor(&self, eye: Vec3) -> f32 {
        let half_fov = (self.sm_fov_deg * 0.5).to_radians();
        let radius = self.near_plane() * (1.0f32).hypot(half_fov.tan() * (1.0f32).hypot(self.last_aspect));
        let mut peak = self.ground_z_scaled(eye.x, eye.y).unwrap_or(-1e6);
        if let (Some(patch), Some(sg)) = (&self.patch, &self.surface_grid) {
            if let (Some((left, top)), Some((right, bottom))) = (
                self.grid_uv(eye.x - radius, eye.y + radius),
                self.grid_uv(eye.x + radius, eye.y - radius),
            ) {
                let r0 = (top.ceil() as usize).min(sg.rows - 1);
                let r1 = (bottom.floor() as usize).min(sg.rows - 1);
                let c0 = (left.ceil() as usize).min(sg.cols - 1);
                let c1 = (right.floor() as usize).min(sg.cols - 1);
                if r1.saturating_sub(r0) <= 24 && c1.saturating_sub(c0) <= 24 {
                    for r in r0..=r1 {
                        for c in c0..=c1 {
                            peak = peak.max(patch.elev[r * sg.cols + c] * self.v_exag);
                        }
                    }
                }
            }
            for s in [-radius, radius] {
                self.trace_surface(
                    Vec3::new(eye.x + s, eye.y - radius, 0.0),
                    Vec3::new(eye.x + s, eye.y + radius, 0.0),
                    |_, h| peak = peak.max(h),
                );
                self.trace_surface(
                    Vec3::new(eye.x - radius, eye.y + s, 0.0),
                    Vec3::new(eye.x + radius, eye.y + s, 0.0),
                    |_, h| peak = peak.max(h),
                );
            }
        }
        peak + radius + 4.0
    }

    fn drawn_pos(&self, pos: Vec3, f: Vec3, k: f32, aft: f32) -> Vec3 {
        let Some(gz) = self.ground_z_scaled(pos.x, pos.y) else {
            return pos;
        };
        let reach = f.z.max(0.0) * aft + (-f.z).max(0.0) * NOSE_X + (1.0 - f.z.abs()) * 1.15 + 0.15;
        let mut min_z = gz + k * reach;
        // Check rendered fuselage length along sharp mountain ridges
        let start = pos - f * (aft * k);
        let end = pos + f * (NOSE_X * k);
        self.trace_surface(start, end, |t, height| {
            let rel = (-aft + t * (NOSE_X + aft)) * k * f.z;
            min_z = min_z.max(height + k * 0.32 - rel);
        });
        if pos.z >= min_z { pos } else { Vec3::new(pos.x, pos.y, min_z) }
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
        let sun = self.lighting.sun_dir();
        let (verts, indices) = build_terrain_mesh_with_sun(&patch, lat0, lon0, sun);
        let z_min = patch.z_min;
        self.baked_lighting = self.lighting;
        self.terrain_version += 1;
        let ver = self.terrain_version;
        self.patch = Some(patch);
        self.rebuild_surface_grid();
        self.pending_mesh = Some(Arc::new((ver, verts, indices, z_min)));
        self.pending_mosaic = None;
        self.mosaic_loaded_id = 0;

        let mosaic_id = (self.viewport_id << 32) ^ ver;
        self.active_mosaic_id = mosaic_id;
        tile_cache.request_mosaic(mosaic_id, BasemapProvider::Satellite, bounds, 8);
    }

    fn maybe_rebake_terrain_shadows(&mut self) {
        if self.baked_lighting == self.lighting {
            return;
        }
        let (Some(patch), Some((lat0, lon0))) = (&self.patch, self.origin) else {
            self.baked_lighting = self.lighting;
            return;
        };
        let sun = self.lighting.sun_dir();
        let (verts, indices) = build_terrain_mesh_with_sun(patch, lat0, lon0, sun);
        let z_min = patch.z_min;
        self.baked_lighting = self.lighting;
        self.terrain_version += 1;
        self.pending_mesh = Some(Arc::new((self.terrain_version, verts, indices, z_min)));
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
                self.rebuild_surface_grid();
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
                    self.rebuild_surface_grid();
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
        self.vis_est_pos = Vec3::ZERO;
        self.vis_t = 0.0;
        self.shake = 0.0;
        self.snap_cam = true;
        self.sm_eye_lift = 0.0;
    }

    pub fn clear_origin(&mut self) {
        self.origin = None;
        self.surface_grid = None;
        self.terrain_sig.clear();
    }

    pub fn push_frame(&mut self, frame: &TelemetryFrame) {
        let now = Instant::now();
        let prev = self.current_frame.clone();
        if prev.is_some() {
            let dt_arr = now.saturating_duration_since(self.last_frame_at).as_secs_f32();
            if dt_arr > 0.002 && dt_arr < 1.2 {
                self.frame_interval_s = (self.frame_interval_s * 0.75 + dt_arr * 0.25).clamp(0.004, 1.0);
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
            self.snap_cam = true;
            self.vis_ready = true;
            self.vis_pos = pos;
            let mut ep = self.scale_z(est);
            if let Some(gz) = self.ground_z_scaled(ep.x, ep.y) {
                ep.z = ep.z.max(gz + 10.0);
            }
            self.vis_est_pos = ep;
            self.vis_f = f;
            self.vis_r = r;
            self.vis_u = u;
            self.vis_t = frame.t;
            self.sm_chase_yaw = tail_azimuth(f, frame.att.yaw);
            self.sm_target = pos;
            self.target_pos = pos;
        }

        if frame.stage == "BOOST" {
            self.emit_smoke(prev.as_ref(), frame, pos, f);
            if prev.as_ref().map_or(true, |p| p.stage != "BOOST") {
                self.shake = self.shake.max(0.75);
            }
        } else if frame.stage == "CRUISE" || frame.stage == "TERMINAL" {
            self.emit_contrails(frame, pos, f, r, u);
        }

        if let Some(p) = &prev {
            if p.stage == "BOOST" && frame.stage != "BOOST" {
                self.mark_detach(frame, pos, f, r, u);
                self.shake = self.shake.max(0.55);
            }
            if p.stage != "IMPACT" && frame.stage == "IMPACT" {
                self.mark_boom(frame);
            }
        }
        if matches!(self.camera_mode, CameraMode::Chase | CameraMode::Seeker) {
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
        self.shake = 0.0;

        let end_time = frames.last().map(|f| f.t).unwrap_or(0.0);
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
            let is_detach = prev.is_some_and(|p| p.stage == "BOOST" && f.stage != "BOOST");
            if is_detach || (end_time - f.t) <= SMOKE_LIFE + 0.2 {
                let (pos, fv, rv, uv) = self.vehicle_pose(f);
                if is_detach {
                    self.mark_detach(f, pos, fv, rv, uv);
                }
                if f.stage == "BOOST" {
                    self.emit_smoke(prev, f, pos, fv);
                } else if f.stage == "CRUISE" || f.stage == "TERMINAL" {
                    self.emit_contrails(f, pos, fv, rv, uv);
                }
            }
            if prev.is_some_and(|p| p.stage != "IMPACT") && f.stage == "IMPACT" {
                self.mark_boom(f);
            }
            prev = Some(f);
        }

        if let Some(last) = frames.last() {
            let (pos, fv, rv, uv) = self.vehicle_pose(last);
            self.prev_frame = None;
            if let Some(b) = &mut self.boom {
                let elapsed = (end_time - b.t).max(0.0);
                if let Some(shifted) = Instant::now().checked_sub(std::time::Duration::from_secs_f64(elapsed)) {
                    b.started = shifted;
                }
            }
            self.last_frame_at = Instant::now();
            self.vis_ready = true;
            self.vis_pos = pos;
            let est_last = self.world_unscaled(last.est.lat, last.est.lon, last.est.alt);
            let mut ep = self.scale_z(est_last);
            if let Some(gz) = self.ground_z_scaled(ep.x, ep.y) {
                ep.z = ep.z.max(gz + 10.0);
            }
            self.vis_est_pos = ep;
            self.vis_f = fv;
            self.vis_r = rv;
            self.vis_u = uv;
            self.vis_t = last.t;
            if matches!(self.camera_mode, CameraMode::Chase | CameraMode::Seeker) {
                self.target_pos = pos;
                self.sm_target = pos;
            }
        } else {
            self.prev_frame = None;
            self.vis_ready = false;
        }
    }

    pub fn set_camera_mode(&mut self, mode: CameraMode) {
        let old = self.camera_mode;
        if mode == CameraMode::Overview || old == CameraMode::Overview || old == CameraMode::Seeker {
            self.snap_cam = true;
        }
        self.camera_mode = mode;
        match mode {
            CameraMode::Overview => self.frame_overview(),
            CameraMode::Chase => {
                self.user_az = -0.34;
                self.el = 0.20;
                self.dist = 280.0;
                self.sm_eye_lift = 0.0;
                self.sm_yaw_rate = 0.0;
                if let Some(f) = self.current_frame.clone() {
                    let (pos, fv, _, _) = self.vehicle_pose(&f);
                    self.target_pos = pos;
                    if old == CameraMode::Chase {
                        self.sm_chase_yaw = tail_azimuth(fv, f.att.yaw);
                    }
                }
            }
            CameraMode::Seeker => {}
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
        self.snap_cam = true;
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
                self.el = 0.62;
                self.dist = (span_m * 0.98).clamp(2500.0, 420_000.0);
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
        self.el = 0.64;
        self.dist = (span * 1.15 / self.last_aspect.min(1.0)).clamp(1800.0, 420_000.0);
    }

    pub fn reset_view(&mut self) {
        if self.current_frame.is_some() {
            self.set_camera_mode(CameraMode::Chase);
            self.snap_cam = true;
            if let Some(f) = self.current_frame.clone() {
                let (pos, fv, _, _) = self.vehicle_pose(&f);
                self.sm_target = pos;
                self.sm_chase_yaw = tail_azimuth(fv, f.att.yaw);
                self.sm_az = self.sm_chase_yaw + self.user_az;
                self.sm_eye_lift = 0.0;
                self.sm_yaw_rate = 0.0;
            }
        } else {
            self.frame_overview();
        }
    }

    fn attitude_basis(yaw_deg: f64, pitch_deg: f64, roll_deg: f64) -> (Vec3, Vec3, Vec3) {
        let yaw = (yaw_deg as f32).to_radians();
        let pitch = (pitch_deg as f32).to_radians();
        let roll = (roll_deg as f32).to_radians();
        let f = Vec3::new(pitch.cos() * yaw.sin(), pitch.cos() * yaw.cos(), pitch.sin()).normalize_or_zero();
        // Gimbal-lock-free horizontal right vector directly from yaw
        let mut r = Vec3::new(yaw.cos(), -yaw.sin(), 0.0);
        let mut u = r.cross(f).normalize_or_zero();
        if roll.abs() > 1e-4 {
            let (c, s) = (roll.cos(), roll.sin());
            let r2 = r * c + u * s;
            let u2 = u * c - r * s;
            r = r2;
            u = u2;
        }
        (f, r, u)
    }

    fn vehicle_pose(&mut self, frame: &TelemetryFrame) -> (Vec3, Vec3, Vec3, Vec3) {
        let (f, r, u) = Self::attitude_basis(frame.att.yaw, frame.att.pitch, frame.att.roll);
        let raw = self.world_unscaled(frame.truth.lat, frame.truth.lon, frame.truth.alt);
        let scaled = self.scale_z(raw);
        let aft = if frame.stage == "BOOST" { -NOZZLE_X } else { -TAIL_X };
        let pos = self.drawn_pos(scaled, f, self.model_scale, aft);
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
        let n = ((dt * 30.0).round() as usize).clamp(1, 24);
        for i in 0..n {
            let a = (i + 1) as f32 / n as f32;
            let p = p_nozzle.lerp(nozzle, a);
            let jx = (self.next_rand() - 0.5) * 0.28 * k;
            let jy = (self.next_rand() - 0.5) * 0.28 * k;
            let jz = (self.next_rand() - 0.5) * 0.28 * k;
            let s0 = (0.34 + self.next_rand() * 0.24) * k;
            let seed = self.next_rand();
            self.smoke.push(SmokePuff {
                pos: p + Vec3::new(jx, jy, jz),
                t0: frame.t - dt * (1.0 - a as f64),
                size0: s0,
                seed,
            });
        }
        if self.smoke.len() > 2000 {
            let drain = self.smoke.len() - 2000;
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
        let load = if let Some(ctrl) = &frame.ctrl {
            let n_g = (ctrl.accel_turn as f32).hypot(ctrl.accel_climb as f32 + G_ACCEL) / G_ACCEL;
            (n_g - 1.0).abs()
        } else {
            0.0
        };
        let turn = (load * 0.28).max(frame.att.roll.abs() as f32 / 65.0);
        let dive = if frame.stage == "TERMINAL" {
            0.32 + (-f.z).max(0.0) * 0.4
        } else {
            0.0
        };
        let intensity = (0.14 + turn + dive).clamp(0.14, 1.0);
        self.contrail_l.push(ContrailPt { pos: to_w(WINGTIP_L), t: frame.t, alpha: intensity });
        self.contrail_r.push(ContrailPt { pos: to_w(WINGTIP_R), t: frame.t, alpha: intensity });
        if self.contrail_l.len() > 96 {
            self.contrail_l.remove(0);
            self.contrail_r.remove(0);
        }
    }

    fn mark_detach(&mut self, frame: &TelemetryFrame, pos: Vec3, f: Vec3, r: Vec3, u: Vec3) {
        let bpos = pos + f * (BOOST_CENTER_X * self.model_scale);
        let vel = Vec3::new(frame.vel.east as f32, frame.vel.north as f32, frame.vel.up as f32);
        self.detach = Some(BoosterDetach { t: frame.t, pos: bpos, f, r, u, vel });
    }

    /// Physically integrate the jettisoned Mk 135 booster from detachment `0..=bdt`:
    /// - Clean pyrotechnic axial push-off + slight downward tip-off
    /// - Full 3D quadratic aerodynamic drag (varying with angle of attack) + gravity
    /// - Aerodynamically damped nose-down 3D tumble (slows as airspeed drops)
    /// - Exact terrain collision tested along the real trajectory `(x, y)`
    fn simulate_booster(&self, d: &BoosterDetach, bdt: f32) -> Option<BoosterSimState> {
        if !(0.0..17.0).contains(&bdt) {
            return None;
        }
        let k = self.model_scale;
        let vex = self.v_exag.max(0.1);
        let sep_kick = 10.0 + 0.45 * k;
        let mut pos = Vec3::new(d.pos.x, d.pos.y, d.pos.z / vex);
        let mut vel = d.vel - d.f * sep_kick - d.u * 1.8;
        let mut theta = 0.0f32; // nose-down pitch angle (rad)
        let mut omega = 0.25f32; // gentle initial tip-off angular velocity (rad/s)
        let r_gnd = 0.30 * k;

        let mut t_cur = 0.0f32;
        let mut impacted = false;
        let mut impact_time = bdt;
        const DT_STEP: f32 = 0.04;

        while t_cur < bdt {
            let h = (bdt - t_cur).min(DT_STEP);
            let spd = vel.length();
            // Empty Mk 135 steel/composite casing (~240 kg): drag rises as canister turns broadside
            let cd_area = 0.28 + 0.42 * theta.sin().abs();
            let k_drag = (0.5 * 1.225 * cd_area) / 240.0;
            let acc = -vel * (k_drag * spd) + Vec3::new(0.0, 0.0, -G_ACCEL);
            vel += acc * h;
            pos += vel * h;

            // Aerodynamic nose-down tumbling torque under dynamic pressure with rotational damping
            let alpha_rot = (0.00011 * spd * spd * (0.45 + 0.55 * (theta * 1.6).cos().abs()) - 0.85 * omega)
                .clamp(-2.2, 2.4);
            omega = (omega + alpha_rot * h).clamp(-3.2, 3.2);
            theta += omega * h;
            t_cur += h;

            if let Some(gz) = self.ground_z_scaled(pos.x, pos.y) {
                let z_w = pos.z * vex;
                if z_w <= gz + r_gnd {
                    pos.z = (gz + r_gnd) / vex;
                    impacted = true;
                    impact_time = t_cur;
                    break;
                }
            }
        }

        let impact_age = if impacted { (bdt - impact_time).max(0.0) } else { 0.0 };
        if impacted && impact_age > 2.6 {
            return None;
        }
        let alpha = if impacted {
            (1.0 - (impact_age - 0.4).max(0.0) / 2.2).clamp(0.0, 1.0)
        } else if bdt > 13.5 {
            (1.0 - (bdt - 13.5) / 3.5).clamp(0.0, 1.0)
        } else {
            1.0
        };
        if alpha <= 0.005 {
            return None;
        }

        // Build orthonormal 3D tumbled orientation: nose-down pitch + gentle off-axis precession
        let (ct, st) = (theta.cos(), theta.sin());
        let f1 = d.f * ct - d.u * st;
        let u1 = d.u * ct + d.f * st;
        let psi = 0.22 * (theta * 0.65).sin() + 0.12 * theta;
        let (cp, sp) = (psi.cos(), psi.sin());
        let f2 = (f1 * cp + d.r * sp).normalize_or_zero();
        let r1 = (d.r * cp - f1 * sp).normalize_or_zero();
        let phi = 0.28 * theta;
        let (cr, sr) = (phi.cos(), phi.sin());
        let r2 = (r1 * cr + u1 * sr).normalize_or_zero();
        let u2 = f2.cross(r2).normalize_or_zero();
        // Keep exact right-handed basis (f, r, u) where r.cross(f) ~ u -> u2 = r2.cross(f2)
        let u_out = r2.cross(f2).normalize_or_zero();
        let _ = u2;

        Some(BoosterSimState {
            world_pos: Vec3::new(pos.x, pos.y, pos.z * vex),
            f: f2,
            r: r2,
            u: u_out,
            alpha,
            impacted,
            impact_age,
        })
    }

    fn mark_boom(&mut self, frame: &TelemetryFrame) {
        let gnd = frame.truth.ground_alt.unwrap_or(frame.truth.alt).min(frame.truth.alt);
        let raw = self.world_unscaled(frame.truth.lat, frame.truth.lon, gnd);
        let mut pos = self.scale_z(raw);
        if let Some(gz) = self.ground_z_scaled(pos.x, pos.y) {
            pos.z = pos.z.max(gz);
        }
        let mut parts = Vec::with_capacity(64);
        for i in 0..64 {
            let az = self.next_rand() * std::f32::consts::TAU;
            let el = self.next_rand() * 0.95 + 0.10;
            parts.push(BoomPart {
                dir: Vec3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin()),
                spd: 0.45 + self.next_rand() * 1.45,
                size: 0.45 + self.next_rand() * 0.90,
                hot: i < 30,
                seed: self.next_rand(),
            });
        }
        self.boom = Some(ImpactBoom {
            t: frame.t,
            pos,
            parts,
            started: Instant::now(),
        });
        self.shake = 1.4;
    }

    fn impact_age(&self) -> f32 {
        let Some(b) = &self.boom else {
            return f32::INFINITY;
        };
        let sim = self
            .current_frame
            .as_ref()
            .map(|f| (f.t - b.t).max(0.0) as f32)
            .unwrap_or(0.0);
        // Allow explosion & dust cloud to finish smoothly even if the live stream stops on IMPACT
        sim.max(b.started.elapsed().as_secs_f32())
    }

    fn resolve_terrain_collision(&mut self, anchor: Vec3, ideal_eye: Vec3, dist: f32, dt: f32) -> Vec3 {
        let mut eye = ideal_eye;
        let follow = matches!(self.camera_mode, CameraMode::Chase | CameraMode::Seeker);
        let mut lift = (self.eye_floor(eye) - eye.z).max(0.0);
        if follow {
            let anchor_gnd = self.ground_z_scaled(anchor.x, anchor.y).unwrap_or(anchor.z - 6.0);
            let near_clear = (anchor.z - anchor_gnd).clamp(0.0, 6.0);
            let far_clear = (dist * 0.032).clamp(8.0, 45.0);
            self.trace_surface(anchor, eye, |t, h| {
                if t < 1e-6 {
                    return;
                }
                let margin = near_clear * (1.0 - t) + far_clear * t;
                let height = anchor.z * (1.0 - t) + eye.z * t;
                lift = lift.max((h + margin - height) / t);
            });
        }
        // Never filter a required upward correction; relax smoothly only on the way down.
        let decay = (-5.8 * dt).exp();
        self.sm_eye_lift = lift + (self.sm_eye_lift - lift).max(0.0) * decay;
        eye.z += self.sm_eye_lift;

        // If a steep ridge forced a large vertical lift, shorten along the cleared sightline
        // to preserve apparent airframe size.
        let length = (eye - anchor).length();
        if follow && length > dist * 1.08 {
            let mut shortened = anchor.lerp(eye, dist / length);
            shortened.z = shortened.z.max(self.eye_floor(shortened));
            return shortened;
        }
        eye
    }

    fn step_camera(&mut self, dt: f32, elapsed: f32) -> (Vec3, Vec3, Vec3, Vec3) {
        let instant = self.snap_cam;
        if self.snap_cam {
            self.sm_eye_lift = 0.0;
            self.sm_yaw_rate = 0.0;
            self.snap_cam = false;
        }

        // 1. Constant-velocity frame-to-frame interpolation
        if let Some(frame) = self.current_frame.clone() {
            let (pos1, f1, r1, u1) = self.vehicle_pose(&frame);
            let aft = if frame.stage == "BOOST" { -NOZZLE_X } else { -TAIL_X };
            let lift_est = |s: &mut Self, lat: f64, lon: f64, alt: f64| -> Vec3 {
                let raw_e = s.world_unscaled(lat, lon, alt);
                let mut sp = s.scale_z(raw_e);
                if let Some(gz) = s.ground_z_scaled(sp.x, sp.y) {
                    sp.z = sp.z.max(gz + 10.0);
                }
                sp
            };
            let est1 = lift_est(self, frame.est.lat, frame.est.lon, frame.est.alt);
            if let Some(prev) = self.prev_frame.clone() {
                if frame.stage == "IMPACT" {
                    self.vis_ready = true;
                    self.vis_pos = pos1;
                    self.vis_est_pos = est1;
                    self.vis_f = f1;
                    self.vis_r = r1;
                    self.vis_u = u1;
                    self.vis_t = frame.t;
                } else {
                    let (pos0, _, _, _) = self.vehicle_pose(&prev);
                    if (pos1 - pos0).length() < 8000.0 {
                        let alpha = (Instant::now()
                            .saturating_duration_since(self.last_frame_at)
                            .as_secs_f32()
                            / self.frame_interval_s.max(0.004))
                        .clamp(0.0, 1.0);
                        let lerp_deg = |a: f64, b: f64| -> f64 {
                            let d = wrap_ang(((b - a) as f32).to_radians()).to_degrees() as f64;
                            a + alpha as f64 * d
                        };
                        let (fi, ri, ui) = Self::attitude_basis(
                            lerp_deg(prev.att.yaw, frame.att.yaw),
                            lerp_deg(prev.att.pitch, frame.att.pitch),
                            lerp_deg(prev.att.roll, frame.att.roll),
                        );
                        let est0 = lift_est(self, prev.est.lat, prev.est.lon, prev.est.alt);
                        let mut est_i = est0.lerp(est1, alpha);
                        if let Some(gz) = self.ground_z_scaled(est_i.x, est_i.y) {
                            est_i.z = est_i.z.max(gz + 10.0);
                        }
                        self.vis_ready = true;
                        self.vis_pos = self.drawn_pos(pos0.lerp(pos1, alpha), fi, self.model_scale, aft);
                        self.vis_est_pos = est_i;
                        self.vis_f = fi;
                        self.vis_r = ri;
                        self.vis_u = ui;
                        self.vis_t = prev.t + alpha as f64 * (frame.t - prev.t);
                    } else {
                        self.vis_ready = true;
                        self.vis_pos = pos1;
                        self.vis_est_pos = est1;
                        self.vis_f = f1;
                        self.vis_r = r1;
                        self.vis_u = u1;
                        self.vis_t = frame.t;
                    }
                }
            } else {
                self.vis_ready = true;
                self.vis_pos = pos1;
                self.vis_est_pos = est1;
                self.vis_f = f1;
                self.vis_r = r1;
                self.vis_u = u1;
                self.vis_t = frame.t;
            }
            if matches!(self.camera_mode, CameraMode::Chase | CameraMode::Seeker) {
                self.target_pos = self.vis_pos;
            }
        }

        // Smooth bank & pitch lag (feeds chase banking and Seeker FPV head inertia)
        let roll_rad = self
            .current_frame
            .as_ref()
            .map(|f| (f.att.roll as f32).to_radians())
            .unwrap_or(0.0);
        let pitch_rad = self.vis_f.z.clamp(-1.0, 1.0).asin();
        let bank_d = wrap_ang(roll_rad - self.sm_bank);
        let pitch_d = pitch_rad - self.sm_pitch;
        self.sm_bank = wrap_ang(self.sm_bank + bank_d * if instant { 1.0 } else { 1.0 - (-5.0 * dt).exp() });
        self.sm_pitch += pitch_d * if instant { 1.0 } else { 1.0 - (-7.0 * dt).exp() };

        // 2. Critically damped Chase yaw spring + orbit damping
        let cam_a = if instant { 1.0 } else { 1.0 - (-14.0 * dt).exp() };
        let tgt_a = if instant { 1.0 } else { 1.0 - (-16.0 * dt).exp() };
        if self.camera_mode == CameraMode::Chase && self.vis_ready {
            let yaw_deg = self.current_frame.as_ref().map(|f| f.att.yaw).unwrap_or(0.0);
            let tail_az = tail_azimuth(self.vis_f, yaw_deg);
            let d_yaw = wrap_ang(tail_az - self.sm_chase_yaw);
            let omega = 11.0f32;
            let decay = if instant { 0.0 } else { (-omega * dt).exp() };
            let slope = self.sm_yaw_rate - omega * d_yaw;
            self.sm_chase_yaw = wrap_ang(tail_az + (slope * dt - d_yaw) * decay);
            self.sm_yaw_rate = (self.sm_yaw_rate - omega * slope * dt) * decay;
            let want_az = wrap_ang(self.sm_chase_yaw + self.user_az);
            self.sm_az = wrap_ang(self.sm_az + wrap_ang(want_az - self.sm_az) * cam_a);
        } else {
            self.sm_az = wrap_ang(self.sm_az + wrap_ang(self.world_az - self.sm_az) * cam_a);
        }
        self.sm_el += (self.el - self.sm_el) * cam_a;
        self.sm_dist += (self.dist - self.sm_dist) * cam_a;

        let tgt_err = (self.target_pos - self.sm_target).length();
        if instant || tgt_err > 15_000.0 || (self.camera_mode == CameraMode::Chase && tgt_err < 120.0) {
            self.sm_target = self.target_pos;
        } else {
            self.sm_target = self.sm_target.lerp(self.target_pos, tgt_a);
        }

        // Dynamic speed-linked FOV surge
        let spd = self.current_frame.as_ref().map(read_speed).unwrap_or(0.0);
        let boost = if self.current_frame.as_ref().is_some_and(|f| f.stage == "BOOST") {
            3.0
        } else {
            0.0
        };
        let want_fov = match self.camera_mode {
            CameraMode::Seeker => 58.0 + 14.0 * (spd / 420.0).clamp(0.0, 1.0) + boost,
            CameraMode::Chase => 47.0 + 12.0 * (spd / 390.0).clamp(0.0, 1.0) + boost,
            _ => 48.0,
        };
        self.sm_fov_deg += (want_fov - self.sm_fov_deg) * if instant { 1.0 } else { 1.0 - (-5.0 * dt).exp() };

        // Decay camera shake smoothly
        if self.shake > 0.005 {
            self.shake *= (-3.4 * dt).exp();
        } else {
            self.shake = 0.0;
        }
        let eff_shake = self
            .shake
            .max(if self.current_frame.as_ref().is_some_and(|f| f.stage == "BOOST") { 0.16 } else { 0.0 });

        // 3. Build camera basis (Seeker FPV vs exterior Chase/Orbit/Overview/Free)
        if self.camera_mode == CameraMode::Seeker && self.vis_ready {
            let k = self.model_scale;
            let mut eye = self.vis_pos + self.vis_f * ((NOSE_X + 0.15) * k) + self.vis_u * (0.28 * k);
            eye.z = eye.z.max(self.eye_floor(eye));
            let rush = (spd / 390.0).clamp(0.0, 1.0);
            let agl = self.current_frame.as_ref().and_then(read_agl).unwrap_or(500.0);
            let low = 1.0 - (agl / 280.0).clamp(0.0, 1.0);
            let amp = (0.00052 + 0.0012 * low) * rush + eff_shake * 0.012;
            let pitch_lag = (self.sm_pitch - pitch_rad).clamp(-0.12, 0.12) * 0.14;
            let bank_lag = wrap_ang(self.sm_bank - roll_rad).clamp(-0.35, 0.35) * 0.18;
            let side = amp * ((83.0 * elapsed).sin() + 0.39 * (117.0 * elapsed).sin());
            let rise = pitch_lag + amp * ((89.0 * elapsed).cos() + 0.32 * (131.0 * elapsed).cos());
            let forward = (self.vis_f + self.vis_r * side + self.vis_u * rise).normalize_or_zero();
            let up = (self.vis_r + self.vis_u * bank_lag).cross(forward).normalize_or_zero();
            let right = forward.cross(up).normalize_or_zero();
            return (eye, forward, right, up);
        }

        let following = self.camera_mode == CameraMode::Chase && self.vis_ready;
        let chase = following;
        let anchor = if following { self.vis_pos } else { self.sm_target };
        let look = if chase {
            anchor + self.vis_f * (self.model_scale * 1.07) + Vec3::Z * (self.model_scale * 0.44)
        } else {
            anchor
        };
        let arm = Vec3::new(
            self.sm_el.cos() * self.sm_az.cos(),
            self.sm_el.cos() * self.sm_az.sin(),
            self.sm_el.sin(),
        );
        let amp = eff_shake * (self.sm_dist * 0.014).min(18.0);
        let ideal = anchor
            + arm * self.sm_dist
            + Vec3::new(
                (elapsed * 53.1).sin() * amp,
                (elapsed * 67.3).cos() * amp,
                (elapsed * 41.7 + 1.3).sin() * amp * 0.8,
            );
        let eye = self.resolve_terrain_collision(anchor, ideal, self.sm_dist, dt);
        let forward = (look - eye).normalize_or_zero();
        let horiz = forward.cross(Vec3::Z);
        let mut right = if horiz.length_squared() > 1e-6 { horiz.normalize() } else { Vec3::X };
        if chase {
            let tilt = (self.sm_bank * 0.14).clamp(-0.14, 0.14);
            if tilt.abs() > 1e-4 {
                right = right * tilt.cos() + right.cross(forward) * tilt.sin();
            }
        }
        let up = right.cross(forward).normalize_or_zero();
        (eye, forward, right, up)
    }

    /// Render the interactive 3D viewport into `ui` (takes full available rect).
    pub fn show(&mut self, ui: &mut egui::Ui, p: &Palette) {
        let rect = ui.available_rect_before_wrap();
        if rect.width() < 16.0 || rect.height() < 16.0 {
            return;
        }

        // Re-bake directional terrain self-shadows immediately if lighting preset changed
        self.maybe_rebake_terrain_shadows();

        let response = ui.allocate_rect(rect, Sense::click_and_drag());
        if response.clicked() {
            self.show_view_menu = false;
        }

        // Mouse & keyboard interaction (drag orbits in Chase; right-drag pans freely in Overview)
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
            self.el = (self.el + delta.y * 0.0055).clamp(0.06, 1.42);
        }
        if response.dragged_by(egui::PointerButton::Secondary)
            || response.dragged_by(egui::PointerButton::Middle)
        {
            let delta = response.drag_delta();
            if self.camera_mode != CameraMode::Overview {
                self.world_az = self.sm_az;
                self.camera_mode = CameraMode::Overview;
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
                self.dist = (self.dist * factor).clamp(120.0, 520_000.0);
            }
        }
        if self.camera_mode == CameraMode::Overview && response.hovered() {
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
        let aspect = (rect.width() / rect.height().max(1.0)).max(0.1);
        self.last_aspect = aspect;

        let (eye, forward, right, up) = self.step_camera(dt, elapsed);
        let fov_y = self.sm_fov_deg.to_radians();
        let near = self.near_plane();
        // Reversed-Z infinite projection: zero Z-fighting from 0.65m to infinity
        let proj = Mat4::perspective_infinite_reverse_rh(fov_y, aspect, near);
        let view = Mat4::look_to_rh(eye, forward, up);
        let vp = proj * view;
        self.last_vp = vp;
        self.last_eye = eye;
        self.last_forward = forward;
        self.last_right = right;
        self.last_up = up;

        let ppp = ui.ctx().pixels_per_point();
        let vp_px = [
            ((rect.width() * ppp).round() as u32).clamp(2, 4096),
            ((rect.height() * ppp).round() as u32).clamp(2, 2560),
        ];
        let packet = self.build_draw_packet(vp_px, eye, forward, right, up, vp, fov_y, aspect, elapsed);

        ui.ctx().request_repaint();

        let callback = egui_wgpu::Callback::new_paint_callback(rect, Render3dCallback { packet });
        ui.painter().add(callback);

        // Speed lines, tactical markers, hover pin, and optical Seeker FPV HUD
        self.draw_2d_overlay(ui.painter().with_clip_rect(rect), rect, p, elapsed);

        // Clean top toolbar (Camera + Ground Style + Layers + Options)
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
        let zoom = if self.camera_mode == CameraMode::Seeker {
            0.0
        } else {
            ((self.sm_dist - 2_800.0) / 24_000.0).clamp(0.0, 1.0)
        };
        let fog_density = (1.0 - zoom) / 24_500.0 + zoom / 680_000.0;

        // Dynamic point light (boost flame or impact fireball illuminating terrain & airframe)
        let mut light_pos_rad = [0.0f32; 4];
        let mut light_col = [0.0f32; 4];
        if let Some(frame) = &self.current_frame {
            if self.vis_ready {
                if frame.stage == "BOOST" {
                    let flick = 0.85 + 0.15 * (elapsed * 57.0).sin();
                    let lp = self.vis_pos + self.vis_f * (NOZZLE_X * self.model_scale);
                    light_pos_rad = [lp.x, lp.y, lp.z, self.model_scale * 28.0];
                    light_col = [1.8 * flick, 0.92 * flick, 0.34 * flick, 0.0];
                } else if let Some(b) = &self.boom {
                    let bdt = self.impact_age();
                    if (0.0..2.2).contains(&bdt) {
                        let fade = (1.0 - bdt / 2.2).max(0.0);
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
            merc_bounds: [0.0, 0.0, 1.0, 1.0],
            elev_params: [z_min, z_max, contour_step, 0.0],
            mode_flags: [
                self.terrain_style as u32 as f32,
                if self.show_contours { 1.0 } else { 0.0 },
                0.0,
                sun_int,
            ],
        };

        // --- Vehicle mesh draw calls (BGM-109E Block V airframe + 3-fin inverted-Y tail + airfoil wings + Mk 135 booster) ---
        let mut mesh_draws: Vec<(MeshKind, MeshUniforms)> = Vec::new();
        let stealth_off = if self.missile_livery == MissileLivery::BlockVaBlack { 10.0 } else { 0.0 };
        let mk_mesh_u = |model: Mat4, emissive: f32, alpha: f32, spec: f32, mat_id: f32| MeshUniforms {
            vp: vp.to_cols_array_2d(),
            model: model.to_cols_array_2d(),
            sun_dir: [sun_dir.x, sun_dir.y, sun_dir.z, 0.0],
            cam_pos: [eye.x, eye.y, eye.z, 0.0],
            fog_col_dens: [horizon[0], horizon[1], horizon[2], fog_density],
            sun_col: [sun_col[0], sun_col[1], sun_col[2], 0.0],
            params: [
                emissive,
                alpha,
                spec,
                if mat_id > 0.5 { mat_id + stealth_off } else { 0.0 },
            ],
            light_pos_rad,
            light_col,
        };

        if let Some(frame) = &self.current_frame {
            if self.vis_ready {
                let hide_self = self.camera_mode == CameraMode::Seeker;
                let destroyed = self.boom.is_some() && self.impact_age() > 0.1 && frame.stage == "IMPACT";
                let k = self.model_scale;
                let basis = mat4_basis(self.vis_pos, self.vis_f, self.vis_r, self.vis_u, Vec3::splat(k));

                if !destroyed && !hide_self {
                    // Airframe fuselage with US Navy BGM-109E livery (material 3)
                    mesh_draws.push((MeshKind::Airframe, mk_mesh_u(basis, 0.0, 1.0, 0.62, 3.0)));

                    // Authentic Block IV/V 3-fin inverted-Y empennage (90° dorsal + -30° & -150° ventral)
                    let roll_s = (frame.att.roll as f32).to_radians().sin();
                    let hinge = self.vis_pos + self.vis_f * (FIN_HINGE_X * k);
                    for deg in [90.0f32, -30.0, -150.0] {
                        let a = deg.to_radians();
                        let (ca, sa) = (a.cos(), a.sin());
                        let span = self.vis_r * ca + self.vis_u * sa;
                        let normal = self.vis_u * ca - self.vis_r * sa;
                        let defl = (0.18 * roll_s + 0.30 * self.vis_f.z * ca).clamp(-0.26, 0.26);
                        let (cd, sd) = (defl.cos(), defl.sin());
                        let fin_m = mat4_basis(
                            hinge,
                            self.vis_f * cd + normal * sd,
                            span,
                            normal * cd - self.vis_f * sd,
                            Vec3::splat(k),
                        );
                        mesh_draws.push((MeshKind::Fin, mk_mesh_u(fin_m, 0.0, 1.0, 0.62, 1.0)));
                    }

                    // Folding mid-body wings
                    let mut deploy = if frame.stage == "BOOST" || frame.stage == "PRE_LAUNCHED" {
                        0.0f32
                    } else {
                        1.0f32
                    };
                    if let Some(d) = &self.detach {
                        deploy = ((self.vis_t - d.t - 0.3) / 1.5).clamp(0.0, 1.0) as f32;
                    }
                    let ease = deploy * deploy * (3.0 - 2.0 * deploy);
                    let ang = (1.0 - ease) * WING_STOWED_RAD;
                    let piv_r = WING_PIVOT;
                    let piv_l = Vec3::new(WING_PIVOT.x, -WING_PIVOT.y, WING_PIVOT.z);
                    mesh_draws.push((
                        MeshKind::WingR,
                        mk_mesh_u(basis * mat4_pivot_rot_z(piv_r, ang), 0.0, 1.0, 0.65, 1.0),
                    ));
                    mesh_draws.push((
                        MeshKind::WingL,
                        mk_mesh_u(basis * mat4_pivot_rot_z(piv_l, -ang), 0.0, 1.0, 0.65, 1.0),
                    ));
                    let booster_attached = frame.stage == "BOOST"
                        || self.detach.as_ref().is_some_and(|d| self.vis_t < d.t);
                    if booster_attached {
                        mesh_draws.push((MeshKind::Booster, mk_mesh_u(basis, 0.0, 1.0, 0.45, 5.0)));
                    }

                    // Solid-rocket booster exhaust plume + 4 pulsing Mach shock diamonds (BOOST only)
                    if frame.stage == "BOOST" {
                        let flick = 0.86
                            + 0.18 * (elapsed * 47.0).sin()
                            + 0.10 * (elapsed * 89.0 + 1.7).sin()
                            + 0.06 * (elapsed * 211.0).sin();
                        let fpos = self.vis_pos + self.vis_f * (NOZZLE_X * k);
                        let mut avail = f32::INFINITY;
                        if let Some(gz_n) = self.ground_z_scaled(fpos.x, fpos.y) {
                            if self.vis_f.z > 0.02 {
                                avail = (fpos.z - gz_n).max(0.0) / self.vis_f.z;
                            }
                        }
                        let outer_s = (avail / (3.0 * k)).clamp(0.15, 1.0);
                        let inner_s = (avail / (1.8 * k)).clamp(0.15, 1.0);
                        let m_out = mat4_basis(
                            fpos,
                            self.vis_f * (3.0 * flick * outer_s),
                            self.vis_r * 0.36,
                            self.vis_u * 0.36,
                            Vec3::splat(k),
                        );
                        let m_in = mat4_basis(
                            fpos,
                            self.vis_f * (1.75 * flick * inner_s),
                            self.vis_r * 0.22,
                            self.vis_u * 0.22,
                            Vec3::splat(k),
                        );
                        mesh_draws.push((MeshKind::FlameOuter, mk_mesh_u(m_out, 1.0, 0.42, 0.0, 0.0)));
                        mesh_draws.push((MeshKind::FlameInner, mk_mesh_u(m_in, 1.0, 0.88, 0.0, 0.0)));
                        for i in 0..4 {
                            let width = 0.138 - 0.02 * i as f32;
                            let offset = (0.22 + i as f32 * 0.56) * outer_s * flick * k;
                            let p = fpos - self.vis_f * offset;
                            let m_sd = mat4_basis(
                                p,
                                self.vis_f,
                                self.vis_r,
                                self.vis_u,
                                Vec3::new(0.48 * outer_s * flick * k, width * k, width * k),
                            );
                            mesh_draws.push((
                                MeshKind::FlameInner,
                                mk_mesh_u(m_sd, 1.0, 0.80 - 0.12 * i as f32, 0.0, 0.0),
                            ));
                        }
                    }
                }
            }
        }

        let mut detached_booster: Option<(f32, BoosterSimState)> = None;
        if let Some(frame) = &self.current_frame {
            if self.vis_ready && frame.stage != "BOOST" {
                if let Some(d) = self.detach.clone() {
                    let bdt = (self.vis_t - d.t) as f32;
                    if bdt >= 0.0 {
                        if let Some(bs) = self.simulate_booster(&d, bdt) {
                            let k = self.model_scale;
                            let recenter = Mat4::from_translation(Vec3::new(-BOOST_CENTER_X, 0.0, 0.0));
                            let m = mat4_basis(bs.world_pos, bs.f, bs.r, bs.u, Vec3::splat(k)) * recenter;
                            let kind = if bs.alpha < 0.995 { MeshKind::BoosterAlpha } else { MeshKind::Booster };
                            mesh_draws.push((kind, mk_mesh_u(m, 0.0, bs.alpha, 0.45, 5.0)));
                            detached_booster = Some((bdt, bs));
                        }
                    }
                }
            }
        }

        // --- 3D Ribbons & Volumetric Sprites ---
        let mut beams_add: Vec<EffectVertex> = Vec::new();
        let mut ribbons: Vec<EffectVertex> = Vec::new();
        let mut puffs_alpha: Vec<EffectVertex> = Vec::new();
        let mut smoke_alpha: Vec<EffectVertex> = Vec::new();
        let mut rings_add: Vec<EffectVertex> = Vec::new();
        let mut puffs_add: Vec<EffectVertex> = Vec::new();

        let dist_w = if self.camera_mode == CameraMode::Seeker {
            1.0
        } else {
            (self.sm_dist * 0.0052).clamp(2.4, 380.0)
        };

        // 1. Planned route corridor
        if self.show_planned && self.plan_pts.len() > 1 {
            let mut lifted: Vec<Vec3> = Vec::with_capacity(self.plan_pts.len());
            for &pt in &self.plan_pts {
                let gz = self.ground_z_scaled(pt.x, pt.y).unwrap_or(pt.z * self.v_exag);
                lifted.push(Vec3::new(pt.x, pt.y, (pt.z * self.v_exag).max(gz) + 45.0 * self.v_exag));
            }
            push_ribbon(&mut ribbons, &lifted, eye, |_| dist_w * 0.85, |_| [0.34, 0.58, 0.97, 0.84], false);
        }

        let close = self.sm_dist < 950.0;
        let interp_live = self.vis_ready && self.prev_frame.is_some();
        let fade_len = if close { (self.model_scale * 2.2).clamp(16.0, 56.0) } else { 0.0 };

        // 2. Flown stage-colored trajectory ribbon (smooth 60 FPS tip, no 10 Hz overshoot/stutter)
        if self.show_flown && self.camera_mode != CameraMode::Seeker && !self.path_nodes.is_empty() {
            let end_idx = if interp_live && self.path_nodes.len() >= 2 {
                self.path_nodes.len() - 2
            } else {
                self.path_nodes.len() - 1
            };
            let stride = ((end_idx + 1) / 600).max(1);
            let opacity = if close { 0.44 } else { 0.92 };
            let mut pts = Vec::new();
            let mut cols = Vec::new();
            for (i, n) in self.path_nodes[..=end_idx].iter().enumerate() {
                if i % stride == 0 || i + 24 >= end_idx || i == end_idx {
                    let mut sp = self.scale_z(n.pos);
                    if let Some(gz) = self.ground_z_scaled(sp.x, sp.y) {
                        sp.z = sp.z.max(gz + 10.0);
                    }
                    pts.push(sp);
                    let rgb = stage_rgb(&n.stage);
                    cols.push([rgb[0], rgb[1], rgb[2], opacity]);
                }
            }
            if self.vis_ready
                && pts.last().map_or(true, |&last| self.vis_pos.distance_squared(last) > 1e-4)
            {
                pts.push(self.vis_pos);
                let rgb = stage_rgb(
                    self.current_frame.as_ref().map(|f| f.stage.as_str()).unwrap_or("CRUISE"),
                );
                cols.push([rgb[0], rgb[1], rgb[2], opacity]);
            }
            if pts.len() >= 2 {
                apply_tip_fade(&mut pts, &mut cols, fade_len);
                push_ribbon(
                    &mut ribbons,
                    &pts,
                    eye,
                    |_| dist_w * if close { 0.38 } else { 1.15 },
                    |i| cols[i.min(cols.len() - 1)],
                    false,
                );
            }
        }

        // 3. EKF Estimated 3D track (amber/yellow — 60 FPS interpolated in lockstep with missile)
        if self.show_ekf && self.camera_mode != CameraMode::Seeker && !self.est_pts.is_empty() {
            let end_idx = if interp_live && self.est_pts.len() >= 2 {
                self.est_pts.len() - 2
            } else {
                self.est_pts.len() - 1
            };
            let stride = ((end_idx + 1) / 450).max(1);
            let opacity = if close { 0.52 } else { 0.78 };
            let mut pts = Vec::new();
            let mut cols = Vec::new();
            for (i, &p) in self.est_pts[..=end_idx].iter().enumerate() {
                if i % stride == 0 || i + 24 >= end_idx || i == end_idx {
                    let mut sp = self.scale_z(p);
                    if let Some(gz) = self.ground_z_scaled(sp.x, sp.y) {
                        sp.z = sp.z.max(gz + 10.0);
                    }
                    pts.push(sp);
                    cols.push([0.95, 0.72, 0.28, opacity]);
                }
            }
            if self.vis_ready
                && pts.last().map_or(true, |&last| self.vis_est_pos.distance_squared(last) > 1e-4)
            {
                pts.push(self.vis_est_pos);
                cols.push([0.95, 0.72, 0.28, opacity]);
            }
            if pts.len() >= 2 {
                apply_tip_fade(&mut pts, &mut cols, fade_len);
                push_ribbon(
                    &mut ribbons,
                    &pts,
                    eye,
                    |_| dist_w * if close { 0.34 } else { 0.65 },
                    |i| cols[i.min(cols.len() - 1)],
                    false,
                );
            }
        }

        // 4. Secondary comparison flight track
        if self.compare_pts.len() > 1 {
            let pts: Vec<Vec3> = self.compare_pts.iter().map(|&p| self.scale_z(p)).collect();
            push_ribbon(&mut ribbons, &pts, eye, |_| dist_w * 0.85, |_| [0.85, 0.49, 0.88, 0.82], false);
        }

        // 5. Wingtip contrails anchored cleanly to the live interpolated wingtips
        if self.camera_mode != CameraMode::Seeker && self.vis_ready && self.boom.is_none() {
            let k = self.model_scale;
            let cur_t = self.vis_t;
            for (trail, tip) in [(&self.contrail_l, WINGTIP_L), (&self.contrail_r, WINGTIP_R)] {
                let stream: Vec<&ContrailPt> = trail.iter().filter(|e| e.t < cur_t && cur_t - e.t < 4.0).collect();
                if stream.is_empty() {
                    continue;
                }
                let mut pts: Vec<Vec3> = stream.iter().map(|e| e.pos).collect();
                pts.push(self.vis_pos + self.vis_f * (tip.x * k) + self.vis_r * (tip.y * k) + self.vis_u * (tip.z * k));
                let n = (pts.len() - 1).max(1) as f32;
                push_ribbon(
                    &mut ribbons,
                    &pts,
                    eye,
                    |i| k * (0.024 + 0.12 * (1.0 - i as f32 / n)),
                    |i| {
                        let e = stream[i.min(stream.len() - 1)];
                        let age_f = (1.0 - (cur_t - e.t) as f32 / 4.0).clamp(0.0, 1.0);
                        [0.89, 0.94, 1.0, 0.42 * e.alpha * age_f * age_f]
                    },
                    false,
                );
            }
        }

        // 6. Tactical beacons & blast-radius ring at Launch / Target / Pull-up
        if self.camera_mode != CameraMode::Seeker {
            let mut push_beacon = |base_opt: Option<Vec3>, rgb: [f32; 3], blast_r: Option<f32>| {
                let Some(base) = base_opt else { return };
                let gz = self.ground_z_scaled(base.x, base.y).unwrap_or(base.z * self.v_exag);
                let anc = Vec3::new(base.x, base.y, (base.z * self.v_exag).max(gz));
                let hgt = (self.sm_dist * 0.42).clamp(380.0, 14_000.0);
                let wid = (self.sm_dist * 0.011).clamp(10.0, 260.0);
                for ex in [Vec3::new(wid, 0.0, 0.0), Vec3::new(0.0, wid, 0.0)] {
                    push_sprite_quad(
                        &mut beams_add,
                        anc + Vec3::Z * (hgt * 0.5),
                        ex,
                        Vec3::Z * (hgt * 0.5),
                        [rgb[0], rgb[1], rgb[2], 0.14],
                    );
                }
                let r_pulse = blast_r.unwrap_or(wid * (2.6 + 0.5 * (elapsed * 3.0).sin())).max(wid * 2.2);
                push_sprite_quad(
                    &mut rings_add,
                    anc + Vec3::Z * 5.0,
                    Vec3::new(r_pulse, 0.0, 0.0),
                    Vec3::new(0.0, r_pulse, 0.0),
                    [rgb[0], rgb[1], rgb[2], 0.62],
                );
            };
            push_beacon(self.start_world, [0.22, 0.90, 0.45], None);
            push_beacon(self.target_world, [1.0, 0.30, 0.24], Some(self.blast_radius_m));
            push_beacon(self.pullup_world, [1.0, 0.62, 0.25], None);
        }

        // 7. Vehicle AGL drop line, ground shadow, turbofan core glow, billowing smoke, impact detonation
        if let Some(frame) = &self.current_frame {
            if self.vis_ready {
                let destroyed = self.boom.is_some() && self.impact_age() > 0.1 && frame.stage == "IMPACT";
                let k = self.model_scale;

                if !destroyed {
                    if let Some(gz) = self.ground_z_scaled(self.vis_pos.x, self.vis_pos.y) {
                        if self.camera_mode != CameraMode::Seeker && self.vis_pos.z > gz + 6.0 {
                            let g_pt = Vec3::new(self.vis_pos.x, self.vis_pos.y, gz + 2.0);
                            push_ribbon(
                                &mut ribbons,
                                &[self.vis_pos, g_pt],
                                eye,
                                |_| (dist_w * 0.30).max(1.2),
                                |i| if i == 0 { [0.45, 0.85, 1.0, 0.45] } else { [0.45, 0.85, 1.0, 0.18] },
                                false,
                            );
                        }
                        let agl_w = ((self.vis_pos.z - gz) / self.v_exag).max(0.0);
                        let srad = k * 1.45 * (1.0 + agl_w / 3500.0);
                        let sa = (0.45 - agl_w / 5500.0).clamp(0.06, 0.45);
                        push_sprite_quad(
                            &mut puffs_alpha,
                            Vec3::new(self.vis_pos.x, self.vis_pos.y, gz + (k * 0.08).max(2.0)),
                            Vec3::new(srad, 0.0, 0.0),
                            Vec3::new(0.0, srad * 0.62, 0.0),
                            [0.0, 0.0, 0.0, sa],
                        );
                        let ring_r = k * (1.2 + 0.18 * (elapsed * 4.5).sin());
                        let rcol = if frame.stage == "TERMINAL" {
                            [1.0, 0.36, 0.32, 0.55]
                        } else {
                            [0.35, 0.85, 1.0, 0.42]
                        };
                        push_sprite_quad(
                            &mut rings_add,
                            Vec3::new(self.vis_pos.x, self.vis_pos.y, gz + (k * 0.10).max(3.0)),
                            Vec3::new(ring_r, 0.0, 0.0),
                            Vec3::new(0.0, ring_r, 0.0),
                            rcol,
                        );
                    }

                    if self.camera_mode != CameraMode::Seeker {
                        if frame.stage == "BOOST" {
                            let fpos = self.vis_pos + self.vis_f * (NOZZLE_X * k);
                            let flick = 0.82 + 0.18 * (elapsed * 61.0 + 2.2).sin();
                            push_billboard(&mut puffs_add, fpos, right, up, k * 1.35 * flick, [1.0, 0.58, 0.22, 0.65]);
                            push_billboard(&mut puffs_add, fpos, right, up, k * 0.55, [1.0, 0.95, 0.78, 0.90]);
                        } else if frame.stage == "CRUISE" || frame.stage == "TERMINAL" {
                            // Subtle HDR glowing turbofan exhaust core (blooms softly)
                            let core = self.vis_pos + self.vis_f * ((TAIL_X - 0.014) * k);
                            let glow = 0.72 + 0.08 * (elapsed * 42.0).cos();
                            push_billboard(&mut puffs_add, core, right, up, 0.18 * k, [3.8, 1.35, 0.38, glow]);
                            push_billboard(&mut puffs_add, core, right, up, 0.49 * k, [0.94, 0.34, 0.14, 0.22]);
                        }
                    }
                }

                {
                    // Billowing textured booster smoke plume
                    let cur_t = if let Some(b) = &self.boom {
                        b.t + self.impact_age() as f64
                    } else {
                        self.vis_t
                    };
                    let mut alive = 0usize;
                    for s in &self.smoke {
                        let age = (cur_t - s.t0) as f32;
                        if !(0.0..=SMOKE_LIFE as f32).contains(&age) {
                            continue;
                        }
                        alive += 1;
                        if alive > 1400 {
                            break;
                        }
                        let g = age / SMOKE_LIFE as f32;
                        let rad = s.size0 * (1.32 + g.sqrt() * 5.8);
                        let depth = (s.pos - eye).dot(forward);
                        if depth < rad * 0.4 {
                            continue;
                        }
                        let rise = 6.0 * age * self.v_exag * (0.4 + s.seed * 0.5);
                        let drift = 3.0 * age;
                        let a = 0.50 * (1.0 - g) * (1.0 - g) * (depth / (rad * 2.4)).clamp(0.0, 1.0);
                        let grey = 0.68 + 0.20 * s.seed;
                        let curl = (3.6 * age + s.seed * 5.0).sin() * rad * 0.27;
                        let p = s.pos + Vec3::new(drift + curl, -curl, rise);
                        push_billboard(&mut smoke_alpha, p, right, up, rad, [grey * 0.81, grey * 0.86, grey * 0.91, a]);
                    }
                    if frame.stage == "BOOST" {
                        let tail_start = self.smoke.len().saturating_sub(26);
                        for s in &self.smoke[tail_start..] {
                            let age = (cur_t - s.t0) as f32;
                            if (0.0..0.75).contains(&age) {
                                push_billboard(
                                    &mut puffs_add,
                                    s.pos,
                                    right,
                                    up,
                                    s.size0 * 1.5,
                                    [1.0, 0.56, 0.20, 0.30 * (1.0 - age / 0.75)],
                                );
                            }
                        }
                    }

                    // Subtle burnout residual smoke wisp & touchdown dust puff for jettisoned Mk 135 booster
                    if let Some((bdt, bs)) = detached_booster {
                        if !bs.impacted && bdt < 1.5 {
                            let fade = (1.0 - bdt / 1.5).clamp(0.0, 1.0);
                            let nozzle_off = (NOZZLE_X - BOOST_CENTER_X) * k;
                            for j in 0..3 {
                                let back = nozzle_off - (j as f32 + 0.4) * 0.42 * k;
                                let p = bs.world_pos + bs.f * back;
                                push_billboard(
                                    &mut smoke_alpha,
                                    p,
                                    right,
                                    up,
                                    k * (0.28 + 0.16 * j as f32),
                                    [0.64, 0.67, 0.70, 0.24 * fade * (1.0 - 0.22 * j as f32)],
                                );
                            }
                        } else if bs.impacted && bs.impact_age < 2.2 {
                            let g = bs.impact_age / 2.2;
                            for j in 0..6 {
                                let a = j as f32 * std::f32::consts::TAU / 6.0;
                                let spread = k * (0.35 + 1.8 * g.sqrt());
                                let dp = bs.world_pos + Vec3::new(a.cos() * spread, a.sin() * spread, k * (0.15 + 0.85 * g));
                                push_billboard(
                                    &mut smoke_alpha,
                                    dp,
                                    right,
                                    up,
                                    k * (0.55 + 1.45 * g),
                                    [0.44, 0.37, 0.28, 0.42 * (1.0 - g) * (1.0 - g)],
                                );
                            }
                        }
                    }

                    // Cinematic Impact Detonation: HDR core flash + shockwave + terrain dust + sparks + smoke
                    if let Some(b) = &self.boom {
                        let dt_b = self.impact_age();
                        let gz_e = self.ground_z_scaled(b.pos.x, b.pos.y).unwrap_or(b.pos.z);
                        let bpos = Vec3::new(b.pos.x, b.pos.y, b.pos.z.max(gz_e));
                        if (0.0..4.5).contains(&dt_b) {
                            if dt_b < 0.5 {
                                push_billboard(
                                    &mut puffs_add,
                                    bpos + Vec3::Z * (k * 0.8),
                                    right,
                                    up,
                                    k * (2.5 + 16.0 * dt_b),
                                    [10.0, 7.4, 4.78, 0.95 * (1.0 - dt_b / 0.5)],
                                );
                            }
                            if dt_b < 1.35 {
                                let sg = dt_b / 1.35;
                                let srad = k * (1.5 + 18.0 * sg.powf(0.68));
                                push_sprite_quad(
                                    &mut rings_add,
                                    bpos + Vec3::Z * (k * 0.15).max(4.0),
                                    Vec3::new(srad, 0.0, 0.0),
                                    Vec3::new(0.0, srad, 0.0),
                                    [1.0, 0.78, 0.45, 0.82 * (1.0 - sg)],
                                );
                                // 32 terrain-following dust front billows
                                for j in 0..32 {
                                    let ang = j as f32 * std::f32::consts::PI / 16.0;
                                    let x = bpos.x + srad * ang.cos();
                                    let y = bpos.y + srad * ang.sin();
                                    let h = self.ground_z_scaled(x, y).unwrap_or(bpos.z);
                                    push_billboard(
                                        &mut smoke_alpha,
                                        Vec3::new(x, y, h + k * (0.4 + sg)),
                                        right,
                                        up,
                                        k * (0.73 + sg * 2.1),
                                        [0.40 + 0.07 * (j as f32).sin(), 0.29, 0.17, 0.67 * (1.0 - sg)],
                                    );
                                }
                            }
                            for pt in &b.parts {
                                let reach = 1.0 - (-dt_b * 1.85).exp();
                                let mut c = bpos + pt.dir * (pt.spd * k * 2.6 * reach);
                                if pt.hot && dt_b < 1.85 {
                                    let g = dt_b / 1.85;
                                    let mut spark = bpos + pt.dir * (k * pt.spd * 8.0 * reach);
                                    spark.z += k * (0.43 + dt_b * 2.2 - 3.8 * dt_b * dt_b);
                                    let tail = pt.dir * 1.2 - Vec3::Z * dt_b;
                                    let side = tail.cross(forward).normalize_or_zero();
                                    push_sprite_quad(
                                        &mut puffs_add,
                                        spark,
                                        tail * (0.36 * k),
                                        side * (0.038 * k),
                                        [7.0, 2.1, 0.28, 1.0 - g],
                                    );
                                    c.z += k * (0.33 + dt_b * (0.7 + pt.seed));
                                    let heat = (1.0 - g * 1.14).max(0.0);
                                    push_billboard(
                                        &mut puffs_add,
                                        c,
                                        right,
                                        up,
                                        k * pt.size * (0.58 + 1.75 * g),
                                        [4.7, 0.38 + heat * 1.5, 0.085, 0.64 * heat],
                                    );
                                } else if !pt.hot {
                                    let g = ((dt_b - 0.14) / 4.2).clamp(0.0, 1.0);
                                    if g < 1.0 {
                                        let dark = 0.029 + 0.075 * pt.seed;
                                        push_billboard(
                                            &mut smoke_alpha,
                                            c + Vec3::new(k * g * g, 0.0, k * dt_b * (1.18 + pt.seed)),
                                            right,
                                            up,
                                            k * pt.size * (0.88 + 3.6 * g),
                                            [dark, dark * 0.89, dark * 0.83, 0.86 * (1.0 - g * g)],
                                        );
                                    }
                                }
                            }
                            push_sprite_quad(
                                &mut puffs_alpha,
                                bpos + Vec3::Z * (k * 0.08).max(2.0),
                                Vec3::new(k * 3.0, 0.0, 0.0),
                                Vec3::new(0.0, k * 3.0, 0.0),
                                [0.0, 0.0, 0.0, 0.55 * (dt_b * 3.0).clamp(0.0, 1.0)],
                            );
                        } else if dt_b >= 4.5 {
                            push_sprite_quad(
                                &mut puffs_alpha,
                                bpos + Vec3::Z * (k * 0.08).max(2.0),
                                Vec3::new(k * 3.0, 0.0, 0.0),
                                Vec3::new(0.0, k * 3.0, 0.0),
                                [0.05, 0.04, 0.04, 0.50],
                            );
                        }
                    }
                }
            }
        }

        // Compute screen-space exhaust heat shimmer + impact flash for the HDR post-pass
        let vignette = if self.camera_mode == CameraMode::Seeker { 0.46 } else { 0.17 };
        let flash = if self.boom.is_some() {
            2.7 * (-self.impact_age() * 13.0).exp()
        } else {
            0.0
        };
        let mut heat = [0.0f32; 4];
        if let Some(frame) = &self.current_frame {
            if self.vis_ready && self.boom.is_none() && self.camera_mode != CameraMode::Seeker {
                let is_boost = frame.stage == "BOOST";
                let p = self.vis_pos + self.vis_f * ((if is_boost { NOZZLE_X - 1.3 } else { TAIL_X - 0.85 }) * self.model_scale);
                let clip = vp * p.extend(1.0);
                if clip.w > 0.001 {
                    let ndc = clip.truncate() / clip.w;
                    let radius = self.model_scale * (if is_boost { 1.12 } else { 0.45 }) / (p - eye).length().max(1.0);
                    if radius > 0.004 && ndc.x.abs() < 1.2 && ndc.y.abs() < 1.2 {
                        let u = ndc.x * 0.5 + 0.5;
                        let v = 0.5 - ndc.y * 0.5; // top-down UV matching blit.wgsl
                        heat = [u, v, aspect / radius, 1.0 / radius];
                    }
                }
            }
        }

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
            pending_mesh: self.pending_mesh.clone(),
            pending_mosaic: self.pending_mosaic.clone(),
            uploaded_terrain_ver: self.uploaded_terrain_ver.clone(),
            uploaded_mosaic_id: self.uploaded_mosaic_id.clone(),
            mesh_draws,
            stealth_livery: self.missile_livery == MissileLivery::BlockVaBlack,
            vp: vp.to_cols_array_2d(),
            beams_add,
            ribbons,
            puffs_alpha,
            smoke_alpha,
            rings_add,
            puffs_add,
            post_vignette: vignette,
            post_flash: flash,
            post_time: elapsed,
            post_heat: heat,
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

    fn draw_2d_overlay(&self, painter: egui::Painter, rect: Rect, p: &Palette, elapsed: f32) {
        // Full optical Seeker FPV HUD replaces duplicate pins & bottom telemetry pill
        if self.camera_mode == CameraMode::Seeker && self.vis_ready {
            self.draw_seeker_hud(&painter, rect, elapsed);
            return;
        }

        let close = self.vis_ready && self.sm_dist < 950.0;
        let draw_pin = |world_opt: Option<Vec3>, color: Color32, label: &str| {
            let Some(w) = world_opt else { return };
            let gz = self.ground_z_scaled(w.x, w.y).unwrap_or(w.z * self.v_exag);
            let anchor = Vec3::new(w.x, w.y, (w.z * self.v_exag).max(gz));
            if close {
                if let Some(p0) = self.project(anchor + Vec3::Z * 15.0, rect) {
                    let d = 6.0;
                    let pts = vec![
                        p0 + Vec2::new(0.0, -d),
                        p0 + Vec2::new(d, 0.0),
                        p0 + Vec2::new(0.0, d),
                        p0 + Vec2::new(-d, 0.0),
                        p0 + Vec2::new(0.0, -d),
                    ];
                    painter.add(egui::Shape::line(pts, Stroke::new(1.8, color)));
                }
                return;
            }
            let top = anchor + Vec3::Z * (self.sm_dist * 0.035).clamp(18.0, 1200.0);
            if let (Some(p0), Some(p1)) = (self.project(anchor, rect), self.project(top, rect)) {
                painter.line_segment([p0, p1], Stroke::new(1.5, color.gamma_multiply(0.85)));
                painter.circle_filled(p0, 3.5, color);
                painter.circle_filled(p1, 4.5, color);
                painter.circle_stroke(p1, 4.5, Stroke::new(1.5, Color32::from_rgb(16, 20, 26)));
                draw_tag(&painter, p1 + Vec2::new(8.0, -9.0), label, color);
            }
        };

        draw_pin(self.start_world, p.launch, "Launch");
        draw_pin(self.target_world, p.target, "Target");
        draw_pin(self.pullup_world, p.terminal, "Pull-up");

        // Profile hover-sync marker in 3D space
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
            if self.vis_ready && (self.sm_dist > 1100.0 || self.camera_mode == CameraMode::Overview) {
                if let Some(sp) = self.project(self.vis_pos, rect) {
                    let col = p.stage_color(&frame.stage);
                    draw_tag(&painter, sp + Vec2::new(12.0, -10.0), &self.label, col);
                }
            }
        }

        // Compact bottom-left telemetry pill when flying in exterior camera
        if let Some(frame) = &self.current_frame {
            let agl_txt = read_agl(frame)
                .map(|a| format!("{a:.0} m"))
                .unwrap_or_else(|| "—".into());
            let spd = read_speed(frame);
            let live_mach = frame.prop.as_ref().and_then(|pr| pr.mach);
            let mach = live_mach.unwrap_or(spd as f64 / 340.3);
            let m_pfx = if live_mach.is_some() { "M" } else { "M~" };
            let txt = format!(
                "{}  ·  ALT {:.0} m  ·  AGL {}  ·  SPD {:.0} m/s ({} {:.2})",
                frame.stage, frame.truth.alt, agl_txt, spd, m_pfx, mach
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

        if self.active_mosaic_id != 0
            && self.mosaic_loaded_id != self.active_mosaic_id
            && self.terrain_style == TerrainStyle::Satellite
        {
            let txt = "Streaming satellite imagery…";
            let galley = painter.layout_no_wrap(
                txt.to_string(),
                FontId::monospace(10.5),
                Color32::from_rgb(200, 212, 228),
            );
            let pos = Pos2::new(rect.right() - galley.size().x - 24.0, rect.bottom() - 28.0);
            draw_hud_bar(&painter, pos, txt);
        }
    }

    /// Full optical first-person Seeker HUD (pitch ladder, scrolling compass tape, target diamond,
    /// airspeed & altitude tapes, and low-AGL TERRAIN alert) matching web2.
    fn draw_seeker_hud(&self, painter: &egui::Painter, rect: Rect, elapsed: f32) {
        let Some(frame) = &self.current_frame else { return };
        let w = rect.width();
        let h = rect.height();
        let c = rect.center();
        let unit = (w / 760.0).min(h / 480.0).clamp(0.65, 1.35);
        let compact = w < 450.0 || h < 300.0;
        let ink = Color32::from_rgb(170, 255, 216);
        let hot = Color32::from_rgb(255, 206, 116);
        let warn_col = Color32::from_rgb(255, 158, 118);
        let dark = Color32::from_rgba_unmultiplied(3, 24, 27, 196);
        let shadow = Color32::from_rgba_unmultiplied(0, 16, 21, 220);
        let lw = (1.25 * unit).max(1.0);

        let draw_line = |p0: Pos2, p1: Pos2, col: Color32, width: f32| {
            painter.line_segment([p0 + Vec2::new(0.0, 1.0), p1 + Vec2::new(0.0, 1.0)], Stroke::new(width + 1.0, shadow));
            painter.line_segment([p0, p1], Stroke::new(width, col));
        };
        let draw_text = |pos: Pos2, text: &str, size: f32, col: Color32| {
            let font = FontId::monospace((size * unit).round().max(9.0));
            painter.text(pos + Vec2::new(0.0, 1.0), egui::Align2::CENTER_CENTER, text, font.clone(), shadow);
            painter.text(pos, egui::Align2::CENTER_CENTER, text, font, col);
        };
        let draw_box = |center: Pos2, bw: f32, bh: f32, text: &str, col: Color32| {
            let r = Rect::from_center_size(center, Vec2::new(bw, bh));
            painter.rect_filled(r, CornerRadius::ZERO, dark);
            painter.rect_stroke(r, CornerRadius::ZERO, Stroke::new(lw, col), egui::StrokeKind::Inside);
            draw_text(center, text, 13.5, col);
        };

        let side = (w * 0.108).max(46.0);
        let top = rect.top() + (h * 0.32).min(if w < 505.0 { 89.0 } else { 56.0 } + 18.0 * unit);
        let half = (w * 0.31).min(214.0 * unit);
        let focal = (h * 0.5) / (0.5 * self.sm_fov_deg.to_radians()).tan().max(0.05);

        let fwd = self.last_forward;
        let right = self.last_right;
        let up = self.last_up;
        let heading = if fwd.x.hypot(fwd.y) < 0.001 {
            frame.att.yaw as f32
        } else {
            fwd.x.atan2(fwd.y).to_degrees()
        };
        let fmt_hdg = |n: f32| format!("{:03}", ((n.round() as i32) + 720) % 360);

        // 1. Clipped, bank- & pitch-aligned artificial horizon pitch ladder
        let pitch = fwd.z.clamp(-1.0, 1.0).asin();
        let bank_rot = right.z.atan2(up.z);
        let (cb, sb) = (bank_rot.cos(), bank_rot.sin());
        let xform = |lx: f32, ly: f32| -> Pos2 {
            Pos2::new(c.x + lx * cb - ly * sb, c.y + lx * sb + ly * cb)
        };
        let ladder_clip = Rect::from_min_max(
            Pos2::new(rect.left() + side + 40.0 * unit, top + 28.0 * unit),
            Pos2::new(rect.right() - side - 40.0 * unit, rect.bottom() - 62.0 * unit),
        );
        if ladder_clip.is_positive() {
            let lp = painter.with_clip_rect(ladder_clip);
            for deg in (-90i32..=90).step_by(5) {
                let diff = pitch - (deg as f32).to_radians();
                if diff.abs() >= std::f32::consts::FRAC_PI_2 - 0.02 {
                    continue;
                }
                let y = focal * diff.tan();
                if y.abs() > h * 0.48 {
                    continue;
                }
                let major = deg % 10 == 0;
                let span = (w * 0.21).min((if deg == 0 { 138.0 } else if major { 79.0 } else { 54.0 }) * unit);
                let gap = 25.0 * unit;
                let alpha = if deg == 0 { 255 } else if major { 224 } else { 153 };
                let col = Color32::from_rgba_unmultiplied(170, 255, 216, alpha);
                let st = Stroke::new(lw, col);
                for s in [-1.0f32, 1.0] {
                    if deg < 0 {
                        // Dashed dive bars
                        let segs = 4;
                        for k in 0..segs {
                            let t0 = k as f32 / segs as f32;
                            let t1 = ((k as f32 + 0.58) / segs as f32).min(1.0);
                            let x0 = s * (gap + (span - gap) * t0);
                            let x1 = s * (gap + (span - gap) * t1);
                            lp.line_segment([xform(x0, y), xform(x1, y)], st);
                        }
                    } else {
                        lp.line_segment([xform(s * gap, y), xform(s * span, y)], st);
                    }
                    if deg != 0 {
                        let tick_y = y + (deg.signum() as f32) * 4.5 * unit;
                        lp.line_segment([xform(s * span, y), xform(s * span, tick_y)], st);
                    }
                    if major && !compact {
                        let pos = xform(s * (span + 16.0 * unit), y);
                        lp.text(
                            pos,
                            egui::Align2::CENTER_CENTER,
                            deg.to_string(),
                            FontId::monospace((10.5 * unit).round().max(9.0)),
                            col,
                        );
                    }
                }
            }
        }

        // 2. Center boresight flight-path marker
        painter.circle_stroke(c, 4.0 * unit, Stroke::new(lw, ink));
        for s in [-1.0f32, 1.0] {
            draw_line(
                Pos2::new(c.x + s * 7.0 * unit, c.y),
                Pos2::new(c.x + s * 20.0 * unit, c.y),
                ink,
                lw,
            );
        }
        draw_line(
            Pos2::new(c.x, c.y - 7.0 * unit),
            Pos2::new(c.x, c.y - 13.0 * unit),
            ink,
            lw,
        );

        // 3. Scrolling compass tape + boxed digital heading
        let x_scale = half / 35.0;
        draw_line(Pos2::new(c.x - half, top), Pos2::new(c.x + half, top), ink, lw);
        let mut tick = ((heading - 35.0) / 5.0).ceil() as i32 * 5;
        while (tick as f32) <= heading + 35.0 {
            let x = c.x + (tick as f32 - heading) * x_scale;
            let len = if tick % 10 == 0 { 8.0 } else { 4.0 } * unit;
            draw_line(Pos2::new(x, top), Pos2::new(x, top + len), ink, lw);
            if tick % 10 == 0 {
                draw_text(Pos2::new(x, top + 16.0 * unit), &fmt_hdg(tick as f32), 10.0, ink);
            }
            tick += 5;
        }
        draw_box(Pos2::new(c.x, top - 11.0 * unit), 49.0 * unit, 21.0 * unit, &fmt_hdg(heading), ink);

        // 4. Target bearing caret + 3D-projected target diamond & corner lock brackets
        let mut warning_y = rect.top() + h * 0.78;
        if let (Some(tw), Some((lat0, lon0))) = (self.target_world, self.origin) {
            let cur_w = Vec3::new(
                ((frame.truth.lon - lon0) * self.m_per_lon) as f32,
                ((frame.truth.lat - lat0) * self.m_per_lat) as f32,
                frame.truth.alt as f32 * self.v_exag,
            );
            let tw_scaled = self.scale_z(tw);
            let delta = tw_scaled - cur_w;
            let bearing = wrap_ang(delta.x.atan2(delta.y) - heading.to_radians());
            let caret_x = c.x + bearing.to_degrees().clamp(-35.0, 35.0) * x_scale;
            painter.add(egui::Shape::convex_polygon(
                vec![
                    Pos2::new(caret_x, top + 1.0),
                    Pos2::new(caret_x - 5.0 * unit, top + 10.0 * unit),
                    Pos2::new(caret_x + 5.0 * unit, top + 10.0 * unit),
                ],
                hot,
                Stroke::NONE,
            ));

            let gz = self.ground_z_scaled(tw.x, tw.y).unwrap_or(tw_scaled.z);
            let pt = self.project(Vec3::new(tw.x, tw.y, tw_scaled.z.max(gz) + 2.0), rect);
            let range_m = delta.x.hypot(delta.y).hypot(delta.z / self.v_exag);
            let range_txt = if range_m >= 1000.0 {
                format!("{:.2} KM", range_m / 1000.0)
            } else {
                format!("{:.0} M", range_m)
            };
            let in_frame = pt.filter(|tp| {
                tp.x > rect.left() + 26.0 * unit
                    && tp.x < rect.right() - 26.0 * unit
                    && tp.y > top + 25.0 * unit
                    && tp.y < rect.bottom() - 24.0 * unit
            });
            if let Some(tp) = in_frame {
                if (tp.x - c.x).abs() < 108.0 * unit && (tp.y - warning_y).abs() < 55.0 * unit {
                    warning_y = (top + 44.0 * unit).max(rect.top() + h * 0.34);
                }
                let d = 13.0 * unit;
                let st_t = Stroke::new(1.7 * unit, hot);
                painter.add(egui::Shape::closed_line(
                    vec![
                        tp + Vec2::new(0.0, -d),
                        tp + Vec2::new(d, 0.0),
                        tp + Vec2::new(0.0, d),
                        tp + Vec2::new(-d, 0.0),
                    ],
                    st_t,
                ));
                for a in [-1.0f32, 1.0] {
                    for b in [-1.0f32, 1.0] {
                        let p0 = tp + Vec2::new(11.0 * a * unit, 18.0 * b * unit);
                        let p1 = tp + Vec2::new(18.0 * a * unit, 18.0 * b * unit);
                        let p2 = tp + Vec2::new(18.0 * a * unit, 11.0 * b * unit);
                        painter.line_segment([p0, p1], st_t);
                        painter.line_segment([p1, p2], st_t);
                    }
                }
                let lbl_y = if tp.y > rect.bottom() - 48.0 * unit {
                    tp.y - 30.0 * unit
                } else {
                    tp.y + 30.0 * unit
                };
                draw_text(Pos2::new(tp.x, lbl_y), &range_txt, 12.0, hot);
            } else {
                draw_text(Pos2::new(c.x, rect.bottom() - 22.0 * unit), &format!("TGT  {range_txt}"), 12.0, hot);
            }
        }

        // 5. Left airspeed tape & right altitude tape
        let draw_tape = |x: f32, sign: f32, value: f32, step: f32, title: &str, subtext: &str| {
            let extent = (90.0 * unit).min(h * 0.17);
            let line_x = x + sign * 35.0 * unit;
            draw_line(Pos2::new(line_x, c.y - extent), Pos2::new(line_x, c.y + extent), ink, lw);
            let t0 = (value / step - 4.0).ceil() as i32;
            let t1 = (value / step + 4.0).floor() as i32;
            for tick in t0..=t1 {
                let y = c.y + (value / step - tick as f32) * extent / 4.0;
                if (tick < 0 && sign > 0.0) || (y - c.y).abs() < 14.0 * unit {
                    continue;
                }
                let tlen = if tick % 2 == 0 { 10.0 } else { 5.0 } * unit;
                draw_line(Pos2::new(line_x, y), Pos2::new(line_x - sign * tlen, y), ink, lw);
                if tick % 2 == 0 {
                    draw_text(Pos2::new(x - sign * 3.0 * unit, y), &(tick * step as i32).to_string(), 10.5, ink);
                }
            }
            draw_box(Pos2::new(x, c.y), 67.0 * unit, 24.0 * unit, &format!("{:.0}", value.round()), ink);
            draw_text(Pos2::new(x, c.y - extent - 15.0 * unit), title, 11.0, ink);
            draw_text(Pos2::new(x, c.y + extent + 15.0 * unit), subtext, 12.0, ink);
        };

        let spd = read_speed(frame);
        let agl = read_agl(frame);
        let live_mach = frame.prop.as_ref().and_then(|pr| pr.mach);
        let mach = live_mach.unwrap_or(spd as f64 / 340.3);
        let mach_txt = format!("{}{:.2}", if live_mach.is_some() { "M " } else { "M~" }, mach);
        let agl_txt = agl.map(|a| format!("AGL {:.0}", a.round())).unwrap_or_else(|| "AGL —".into());
        let alt_step = if frame.truth.alt < 2000.0 { 25.0 } else { 100.0 };

        draw_tape(rect.left() + side, 1.0, spd * 1.94384, 10.0, "EST KT", &mach_txt);
        draw_tape(rect.right() - side, -1.0, frame.truth.alt as f32, alt_step, "ALT M", &agl_txt);

        // 6. Low-AGL TERRAIN alert
        if let Some(a) = agl {
            if a < 75.0 && self.boom.is_none() && frame.stage != "PRE_LAUNCHED" {
                let pulse = (0.78 + 0.22 * (elapsed * 9.0).sin()).clamp(0.5, 1.0);
                let col = warn_col.gamma_multiply(pulse);
                draw_box(Pos2::new(c.x, warning_y), 131.0 * unit, 25.0 * unit, "TERRAIN", col);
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
                        for mode in [CameraMode::Chase, CameraMode::Seeker, CameraMode::Overview] {
                            let tip = match mode {
                                CameraMode::Chase => "Follow missile (drag to orbit, click again to recenter)",
                                CameraMode::Seeker => "First-person nose seeker HUD",
                                CameraMode::Overview => "Frame full route (right-drag / WASD to pan)",
                            };
                            if seg_button(ui, &hud_p, mode.label(), self.camera_mode == mode)
                                .on_hover_text(tip)
                                .clicked()
                            {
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
                            if seg_button(ui, &hud_p, "View", self.show_view_menu).clicked() {
                                self.show_view_menu = !self.show_view_menu;
                            }
                            for style in [TerrainStyle::Terrain, TerrainStyle::Satellite] {
                                if seg_button(ui, &hud_p, style.label(), self.terrain_style == style).clicked() {
                                    self.terrain_style = style;
                                }
                            }
                        });
                });
            });
        });

        if self.show_view_menu {
            let pop_w = 256.0;
            let pop_rect = Rect::from_min_size(
                Pos2::new((rect.right() - pop_w - 10.0).max(rect.left() + 10.0), rect.top() + 46.0),
                Vec2::new(pop_w, 276.0),
            );
            ui.scope_builder(egui::UiBuilder::new().max_rect(pop_rect), |ui| {
                egui::Frame::new()
                    .fill(p.surface)
                    .stroke(Stroke::new(1.0, p.border_strong))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(egui::Margin::same(10))
                    .show(ui, |ui| {
                        ui.label(egui::RichText::new("Overlays").size(11.5).strong().color(p.ink));
                        ui.add_space(2.0);
                        ui.checkbox(&mut self.show_planned, "Planned route");
                        ui.checkbox(&mut self.show_flown, "Flown path");
                        ui.checkbox(&mut self.show_ekf, "EKF track");
                        ui.checkbox(&mut self.show_contours, "Elevation contours");
                        ui.separator();
                        ui.label(egui::RichText::new("Scene").size(11.5).strong().color(p.ink));
                        ui.add_space(2.0);
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Lighting").size(11.5).color(p.ink_muted));
                            egui::ComboBox::from_id_salt(("3d_light", self.viewport_id))
                                .selected_text(self.lighting.label())
                                .width(148.0)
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
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Tomahawk").size(11.5).color(p.ink_muted));
                            egui::ComboBox::from_id_salt(("3d_livery", self.viewport_id))
                                .selected_text(self.missile_livery.label())
                                .width(148.0)
                                .show_ui(ui, |ui| {
                                    for v in [MissileLivery::BlockVbGray, MissileLivery::BlockVaBlack] {
                                        ui.selectable_value(&mut self.missile_livery, v, v.label());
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
    Fin,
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
    pending_mesh: Option<Arc<(u64, Vec<TerrainVertex>, Vec<u32>, f32)>>,
    pending_mosaic: Option<Arc<SatelliteMosaic>>,
    uploaded_terrain_ver: Arc<AtomicU64>,
    uploaded_mosaic_id: Arc<AtomicU64>,
    mesh_draws: Vec<(MeshKind, MeshUniforms)>,
    stealth_livery: bool,
    vp: [[f32; 4]; 4],
    beams_add: Vec<EffectVertex>,
    ribbons: Vec<EffectVertex>,
    puffs_alpha: Vec<EffectVertex>,
    smoke_alpha: Vec<EffectVertex>,
    rings_add: Vec<EffectVertex>,
    puffs_add: Vec<EffectVertex>,
    post_vignette: f32,
    post_flash: f32,
    post_time: f32,
    post_heat: [f32; 4],
}

struct Render3dCallback {
    packet: FramePacket,
}

impl egui_wgpu::CallbackTrait for Render3dCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(res) = callback_resources.get_mut::<Gpu3dResources>() else {
            return Vec::new();
        };

        let vp_id = self.packet.viewport_id;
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

        let render_w = self.packet.viewport_px[0].clamp(2, 4096);
        let render_h = self.packet.viewport_px[1].clamp(2, 2560);

        // Single concatenated upload for all ribbon & volumetric sprite batches
        let total_eff = self.packet.beams_add.len()
            + self.packet.ribbons.len()
            + self.packet.puffs_alpha.len()
            + self.packet.smoke_alpha.len()
            + self.packet.rings_add.len()
            + self.packet.puffs_add.len();
        if total_eff > 0 {
            res.ensure_effect_buffer(device, total_eff);
            let mut all = Vec::with_capacity(total_eff);
            all.extend_from_slice(&self.packet.beams_add);
            all.extend_from_slice(&self.packet.ribbons);
            all.extend_from_slice(&self.packet.puffs_alpha);
            all.extend_from_slice(&self.packet.smoke_alpha);
            all.extend_from_slice(&self.packet.rings_add);
            all.extend_from_slice(&self.packet.puffs_add);
            queue.write_buffer(&res.dyn_effect_vbo, 0, bytemuck::cast_slice(&all));
        }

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
        let eff_bg_smoke = mk_eff_bg(3.0);
        let eff_bg_beam = mk_eff_bg(4.0);

        let target_is_srgb = if res.target_format.is_srgb() { 1.0 } else { 0.0 };
        res.ensure_viewport(device, vp_id, render_w, render_h);
        let target = res.viewports.get(&vp_id).unwrap();

        // Update HDR post-process uniforms (vignette, impact flash, heat shimmer, elapsed time)
        let blit_u = BlitUniforms {
            flags: [
                target_is_srgb,
                self.packet.post_vignette,
                self.packet.post_flash,
                self.packet.post_time,
            ],
            heat: self.packet.post_heat,
        };
        queue.write_buffer(&target.blit_ubuf, 0, bytemuck::bytes_of(&blit_u));

        // --- Pass 1: 4x MSAA Linear HDR Scene Pass ---
        {
            let mut pass = egui_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("viewer3d_hdr_scene_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.msaa_view,
                    resolve_target: Some(&target.resolve_view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.02, g: 0.04, b: 0.08, a: 1.0 }),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &target.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0), // Reversed-Z infinity
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            // 1. Sky dome (HDR atmospheric clouds + solar disc)
            pass.set_pipeline(&res.sky_pipeline);
            pass.set_bind_group(0, &res.sky_bg, &[]);
            pass.draw(0..3, 0..1);

            // 2. Horizon apron + DEM terrain with baked AO/shadows, satellite drape & noise atlas
            if let Some(terr) = res.terrains.get(&vp_id) {
                pass.set_pipeline(&res.terrain_pipeline);
                pass.set_bind_group(2, &res.noise_bg, &[]);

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

            // 3. PBR BGM-109E Tomahawk Block V airframe, 3-fin inverted-Y tail, airfoil wings, Mk 135 booster & shock diamonds
            let paint_bg = if self.packet.stealth_livery {
                &res.paint_bg_stealth
            } else {
                &res.paint_bg_gray
            };
            for (kind, bg) in &mesh_bgs {
                let (pipe, mesh) = match kind {
                    MeshKind::Airframe => (&res.mesh_pipeline_opaque, &res.mesh_airframe),
                    MeshKind::Fin => (&res.mesh_pipeline_opaque, &res.mesh_fin),
                    MeshKind::WingR => (&res.mesh_pipeline_opaque, &res.mesh_wing_r),
                    MeshKind::WingL => (&res.mesh_pipeline_opaque, &res.mesh_wing_l),
                    MeshKind::Booster => (&res.mesh_pipeline_opaque, &res.mesh_booster),
                    MeshKind::BoosterAlpha => (&res.mesh_pipeline_alpha, &res.mesh_booster),
                    MeshKind::FlameOuter => (&res.mesh_pipeline_additive, &res.mesh_flame_outer),
                    MeshKind::FlameInner => (&res.mesh_pipeline_additive, &res.mesh_flame_inner),
                };
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, bg, &[]);
                pass.set_bind_group(1, paint_bg, &[]);
                pass.set_vertex_buffer(0, mesh.vbo.slice(..));
                pass.draw(0..mesh.count, 0..1);
            }

            // 4. Depth-tested 3D beacons, ribbons, shadows, billowing smoke, shockwaves & HDR flares
            if total_eff > 0 {
                let mut offset = 0u32;
                let n_beam = self.packet.beams_add.len() as u32;
                let n_rib = self.packet.ribbons.len() as u32;
                let n_pa = self.packet.puffs_alpha.len() as u32;
                let n_smk = self.packet.smoke_alpha.len() as u32;
                let n_ring = self.packet.rings_add.len() as u32;
                let n_padd = self.packet.puffs_add.len() as u32;

                pass.set_vertex_buffer(0, res.dyn_effect_vbo.slice(..));
                if n_beam > 0 {
                    pass.set_pipeline(&res.effect_pipeline_additive);
                    pass.set_bind_group(0, &eff_bg_beam, &[]);
                    pass.set_bind_group(1, &res.noise_bg, &[]);
                    pass.draw(offset..offset + n_beam, 0..1);
                    offset += n_beam;
                }
                if n_rib > 0 {
                    pass.set_pipeline(&res.effect_pipeline_alpha);
                    pass.set_bind_group(0, &eff_bg_ribbon, &[]);
                    pass.set_bind_group(1, &res.noise_bg, &[]);
                    pass.draw(offset..offset + n_rib, 0..1);
                    offset += n_rib;
                }
                if n_pa > 0 {
                    pass.set_pipeline(&res.effect_pipeline_alpha);
                    pass.set_bind_group(0, &eff_bg_puff, &[]);
                    pass.set_bind_group(1, &res.noise_bg, &[]);
                    pass.draw(offset..offset + n_pa, 0..1);
                    offset += n_pa;
                }
                if n_smk > 0 {
                    pass.set_pipeline(&res.effect_pipeline_alpha);
                    pass.set_bind_group(0, &eff_bg_smoke, &[]);
                    pass.set_bind_group(1, &res.noise_bg, &[]);
                    pass.draw(offset..offset + n_smk, 0..1);
                    offset += n_smk;
                }
                if n_ring > 0 {
                    pass.set_pipeline(&res.effect_pipeline_additive);
                    pass.set_bind_group(0, &eff_bg_ring, &[]);
                    pass.set_bind_group(1, &res.noise_bg, &[]);
                    pass.draw(offset..offset + n_ring, 0..1);
                    offset += n_ring;
                }
                if n_padd > 0 {
                    pass.set_pipeline(&res.effect_pipeline_additive);
                    pass.set_bind_group(0, &eff_bg_puff, &[]);
                    pass.set_bind_group(1, &res.noise_bg, &[]);
                    pass.draw(offset..offset + n_padd, 0..1);
                }
            }
        }

        // --- Pass 2: Quarter-Resolution HDR Bloom Bright-Pass ---
        {
            let mut bpass = egui_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("viewer3d_bloom_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.bloom_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            bpass.set_pipeline(&res.bloom_pipeline);
            bpass.set_bind_group(0, &target.bloom_bg, &[]);
            bpass.draw(0..3, 0..1);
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

fn read_speed(frame: &TelemetryFrame) -> f32 {
    let gs = frame.vel.ground_speed as f32;
    let spd = if gs > 0.001 {
        gs.hypot(frame.vel.up as f32)
    } else {
        (frame.vel.north as f32).hypot(frame.vel.east as f32).hypot(frame.vel.up as f32)
    };
    spd
}

fn read_agl(frame: &TelemetryFrame) -> Option<f32> {
    frame
        .truth
        .agl
        .or_else(|| frame.truth.ground_alt.map(|g| frame.truth.alt - g))
        .map(|v| v as f32)
}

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

/// Smoothly fades a trail's alpha over a constant arc-length `fade_len` behind its live tip,
/// inserting an exact split vertex at `fade_len` so the fade front never pulses at 10 Hz.
fn apply_tip_fade(pts: &mut Vec<Vec3>, cols: &mut Vec<[f32; 4]>, fade_len: f32) {
    if fade_len <= 0.01 || pts.len() < 2 || pts.len() != cols.len() {
        return;
    }
    let last = pts.len() - 1;
    let tip_col = cols[last];
    cols[last][3] = 0.0;
    let mut acc = 0.0f32;
    for i in (1..=last).rev() {
        let seg_len = pts[i].distance(pts[i - 1]);
        if seg_len < 1e-4 {
            cols[i - 1][3] = 0.0;
            continue;
        }
        if acc + seg_len <= fade_len {
            acc += seg_len;
            let t = (acc / fade_len).clamp(0.0, 1.0);
            cols[i - 1][3] *= t * t * (3.0 - 2.0 * t);
        } else {
            let frac = ((fade_len - acc) / seg_len).clamp(0.0, 1.0);
            let split_pt = pts[i].lerp(pts[i - 1], frac);
            let c_a = if i == last { tip_col } else { cols[i] };
            let c_b = cols[i - 1];
            let split_col = [
                c_a[0] + (c_b[0] - c_a[0]) * frac,
                c_a[1] + (c_b[1] - c_a[1]) * frac,
                c_a[2] + (c_b[2] - c_a[2]) * frac,
                c_b[3],
            ];
            pts.insert(i, split_pt);
            cols.insert(i, split_col);
            break;
        }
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
