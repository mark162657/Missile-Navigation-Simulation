use crate::dem_mmap::TerrainPatch;
use crate::tile_cache::{lat_to_merc_y, lon_to_merc_x};
use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};
use rayon::prelude::*;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct TerrainVertex {
    pub pos: [f32; 3],
    pub nrm: [f32; 3],
    pub uv_merc: [f32; 2],
    pub elev_water: [f32; 2],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct MeshVertex {
    pub pos: [f32; 3],
    pub nrm: [f32; 3],
    pub col: [f32; 3],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct EffectVertex {
    pub pos: [f32; 3],
    pub uv: [f32; 2],
    pub col: [f32; 4],
}

// --- Tomahawk Block V Airframe Constants (body meters: +X nose, +Y right, +Z up) ---
pub const BODY_R: f32 = 0.26;
pub const NOSE_X: f32 = 2.95;
pub const TAIL_X: f32 = -2.66;
pub const BOOST_TAIL_X: f32 = -3.78;
pub const NOZZLE_X: f32 = -4.02;
pub const BOOST_CENTER_X: f32 = (TAIL_X + NOZZLE_X) * 0.5;
pub const WING_PIVOT: Vec3 = Vec3::new(0.58, 0.10, -0.02);
pub const WING_STOWED_RAD: f32 = 82.0 * std::f32::consts::PI / 180.0;
pub const WINGTIP_L: Vec3 = Vec3::new(-0.02, -1.38, -0.02);
pub const WINGTIP_R: Vec3 = Vec3::new(-0.02, 1.38, -0.02);

const BODY_COL: [f32; 3] = [0.70, 0.74, 0.77];
const TRIM_COL: [f32; 3] = [0.52, 0.56, 0.61];
const DARK_COL: [f32; 3] = [0.14, 0.17, 0.20];
const BAND_COL: [f32; 3] = [0.84, 0.63, 0.22];

struct MeshBuilder {
    verts: Vec<MeshVertex>,
}

impl MeshBuilder {
    fn new() -> Self {
        Self { verts: Vec::new() }
    }
    fn vert(&mut self, p: Vec3, n: Vec3, col: [f32; 3]) {
        self.verts.push(MeshVertex {
            pos: p.to_array(),
            nrm: n.to_array(),
            col,
        });
    }
    fn tri(&mut self, a: Vec3, b: Vec3, c: Vec3, col: [f32; 3]) {
        let n = (b - a).cross(c - a).normalize_or_zero();
        self.vert(a, n, col);
        self.vert(b, n, col);
        self.vert(c, n, col);
    }
    fn quad(&mut self, a: Vec3, b: Vec3, c: Vec3, d: Vec3, col: [f32; 3]) {
        self.tri(a, b, c, col);
        self.tri(a, c, d, col);
    }
    fn revolve(&mut self, profile: &[(f32, f32, [f32; 3])], segs: usize) {
        let slope = |i: usize| -> f32 {
            let i0 = i.saturating_sub(1);
            let i1 = (i + 1).min(profile.len() - 1);
            let dx = (profile[i1].0 - profile[i0].0).abs().max(1e-6)
                * if profile[i1].0 >= profile[i0].0 { 1.0 } else { -1.0 };
            (profile[i1].1 - profile[i0].1) / dx
        };
        for i in 0..profile.len() - 1 {
            let (x0, r0, c0) = profile[i];
            let (x1, r1, c1) = profile[i + 1];
            let m0 = slope(i);
            let m1 = slope(i + 1);
            for j in 0..segs {
                let a0 = (j as f32 / segs as f32) * std::f32::consts::TAU;
                let a1 = ((j + 1) as f32 / segs as f32) * std::f32::consts::TAU;
                let (ca0, sa0) = (a0.cos(), a0.sin());
                let (ca1, sa1) = (a1.cos(), a1.sin());
                let p00 = Vec3::new(x0, r0 * ca0, r0 * sa0);
                let p01 = Vec3::new(x0, r0 * ca1, r0 * sa1);
                let p10 = Vec3::new(x1, r1 * ca0, r1 * sa0);
                let p11 = Vec3::new(x1, r1 * ca1, r1 * sa1);
                let n00 = Vec3::new(-m0, ca0, sa0).normalize_or_zero();
                let n01 = Vec3::new(-m0, ca1, sa1).normalize_or_zero();
                let n10 = Vec3::new(-m1, ca0, sa0).normalize_or_zero();
                let n11 = Vec3::new(-m1, ca1, sa1).normalize_or_zero();
                self.vert(p00, n00, c0);
                self.vert(p10, n10, c1);
                self.vert(p11, n11, c1);
                self.vert(p00, n00, c0);
                self.vert(p11, n11, c1);
                self.vert(p01, n01, c0);
            }
        }
    }
    fn plate(&mut self, poly: &[Vec3], dir: Vec3, thickness: f32, col: [f32; 3]) {
        let off = dir.normalize_or_zero() * (thickness * 0.5);
        let center: Vec3 = poly.iter().copied().sum::<Vec3>() / poly.len() as f32;
        let inset: Vec<Vec3> = poly.iter().map(|&p| center + (p - center) * 0.94).collect();
        let top: Vec<Vec3> = inset.iter().map(|&p| p + off).collect();
        let bot: Vec<Vec3> = inset.iter().map(|&p| p - off).collect();
        let edge_col = [col[0] * 0.78, col[1] * 0.78, col[2] * 0.78];
        for i in 1..poly.len() - 1 {
            self.tri(top[0], top[i], top[i + 1], col);
            self.tri(bot[0], bot[i + 1], bot[i], col);
        }
        for i in 0..poly.len() {
            let j = (i + 1) % poly.len();
            self.quad(top[i], poly[i], poly[j], top[j], edge_col);
            self.quad(poly[i], bot[i], bot[j], poly[j], edge_col);
        }
    }
}

pub fn build_airframe_mesh() -> Vec<MeshVertex> {
    let mut mb = MeshBuilder::new();
    let radome = [0.22, 0.26, 0.30];
    let tip = [0.12, 0.15, 0.18];
    mb.revolve(
        &[
            (NOSE_X, 0.004, tip),
            (NOSE_X - 0.07, 0.09, radome),
            (NOSE_X - 0.20, 0.165, radome),
            (NOSE_X - 0.44, 0.220, radome),
            (NOSE_X - 0.76, 0.248, BODY_COL),
            (NOSE_X - 0.86, 0.252, BAND_COL),
            (NOSE_X - 0.95, 0.254, BODY_COL),
            (NOSE_X - 1.38, BODY_R, BODY_COL),
            (TAIL_X + 0.36, BODY_R, BODY_COL),
            (TAIL_X + 0.08, 0.23, TRIM_COL),
            (TAIL_X, 0.215, DARK_COL),
            (TAIL_X, 0.135, DARK_COL),
            (TAIL_X + 0.08, 0.135, DARK_COL),
            (TAIL_X + 0.08, 0.001, DARK_COL),
        ],
        40,
    );
    // X-cruciform tail fins
    for deg in [45.0f32, 135.0, 225.0, 315.0] {
        let a = deg.to_radians();
        let (c, s) = (a.cos(), a.sin());
        let at = |x: f32, sp: f32| Vec3::new(x, c * (BODY_R * 0.55 + sp), s * (BODY_R * 0.55 + sp));
        mb.plate(
            &[at(-1.98, 0.0), at(-2.42, 0.58), at(-2.63, 0.58), at(-2.63, 0.0)],
            Vec3::new(0.0, -s, c),
            0.036,
            TRIM_COL,
        );
    }
    // Ventral turbofan scoop & dorsal spine fairing
    mb.plate(
        &[
            Vec3::new(-1.26, 0.0, -BODY_R + 0.02),
            Vec3::new(-1.58, 0.0, -0.47),
            Vec3::new(-2.16, 0.0, -0.47),
            Vec3::new(-2.26, 0.0, -BODY_R + 0.02),
        ],
        Vec3::Y,
        0.24,
        DARK_COL,
    );
    mb.plate(
        &[
            Vec3::new(1.20, 0.0, BODY_R - 0.03),
            Vec3::new(0.90, 0.0, BODY_R + 0.065),
            Vec3::new(-1.75, 0.0, BODY_R + 0.065),
            Vec3::new(-2.05, 0.0, BODY_R - 0.03),
        ],
        Vec3::Y,
        0.12,
        TRIM_COL,
    );
    mb.verts
}

pub fn build_wing_mesh(side: f32) -> Vec<MeshVertex> {
    let mut mb = MeshBuilder::new();
    let wz = -0.02;
    let half = 1.40;
    mb.plate(
        &[
            Vec3::new(0.58, side * 0.10, wz),
            Vec3::new(0.28, side * half, wz),
            Vec3::new(-0.16, side * half, wz),
            Vec3::new(-0.12, side * 0.10, wz),
        ],
        Vec3::Z,
        0.036,
        BODY_COL,
    );
    mb.verts
}

pub fn build_booster_mesh() -> Vec<MeshVertex> {
    let mut mb = MeshBuilder::new();
    let col = [0.36, 0.39, 0.43];
    mb.revolve(
        &[
            (TAIL_X, 0.23, col),
            (TAIL_X - 0.08, BODY_R + 0.01, col),
            (TAIL_X - 0.22, BODY_R + 0.01, BAND_COL),
            (TAIL_X - 0.29, BODY_R + 0.01, col),
            (BOOST_TAIL_X + 0.18, BODY_R + 0.01, col),
            (BOOST_TAIL_X, 0.21, DARK_COL),
            (NOZZLE_X, 0.165, DARK_COL),
        ],
        28,
    );
    mb.verts
}

pub fn build_flame_mesh(col: [f32; 3]) -> Vec<MeshVertex> {
    let mut mb = MeshBuilder::new();
    let tip = [col[0], col[1] * 0.65, col[2] * 0.45];
    mb.revolve(
        &[
            (0.0, 0.45, col),
            (-0.14, 1.0, col),
            (-0.52, 0.70, col),
            (-1.0, 0.02, tip),
        ],
        16,
    );
    mb.verts
}

pub fn build_horizon_apron(z_base: f32) -> (Vec<TerrainVertex>, Vec<u32>) {
    let s = 1.6e6_f32;
    let v = |x: f32, y: f32| TerrainVertex {
        pos: [x, y, z_base],
        nrm: [0.0, 0.0, 1.0],
        uv_merc: [0.0, 0.0],
        elev_water: [z_base, 0.0],
    };
    let verts = vec![v(-s, -s), v(s, -s), v(s, s), v(-s, s)];
    let idx = vec![0, 1, 2, 0, 2, 3];
    (verts, idx)
}

/// Build GPU vertex & index buffers for a `TerrainPatch` in parallel via `rayon`.
pub fn build_terrain_mesh(
    patch: &TerrainPatch,
    origin_lat: f64,
    origin_lon: f64,
) -> (Vec<TerrainVertex>, Vec<u32>) {
    let rows = patch.rows;
    let cols = patch.cols;
    let b = &patch.bounds;
    let m_per_lat = 111_320.0_f64;
    let m_per_lon = 111_320.0_f64 * origin_lat.to_radians().cos();
    let lat_step = (b.north - b.south) / (rows - 1) as f64;
    let lon_step = (b.east - b.west) / (cols - 1) as f64;
    let dx_m = (lon_step * m_per_lon).max(1.0) as f32;
    let dy_m = (lat_step * m_per_lat).max(1.0) as f32;

    let mut verts = vec![TerrainVertex::zeroed(); rows * cols];
    verts.par_chunks_mut(cols).enumerate().for_each(|(r, row_out)| {
        let lat = b.north - r as f64 * lat_step;
        let y = ((lat - origin_lat) * m_per_lat) as f32;
        let my = lat_to_merc_y(lat) as f32;
        let r_up = r.saturating_sub(1);
        let r_dn = (r + 1).min(rows - 1);

        for (c, slot) in row_out.iter_mut().enumerate() {
            let lon = b.west + c as f64 * lon_step;
            let x = ((lon - origin_lon) * m_per_lon) as f32;
            let mx = lon_to_merc_x(lon) as f32;
            let idx = r * cols + c;
            let z = patch.elev[idx];
            let wm = patch.water_mask[idx];

            let c_lt = c.saturating_sub(1);
            let c_rt = (c + 1).min(cols - 1);
            let dzdx = (patch.elev[r * cols + c_rt] - patch.elev[r * cols + c_lt]) / (2.0 * dx_m);
            // Note: row 0 is north (+Y), row+1 is south (-Y)
            let dzdy = (patch.elev[r_up * cols + c] - patch.elev[r_dn * cols + c]) / (2.0 * dy_m);
            let n = Vec3::new(-dzdx, -dzdy, 1.0).normalize_or_zero();

            *slot = TerrainVertex {
                pos: [x, y, z],
                nrm: n.to_array(),
                uv_merc: [mx, my],
                elev_water: [z, wm],
            };
        }
    });

    let mut indices = Vec::with_capacity((rows - 1) * (cols - 1) * 6);
    for r in 0..rows - 1 {
        let row_a = (r * cols) as u32;
        let row_b = ((r + 1) * cols) as u32;
        for c in 0..cols - 1 {
            let a = row_a + c as u32;
            let b_i = row_b + c as u32;
            // Diagonal matches TerrainPatch::ground_m_at: (0,0)-(1,0)-(0,1) and (0,1)-(1,0)-(1,1)
            indices.push(a);
            indices.push(b_i);
            indices.push(a + 1);
            indices.push(a + 1);
            indices.push(b_i);
            indices.push(b_i + 1);
        }
    }

    let _ = Vec2::ZERO;
    (verts, indices)
}
