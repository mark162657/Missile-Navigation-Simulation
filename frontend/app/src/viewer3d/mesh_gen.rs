use crate::dem_mmap::TerrainPatch;
use crate::tile_cache::{lat_to_merc_y, lon_to_merc_x};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use rayon::prelude::*;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct TerrainVertex {
    pub pos: [f32; 3],
    pub nrm: [f32; 3],
    pub uv_merc: [f32; 2],
    pub elev_water: [f32; 2],
    /// x = baked sky AO (0..1), y = max terrain slope along sun ray (at v_exag = 1.0)
    pub ao_shadow: [f32; 2],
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

// --- BGM-109E Tomahawk Block V / Va Constants (body meters: +X nose, +Y right, +Z up) ---
// Real specs: 5.56 m airframe, 6.25-6.46 m w/ Mk 135 booster, 0.52 m diameter, 2.67 m wingspan.
pub const BODY_R: f32 = 0.26;
pub const NOSE_X: f32 = 2.90;
pub const TAIL_X: f32 = -2.66;
pub const BOOST_START_X: f32 = -2.58;
pub const BOOST_TAIL_X: f32 = -3.48;
pub const NOZZLE_X: f32 = -3.54;
pub const BOOST_CENTER_X: f32 = (BOOST_START_X + NOZZLE_X) * 0.5;
pub const FIN_HINGE_X: f32 = -2.30;
pub const WING_PIVOT: Vec3 = Vec3::new(0.46, 0.14, 0.045);
pub const WING_STOWED_RAD: f32 = 82.0 * std::f32::consts::PI / 180.0;
pub const WINGTIP_L: Vec3 = Vec3::new(-0.08, -1.36, 0.045);
pub const WINGTIP_R: Vec3 = Vec3::new(-0.08, 1.36, 0.045);

// US Navy FS 36375 Tactical Haze Gray palette (overridden softly in shader for Stealth Black MST)
const BODY_COL: [f32; 3] = [0.64, 0.67, 0.70];
const BODY_LIGHT: [f32; 3] = [0.69, 0.72, 0.75];
const TRIM_COL: [f32; 3] = [0.54, 0.58, 0.62];
const STEEL_COL: [f32; 3] = [0.34, 0.37, 0.41];
const DARK_COL: [f32; 3] = [0.13, 0.15, 0.18];
const CAVITY_COL: [f32; 3] = [0.04, 0.05, 0.06];
const RADOME_COL: [f32; 3] = [0.46, 0.49, 0.53];
const GLASS_COL: [f32; 3] = [0.07, 0.12, 0.16];
const BAND_YELLOW: [f32; 3] = [0.85, 0.68, 0.18];
const BOOSTER_WHITE: [f32; 3] = [0.86, 0.87, 0.88];
const BOOSTER_BAND: [f32; 3] = [0.14, 0.30, 0.62];
const VANE_COPPER: [f32; 3] = [0.38, 0.14, 0.10];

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
    fn quad_smooth(
        &mut self,
        a: Vec3,
        na: Vec3,
        ca: [f32; 3],
        b: Vec3,
        nb: Vec3,
        cb: [f32; 3],
        c: Vec3,
        nc: Vec3,
        cc: [f32; 3],
        d: Vec3,
        nd: Vec3,
        cd: [f32; 3],
    ) {
        self.vert(a, na, ca);
        self.vert(b, nb, cb);
        self.vert(c, nc, cc);
        self.vert(a, na, ca);
        self.vert(c, nc, cc);
        self.vert(d, nd, cd);
    }

    fn revolve(&mut self, profile: &[(f32, f32, [f32; 3])], segs: usize) {
        self.revolve_shaped(profile, segs, |_x, r, _ang| r);
    }

    /// Surface of revolution with optional angular radius modulation (e.g., Block V nose chine).
    fn revolve_shaped<F>(&mut self, profile: &[(f32, f32, [f32; 3])], segs: usize, shape_r: F)
    where
        F: Fn(f32, f32, f32) -> f32,
    {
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
                let r00 = shape_r(x0, r0, a0);
                let r01 = shape_r(x0, r0, a1);
                let r10 = shape_r(x1, r1, a0);
                let r11 = shape_r(x1, r1, a1);
                let p00 = Vec3::new(x0, r00 * ca0, r00 * sa0);
                let p01 = Vec3::new(x0, r01 * ca1, r01 * sa1);
                let p10 = Vec3::new(x1, r10 * ca0, r10 * sa0);
                let p11 = Vec3::new(x1, r11 * ca1, r11 * sa1);
                let n00 = Vec3::new(-m0, ca0, sa0).normalize_or_zero();
                let n01 = Vec3::new(-m0, ca1, sa1).normalize_or_zero();
                let n10 = Vec3::new(-m1, ca0, sa0).normalize_or_zero();
                let n11 = Vec3::new(-m1, ca1, sa1).normalize_or_zero();
                self.quad_smooth(p00, n00, c0, p10, n10, c1, p11, n11, c1, p01, n01, c0);
            }
        }
    }

    /// Add a beveled box aligned with body axes (for conformal antennas, hatches, lugs, vanes).
    fn box_beveled(&mut self, min: Vec3, max: Vec3, top_inset: f32, col: [f32; 3]) {
        let edge = [col[0] * 0.80, col[1] * 0.80, col[2] * 0.80];
        let dx = (max.x - min.x) * top_inset;
        let dy = (max.y - min.y) * top_inset;
        let b0 = Vec3::new(min.x, min.y, min.z);
        let b1 = Vec3::new(max.x, min.y, min.z);
        let b2 = Vec3::new(max.x, max.y, min.z);
        let b3 = Vec3::new(min.x, max.y, min.z);
        let t0 = Vec3::new(min.x + dx, min.y + dy, max.z);
        let t1 = Vec3::new(max.x - dx, min.y + dy, max.z);
        let t2 = Vec3::new(max.x - dx, max.y - dy, max.z);
        let t3 = Vec3::new(min.x + dx, max.y - dy, max.z);
        self.quad(t0, t1, t2, t3, col);
        self.quad(b0, b3, b2, b1, edge);
        self.quad(b0, b1, t1, t0, edge);
        self.quad(b1, b2, t2, t1, edge);
        self.quad(b2, b3, t3, t2, edge);
        self.quad(b3, b0, t0, t3, edge);
    }

    /// Add a small cylinder along the X axis centered at `(y, z)` from `x0` to `x1`.
    fn cyl_x(&mut self, x0: f32, x1: f32, cy: f32, cz: f32, r0: f32, r1: f32, segs: usize, col: [f32; 3]) {
        let cap_col = [col[0] * 0.85, col[1] * 0.85, col[2] * 0.85];
        let c0 = Vec3::new(x0, cy, cz);
        let c1 = Vec3::new(x1, cy, cz);
        for j in 0..segs {
            let a0 = (j as f32 / segs as f32) * std::f32::consts::TAU;
            let a1 = ((j + 1) as f32 / segs as f32) * std::f32::consts::TAU;
            let (ca0, sa0) = (a0.cos(), a0.sin());
            let (ca1, sa1) = (a1.cos(), a1.sin());
            let p00 = Vec3::new(x0, cy + r0 * ca0, cz + r0 * sa0);
            let p01 = Vec3::new(x0, cy + r0 * ca1, cz + r0 * sa1);
            let p10 = Vec3::new(x1, cy + r1 * ca0, cz + r1 * sa0);
            let p11 = Vec3::new(x1, cy + r1 * ca1, cz + r1 * sa1);
            let n0 = Vec3::new(0.0, ca0, sa0);
            let n1 = Vec3::new(0.0, ca1, sa1);
            self.quad_smooth(p00, n0, col, p10, n0, col, p11, n1, col, p01, n1, col);
            if r0 > 1e-4 {
                self.tri(c0, p01, p00, cap_col);
            }
            if r1 > 1e-4 {
                self.tri(c1, p10, p11, cap_col);
            }
        }
    }

    /// Loft a closed polygon ring cross-section across multiple stations (airfoil wings & fins).
    fn loft_closed(&mut self, rings: &[Vec<Vec3>], colors: &[[f32; 3]]) {
        if rings.len() < 2 {
            return;
        }
        let m = rings[0].len();
        for s in 0..rings.len() - 1 {
            let r0 = &rings[s];
            let r1 = &rings[s + 1];
            let c0 = colors[s];
            let c1 = colors[s + 1];
            for k in 0..m {
                let kn = (k + 1) % m;
                let n0 = (r0[kn] - r0[k]).cross(r1[k] - r0[k]).normalize_or_zero();
                self.vert(r0[k], n0, c0);
                self.vert(r0[kn], n0, c0);
                self.vert(r1[kn], n0, c1);
                self.vert(r0[k], n0, c0);
                self.vert(r1[kn], n0, c1);
                self.vert(r1[k], n0, c1);
            }
        }
        // Cap both ends cleanly
        let cap = |mb: &mut Self, ring: &[Vec3], flip: bool, col: [f32; 3]| {
            let center: Vec3 = ring.iter().copied().sum::<Vec3>() / ring.len() as f32;
            for k in 0..ring.len() {
                let kn = (k + 1) % ring.len();
                if flip {
                    mb.tri(center, ring[kn], ring[k], col);
                } else {
                    mb.tri(center, ring[k], ring[kn], col);
                }
            }
        };
        cap(self, &rings[0], true, colors[0]);
        cap(self, rings.last().unwrap(), false, *colors.last().unwrap());
    }
}

/// Build the high-detail BGM-109E Tomahawk Block V airframe:
/// - Smooth 64-segment blunt ogive nose with subtle lower-cheek chine & dielectric radome cap
/// - Modular fuselage sections with recessed clamp rings & dorsal lifting lugs
/// - Sculpted upper-mid wing-box slot fairings, flush dorsal SATCOM/GPS CRPA conformal antennas
/// - Ventral DSMAC electro-optical window & radar altimeter flush plate
/// - Streamlined ventral-aft flush F415 turbofan intake scoop with recessed compressor duct
/// - Tapered Block V boat-tail with recessed turbofan exhaust nozzle & central plug cone
pub fn build_airframe_mesh() -> Vec<MeshVertex> {
    let mut mb = MeshBuilder::new();
    let tip = [0.20, 0.23, 0.26];

    // 1. Main fuselage revolution (64 segments around circumference for razor-smooth speculars)
    let profile: &[(f32, f32, [f32; 3])] = &[
        (NOSE_X, 0.003, tip),
        (NOSE_X - 0.025, 0.052, tip),
        (NOSE_X - 0.075, 0.105, RADOME_COL),
        (NOSE_X - 0.155, 0.154, RADOME_COL),
        (NOSE_X - 0.265, 0.198, RADOME_COL),
        (NOSE_X - 0.415, 0.232, RADOME_COL),
        (NOSE_X - 0.590, 0.252, RADOME_COL),
        (NOSE_X - 0.760, BODY_R, BODY_COL),
        // Guidance / Warhead metallic seam collar
        (1.64, BODY_R, BODY_COL),
        (1.62, BODY_R + 0.004, STEEL_COL),
        (1.59, BODY_R, BODY_COL),
        // Authentic US Navy yellow HE warhead band (live ordnance)
        (1.53, BODY_R, BODY_COL),
        (1.52, BODY_R, BAND_YELLOW),
        (1.44, BODY_R, BAND_YELLOW),
        (1.43, BODY_R, BODY_COL),
        // Mid-body fuel & wing-box cylinder
        (0.38, BODY_R, BODY_COL),
        (0.36, BODY_R + 0.003, STEEL_COL),
        (0.34, BODY_R, BODY_LIGHT),
        (-1.12, BODY_R, BODY_COL),
        // Aft propulsion clamp collar
        (-1.14, BODY_R + 0.004, STEEL_COL),
        (-1.17, BODY_R, BODY_COL),
        // Authentic Block IV / Block V smooth tapered boat-tail
        (-1.42, BODY_R, BODY_COL),
        (-1.66, 0.251, BODY_COL),
        (-1.92, 0.234, BODY_COL),
        (-2.18, 0.212, TRIM_COL),
        (-2.44, 0.188, TRIM_COL),
        (TAIL_X + 0.04, 0.168, STEEL_COL),
        (TAIL_X, 0.160, DARK_COL),
        // Recessed turbofan exhaust lip & inner nozzle duct
        (TAIL_X, 0.128, DARK_COL),
        (TAIL_X + 0.14, 0.118, CAVITY_COL),
        (TAIL_X + 0.14, 0.058, DARK_COL),
        // Center Williams F415 turbine exhaust plug cone
        (TAIL_X - 0.05, 0.022, STEEL_COL),
        (TAIL_X - 0.08, 0.002, DARK_COL),
    ];

    mb.revolve_shaped(profile, 64, |x, r, ang| {
        // Subtle Block V / Va lower-cheek chine contour on the forward nose ogive
        if x > 2.15 && x < NOSE_X - 0.04 {
            let t = ((x - 2.15) / (NOSE_X - 2.19)).clamp(0.0, 1.0);
            let env = (t * std::f32::consts::PI).sin();
            let s = ang.sin(); // -1 = bottom, 0 = sides
            if s < 0.0 {
                // Slightly crisp horizontal cheek near -25 deg and subtle belly flattening
                let cheek = (2.0 * ang).cos().max(0.0) * 0.028 * env;
                let belly = (-s).powf(2.4) * 0.045 * env;
                return r * (1.0 + cheek - belly);
            }
        }
        r
    });

    // 2. Sculpted upper-mid wing-box fairing & recessed slot cheeks (matches Block V photo!)
    mb.box_beveled(
        Vec3::new(-0.28, -0.245, 0.015),
        Vec3::new(0.56, 0.245, 0.082),
        0.18,
        TRIM_COL,
    );
    // Dark recessed slot shadow stripes along port & starboard wing deployment channels
    for side in [-1.0f32, 1.0] {
        let y0 = side * 0.248;
        let y1 = side * 0.264;
        let (ymn, ymx) = if y0 < y1 { (y0, y1) } else { (y1, y0) };
        mb.box_beveled(
            Vec3::new(-0.22, ymn, 0.028),
            Vec3::new(0.50, ymx, 0.064),
            0.08,
            CAVITY_COL,
        );
    }

    // 3. Flush dorsal avionics spine + two dark composite conformal SATCOM/GPS antenna patches
    mb.box_beveled(
        Vec3::new(-1.46, -0.042, BODY_R - 0.012),
        Vec3::new(1.32, 0.042, BODY_R + 0.026),
        0.24,
        TRIM_COL,
    );
    // Forward GPS anti-jam CRPA disc fairing
    mb.box_beveled(
        Vec3::new(1.06, -0.072, BODY_R - 0.010),
        Vec3::new(1.30, 0.072, BODY_R + 0.022),
        0.26,
        DARK_COL,
    );
    // Two signature aft dorsal dark-gray SATCOM / data-link patches (aft of wing root)
    mb.box_beveled(
        Vec3::new(-0.84, -0.085, BODY_R - 0.012),
        Vec3::new(-0.36, 0.085, BODY_R + 0.020),
        0.22,
        DARK_COL,
    );
    mb.box_beveled(
        Vec3::new(-1.38, -0.078, BODY_R - 0.012),
        Vec3::new(-1.02, 0.078, BODY_R + 0.018),
        0.22,
        DARK_COL,
    );
    // Dorsal handling / lifting lug hardpoints
    for lx in [0.92f32, -0.94] {
        mb.box_beveled(
            Vec3::new(lx - 0.05, -0.018, BODY_R + 0.014),
            Vec3::new(lx + 0.05, 0.018, BODY_R + 0.042),
            0.22,
            STEEL_COL,
        );
    }

    // 4. Ventral DSMAC optical sensor window + radar altimeter flush bezel
    mb.box_beveled(
        Vec3::new(1.66, -0.058, -BODY_R - 0.012),
        Vec3::new(1.94, 0.058, -BODY_R + 0.015),
        0.20,
        STEEL_COL,
    );
    mb.box_beveled(
        Vec3::new(1.70, -0.040, -BODY_R - 0.015),
        Vec3::new(1.90, 0.040, -BODY_R - 0.004),
        0.10,
        GLASS_COL,
    );
    mb.box_beveled(
        Vec3::new(0.92, -0.045, -BODY_R - 0.008),
        Vec3::new(1.22, 0.045, -BODY_R + 0.012),
        0.20,
        DARK_COL,
    );

    // 5. Sleek Block V Ventral Flush Williams F415 Turbofan Intake Scoop (curved 3D lofted duct!)
    // Smoothly faired U-shaped cowl emerging on lower-aft body with recessed dark compressor mouth
    build_flush_ventral_intake(&mut mb);

    // 6. Signature Block IV/V boat-tail flush circular port/bezel pockets on upper-rear cheeks
    for side in [-1.0f32, 1.0] {
        let ang = side * 0.55; // ~±32° below dorsal centerline on boat-tail
        let cy = ang.sin() * 0.215;
        let cz = ang.cos() * 0.215;
        mb.cyl_x(-1.98, -1.78, cy, cz, 0.036, 0.036, 16, TRIM_COL);
    }

    mb.verts
}

/// Sculpted low-profile curved ventral turbofan intake shroud + shadowed recessed compressor duct.
fn build_flush_ventral_intake(mb: &mut MeshBuilder) {
    // 5 axial stations from forward lip (-1.18) through intake throat (-1.34) to boat-tail blend (-2.12)
    // Cross-section is an inverted U-arch around the bottom belly (-Z).
    let stations: &[(f32, f32, f32, [f32; 3])] = &[
        (-1.26, 0.098, 0.348, STEEL_COL), // Sharp metallic inlet lip
        (-1.38, 0.122, 0.362, BODY_COL),  // Peak duct cowl
        (-1.66, 0.118, 0.344, BODY_COL),  // Mid fairing
        (-1.92, 0.092, 0.292, TRIM_COL),  // Aft taper
        (-2.14, 0.042, 0.222, TRIM_COL),  // Smooth blend into boat-tail
    ];
    let n_arc = 10usize;
    let mut rings: Vec<Vec<Vec3>> = Vec::with_capacity(stations.len());
    let mut cols: Vec<[f32; 3]> = Vec::with_capacity(stations.len());
    for &(x, half_w, depth_z, col) in stations {
        let mut ring = Vec::with_capacity(n_arc + 2);
        // Outer curved U-arch from starboard fuselage wall down under belly to port wall
        for i in 0..=n_arc {
            let t = i as f32 / n_arc as f32;
            let a = t * std::f32::consts::PI; // 0 -> pi
            let y = a.cos() * half_w;
            let z = -(BODY_R - 0.06) - a.sin() * (depth_z - (BODY_R - 0.06));
            ring.push(Vec3::new(x, y, z));
        }
        // Close top back inside fuselage hull
        ring.push(Vec3::new(x, 0.0, -(BODY_R - 0.09)));
        rings.push(ring);
        cols.push(col);
    }
    mb.loft_closed(&rings, &cols);

    // Deep dark compressor intake cavity inside the forward mouth (-1.258)
    let mouth_ring: Vec<Vec3> = (0..=n_arc)
        .map(|i| {
            let a = (i as f32 / n_arc as f32) * std::f32::consts::PI;
            Vec3::new(-1.256, a.cos() * 0.082, -(BODY_R - 0.05) - a.sin() * 0.132)
        })
        .collect();
    let center_mouth = Vec3::new(-1.31, 0.0, -(BODY_R + 0.03));
    for i in 0..n_arc {
        mb.tri(center_mouth, mouth_ring[i], mouth_ring[i + 1], CAVITY_COL);
    }
    // Subtle titanium splitter diverter lip just ahead of the intake mouth
    mb.box_beveled(
        Vec3::new(-1.26, -0.072, -BODY_R - 0.015),
        Vec3::new(-1.12, 0.072, -BODY_R + 0.015),
        0.25,
        DARK_COL,
    );
}

/// True 3D lofted cambered airfoil wing (2.67 m full span, ~16° aft sweep, raked wingtip).
pub fn build_wing_mesh(side: f32) -> Vec<MeshVertex> {
    let mut mb = MeshBuilder::new();
    let wz = 0.045;

    // 14-point closed NACA-style cambered airfoil (u in 0..1 from LE to TE, thickness in chord units)
    const AIRFOIL: &[(f32, f32)] = &[
        (0.00, 0.000),
        (0.05, 0.042),
        (0.16, 0.068),
        (0.34, 0.074),
        (0.58, 0.056),
        (0.82, 0.028),
        (1.00, 0.004),
        (1.00, -0.004),
        (0.82, -0.012),
        (0.58, -0.022),
        (0.34, -0.028),
        (0.16, -0.028),
        (0.05, -0.020),
    ];

    // Spanwise stations: (y_abs, x_leading_edge, chord, thickness_scale, color)
    let stations: &[(f32, f32, f32, f32, [f32; 3])] = &[
        (0.10, 0.50, 0.48, 1.05, TRIM_COL),   // Root inside fuselage wing-box
        (0.28, 0.46, 0.46, 1.00, BODY_COL),   // Emerging from slot fairing
        (0.95, 0.25, 0.39, 0.88, BODY_LIGHT), // Mid-outer span
        (1.335, 0.12, 0.33, 0.72, BODY_COL),  // Wingtip shoulder
        (1.385, 0.04, 0.22, 0.36, TRIM_COL),  // Sleek raked wingtip cap
    ];

    let mut rings: Vec<Vec<Vec3>> = Vec::with_capacity(stations.len());
    let mut cols: Vec<[f32; 3]> = Vec::with_capacity(stations.len());
    for &(y_abs, x_le, chord, t_scale, col) in stations {
        let mut ring: Vec<Vec3> = AIRFOIL
            .iter()
            .map(|&(u, dz)| Vec3::new(x_le - u * chord, side * y_abs, wz + dz * chord * t_scale))
            .collect();
        if side < 0.0 {
            ring.reverse();
        }
        rings.push(ring);
        cols.push(col);
    }
    mb.loft_closed(&rings, &cols);
    mb.verts
}

/// Authentic Block IV/V tail control fin (drawn x3 in inverted-Y at 90°, 210°, 330°):
/// - Symmetric lofted airfoil blade with squared tip and subtle aft sweep
/// - Signature cylindrical metallic root actuator bullet fairing along the hinge line!
pub fn build_fin_mesh() -> Vec<MeshVertex> {
    let mut mb = MeshBuilder::new();

    // 10-point symmetric double-wedge / NACA control-surface airfoil
    const FIN_FOIL: &[(f32, f32)] = &[
        (0.00, 0.000),
        (0.10, 0.032),
        (0.32, 0.052),
        (0.68, 0.044),
        (1.00, 0.006),
        (1.00, -0.006),
        (0.68, -0.044),
        (0.32, -0.052),
        (0.10, -0.032),
    ];

    // Spanwise stations along +Y (fin radial axis; hinge sits at X=0, fuselage skin ~Y=0.175)
    let stations: &[(f32, f32, f32, f32, [f32; 3])] = &[
        (0.14, 0.24, 0.45, 1.00, TRIM_COL),
        (0.24, 0.22, 0.44, 0.96, BODY_COL),
        (0.58, 0.14, 0.38, 0.85, BODY_LIGHT),
        (0.73, 0.10, 0.34, 0.72, TRIM_COL),
    ];

    let mut rings: Vec<Vec<Vec3>> = Vec::with_capacity(stations.len());
    let mut cols: Vec<[f32; 3]> = Vec::with_capacity(stations.len());
    for &(r_span, x_le, chord, t_scale, col) in stations {
        let ring: Vec<Vec3> = FIN_FOIL
            .iter()
            .map(|&(u, dz)| Vec3::new(x_le - u * chord, r_span, dz * chord * t_scale))
            .collect();
        rings.push(ring);
        cols.push(col);
    }
    mb.loft_closed(&rings, &cols);

    // Signature cylindrical metallic hinge/actuator bullet fairing along the root base (from US Navy photo!)
    mb.cyl_x(-0.26, 0.14, 0.205, 0.0, 0.022, 0.024, 14, STEEL_COL);
    mb.cyl_x(-0.30, -0.26, 0.205, 0.0, 0.006, 0.022, 14, DARK_COL);

    mb.verts
}

/// Museum-grade L3Harris Mk 135 Solid Rocket Booster matching the official US Navy photo:
/// - Forward metallic interface clamp collar
/// - Clean white/off-white cylindrical casing with bold circumferential band
/// - Flat bolted aft faceplate with 24 sculpted metallic perimeter bolt heads
/// - Off-center circular igniter / umbilical port
/// - Recessed black De Laval exhaust nozzle throat with 4 copper-graphite TVC jet vanes!
pub fn build_booster_mesh() -> Vec<MeshVertex> {
    let mut mb = MeshBuilder::new();

    // 1. Main booster canister + recessed nozzle cavity
    let profile: &[(f32, f32, [f32; 3])] = &[
        (BOOST_START_X, 0.188, STEEL_COL),
        (BOOST_START_X - 0.03, 0.250, STEEL_COL),
        (BOOST_START_X - 0.06, 0.264, BOOSTER_WHITE),
        // Forward cylindrical white casing
        (-3.26, 0.264, BOOSTER_WHITE),
        // Bold circumferential identification band near aft end (exact match to photo!)
        (-3.265, 0.265, BOOSTER_BAND),
        (-3.365, 0.265, BOOSTER_BAND),
        (-3.370, 0.264, BOOSTER_WHITE),
        // Aft bolted flange bevel
        (-3.44, 0.264, BOOSTER_WHITE),
        (BOOST_TAIL_X, 0.252, BOOSTER_WHITE),
        // Flat aft faceplate dropping into recessed dark nozzle cavity
        (BOOST_TAIL_X, 0.148, BOOSTER_WHITE),
        (BOOST_TAIL_X, 0.142, DARK_COL),
        (NOZZLE_X, 0.132, STEEL_COL),
        (NOZZLE_X, 0.114, DARK_COL),
        (BOOST_TAIL_X + 0.14, 0.088, CAVITY_COL),
        (BOOST_TAIL_X + 0.18, 0.002, CAVITY_COL),
    ];
    mb.revolve(profile, 48);

    // 2. 24 sculpted perimeter steel bolts around the aft faceplate rim
    let n_bolts = 24usize;
    for i in 0..n_bolts {
        let a = (i as f32 / n_bolts as f32) * std::f32::consts::TAU;
        let by = a.cos() * 0.228;
        let bz = a.sin() * 0.228;
        mb.cyl_x(BOOST_TAIL_X - 0.014, BOOST_TAIL_X + 0.004, by, bz, 0.010, 0.010, 6, STEEL_COL);
    }

    // 3. Off-center circular igniter / umbilical port on the aft faceplate (visible in photo!)
    mb.cyl_x(BOOST_TAIL_X - 0.008, BOOST_TAIL_X + 0.012, 0.186, 0.032, 0.024, 0.024, 14, CAVITY_COL);

    // 4. Four ablative thrust-vectoring jet vanes (TVC paddles) arranged inside the recessed nozzle!
    for j in 0..4 {
        let a = (j as f32) * std::f32::consts::FRAC_PI_2 + std::f32::consts::FRAC_PI_4;
        let (ca, sa) = (a.cos(), a.sin());
        let r_in = 0.052;
        let r_out = 0.136;
        let half_t = 0.014;
        let tx = -sa * half_t;
        let ty = ca * half_t;
        let p0 = Vec3::new(NOZZLE_X + 0.012, ca * r_in + tx, sa * r_in + ty);
        let p1 = Vec3::new(NOZZLE_X + 0.012, ca * r_out + tx, sa * r_out + ty);
        let p2 = Vec3::new(NOZZLE_X + 0.012, ca * r_out - tx, sa * r_out - ty);
        let p3 = Vec3::new(NOZZLE_X + 0.012, ca * r_in - tx, sa * r_in - ty);
        let q0 = p0 + Vec3::X * 0.085;
        let q1 = p1 + Vec3::X * 0.085;
        let q2 = p2 + Vec3::X * 0.085;
        let q3 = p3 + Vec3::X * 0.085;
        mb.quad(p0, p1, p2, p3, VANE_COPPER);
        mb.quad(p0, q0, q1, p1, VANE_COPPER);
        mb.quad(p2, q2, q3, p3, VANE_COPPER);
        mb.quad(p3, q3, q0, p0, DARK_COL);
    }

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
        18,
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
        ao_shadow: [1.0, -10.0],
    };
    let verts = vec![v(-s, -s), v(s, -s), v(s, s), v(-s, s)];
    let idx = vec![0, 1, 2, 0, 2, 3];
    (verts, idx)
}

/// Build GPU vertex & index buffers for a `TerrainPatch` using the default Daylight sun direction.
#[allow(dead_code)]
pub fn build_terrain_mesh(
    patch: &TerrainPatch,
    origin_lat: f64,
    origin_lon: f64,
) -> (Vec<TerrainVertex>, Vec<u32>) {
    build_terrain_mesh_with_sun(
        patch,
        origin_lat,
        origin_lon,
        Vec3::new(-0.58, 0.44, 0.68).normalize(),
    )
}

/// Build GPU vertex & index buffers for a `TerrainPatch` in parallel via `rayon`:
/// - Adds a 1-cell sloping skirt around all four borders so there is never an open edge to peek under.
/// - Bakes multi-scale sky ambient occlusion and directional sun horizon slope (at v_exag = 1.0)
///   so terrain self-shadowing stays crisp and updates live with the Relief Scale slider.
pub fn build_terrain_mesh_with_sun(
    patch: &TerrainPatch,
    origin_lat: f64,
    origin_lon: f64,
    sun_dir: Vec3,
) -> (Vec<TerrainVertex>, Vec<u32>) {
    let g_rows = patch.rows;
    let g_cols = patch.cols;
    let rows = g_rows + 2;
    let cols = g_cols + 2;
    let b = &patch.bounds;
    let m_per_lat = 111_320.0_f64;
    let m_per_lon = 111_320.0_f64 * origin_lat.to_radians().cos();
    let lat_step = (b.north - b.south) / (g_rows - 1) as f64;
    let lon_step = (b.east - b.west) / (g_cols - 1) as f64;
    let dx_m = (lon_step * m_per_lon).max(1.0) as f32;
    let dy_m = (lat_step * m_per_lat).max(1.0) as f32;
    let x0 = ((b.west - origin_lon) * m_per_lon) as f32;
    let y0 = ((b.north - origin_lat) * m_per_lat) as f32;
    let skirt_span = (2.0 * (patch.z_max - patch.z_min)).max(1800.0);
    let skirt_z = patch.z_min - 40.0;

    let mut xs = vec![0.0f32; cols];
    let mut ys = vec![0.0f32; rows];
    let mut mxs = vec![0.0f32; cols];
    let mut mys = vec![0.0f32; rows];
    for c in 0..cols {
        let ic = c.clamp(1, cols - 2) - 1;
        let base_x = x0 + ic as f32 * dx_m;
        xs[c] = base_x + if c == 0 { -skirt_span } else if c == cols - 1 { skirt_span } else { 0.0 };
        let lon = b.west + ic as f64 * lon_step;
        mxs[c] = lon_to_merc_x(lon) as f32;
    }
    for r in 0..rows {
        let ir = r.clamp(1, rows - 2) - 1;
        let base_y = y0 - ir as f32 * dy_m;
        ys[r] = base_y + if r == 0 { skirt_span } else if r == rows - 1 { -skirt_span } else { 0.0 };
        let lat = b.north - ir as f64 * lat_step;
        mys[r] = lat_to_merc_y(lat) as f32;
    }

    let mut z_pad = vec![skirt_z; rows * cols];
    let mut w_pad = vec![0.0f32; rows * cols];
    for r in 0..g_rows {
        let dst_row = (r + 1) * cols + 1;
        let src_row = r * g_cols;
        z_pad[dst_row..dst_row + g_cols].copy_from_slice(&patch.elev[src_row..src_row + g_cols]);
        w_pad[dst_row..dst_row + g_cols].copy_from_slice(&patch.water_mask[src_row..src_row + g_cols]);
    }

    let sh_len = sun_dir.x.hypot(sun_dir.y).max(1e-4);
    let sx_h = sun_dir.x / sh_len;
    let sy_h = sun_dir.y / sh_len;
    let stride = 1.0 / (sx_h.abs() / dx_m).max(sy_h.abs() / dy_m).max(1e-6);
    const SHADOW_STEPS: [f32; 12] = [1.0, 2.0, 3.0, 4.0, 6.0, 9.0, 13.0, 19.0, 28.0, 42.0, 64.0, 96.0];
    const AO_RINGS: [usize; 3] = [1, 4, 12];

    let mut verts = vec![TerrainVertex::zeroed(); rows * cols];
    verts.par_chunks_mut(cols).enumerate().for_each(|(r, row_out)| {
        let r_up = r.saturating_sub(1);
        let r_dn = (r + 1).min(rows - 1);
        let dy_span = (ys[r_up] - ys[r_dn]).max(1.0);
        let is_row_edge = r == 0 || r == rows - 1;

        for (c, slot) in row_out.iter_mut().enumerate() {
            let idx = r * cols + c;
            let h = z_pad[idx];
            let wm = w_pad[idx];
            let edge = is_row_edge || c == 0 || c == cols - 1;

            let c_lt = c.saturating_sub(1);
            let c_rt = (c + 1).min(cols - 1);
            let dx_span = (xs[c_rt] - xs[c_lt]).max(1.0);
            let gx = (z_pad[r * cols + c_rt] - z_pad[r * cols + c_lt]) / dx_span;
            let gy = (z_pad[r_up * cols + c] - z_pad[r_dn * cols + c]) / dy_span;
            let n = Vec3::new(-gx, -gy, 1.0).normalize_or_zero();

            let mut occ = 0.0f32;
            let mut max_slope = -10.0f32;
            if !edge {
                for &step in &SHADOW_STEPS {
                    let d = step * stride;
                    let xc = (c as f32 + sx_h * d / dx_m).round() as isize;
                    let yr = (r as f32 - sy_h * d / dy_m).round() as isize;
                    if xc < 1 || xc >= (cols as isize - 1) || yr < 1 || yr >= (rows as isize - 1) {
                        break;
                    }
                    let hz = z_pad[(yr as usize) * cols + (xc as usize)];
                    max_slope = max_slope.max((hz - h) / d);
                }
                for &j in &AO_RINGS {
                    let ew = z_pad[r * cols + c.saturating_sub(j).max(1)]
                        + z_pad[r * cols + (c + j).min(cols - 2)]
                        - 2.0 * h;
                    let ns = z_pad[r.saturating_sub(j).max(1) * cols + c]
                        + z_pad[(r + j).min(rows - 2) * cols + c]
                        - 2.0 * h;
                    occ += ((ew / dx_m + ns / dy_m) / j as f32).clamp(0.0, 1.0);
                }
            }

            *slot = TerrainVertex {
                pos: [xs[c], ys[r], h],
                nrm: n.to_array(),
                uv_merc: [mxs[c], mys[r]],
                elev_water: [h, wm],
                ao_shadow: [(1.0 - 0.17 * occ).clamp(0.25, 1.0), max_slope],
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
            indices.push(a);
            indices.push(b_i);
            indices.push(a + 1);
            indices.push(a + 1);
            indices.push(b_i);
            indices.push(b_i + 1);
        }
    }

    (verts, indices)
}
