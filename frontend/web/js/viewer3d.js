// WebGL2 flight viewer. World axes are east, north and exaggerated elevation.
import { cssVar, clamp } from "./util.js";
import { api } from "./api.js";
import { MESH_VS, MESH_FS, SKY_VS, SKY_FS, RIBBON_VS, RIBBON_FS, SPRITE_VS, SPRITE_FS, POST_VS, POST_FS, BLOOM_FS } from "./scene_shaders.js";
import { paintMapLabel, MAP_PAINT } from "./map_presentation.js";
import { buildModelPaint } from "./model_paint.js";

const DEG = Math.PI / 180;
const G = 9.80665;
const SMOKE_LIFE = 11.5;

// --- vec3 helpers -------------------------------------------------------------
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a) => Math.hypot(a[0], a[1], a[2]);
const norm = (a) => { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const lerp3 = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const wrapAng = (a) => Math.atan2(Math.sin(a), Math.cos(a));

// --- mat4 (column-major) helpers ----------------------------------------------
function m4mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
  }
  return o;
}
function m4basis(pos, f, r, u, sx, sy = sx, sz = sx) {
  return new Float32Array([
    f[0] * sx, f[1] * sx, f[2] * sx, 0,
    r[0] * sy, r[1] * sy, r[2] * sy, 0,
    u[0] * sz, u[1] * sz, u[2] * sz, 0,
    pos[0], pos[1], pos[2], 1,
  ]);
}
function m4persp(fovY, aspect, near, far) {
  const t = 1 / Math.tan(fovY / 2);
  return new Float32Array([
    t / aspect, 0, 0, 0,
    0, t, 0, 0,
    0, 0, (far + near) / (near - far), -1,
    0, 0, (2 * far * near) / (near - far), 0,
  ]);
}
function m4view(eye, f, r, u) {
  return new Float32Array([
    r[0], u[0], -f[0], 0,
    r[1], u[1], -f[1], 0,
    r[2], u[2], -f[2], 0,
    -dot(r, eye), -dot(u, eye), dot(f, eye), 1,
  ]);
}
function m4pivotRotZ(pivot, ang) {
  const c = Math.cos(ang), s = Math.sin(ang);
  const [px, py] = pivot;
  return new Float32Array([
    c, s, 0, 0,
    -s, c, 0, 0,
    0, 0, 1, 0,
    px - c * px + s * py, py - s * px - c * py, 0, 1,
  ]);
}

function mulberry(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hexToRgb01(cssStr, fallback) {
  const s = (cssStr || "").trim();
  const m = s.match(/^#([0-9a-f]{6})$/i);
  if (m) {
    const n = parseInt(m[1], 16);
    return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
  }
  return fallback;
}

function compile(gl, vsSrc, fsSrc) {
  const mk = (type, src) => {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src); gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh) || "shader compile failed");
    return sh;
  };
  const p = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vsSrc], [gl.FRAGMENT_SHADER, fsSrc]]) {
    const shader = mk(type, source);
    gl.attachShader(p, shader);
    gl.deleteShader(shader);
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) || "program link failed");
  return p;
}

// =================================================================================
// Mesh building (interleaved pos3 / nrm3 / col3)
// =================================================================================
class MeshBuilder {
  constructor() { this.v = []; }
  vert(p, n, c) { this.v.push(p[0], p[1], p[2], n[0], n[1], n[2], c[0], c[1], c[2]); }
  tri(a, b, c, col, n = null) {
    const nn = n || norm(cross(sub(b, a), sub(c, a)));
    this.vert(a, nn, col); this.vert(b, nn, col); this.vert(c, nn, col);
  }
  quad(a, b, c, d, col, n = null) { this.tri(a, b, c, col, n); this.tri(a, c, d, col, n); }
  quadSmooth(a, na, ca, b, nb, cb, c, nc, cc, d, nd, cd) {
    this.vert(a, na, ca); this.vert(b, nb, cb); this.vert(c, nc, cc);
    this.vert(a, na, ca); this.vert(c, nc, cc); this.vert(d, nd, cd);
  }
  revolve(profile, seg, defCol) {
    this.revolveShaped(profile, seg, defCol, null);
  }
  revolveShaped(profile, seg, defCol, shapeR) {
    const P = profile;
    const slope = (i) => {
      const i0 = Math.max(0, i - 1), i1 = Math.min(P.length - 1, i + 1);
      const dx = P[i1][0] - P[i0][0] || 1e-6;
      return (P[i1][1] - P[i0][1]) / dx;
    };
    for (let i = 0; i < P.length - 1; i++) {
      const [x0, r0] = P[i], [x1, r1] = P[i + 1];
      const c0 = P[i][2] || defCol, c1 = P[i + 1][2] || defCol;
      const m0 = slope(i), m1 = slope(i + 1);
      for (let j = 0; j < seg; j++) {
        const a0 = (j / seg) * 2 * Math.PI, a1 = ((j + 1) / seg) * 2 * Math.PI;
        const ca0 = Math.cos(a0), sa0 = Math.sin(a0), ca1 = Math.cos(a1), sa1 = Math.sin(a1);
        const r00 = shapeR ? shapeR(x0, r0, a0) : r0;
        const r01 = shapeR ? shapeR(x0, r0, a1) : r0;
        const r10 = shapeR ? shapeR(x1, r1, a0) : r1;
        const r11 = shapeR ? shapeR(x1, r1, a1) : r1;
        const p00 = [x0, r00 * ca0, r00 * sa0], p01 = [x0, r01 * ca1, r01 * sa1];
        const p10 = [x1, r10 * ca0, r10 * sa0], p11 = [x1, r11 * ca1, r11 * sa1];
        const n00 = norm([-m0, ca0, sa0]), n01 = norm([-m0, ca1, sa1]);
        const n10 = norm([-m1, ca0, sa0]), n11 = norm([-m1, ca1, sa1]);
        this.quadSmooth(p00, n00, c0, p10, n10, c1, p11, n11, c1, p01, n01, c0);
      }
    }
  }
  boxBeveled(min, max, topInset, col) {
    const edge = col.map((c) => c * 0.80);
    const dx = (max[0] - min[0]) * topInset, dy = (max[1] - min[1]) * topInset;
    const b0 = [min[0], min[1], min[2]], b1 = [max[0], min[1], min[2]];
    const b2 = [max[0], max[1], min[2]], b3 = [min[0], max[1], min[2]];
    const t0 = [min[0] + dx, min[1] + dy, max[2]], t1 = [max[0] - dx, min[1] + dy, max[2]];
    const t2 = [max[0] - dx, max[1] - dy, max[2]], t3 = [min[0] + dx, max[1] - dy, max[2]];
    this.quad(t0, t1, t2, t3, col);
    this.quad(b0, b3, b2, b1, edge);
    this.quad(b0, b1, t1, t0, edge);
    this.quad(b1, b2, t2, t1, edge);
    this.quad(b2, b3, t3, t2, edge);
    this.quad(b3, b0, t0, t3, edge);
  }
  cylX(x0, x1, cy, cz, r0, r1, segs, col) {
    const capCol = col.map((c) => c * 0.85);
    const c0 = [x0, cy, cz], c1 = [x1, cy, cz];
    for (let j = 0; j < segs; j++) {
      const a0 = (j / segs) * 2 * Math.PI, a1 = ((j + 1) / segs) * 2 * Math.PI;
      const ca0 = Math.cos(a0), sa0 = Math.sin(a0), ca1 = Math.cos(a1), sa1 = Math.sin(a1);
      const p00 = [x0, cy + r0 * ca0, cz + r0 * sa0], p01 = [x0, cy + r0 * ca1, cz + r0 * sa1];
      const p10 = [x1, cy + r1 * ca0, cz + r1 * sa0], p11 = [x1, cy + r1 * ca1, cz + r1 * sa1];
      const n0 = [0, ca0, sa0], n1 = [0, ca1, sa1];
      this.quadSmooth(p00, n0, col, p10, n0, col, p11, n1, col, p01, n1, col);
      if (r0 > 1e-4) this.tri(c0, p01, p00, capCol);
      if (r1 > 1e-4) this.tri(c1, p10, p11, capCol);
    }
  }
  loftClosed(rings, colors) {
    if (rings.length < 2) return;
    const m = rings[0].length;
    for (let s = 0; s < rings.length - 1; s++) {
      const r0 = rings[s], r1 = rings[s + 1], c0 = colors[s], c1 = colors[s + 1];
      for (let k = 0; k < m; k++) {
        const kn = (k + 1) % m;
        const n = norm(cross(sub(r0[kn], r0[k]), sub(r1[k], r0[k])));
        this.vert(r0[k], n, c0); this.vert(r0[kn], n, c0); this.vert(r1[kn], n, c1);
        this.vert(r0[k], n, c0); this.vert(r1[kn], n, c1); this.vert(r1[k], n, c1);
      }
    }
    const cap = (ring, flip, col) => {
      const center = scale(ring.reduce((acc, p) => add(acc, p), [0, 0, 0]), 1 / ring.length);
      for (let k = 0; k < ring.length; k++) {
        const kn = (k + 1) % ring.length;
        if (flip) this.tri(center, ring[kn], ring[k], col);
        else this.tri(center, ring[k], ring[kn], col);
      }
    };
    cap(rings[0], true, colors[0]);
    cap(rings[rings.length - 1], false, colors[colors.length - 1]);
  }
  plate(poly, dir, th, col) {
    const off = scale(norm(dir), th / 2);
    const center = scale(poly.reduce((sum, p) => add(sum, p), [0, 0, 0]), 1 / poly.length);
    const inset = poly.map((p) => add(center, scale(sub(p, center), 0.94)));
    const a = inset.map((p) => add(p, off)), b = inset.map((p) => sub(p, off));
    const edgeColor = col.map((c) => c * 0.78);
    for (let i = 1; i < poly.length - 1; i++) {
      this.tri(a[0], a[i], a[i + 1], col);
      this.tri(b[0], b[i + 1], b[i], col);
    }
    for (let i = 0; i < poly.length; i++) {
      const j = (i + 1) % poly.length;
      this.quad(a[i], poly[i], poly[j], a[j], edgeColor);
      this.quad(poly[i], b[i], b[j], poly[j], edgeColor);
    }
  }
  upload(gl) {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(this.v), gl.STATIC_DRAW);
    for (const [loc, size, off] of [[0, 3, 0], [1, 3, 12], [2, 3, 24]]) {
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 36, off);
    }
    gl.bindVertexArray(null);
    return { vao, vbo, count: this.v.length / 9 };
  }
}

// --- BGM-109E Tomahawk Block V / Va (body frame, metres: x=nose fwd, y=right, z=up) ---
// Real dimensions: 5.56 m airframe, 6.44 m w/ Mk 135 booster, 0.52 m diameter, 2.67 m wingspan.
const R = 0.26;
const NOSE = 2.90, TAIL = -2.66;
const BOOST_START = -2.58, BOOST_TAIL = -3.48, NOZZLE_X = -3.54;
const BOOST_CENTER = (BOOST_START + NOZZLE_X) / 2;
const FIN_HINGE_X = -2.30;
const BODY_COL = [0.64, 0.67, 0.70];
const BODY_LIGHT = [0.69, 0.72, 0.75];
const TRIM_COL = [0.54, 0.58, 0.62];
const STEEL_COL = [0.34, 0.37, 0.41];
const DARK_COL = [0.13, 0.15, 0.18];
const CAVITY_COL = [0.04, 0.05, 0.06];
const RADOME_COL = [0.46, 0.49, 0.53];
const GLASS_COL = [0.07, 0.12, 0.16];
const BAND_YELLOW = [0.85, 0.68, 0.18];
const BOOSTER_WHITE = [0.86, 0.87, 0.88];
const BOOSTER_BAND = [0.14, 0.30, 0.62];
const VANE_COPPER = [0.38, 0.14, 0.10];

function buildFlushVentralIntake(mb) {
  const stations = [
    [-1.26, 0.098, 0.348, STEEL_COL],
    [-1.38, 0.122, 0.362, BODY_COL],
    [-1.66, 0.118, 0.344, BODY_COL],
    [-1.92, 0.092, 0.292, TRIM_COL],
    [-2.14, 0.042, 0.222, TRIM_COL],
  ];
  const nArc = 10;
  const rings = [], cols = [];
  for (const [x, halfW, depthZ, col] of stations) {
    const ring = [];
    for (let i = 0; i <= nArc; i++) {
      const a = (i / nArc) * Math.PI;
      ring.push([x, Math.cos(a) * halfW, -(R - 0.06) - Math.sin(a) * (depthZ - (R - 0.06))]);
    }
    ring.push([x, 0, -(R - 0.09)]);
    rings.push(ring);
    cols.push(col);
  }
  mb.loftClosed(rings, cols);

  const mouthRing = [];
  for (let i = 0; i <= nArc; i++) {
    const a = (i / nArc) * Math.PI;
    mouthRing.push([-1.256, Math.cos(a) * 0.082, -(R - 0.05) - Math.sin(a) * 0.132]);
  }
  const cMouth = [-1.31, 0, -(R + 0.03)];
  for (let i = 0; i < nArc; i++) mb.tri(cMouth, mouthRing[i], mouthRing[i + 1], CAVITY_COL);
  mb.boxBeveled([-1.26, -0.072, -R - 0.015], [-1.12, 0.072, -R + 0.015], 0.25, DARK_COL);
}

function buildAirframe() {
  const mb = new MeshBuilder();
  const tip = [0.20, 0.23, 0.26];
  mb.revolveShaped([
    [NOSE, 0.003, tip], [NOSE - 0.025, 0.052, tip], [NOSE - 0.075, 0.105, RADOME_COL],
    [NOSE - 0.155, 0.154, RADOME_COL], [NOSE - 0.265, 0.198, RADOME_COL], [NOSE - 0.415, 0.232, RADOME_COL],
    [NOSE - 0.590, 0.252, RADOME_COL], [NOSE - 0.760, R, BODY_COL],
    [1.64, R, BODY_COL], [1.62, R + 0.004, STEEL_COL], [1.59, R, BODY_COL],
    [1.53, R, BODY_COL], [1.52, R, BAND_YELLOW], [1.44, R, BAND_YELLOW], [1.43, R, BODY_COL],
    [0.38, R, BODY_COL], [0.36, R + 0.003, STEEL_COL], [0.34, R, BODY_LIGHT],
    [-1.12, R, BODY_COL], [-1.14, R + 0.004, STEEL_COL], [-1.17, R, BODY_COL],
    [-1.42, R, BODY_COL], [-1.66, 0.251, BODY_COL], [-1.92, 0.234, BODY_COL],
    [-2.18, 0.212, TRIM_COL], [-2.44, 0.188, TRIM_COL], [TAIL + 0.04, 0.168, STEEL_COL],
    [TAIL, 0.160, DARK_COL], [TAIL, 0.128, DARK_COL], [TAIL + 0.14, 0.118, CAVITY_COL],
    [TAIL + 0.14, 0.058, DARK_COL], [TAIL - 0.05, 0.022, STEEL_COL], [TAIL - 0.08, 0.002, DARK_COL],
  ], 64, BODY_COL, (x, r, ang) => {
    if (x > 2.15 && x < NOSE - 0.04) {
      const t = clamp((x - 2.15) / (NOSE - 2.19), 0, 1);
      const env = Math.sin(t * Math.PI);
      const s = Math.sin(ang);
      if (s < 0) {
        const cheek = Math.max(0, Math.cos(2 * ang)) * 0.028 * env;
        const belly = Math.pow(-s, 2.4) * 0.045 * env;
        return r * (1 + cheek - belly);
      }
    }
    return r;
  });

  // Upper-mid wing-box fairing & recessed slot shadows
  mb.boxBeveled([-0.28, -0.245, 0.015], [0.56, 0.245, 0.082], 0.18, TRIM_COL);
  for (const side of [-1, 1]) {
    const y0 = side * 0.248, y1 = side * 0.264;
    mb.boxBeveled([-0.22, Math.min(y0, y1), 0.028], [0.50, Math.max(y0, y1), 0.064], 0.08, CAVITY_COL);
  }

  // Flush dorsal spine + GPS CRPA disc + two signature aft SATCOM antenna patches + lifting lugs
  mb.boxBeveled([-1.46, -0.042, R - 0.012], [1.32, 0.042, R + 0.026], 0.24, TRIM_COL);
  mb.boxBeveled([1.06, -0.072, R - 0.010], [1.30, 0.072, R + 0.022], 0.26, DARK_COL);
  mb.boxBeveled([-0.84, -0.085, R - 0.012], [-0.36, 0.085, R + 0.020], 0.22, DARK_COL);
  mb.boxBeveled([-1.38, -0.078, R - 0.012], [-1.02, 0.078, R + 0.018], 0.22, DARK_COL);
  for (const lx of [0.92, -0.94]) {
    mb.boxBeveled([lx - 0.05, -0.018, R + 0.014], [lx + 0.05, 0.018, R + 0.042], 0.22, STEEL_COL);
  }

  // Ventral DSMAC optical sensor window + flush radar altimeter plate
  mb.boxBeveled([1.66, -0.058, -R - 0.012], [1.94, 0.058, -R + 0.015], 0.20, STEEL_COL);
  mb.boxBeveled([1.70, -0.040, -R - 0.015], [1.90, 0.040, -R - 0.004], 0.10, GLASS_COL);
  mb.boxBeveled([0.92, -0.045, -R - 0.008], [1.22, 0.045, -R + 0.012], 0.20, DARK_COL);

  // Streamlined curved ventral flush F415 turbofan intake scoop
  buildFlushVentralIntake(mb);

  // Boat-tail upper-cheek flush port fairings
  for (const side of [-1, 1]) {
    const a = side * 0.55;
    mb.cylX(-1.98, -1.78, Math.sin(a) * 0.215, Math.cos(a) * 0.215, 0.036, 0.036, 16, TRIM_COL);
  }
  return mb;
}

function buildWing(side) {
  const mb = new MeshBuilder();
  const wz = 0.045;
  const airfoil = [
    [0.00, 0.000], [0.05, 0.042], [0.16, 0.068], [0.34, 0.074],
    [0.58, 0.056], [0.82, 0.028], [1.00, 0.004], [1.00, -0.004],
    [0.82, -0.012], [0.58, -0.022], [0.34, -0.028], [0.16, -0.028], [0.05, -0.020],
  ];
  const stations = [
    [0.10, 0.50, 0.48, 1.05, TRIM_COL],
    [0.28, 0.46, 0.46, 1.00, BODY_COL],
    [0.95, 0.25, 0.39, 0.88, BODY_LIGHT],
    [1.335, 0.12, 0.33, 0.72, BODY_COL],
    [1.385, 0.04, 0.22, 0.36, TRIM_COL],
  ];
  const rings = [], cols = [];
  for (const [yAbs, xLe, chord, tScale, col] of stations) {
    const ring = airfoil.map(([u, dz]) => [xLe - u * chord, side * yAbs, wz + dz * chord * tScale]);
    if (side < 0) ring.reverse();
    rings.push(ring);
    cols.push(col);
  }
  mb.loftClosed(rings, cols);
  return mb;
}

function buildBooster() {
  const mb = new MeshBuilder();
  mb.revolve([
    [BOOST_START, 0.188, STEEL_COL], [BOOST_START - 0.03, 0.250, STEEL_COL],
    [BOOST_START - 0.06, 0.264, BOOSTER_WHITE], [-3.26, 0.264, BOOSTER_WHITE],
    [-3.265, 0.265, BOOSTER_BAND], [-3.365, 0.265, BOOSTER_BAND], [-3.370, 0.264, BOOSTER_WHITE],
    [-3.44, 0.264, BOOSTER_WHITE], [BOOST_TAIL, 0.252, BOOSTER_WHITE],
    [BOOST_TAIL, 0.148, BOOSTER_WHITE], [BOOST_TAIL, 0.142, DARK_COL],
    [NOZZLE_X, 0.132, STEEL_COL], [NOZZLE_X, 0.114, DARK_COL],
    [BOOST_TAIL + 0.14, 0.088, CAVITY_COL], [BOOST_TAIL + 0.18, 0.002, CAVITY_COL],
  ], 48, BOOSTER_WHITE);

  // 24 perimeter bolts around aft faceplate
  for (let i = 0; i < 24; i++) {
    const a = (i / 24) * 2 * Math.PI;
    mb.cylX(BOOST_TAIL - 0.014, BOOST_TAIL + 0.004, Math.cos(a) * 0.228, Math.sin(a) * 0.228, 0.010, 0.010, 6, STEEL_COL);
  }
  // Off-center circular igniter / umbilical port
  mb.cylX(BOOST_TAIL - 0.008, BOOST_TAIL + 0.012, 0.186, 0.032, 0.024, 0.024, 14, CAVITY_COL);

  // 4 ablative thrust-vectoring jet vanes inside recessed nozzle cavity
  for (let j = 0; j < 4; j++) {
    const a = j * (Math.PI / 2) + Math.PI / 4;
    const ca = Math.cos(a), sa = Math.sin(a);
    const rIn = 0.052, rOut = 0.136, ht = 0.014;
    const tx = -sa * ht, ty = ca * ht;
    const xA = NOZZLE_X + 0.012, xB = xA + 0.085;
    const p0 = [xA, ca * rIn + tx, sa * rIn + ty], p1 = [xA, ca * rOut + tx, sa * rOut + ty];
    const p2 = [xA, ca * rOut - tx, sa * rOut - ty], p3 = [xA, ca * rIn - tx, sa * rIn - ty];
    const q0 = [xB, p0[1], p0[2]], q1 = [xB, p1[1], p1[2]], q2 = [xB, p2[1], p2[2]], q3 = [xB, p3[1], p3[2]];
    mb.quad(p0, p1, p2, p3, VANE_COPPER);
    mb.quad(p0, q0, q1, p1, VANE_COPPER);
    mb.quad(p2, q2, q3, p3, VANE_COPPER);
    mb.quad(p3, q3, q0, p0, DARK_COL);
  }
  return mb;
}
function buildFlame(col) {
  const mb = new MeshBuilder();
  const tip = [col[0], col[1] * 0.65, col[2] * 0.45];
  mb.revolve([[0, 0.45, col], [-0.14, 1.0, col], [-0.52, 0.70, col], [-1.0, 0.02, tip]], 18);
  return mb;
}
function buildApron() {
  // Large flat distant ground horizon skirt (material 4) so the terrain never floats over void
  const mb = new MeshBuilder();
  const S = 1.4e6;
  mb.quad([-S, -S, 0], [S, -S, 0], [S, S, 0], [-S, S, 0], [1, 1, 1], [0, 0, 1]);
  return mb;
}

const WING_PIVOT = [0.46, 0.14, 0.045];
const WING_STOWED = 82 * DEG;
const WINGTIP_L = [-0.08, -1.36, 0.045];
const WINGTIP_R = [-0.08, 1.36, 0.045];

// =================================================================================
// Viewer3D
// =================================================================================
// One periodic FBM tile shared by terrain, clouds and smoke. Store gradients
// alongside the field so shaded pixels don't need four extra noise evaluations.
function buildNoise(gl) {
  const N = 256, pixels = new Uint8Array(N * N * 4);
  const rng = mulberry(519), field = new Float32Array(N * N * 3);
  for (let cells = 4, gain = .46; cells <= 128; cells *= 2, gain *= .55) {
    const lattice = Float32Array.from({ length: cells * cells }, rng);
    const at = (x, y) => lattice[(y % cells) * cells + x % cells];
    for (let y = 0; y < N; y++) {
      const j = Math.floor(y * cells / N), v = y * cells / N - j;
      const fy = v * v * (3 - 2 * v);
      for (let x = 0; x < N; x++) {
        const i = Math.floor(x * cells / N), u = x * cells / N - i;
        const fx = u * u * (3 - 2 * u);
        const a = at(i, j), b = at(i + 1, j), c = at(i, j + 1), d = at(i + 1, j + 1);
        const top = a + (b - a) * fx, bottom = c + (d - c) * fx;
        const k = (y * N + x) * 3;
        field[k] += gain * (top + fy * (bottom - top) - .5);
        const weight = gain * cells * .22;
        field[k + 1] += weight * u * (1 - u) * ((b - a) * (1 - fy) + (d - c) * fy);
        field[k + 2] += weight * v * (1 - v) * (bottom - top);
      }
    }
  }
  for (let i = 0; i < N * N; i++) {
    for (let j = 0; j < 3; j++) pixels[4 * i + j] = clamp(128 + 316 * field[3 * i + j], 0, 255);
    pixels[4 * i + 3] = rng() * 255;
  }
  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, N, N, 0, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  return texture;
}

function freeTarget(gl, target) {
  if (!target) return;
  gl.deleteTexture(target.tex);
  gl.deleteFramebuffer(target.fbo);
  if (target.depth) gl.deleteRenderbuffer(target.depth);
}

function makeTarget(gl, w, h, hdr, withDepth) {
  const tex = gl.createTexture(), fbo = gl.createFramebuffer();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texStorage2D(gl.TEXTURE_2D, 1, hdr ? gl.RGBA16F : gl.RGBA8, w, h);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  const target = { w, h, tex, fbo };
  if (withDepth) {
    target.depth = gl.createRenderbuffer();
    gl.bindRenderbuffer(gl.RENDERBUFFER, target.depth);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, target.depth);
  }
  if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE) return target;
  freeTarget(gl, target);
  return null;
}

function buildFin() {
  const mb = new MeshBuilder();
  const finFoil = [
    [0.00, 0.000], [0.10, 0.032], [0.32, 0.052], [0.68, 0.044],
    [1.00, 0.006], [1.00, -0.006], [0.68, -0.044], [0.32, -0.052], [0.10, -0.032],
  ];
  const stations = [
    [0.14, 0.24, 0.45, 1.00, TRIM_COL],
    [0.24, 0.22, 0.44, 0.96, BODY_COL],
    [0.58, 0.14, 0.38, 0.85, BODY_LIGHT],
    [0.73, 0.10, 0.34, 0.72, TRIM_COL],
  ];
  const rings = [], cols = [];
  for (const [rSpan, xLe, chord, tScale, col] of stations) {
    rings.push(finFoil.map(([u, dz]) => [xLe - u * chord, rSpan, dz * chord * tScale]));
    cols.push(col);
  }
  mb.loftClosed(rings, cols);
  // Signature cylindrical metallic hinge/actuator bullet fairing along the root base
  mb.cylX(-0.26, 0.14, 0.205, 0, 0.022, 0.024, 14, STEEL_COL);
  mb.cylX(-0.30, -0.26, 0.205, 0, 0.006, 0.022, 14, DARK_COL);
  return mb;
}

function freeMesh(gl, mesh) {
  if (!mesh) return;
  gl.deleteVertexArray(mesh.vao);
  gl.deleteBuffer(mesh.vbo);
  if (mesh.ibo) gl.deleteBuffer(mesh.ibo);
}

function readSpeed(frame) {
  const v = frame?.vel;
  return v?.airspeed ?? v?.tas ?? Math.hypot(v?.ground_speed ?? Math.hypot(v?.north || 0, v?.east || 0), v?.up || 0);
}

function readAGL(frame) {
  const t = frame?.true;
  return t?.agl ?? (t?.ground_alt != null ? t.alt - t.ground_alt : null);
}

export class Viewer3D {
  constructor(canvas) {
    this.canvas = canvas;
    this.grid = null;
    this.origin = null;
    this.mPerLat = 111320;
    this.mPerLon = 111320;
    this.plan = null;
    this._planRaw = null;
    this.path = [];
    this.target = null;
    this.start = null;
    this.pullup = null;
    this.frame = null;
    this.label = "TLAM-01";

    // Camera modes: "chase" | "orbit" | "seeker" | "overview"
    this.cameraMode = "chase";
    this.onModeChange = null;
    this.follow = true;
    this.showTerrain = true;
    this.showPlanned = true;
    this.showFlown = true;
    this.stealthLivery = false;

    // Realistic terrain vertical scale + crisp balanced missile scale
    this.vExag = 1.65;
    this.modelScale = 22;

    // Camera targets & smoothed state
    this.cam = {
      userAz: -0.34,     // relative tail-quarter angle in chase mode (0 = dead astern)
      worldAz: -0.7,     // compass azimuth in orbit / overview mode
      el: 0.195,          // elevation above horizon (rad)
      dist: 264,         // boom length from missile object
      target: [0, 0, 200],
    };
    this._sm = {
      az: -0.7,
      el: 0.195,
      dist: 264,
      chaseYaw: 0,       // smoothed world-tail azimuth behind missile heading
      target: [0, 0, 200],
      eyeLift: 0,        // smoothed spring-arm vertical lift over mountain ridges
      fovDeg: 50,
    };

    // Only the display interpolates the supplied frames. Input controls the camera.
    this._vis = {
      ready: false,
      pos: [0, 0, 0],
      f: [0, 1, 0],
      r: [1, 0, 0],
      u: [0, 0, 1],
      t: 0,
    };
    this._prevFrame = null;
    this._lastFrameMs = performance.now();
    this._frameIntervalMs = 100;

    this._lastNow = null;
    this._aspect = 1;
    this._snap = true;
    this._sm.bank = this._sm.pitch = this._sm.yawRate = 0;
    this._motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
    this._motionChange = () => { this._dirty = true; };
    this._motionQuery.addEventListener("change", this._motionChange);

    this.detach = null;
    this.boom = null;
    this.smoke = [];
    this.contrailL = [];
    this.contrailR = [];
    this._shake = 0;

    this._dirty = true;
    this._raf = null;
    this._terr = null;
    this._elevRange = [0, 2000];

    this._events = new AbortController();
    this._initGL();
    this._initOverlay();
    this._wire();
    this._loop();
    this._ro = new ResizeObserver(() => { this._dirty = true; });
    this._ro.observe(this.canvas);
  }

  _initGL() {
    const gl = this.canvas.getContext("webgl2", { antialias: false, alpha: false, powerPreference: "high-performance" });
    this.gl = gl;
    if (!gl) return;
    this.progMesh = compile(gl, MESH_VS, MESH_FS);
    this.progSky = compile(gl, SKY_VS, SKY_FS);
    this.progRibbon = compile(gl, RIBBON_VS, RIBBON_FS);
    this.progSprite = compile(gl, SPRITE_VS, SPRITE_FS);

    this._hdr = !!(gl.getExtension("EXT_color_buffer_float") || gl.getExtension("EXT_color_buffer_half_float"));
    this.progBloom = compile(gl, POST_VS, BLOOM_FS);
    this.progPost = compile(gl, POST_VS, POST_FS);
    const uniforms = (p, names) => Object.fromEntries(names.map(name => [name, gl.getUniformLocation(p, name)]));
    this.uni = {
      bloom: uniforms(this.progBloom, ["uScene", "uOutputScale"]),
      post: uniforms(this.progPost, ["uScene", "uBloom", "uOutputScale", "uVignette", "uHeat", "uTime", "uFlash"]),
      mesh: Object.fromEntries([
        "uVP", "uModel", "uSun", "uCamPos", "uNoise", "uOutputScale", "uFogDensity",
        "uEmissive", "uAlpha", "uAmbient", "uSpec", "uMaterial", "uPaint",
        "uLightPos", "uLightColor", "uLightRadius", "uElevRange",
      ].map((n) => [n, gl.getUniformLocation(this.progMesh, n)])),
      sky: Object.fromEntries(["uNoise", "uOutputScale", "uCamF", "uCamR", "uCamU", "uTanF", "uAspect", "uSun", "uTime"].map((n) => [n, gl.getUniformLocation(this.progSky, n)])),
      ribbon: Object.fromEntries(["uVP", "uOutputScale"].map((n) => [n, gl.getUniformLocation(this.progRibbon, n)])),
      sprite: Object.fromEntries(["uVP", "uMode", "uNoise", "uOutputScale"].map((n) => [n, gl.getUniformLocation(this.progSprite, n)])),
    };

    // Sky fullscreen triangle
    this.skyVAO = gl.createVertexArray();
    gl.bindVertexArray(this.skyVAO);
    const sb = this.skyVBO = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, sb);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    // Dynamic 3D ribbon buffer (pos3 + col4 = 28 bytes/vert)
    this.ribbonVAO = gl.createVertexArray();
    gl.bindVertexArray(this.ribbonVAO);
    this.ribbonVBO = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.ribbonVBO);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);

    // Dynamic sprite buffer (pos3 + uv2 + col4 = 36 bytes/vert)
    this.spriteVAO = gl.createVertexArray();
    gl.bindVertexArray(this.spriteVAO);
    this.spriteVBO = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.spriteVBO);
    for (const [loc, size, off] of [[0, 3, 0], [1, 2, 12], [2, 4, 20]]) {
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 36, off);
    }
    gl.bindVertexArray(null);

    this.noiseTexture = buildNoise(gl);
    this.meshFin = buildFin().upload(gl);
    this.paintTextureGray = buildModelPaint(gl, false);
    this.paintTextureStealth = buildModelPaint(gl, true);
    this.meshAirframe = buildAirframe().upload(gl);
    this.meshWingR = buildWing(1).upload(gl);
    this.meshWingL = buildWing(-1).upload(gl);
    this.meshBooster = buildBooster().upload(gl);
    this.meshFlameOuter = buildFlame([1.0, 0.50, 0.14]).upload(gl);
    this.meshFlameInner = buildFlame([1.0, 0.96, 0.78]).upload(gl);
    this.meshApron = buildApron().upload(gl);

    this.sun = norm([-0.62, 0.48, 0.62]);
    this._scene = this._bloom = null;
  }

  _initOverlay() {
    this.overlay = document.createElement("canvas");
    Object.assign(this.overlay.style, { position: "absolute", inset: "0", width: "100%", height: "100%", pointerEvents: "none", zIndex: "1" });
    (this.canvas.parentElement || this.canvas.closest(".instr"))?.appendChild(this.overlay);
  }

  // --- public camera mode API -------------------------------------------------
  setCameraMode(mode) {
    if (mode === "orbit") mode = "chase";
    if (!["chase", "seeker", "overview"].includes(mode)) return;
    const oldMode = this.cameraMode;
    this._snap ||= mode === "overview" || oldMode === "overview" || oldMode === "seeker";
    this.cameraMode = mode;
    if (mode === "overview") {
      this.follow = false;
      this.frameCamera();
      return;
    }
    this.follow = true;
    if (mode === "chase") {
      this.cam.userAz = -0.34;
      this.cam.el = 0.195;
      this.cam.dist = 264;
      this._sm.eyeLift = 0;
      this._sm.yawRate = 0;
      if (this.frame) {
        const st = this._vehicleState(this.frame);
        this.cam.target = st.pos;
        if (oldMode === "chase") this._sm.chaseYaw = this._tailAzimuth(st.f, this.frame.att.yaw);
      }
    } else if (this.frame) {
      const st = this._vehicleState(this.frame);
      this.cam.target = st.pos;
    }
    this.onModeChange?.(mode);
    this._dirty = true;
  }

  resetView() {
    this.cameraMode = "chase";
    this.follow = true;
    this.cam.userAz = -0.34;
    this.cam.el = 0.195;
    this.cam.dist = 264;
    this._snap = true;
    this._sm.eyeLift = 0;
    if (this.frame) {
      const st = this._vehicleState(this.frame);
      this.cam.target = st.pos;
      this._sm.target = [...st.pos];
      this._sm.chaseYaw = Math.atan2(-st.f[1], -st.f[0]);
      this._sm.az = this._sm.chaseYaw + this.cam.userAz;
    } else if (this.start) {
      const gz = this._groundZAt(this.start[0], this.start[1]);
      const p = [this.start[0], this.start[1], Math.max(this.start[2], (gz ?? 0) + 60)];
      this.cam.target = p;
      this._sm.target = [...p];
    }
    this.onModeChange?.("chase");
    this._dirty = true;
  }

  frameCamera() {
    const pts = [];
    if (this.plan) for (const p of this.plan) pts.push(p);
    for (const entry of this.path) pts.push(entry.p);
    if (this.start) pts.push(this.start);
    if (this.target) pts.push(this.target);
    if (!pts.length) pts.push(this._vis.ready ? this._vis.pos : this.cam.target);
    this._snap = true;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (const p of pts) {
      if (p[0] < minX) minX = p[0]; if (p[0] > maxX) maxX = p[0];
      if (p[1] < minY) minY = p[1]; if (p[1] > maxY) maxY = p[1];
      if (p[2] > maxZ) maxZ = p[2];
    }
    const mid = [(minX + maxX) * 0.5, (minY + maxY) * 0.5, Math.max(maxZ * 0.5, this._elevRange[0])];
    const span = Math.max(1200, Math.hypot(maxX - minX, maxY - minY));
    this.cameraMode = "overview";
    this.follow = false;
    this.cam.target = mid;
    this.cam.el = 0.88;
    this.cam.dist = clamp(span * 1.42 / Math.min(1,this._aspect), 1600, 1500000);
    this.onModeChange?.("overview");
    this._dirty = true;
  }

  // --- data contract ----------------------------------------------------------
  setDEM(grid) {
    this.grid = grid;
    this._finePending = null;
    if (!grid) this._elevRange = [0,2000];
    if (!this.origin && grid) { const b = grid.bounds; this._setOrigin((b.north + b.south) / 2, (b.west + b.east) / 2); }
    if (grid) this._elevRange = [grid.z_min * this.vExag, grid.z_max * this.vExag];
    this._prepareGround();
    this._dirty = true;
    this._fetchFineGrid(grid);
  }
  async _fetchFineGrid(grid) {
    if (!grid?.name || Math.max(grid.rows || 0, grid.cols || 0) >= 320) return;
    const want = (this._finePending = grid);
    try {
      const fine = await api.demGrid(grid.name, 420);
      if (this._finePending === want && this.grid === grid) {
        this.grid = fine;
        this._elevRange = [fine.z_min * this.vExag, fine.z_max * this.vExag];
        this._prepareGround();
        this._rebuildPlan();
        this._dirty = true;
      }
    } catch { /* keep coarse grid */ }
  }
  _setOrigin(lat0, lon0) { this.origin = [lat0, lon0]; this.mPerLon = 111320 * Math.cos(lat0 * DEG); }
  _world(lat, lon, z) {
    if (!this.origin) this._setOrigin(lat, lon);
    return [(lon - this.origin[1]) * this.mPerLon, (lat - this.origin[0]) * this.mPerLat, z * this.vExag];
  }
  setStart(gps) {
    if (!gps) return;
    this._setOrigin(gps[0], gps[1]);
    this.start = this._world(gps[0], gps[1], gps[2]);
    if (!this.frame && this.follow) {
      const p = [this.start[0], this.start[1], this.start[2] + 60];
      this.cam.target = p;
      this._sm.target = [...p];
    }
    this._prepareGround();
    if (this._planRaw) this._rebuildPlan();
    this._dirty = true;
  }
  setTarget(gps) { if (gps) { this.target = this._world(gps[0], gps[1], gps[2]); this._dirty = true; } }
  setPullup(gps) { this.pullup = gps ? this._world(gps[0], gps[1], gps[2] || 0) : null; this._dirty = true; }
  _rebuildPlan() {
    if (this._planRaw && this._planRaw.length) {
      // Lift planned route slightly above ground mesh so the guidance corridor reads cleanly
      this.plan = this._planRaw.map((p) => {
        const w = this._world(p[0], p[1], p[2]);
        const gz = this._groundZAt(w[0], w[1]);
        return [w[0], w[1], Math.max(w[2], gz ?? w[2]) + 45 * this.vExag];
      });
    } else {
      this.plan = null;
    }
  }
  setPlan(traj) {
    this._planRaw = traj && traj.length ? traj : null;
    this._rebuildPlan();
    this._dirty = true;
  }
  resetPath() {
    this.frame = null;
    this._prevFrame = null;
    this._lastFrameMs = performance.now();
    this._frameIntervalMs = 100;
    this.path = [];
    this.detach = null;
    this.boom = null;
    this.smoke = [];
    this.contrailL = [];
    this.contrailR = [];
    this._vis.ready = false;
    this._shake = 0;
    this._snap = true;
    this._sm.eyeLift = 0;
    this._dirty = true;
  }

  _pathEntry(frame) {
    const t = frame.true;
    const raw = this._world(t.lat, t.lon, t.alt);
    const gz = this._groundZAt(raw[0], raw[1]);
    const groundZ = Math.max(gz ?? -Infinity, t.ground_alt != null ? t.ground_alt * this.vExag : -Infinity);
    // Keep visual path safely above the drawn coarse mesh so mountains never swallow the trail
    const p = [raw[0], raw[1], Number.isFinite(groundZ) ? Math.max(raw[2], groundZ + 12) : raw[2]];
    const ground = [raw[0], raw[1], Number.isFinite(groundZ) ? groundZ : 0];
    return { p, ground, stage: frame.stage };
  }

  pushFrame(frame) {
    const nowMs = performance.now();
    const prev = this.frame;
    if (prev) {
      const dtArr = nowMs - this._lastFrameMs;
      if (dtArr > 2 && dtArr < 1200) {
        this._frameIntervalMs = clamp(this._frameIntervalMs * 0.75 + dtArr * 0.25, 4, 1000);
      }
    } else {
      this._frameIntervalMs = 100;
    }
    this._prevFrame = prev;
    this.frame = frame;
    this._lastFrameMs = nowMs;
    const entry = this._pathEntry(frame);
    this.path.push(entry);

    const st = this._vehicleState(frame);
    if (!this._vis.ready) {
      this._snap = true;
      this._vis = { ready: true, pos: [...st.pos], f: [...st.f], r: [...st.r], u: [...st.u], t: frame.t };
      this._sm.chaseYaw = this._tailAzimuth(st.f, frame.att.yaw);
      if (this.follow) this._sm.target = [...st.pos];
    }

    if (frame.stage === "BOOST") {
      this._emitSmoke(prev, frame, st);
      if (!prev || prev.stage !== "BOOST") this._shake = Math.max(this._shake, 0.75);
    } else if (frame.stage === "CRUISE" || frame.stage === "TERMINAL") {
      this._emitContrails(frame, st);
    }
    if (prev && prev.stage === "BOOST" && frame.stage !== "BOOST") {
      this._markDetach(frame, st);
      this._shake = Math.max(this._shake, 0.55);
    }
    if (prev?.stage !== "IMPACT" && frame.stage === "IMPACT") {
      this._markBoom(frame);
    }
    if (this.follow) this.cam.target = st.pos;
    this._dirty = true;
  }

  setPathFrames(frames) {
    this.resetPath();
    const endTime = frames.at(-1)?.t ?? 0;
    let prev = null;
    for (const f of frames) {
      this.frame = f;
      this.path.push(this._pathEntry(f));
      const detach = prev?.stage === "BOOST" && f.stage !== "BOOST";
      if (detach || endTime - f.t <= SMOKE_LIFE + .2) {
        const st = this._vehicleState(f);
        if (detach) this._markDetach(f, st);
        if (f.stage === "BOOST") this._emitSmoke(prev, f, st);
        else if (f.stage === "CRUISE" || f.stage === "TERMINAL") this._emitContrails(f, st);
      }
      if (prev?.stage !== "IMPACT" && f.stage === "IMPACT") this._markBoom(f);
      prev = f;
    }
    if (frames.length) {
      const st = this._vehicleState(this.frame);
      this._prevFrame = null;
      if (this.boom) this.boom.started -= (endTime-this.boom.t)*1000;
      this._lastFrameMs = performance.now();
      // Snap visual state cleanly when scrubbing replay timeline
      this._vis = { ready: true, pos: [...st.pos], f: [...st.f], r: [...st.r], u: [...st.u], t: this.frame.t };
      if (this.follow) {
        this.cam.target = st.pos;
        this._sm.target = [...st.pos];
      }
    } else {
      this._prevFrame = null;
      this._vis.ready = false;
    }
    this._dirty = true;
  }

  _emitContrails(frame, st) {
    // Only stream contrails once wings have started deploying
    const deploy = this.detach ? clamp((frame.t - this.detach.t - 0.5) / 1.4, 0, 1) : 1;
    if (deploy < 0.75) return;
    const k = this.modelScale;
    const toWorld = (pt) => add(st.pos, add(scale(st.f, pt[0] * k), add(scale(st.r, pt[1] * k), scale(st.u, pt[2] * k))));
    const rawLoad = frame.load_factor ?? frame.att?.g ?? (
      frame.ctrl?.accel_turn != null || frame.ctrl?.accel_climb != null
        ? Math.hypot(frame.ctrl.accel_turn || 0, (frame.ctrl.accel_climb || 0) + G) / G
        : 1
    );
    const load = Math.abs(rawLoad - 1);
    const turn = Math.max(load*.28,Math.abs(frame.att.roll || 0)/65);
    const dive = frame.stage === "TERMINAL" ? .32 + Math.max(0,-st.f[2])*.4 : 0;
    const gIntensity = clamp(.14 + turn + dive,.14,1);
    this.contrailL.push({ p: toWorld(WINGTIP_L), t: frame.t, a: gIntensity });
    this.contrailR.push({ p: toWorld(WINGTIP_R), t: frame.t, a: gIntensity });
    if (this.contrailL.length > 90) { this.contrailL.shift(); this.contrailR.shift(); }
  }

  _markDetach(frame, st) {
    const k = this.modelScale;
    const pos = add(st.pos, scale(st.f, BOOST_CENTER * k));
    const vel = [frame.vel.east || 0, frame.vel.north || 0, frame.vel.up || 0];
    this.detach = { t: frame.t, pos, f: st.f, r: st.r, u: st.u, vel };
  }

  _simulateBooster(d, bdt) {
    if (bdt < 0 || bdt >= 17) return null;
    const k = this.modelScale;
    const vex = Math.max(0.1, this.vExag);
    const sepKick = 10.0 + 0.45 * k;
    let px = d.pos[0], py = d.pos[1], pz = d.pos[2] / vex;
    let vx = d.vel[0] - d.f[0] * sepKick - d.u[0] * 1.8;
    let vy = d.vel[1] - d.f[1] * sepKick - d.u[1] * 1.8;
    let vz = d.vel[2] - d.f[2] * sepKick - d.u[2] * 1.8;
    let theta = 0.0, omega = 0.25;
    const rGnd = 0.30 * k;

    let tCur = 0, impacted = false, impactTime = bdt;
    const dtStep = 0.04;
    while (tCur < bdt) {
      const h = Math.min(dtStep, bdt - tCur);
      const spd = Math.hypot(vx, vy, vz);
      const cdArea = 0.28 + 0.42 * Math.abs(Math.sin(theta));
      const kDrag = (0.5 * 1.225 * cdArea) / 240.0;
      const dFactor = kDrag * spd;
      vx += (-vx * dFactor) * h;
      vy += (-vy * dFactor) * h;
      vz += (-vz * dFactor - G) * h;
      px += vx * h;
      py += vy * h;
      pz += vz * h;

      const alphaRot = clamp(0.00011 * spd * spd * (0.45 + 0.55 * Math.abs(Math.cos(theta * 1.6))) - 0.85 * omega, -2.2, 2.4);
      omega = clamp(omega + alphaRot * h, -3.2, 3.2);
      theta += omega * h;
      tCur += h;

      const gz = this._groundZAt(px, py);
      if (gz != null && pz * vex <= gz + rGnd) {
        pz = (gz + rGnd) / vex;
        impacted = true;
        impactTime = tCur;
        break;
      }
    }

    const impactAge = impacted ? Math.max(0, bdt - impactTime) : 0;
    if (impacted && impactAge > 2.6) return null;
    const alpha = impacted
      ? clamp(1 - Math.max(0, impactAge - 0.4) / 2.2, 0, 1)
      : bdt > 13.5 ? clamp(1 - (bdt - 13.5) / 3.5, 0, 1) : 1;
    if (alpha <= 0.005) return null;

    const ct = Math.cos(theta), st = Math.sin(theta);
    const f1 = sub(scale(d.f, ct), scale(d.u, st));
    const u1 = add(scale(d.u, ct), scale(d.f, st));
    const psi = 0.22 * Math.sin(theta * 0.65) + 0.12 * theta;
    const cp = Math.cos(psi), sp = Math.sin(psi);
    const f2 = norm(add(scale(f1, cp), scale(d.r, sp)));
    const r1 = norm(sub(scale(d.r, cp), scale(f1, sp)));
    const phi = 0.28 * theta;
    const cr = Math.cos(phi), sr = Math.sin(phi);
    const r2 = norm(add(scale(r1, cr), scale(u1, sr)));
    const u2 = norm(cross(r2, f2));
    return { pos: [px, py, pz * vex], f: f2, r: r2, u: u2, alpha, impacted, impactAge };
  }

  _markBoom(frame) {
    const t = frame.true;
    const pos = this._world(t.lat, t.lon, t.ground_alt != null ? Math.min(t.alt, t.ground_alt) : t.alt);
    const rng = mulberry(Math.round(frame.t * 1000) + 17);
    const parts = [];
    for (let i = 0; i < 64; i++) {
      const az = rng() * 2 * Math.PI, el = rng() * 0.95 + 0.10;
      parts.push({
        dir: [Math.cos(el) * Math.cos(az), Math.cos(el) * Math.sin(az), Math.sin(el)],
        spd: 0.45 + rng() * 1.45, size: 0.45 + rng() * 0.9, hot: i < 30, seed: rng(),
      });
    }
    pos[2] = Math.max(pos[2],this._groundZAt(...pos));
    this.boom = { t: frame.t, pos, parts, started: performance.now() };
    this._shake = 1.4;
  }

  _emitSmoke(prev, frame, st) {
    const k = this.modelScale;
    const nozzle = add(st.pos, scale(st.f, NOZZLE_X * k));
    const rng = mulberry(Math.round(frame.t*10000)+73);
    const pSt = prev ? this._vehicleState(prev) : st;
    const pNozzle = add(pSt.pos, scale(pSt.f, NOZZLE_X * k));
    const dt = prev ? Math.max(0.001, frame.t - prev.t) : 0.05;
    const n = clamp(Math.round(dt * 30), 1, 24);
    for (let i = 0; i < n; i++) {
      const a = (i + 1) / n;
      const p = lerp3(pNozzle, nozzle, a);
      const j = () => (rng() - 0.5) * 0.28 * k;
      this.smoke.push({ p: [p[0] + j(), p[1] + j(), p[2] + j()], t0: frame.t - dt * (1 - a), size0: (0.34 + rng() * 0.24) * k, seed: rng() });
    }
    if (this.smoke.length > 2200) this.smoke.splice(0, this.smoke.length - 2200);
  }

  // --- interaction ------------------------------------------------------------
  _wire() {
    const c = this.canvas;
    const signal = this._events.signal;
    const listen = (type, handler, options) => c.addEventListener(type, handler, { ...options, signal });
    listen("webglcontextlost", e => e.preventDefault());
    listen("webglcontextrestored", () => {
      this._terr = null;
      this._initGL();
      this.invalidate();
    });
    let dragging = false, lx = 0, ly = 0;
    c.style.touchAction = "none";
    listen("pointerdown", (e) => {
      dragging = true; lx = e.clientX; ly = e.clientY;
      c.setPointerCapture(e.pointerId);
    });
    listen("pointermove", (e) => {
      if (!dragging) return;
      const dx = e.clientX - lx, dy = e.clientY - ly;
      lx = e.clientX; ly = e.clientY;
      if (this.cameraMode === "seeker") {
        // Dragging out of Seeker switches smoothly into Chase orbit
        this.setCameraMode("chase");
      }
      if (this.cameraMode === "chase") {
        this.cam.userAz = wrapAng(this.cam.userAz - dx * 0.006);
      } else {
        this.cam.worldAz = wrapAng(this.cam.worldAz - dx * 0.006);
      }
      // Keep elevation positive (above ground plane) so user can't deliberately dive under terrain
      this.cam.el = clamp(this.cam.el + dy * 0.0055, 0.06, 1.42);
      this._dirty = true;
    });
    const endDrag = (e) => { dragging = false; if (e.pointerId != null && c.hasPointerCapture(e.pointerId)) c.releasePointerCapture(e.pointerId); };
    listen("pointerup", endDrag);
    listen("pointercancel", endDrag);
    listen("lostpointercapture", () => { dragging = false; });
    listen("wheel", (e) => {
      e.preventDefault();
      if (this.cameraMode === "seeker") this.setCameraMode("chase");
      const delta = e.deltaY * (e.deltaMode ? .034 : .00145);
      this.cam.dist = clamp(this.cam.dist * Math.exp(clamp(delta, -.32, .32)), 145, this.follow ? 260000 : 1500000);
      this._dirty = true;
    }, { passive: false });
    window.addEventListener("themechange", () => this.invalidate(), { signal });
  }

  // The mesh and collision queries share one padded grid. The extra row on
  // each side slopes down to the apron, so there is no open edge to look under.
  _prepareGround() {
    if (this.gl) freeMesh(this.gl, this._terr);
    this._terr = this._surface = null;
    const g = this.grid;
    if (!g || !this.origin) return;
    const b = g.bounds, C = g.cols + 2, R = g.rows + 2;
    const dx = (b.east - b.west) * this.mPerLon / (g.cols - 1);
    const dy = (b.north - b.south) * this.mPerLat / (g.rows - 1);
    const x0 = (b.west - this.origin[1]) * this.mPerLon;
    const y0 = (b.north - this.origin[0]) * this.mPerLat;
    const span = Math.max(1800, 2 * (this._elevRange[1] - this._elevRange[0]));
    const xs = new Float64Array(C), ys = new Float64Array(R);
    const z = new Float32Array(C * R).fill(this._elevRange[0] - 40);
    for (let i = 0; i < C; i++) xs[i] = x0 + (clamp(i, 1, C-2)-1)*dx + (i === 0 ? -span : i === C-1 ? span : 0);
    for (let j = 0; j < R; j++) ys[j] = y0 - (clamp(j, 1, R-2)-1)*dy + (j === 0 ? span : j === R-1 ? -span : 0);
    for (let j = 1; j < R-1; j++) for (let i = 1; i < C-1; i++) {
      const height = g.elev[(j-1)*g.cols+i-1];
      z[j*C+i] = (Number.isFinite(height) ? height : g.z_min) * this.vExag;
    }
    this._surface = { C, R, xs, ys, z, dx, dy, span };
  }

  _gridUV(x, y) {
    const { C, R, xs, ys, dx, dy, span } = this._surface;
    const u = x < xs[1] ? (x-xs[0])/span : x > xs[C-2] ? C-2+(x-xs[C-2])/span : 1+(x-xs[1])/dx;
    const v = y > ys[1] ? (ys[0]-y)/span : y < ys[R-2] ? R-2+(ys[R-2]-y)/span : 1+(ys[1]-y)/dy;
    return [clamp(u,0,C-1), clamp(v,0,R-1)];
  }

  _groundZAt(x, y) {
    if (!this._surface) return this._elevRange[0] - 40;
    const { C, R, z } = this._surface;
    const [u,v] = this._gridUV(x,y);
    const i = Math.min(C-2, Math.floor(u)), j = Math.min(R-2, Math.floor(v));
    const a = j*C+i, x1 = u-i, y1 = v-j;
    return x1+y1 <= 1
      ? z[a] + (z[a+1]-z[a])*x1 + (z[a+C]-z[a])*y1
      : z[a+C+1] + (z[a+C]-z[a+C+1])*(1-x1) + (z[a+1]-z[a+C+1])*(1-y1);
  }

  // A straight segment is affine within each triangle. Test the cell boundaries
  // and the internal diagonal, including the two non-uniform apron intervals.
  _traceSurface(a, b, visit) {
    const dx = b[0]-a[0], dy = b[1]-a[1];
    const sample = t => visit(t, this._groundZAt(a[0]+dx*t, a[1]+dy*t));
    sample(0);
    if (!this._surface) { sample(1); return; }
    const { xs, ys } = this._surface;
    const start = this._gridUV(a[0],a[1]), end = this._gridUV(b[0],b[1]);
    const cuts = [1];
    const split = (axis, coords, delta) => {
      if (!delta) return;
      const lo = Math.ceil(Math.min(start[axis],end[axis]));
      const hi = Math.floor(Math.max(start[axis],end[axis]));
      for (let i = lo; i <= hi; i++) {
        const t = (coords[i]-a[axis])/delta;
        if (t > 0 && t < 1) cuts.push(t);
      }
    };
    split(0,xs,dx);
    split(1,ys,dy);
    cuts.sort((x,y) => x-y);
    let last = 0, sum = start[0]+start[1];
    for (const t of cuts) {
      const [x,y] = this._gridUV(a[0]+dx*t,a[1]+dy*t);
      const next = x+y;
      const diagonal = Math.floor(Math.min(sum,next))+1;
      if (diagonal < Math.max(sum,next)) sample(last+(t-last)*(diagonal-sum)/(next-sum));
      sample(t);
      last = t;
      sum = next;
    }
  }

  _near() {
    return this.cameraMode === "seeker" ? .65 : clamp(this._sm.dist*.003, .5, 160);
  }

  _eyeFloor(eye) {
    const radius = this._near() * Math.hypot(1, Math.tan(this._sm.fovDeg*DEG/2) * Math.hypot(1, this._aspect));
    const [x,y] = eye;
    let peak = this._groundZAt(x,y);
    if (this._surface) {
      const { C, z } = this._surface;
      const [left,top] = this._gridUV(x-radius,y+radius);
      const [right,bottom] = this._gridUV(x+radius,y-radius);
      // Interior vertices and the four clipped edges bound the whole near plane.
      for (let r = Math.ceil(top); r <= bottom; r++) for (let c = Math.ceil(left); c <= right; c++) {
        peak = Math.max(peak,z[r*C+c]);
      }
      const take = (_, h) => { peak = Math.max(peak,h); };
      for (const s of [-radius,radius]) {
        this._traceSurface([x+s,y-radius],[x+s,y+radius],take);
        this._traceSurface([x-radius,y+s],[x+radius,y+s],take);
      }
    }
    return peak + radius + 4;
  }

  _reach(f, aft) {
    return Math.max(f[2], 0) * aft + Math.max(-f[2], 0) * NOSE + (1 - Math.abs(f[2])) * 1.15 + 0.15;
  }

  _drawnPos(pos, f, k, aft) {
    const gz = this._groundZAt(pos[0], pos[1]);
    if (gz == null) return pos;
    let minZ = gz + k * this._reach(f, aft);
    // Check the rendered hull as well as its centre on sharp ridges.
    const start = add(pos,scale(f,-aft*k)), end = add(pos,scale(f,NOSE*k));
    this._traceSurface(start,end,(t,height) => {
      const rel = (-aft+t*(NOSE+aft))*k*f[2];
      minZ = Math.max(minZ,height+k*.32-rel);
    });
    return pos[2] >= minZ ? pos : [pos[0], pos[1], minZ];
  }

  _tailAzimuth(f, yawDeg) {
    if (Math.hypot(f[0], f[1]) > 0.25) {
      return Math.atan2(-f[1], -f[0]);
    }
    const yaw = (yawDeg || 0) * DEG;
    return Math.atan2(-Math.cos(yaw), -Math.sin(yaw));
  }

  _attitudeBasis(frame) {
    const yaw = (frame.att.yaw || 0) * DEG, pitch = (frame.att.pitch || 0) * DEG, roll = (frame.att.roll || 0) * DEG;
    const f = norm([Math.cos(pitch) * Math.sin(yaw), Math.cos(pitch) * Math.cos(yaw), Math.sin(pitch)]);
    // Derive horizontal right vector directly from yaw (gimbal-lock-free at pitch = ±90°)
    let r = [Math.cos(yaw), -Math.sin(yaw), 0];
    let u = norm(cross(r, f));
    if (roll) {
      const c = Math.cos(roll), s = Math.sin(roll);
      const r2 = add(scale(r, c), scale(u, s)), u2 = sub(scale(u, c), scale(r, s));
      r = r2; u = u2;
    }
    return { f, r, u };
  }

  _vehicleState(frame) {
    const t = frame.true;
    const basis = this._attitudeBasis(frame);
    const k = this.modelScale;
    const aft = frame.stage === "BOOST" ? -NOZZLE_X : -TAIL;
    const raw = this._world(t.lat, t.lon, t.alt);
    const pos = this._drawnPos(raw, basis.f, k, aft);
    return { pos, ...basis, k, aft };
  }

  _resolveTerrainCollision(anchor, idealEye, dist, dt) {
    const eye = [...idealEye];
    let lift = Math.max(0, this._eyeFloor(eye) - eye[2]);
    if (this.follow) {
      const nearClear = Math.min(6, Math.max(0, anchor[2] - this._groundZAt(...anchor)));
      const farClear = clamp(dist*.032, 8, 45);
      this._traceSurface(anchor,eye,(t,h) => {
        if (t < 1e-8) return;
        const margin = nearClear*(1-t) + farClear*t;
        const height = anchor[2]*(1-t) + eye[2]*t;
        lift = Math.max(lift, (h+margin-height)/t);
      });
    }
    // Never filter a required upward correction. Relax only on the way down.
    const decay = this._motionQuery.matches ? 0 : Math.exp(-5.8*dt);
    this._sm.eyeLift = lift + Math.max(0, this._sm.eyeLift-lift)*decay;
    this._relaxing = this._sm.eyeLift-lift > .02;
    eye[2] += this._sm.eyeLift;
    // A nearby steep wall can require a large correction. Shorten along
    // the cleared sightline to preserve the apparent size of the airframe.
    const length = len(sub(eye,anchor));
    if (this.follow && length > dist*1.08) {
      const shortened = lerp3(anchor,eye,dist/length);
      shortened[2] = Math.max(shortened[2], this._eyeFloor(shortened));
      return shortened;
    }
    return eye;
  }

  _stepSimulationAndCamera(now) {
    const dt = this._lastNow == null ? 1 / 60 : clamp((now - this._lastNow) / 1000, 0.001, 0.05);
    this._lastNow = now;
    const instant = this._motionQuery.matches || this._snap;
    if (this._snap) {
      this._sm.eyeLift = 0;
      this._sm.yawRate = 0;
      this._snap = false;
    }
    let moving = false;

    // 1. Constant-velocity frame-to-frame interpolation between 10 Hz frames
    if (this.frame) {
      const st1 = this._vehicleState(this.frame);
      if (!this._prevFrame || this._motionQuery.matches || this.frame.stage === "IMPACT") {
        this._vis = { ready: true, pos: [...st1.pos], f: [...st1.f], r: [...st1.r], u: [...st1.u], t: this.frame.t };
      } else {
        const st0 = this._vehicleState(this._prevFrame);
        const dp = len(sub(st1.pos, st0.pos));
        if (dp > 8000) {
          this._vis = { ready: true, pos: [...st1.pos], f: [...st1.f], r: [...st1.r], u: [...st1.u], t: this.frame.t };
        } else {
          const alpha = clamp((now - this._lastFrameMs) / Math.max(4, this._frameIntervalMs), 0, 1);
          const angle = key => {
            const start = this._prevFrame.att[key] || 0;
            return start + alpha*wrapAng(((this.frame.att[key] || 0)-start)*DEG)/DEG;
          };
          const { f: fI, u: uI, r: rI } = this._attitudeBasis({
            att: { yaw: angle("yaw"), pitch: angle("pitch"), roll: angle("roll") },
          });
          this._vis.ready = true;
          this._vis.pos = this._drawnPos(lerp3(st0.pos, st1.pos, alpha), fI, st1.k, st1.aft);
          this._vis.f = fI;
          this._vis.r = rI;
          this._vis.u = uI;
          this._vis.t = this._prevFrame.t + alpha*(this.frame.t-this._prevFrame.t);
          if (alpha < 1) moving = true;
        }
      }
      if (this.follow) this.cam.target = this._vis.pos;
    }

    const bankDelta = wrapAng((this.frame?.att.roll || 0)*DEG - this._sm.bank);
    const pitchDelta = Math.asin(clamp(this._vis.f[2],-1,1)) - this._sm.pitch;
    this._sm.bank = wrapAng(this._sm.bank+bankDelta*(instant ? 1 : 1-Math.exp(-5*dt)));
    this._sm.pitch += pitchDelta*(instant ? 1 : 1-Math.exp(-7*dt));
    if (Math.abs(bankDelta)+Math.abs(pitchDelta) > .001 || this._relaxing && !instant) moving = true;

    // 2. Smooth camera heading & orbit
    const camAlpha = instant ? 1 : 1 - Math.exp(-14 * dt);
    const tgtAlpha = instant ? 1 : 1 - Math.exp(-16 * dt);

    if (this.cameraMode === "chase" && this._vis.ready) {
      // Smoothly track behind the missile's horizontal flight vector (vertical-safe tail azimuth)
      const tailAz = this._tailAzimuth(this._vis.f, this.frame?.att?.yaw);
      const dYaw = wrapAng(tailAz - this._sm.chaseYaw);
      // Closed form of a critically damped angular spring. Use the short arc.
      const omega = 11, decay = instant ? 0 : Math.exp(-omega*dt);
      const slope = this._sm.yawRate - omega*dYaw;
      this._sm.chaseYaw = wrapAng(tailAz + (slope*dt-dYaw)*decay);
      this._sm.yawRate = (this._sm.yawRate-omega*slope*dt)*decay;
      if (Math.abs(dYaw) > .0005) moving = true;
      const wantAz = wrapAng(this._sm.chaseYaw + this.cam.userAz);
      const dAz = wrapAng(wantAz - this._sm.az);
      if (Math.abs(dAz) > 0.0002) { this._sm.az = wrapAng(this._sm.az + dAz * camAlpha); moving = true; }
    } else {
      const dAz = wrapAng(this.cam.worldAz - this._sm.az);
      if (Math.abs(dAz) > 0.0002) { this._sm.az = wrapAng(this._sm.az + dAz * camAlpha); moving = true; }
    }

    const dEl = this.cam.el - this._sm.el;
    if (Math.abs(dEl) > 0.0002) { this._sm.el += dEl * camAlpha; moving = true; }
    const dDist = this.cam.dist - this._sm.dist;
    if (Math.abs(dDist) > 0.05) { this._sm.dist += dDist * camAlpha; moving = true; }

    const dtgt = len(sub(this.cam.target, this._sm.target));
    if (dtgt > 0.08) {
      this._sm.target = (instant || dtgt > 15000 || (this.cameraMode === "chase" && dtgt < 120))
        ? [...this.cam.target]
        : lerp3(this._sm.target, this.cam.target, tgtAlpha);
      moving = true;
    }

    // Dynamic speed-linked FOV surge in Chase & Seeker modes
    const spd = readSpeed(this.frame);
    const boost = this.frame?.stage === "BOOST" ? 3 : 0;
    const wantFov = this.cameraMode === "seeker" ? 58 + 14*clamp(spd/420,0,1) + boost
      : this.cameraMode === "chase" ? 47 + 12*clamp(spd/390,0,1) + boost : 48;
    if (Math.abs(wantFov - this._sm.fovDeg) > 0.05) {
      this._sm.fovDeg += (wantFov - this._sm.fovDeg) * (instant ? 1 : 1 - Math.exp(-5 * dt));
      moving = true;
    }

    // Decay camera shake smoothly (boost ignition, separation, impact)
    if (this._shake > 0.005) {
      this._shake *= Math.exp(-3.4 * dt);
      moving = true;
    } else {
      this._shake = 0;
    }

    return { moving, dt };
  }

  _basis(dt) {
    const time = this._effectTime(), motion = !this._motionQuery.matches;
    const { az, el, dist, bank, pitch } = this._sm;
    const vis = this._vis, k = this.modelScale;
    const shake = motion ? Math.max(this._shake, this.frame?.stage === "BOOST" ? .16 : 0) : 0;
    if (this.cameraMode === "seeker" && vis.ready) {
      this._relaxing = false;
      const eye = add(vis.pos,add(scale(vis.f,(NOSE+.15)*k),scale(vis.u,.28*k)));
      eye[2] = Math.max(eye[2],this._eyeFloor(eye));
      const rush = clamp(readSpeed(this.frame)/390,0,1);
      const low = 1-clamp((readAGL(this.frame) ?? 500)/280,0,1);
      const amp = motion ? (.00052+.0012*low)*rush + shake*.012 : 0;
      const pitchLag = motion ? clamp(pitch-Math.asin(clamp(vis.f[2],-1,1)),-.12,.12)*.14 : 0;
      const bankLag = motion ? clamp(wrapAng(bank-(this.frame.att.roll || 0)*DEG),-.35,.35)*.18 : 0;
      const side = amp*(Math.sin(83*time)+.39*Math.sin(117*time));
      const rise = pitchLag + amp*(Math.cos(89*time)+.32*Math.cos(131*time));
      const forward = norm(add(vis.f,add(scale(vis.r,side),scale(vis.u,rise))));
      const up = norm(cross(add(vis.r,scale(vis.u,bankLag)),forward));
      return { eye, forward, right: cross(forward,up), up };
    }

    const following = this.follow && vis.ready;
    const chase = following && this.cameraMode === "chase";
    const anchor = following ? vis.pos : this._sm.target;
    const look = chase ? add(anchor,add(scale(vis.f,k*1.07),[0,0,k*.44])) : anchor;
    const arm = [Math.cos(el)*Math.cos(az), Math.cos(el)*Math.sin(az), Math.sin(el)];
    const ideal = add(anchor,scale(arm,dist));
    const amp = shake*Math.min(dist*.014,18);
    ideal[0] += Math.sin(time*53.1)*amp;
    ideal[1] += Math.cos(time*67.3)*amp;
    ideal[2] += Math.sin(time*41.7+1.3)*amp*.8;
    const eye = this._resolveTerrainCollision(anchor,ideal,dist,dt);
    const forward = norm(sub(look,eye));
    const horizontal = cross(forward,[0,0,1]);
    let right = len(horizontal) > 1e-6 ? norm(horizontal) : [1,0,0];
    if (chase && motion) {
      const tilt = clamp(bank*.14,-.14,.14);
      right = add(scale(right,Math.cos(tilt)),scale(cross(right,forward),Math.sin(tilt)));
    }
    return { eye, forward, right, up: cross(right,forward) };
  }

  _impactAge() {
    if (!this.boom) return Infinity;
    const sim = Math.max(0,this.frame.t-this.boom.t);
    if (this._motionQuery.matches) return Math.max(.62,sim);
    // The last frame often ends the stream. Let the explosion finish locally.
    return Math.max(sim,(performance.now()-this.boom.started)/1000);
  }

  _effectTime() { return this._motionQuery.matches ? (this.frame?.t || 0) : performance.now() / 1000; }

  _animating() {
    if (this._motionQuery.matches) return false;
    const f = this.frame;
    if (!f) return false;
    if (this.boom) return this._impactAge() < 4.6;
    if (f.stage === "BOOST" || f.stage === "CRUISE" || f.stage === "TERMINAL") return true;
    if (this.detach && f.t - this.detach.t < 17.5) return true;
    if (this.smoke.length && f.t - this.smoke[this.smoke.length - 1].t0 < SMOKE_LIFE + 1) return true;
    return this._shake > 0.01;
  }

  _loop() {
    const tick = (now) => {
      const { moving, dt } = this._stepSimulationAndCamera(now);
      if (this._dirty || moving || this._animating()) {
        this._dirty = false;
        this._render(dt);
      }
      this._raf = requestAnimationFrame(tick);
    };
    this._raf = requestAnimationFrame(tick);
  }

  invalidate() { this._dirty = true; }
  destroy() {
    cancelAnimationFrame(this._raf);
    this._ro?.disconnect();
    this._motionQuery.removeEventListener("change", this._motionChange);
    this._events.abort();
    this._finePending = null;
    const gl = this.gl;
    if (gl) {
      freeTarget(gl, this._scene);
      freeTarget(gl, this._bloom);
      for (const m of [this._terr, this.meshFin, this.meshAirframe, this.meshWingR, this.meshWingL,
        this.meshBooster, this.meshFlameOuter, this.meshFlameInner, this.meshApron]) freeMesh(gl, m);
      for (const p of [this.progMesh, this.progSky, this.progSprite, this.progRibbon, this.progPost, this.progBloom]) gl.deleteProgram(p);
      for (const vao of [this.skyVAO, this.ribbonVAO, this.spriteVAO]) gl.deleteVertexArray(vao);
      for (const vbo of [this.skyVBO, this.ribbonVBO, this.spriteVBO]) gl.deleteBuffer(vbo);
      gl.deleteTexture(this.noiseTexture);
      gl.deleteTexture(this.paintTextureGray);
      gl.deleteTexture(this.paintTextureStealth);
    }
    this.overlay?.remove();
  }

  // --- render pipeline --------------------------------------------------------
  _prepareScene(gl) {
    const w = this.canvas.width, h = this.canvas.height;
    if (this._scene?.w !== w || this._scene.h !== h) {
      freeTarget(gl, this._scene);
      freeTarget(gl, this._bloom);
      for (;;) {
        this._scene = makeTarget(gl, w, h, this._hdr, true);
        this._bloom = makeTarget(gl, Math.ceil(w / 4), Math.ceil(h / 4), this._hdr, false);
        if (this._scene && this._bloom) break;
        freeTarget(gl, this._scene);
        freeTarget(gl, this._bloom);
        if (!this._hdr) throw new Error("Unable to allocate WebGL render targets");
        this._hdr = false;
      }
      // Preserve headroom for emissive effects even on RGBA8.
      for (const [program, uniforms] of [
        [this.progMesh, this.uni.mesh], [this.progSky, this.uni.sky],
        [this.progSprite, this.uni.sprite], [this.progRibbon, this.uni.ribbon],
        [this.progBloom, this.uni.bloom], [this.progPost, this.uni.post],
      ]) {
        gl.useProgram(program);
        gl.uniform1f(uniforms.uOutputScale, this._hdr ? 1 : .25);
        if (uniforms.uNoise) gl.uniform1i(uniforms.uNoise, 2);
      }
    }
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.noiseTexture);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this._scene.fbo);
    gl.viewport(0, 0, w, h);
  }

  _finishScene(gl, now) {
    const scene = this._scene, bloom = this._bloom;
    gl.disable(gl.DEPTH_TEST);
    gl.bindVertexArray(this.skyVAO);
    gl.bindFramebuffer(gl.FRAMEBUFFER, bloom.fbo);
    gl.viewport(0, 0, bloom.w, bloom.h);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, scene.tex);
    gl.useProgram(this.progBloom);
    gl.uniform1i(this.uni.bloom.uScene, 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, scene.w, scene.h);
    gl.useProgram(this.progPost);
    const u = this.uni.post;
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, bloom.tex);
    gl.uniform1i(u.uScene, 0);
    gl.uniform1i(u.uBloom, 1);
    gl.uniform1f(u.uTime, now);
    gl.uniform1f(u.uVignette, this.cameraMode === "seeker" ? .46 : .17);
    const flash = this.boom && !this._motionQuery.matches ? 2.7 * Math.exp(-this._impactAge() * 13) : 0;
    gl.uniform1f(u.uFlash, flash);
    let heat = [0, 0, 0, 0];
    if (this.frame && !this.boom && this.cameraMode !== "seeker" && !this._motionQuery.matches) {
      const { pos, f } = this._vis;
      const boost = this.frame.stage === "BOOST";
      const p = add(pos, scale(f, (boost ? NOZZLE_X - 1.3 : TAIL - .85) * this.modelScale));
      const pt = this._projectPt(p);
      const radius = this.modelScale * (boost ? 1.12 : .45) / Math.max(1, len(sub(p, this._view.eye)));
      if (pt && radius > .004) heat = [pt[0] / this._W, 1 - pt[1] / this._H, this._W / this._H / radius, 1 / radius];
    }
    gl.uniform4fv(u.uHeat, heat);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.activeTexture(gl.TEXTURE0);
  }

  _fit() {
    const rect = this.canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(rect.width * dpr)), h = Math.max(1, Math.round(rect.height * dpr));
    // Keep HUD at device resolution while capping the heavier scene pass.
    const factor = Math.min(1, Math.sqrt(2100000 / (w * h)), 4096 / Math.max(w,h));
    const sw = Math.max(1, Math.round(w * factor)), sh = Math.max(1, Math.round(h * factor));
    if (this.canvas.width !== sw || this.canvas.height !== sh) { this.canvas.width = sw; this.canvas.height = sh; }
    if (this.overlay.width !== w || this.overlay.height !== h) { this.overlay.width = w; this.overlay.height = h; }
    return [rect.width, rect.height, dpr];
  }

  _render(dt = 1 / 60) {
    const [W, H, dpr] = this._fit();
    if (W < 4 || H < 4) return;
    const octx = this.overlay.getContext("2d");
    octx.setTransform(dpr, 0, 0, dpr, 0, 0);
    octx.clearRect(0, 0, W, H);

    const gl = this.gl;
    if (!gl) { this._overlayNotice(octx, W, H, "WebGL2 unavailable"); return; }

    if (gl.isContextLost()) return;
    this._aspect = W / H;
    const view = this._basis(dt);
    const camAttr = this.cameraMode === "seeker" && !this._vis.ready ? "seeker-idle" : this.cameraMode;
    if (this.overlay.dataset.camera !== camAttr) this.overlay.dataset.camera = camAttr;
    const fovY = this._sm.fovDeg * DEG;
    const near = this._near();
    const far = 4.0e6;
    const proj = m4persp(fovY, W / H, near, far);
    const vp = m4mul(proj, m4view(view.eye, view.forward, view.right, view.up));
    this._vp = vp; this._view = view; this._W = W; this._H = H;
    const zoom = this.cameraMode === "seeker" ? 0 : clamp((this._sm.dist - 2800) / 24000, 0, 1);
    const fogDensity = (1 - zoom) / 24500 + zoom / 680000;
    const now = this._effectTime();

    this._prepareScene(gl);
    gl.disable(gl.CULL_FACE);
    gl.clearColor(0.05, 0.08, 0.13, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);

    // Compute dynamic point light (booster flame or impact fireball illuminating terrain!)
    let lightPos = [0, 0, 0], lightCol = [0, 0, 0], lightRad = 0;
    if (this.frame && this._vis.ready) {
      if (this.frame.stage === "BOOST") {
        const flick = 0.85 + 0.15 * Math.sin(now * 57);
        lightPos = add(this._vis.pos, scale(this._vis.f, NOZZLE_X * this.modelScale));
        lightCol = [1.8 * flick, 0.92 * flick, 0.34 * flick];
        lightRad = this.modelScale * 28;
      } else if (this.boom && this._impactAge() < 2.2) {
        const bdt = this._impactAge();
        const fade = Math.max(0, 1 - bdt / 2.2);
        lightPos = add(this.boom.pos, [0, 0, this.modelScale * 2]);
        lightCol = [3.2 * fade, 1.5 * fade, 0.5 * fade];
        lightRad = this.modelScale * (18 + bdt * 24);
      }
    }

    // 2. PBR Meshes (horizon apron, DEM terrain, missile airframe + wings + booster)
    gl.useProgram(this.progMesh);
    const mu = this.uni.mesh;
    gl.uniformMatrix4fv(mu.uVP, false, vp);
    gl.uniform3fv(mu.uSun, this.sun);
    gl.uniform3fv(mu.uCamPos, view.eye);
    gl.uniform1f(mu.uFogDensity, fogDensity);
    gl.uniform3fv(mu.uLightPos, lightPos);
    gl.uniform3fv(mu.uLightColor, lightCol);
    gl.uniform1f(mu.uLightRadius, lightRad);
    gl.uniform2fv(mu.uElevRange, this._elevRange);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.stealthLivery ? this.paintTextureStealth : this.paintTextureGray);
    gl.uniform1i(mu.uPaint, 0);

    if (this.showTerrain) {
      this._drawTerrain(gl, mu);
      this._drawApron(gl, mu);
    }
    this._drawVehicle(gl, mu);

    // Shade only uncovered sky pixels at the far depth.
    gl.depthMask(false);
    gl.useProgram(this.progSky);
    gl.uniform3fv(this.uni.sky.uCamF, view.forward);
    gl.uniform3fv(this.uni.sky.uCamR, view.right);
    gl.uniform3fv(this.uni.sky.uCamU, view.up);
    gl.uniform1f(this.uni.sky.uTanF, Math.tan(fovY / 2));
    gl.uniform1f(this.uni.sky.uAspect, W / H);
    gl.uniform3fv(this.uni.sky.uSun, this.sun);
    gl.uniform1f(this.uni.sky.uTime, now);
    gl.bindVertexArray(this.skyVAO);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.depthMask(true);

    // 3. Depth-buffered 3D ribbons (planned corridor, flown path, wingtip contrails, AGL laser)
    this._drawRibbons(gl);

    // 4. Volumetric sprites (beacons, ground shadow, AGL ring, plumes, smoke, shockwave/fireball)
    this._drawSprites(gl);
    this._finishScene(gl, now);

    // 5. Crisp 2D tactical overlay (Launch/Target/Pull-up markers + Seeker HUD reticle)
    this._drawOverlay(octx, W, H);
  }

  _setMesh(gl, mu, model, { emissive = 0, alpha = 1, ambient = 0.45, spec = 0.35, material = 0 } = {}) {
    gl.uniformMatrix4fv(mu.uModel, false, model);
    gl.uniform1f(mu.uEmissive, emissive);
    gl.uniform1f(mu.uAlpha, alpha);
    gl.uniform1f(mu.uAmbient, ambient);
    gl.uniform1f(mu.uSpec, spec);
    gl.uniform1i(mu.uMaterial, material);
  }
  static IDENT = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

  _drawApron(gl, mu) {
    const z = this._elevRange[0] - 40;
    const M = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, this._view.eye[0], this._view.eye[1], z, 1]);
    gl.enable(gl.POLYGON_OFFSET_FILL);
    gl.polygonOffset(3, 3);
    this._setMesh(gl, mu, M, { ambient: 0.35, spec: 0.02, material: 4 });
    gl.bindVertexArray(this.meshApron.vao);
    gl.drawArrays(gl.TRIANGLES, 0, this.meshApron.count);
    gl.disable(gl.POLYGON_OFFSET_FILL);
  }

  _buildTerrain() {
    const gl = this.gl;
    const { R: rows, C: cols, xs, ys, z, dx, dy } = this._surface;
    const verts = new Float32Array(rows * cols * 9);
    const [sx,sy,sz] = this.sun;
    const stride = 1 / Math.max(Math.abs(sx/dx), Math.abs(sy/dy));
    const steps = [1,2,3,4,6,9,13,19,28,42,64,96];
    let vi = 0;
    // Bake sky occlusion and directional horizon once per DEM, not per fragment.
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const i = r * cols + c, h = z[i];
        const edge = !r || !c || r === rows-1 || c === cols-1;
        const l = Math.max(0,c-1), right = Math.min(cols-1,c+1);
        const up = Math.max(0,r-1), down = Math.min(rows-1,r+1);
        const gx = (z[r*cols+right]-z[r*cols+l])/(xs[right]-xs[l]);
        const gy = (z[up*cols+c]-z[down*cols+c])/(ys[up]-ys[down]);
        const inv = 1/Math.sqrt(1+gx*gx+gy*gy);
        let occ = 0, horizon = -1;
        if (!edge) {
          for (const step of steps) {
            const d = step*stride;
            const x = Math.round(c+sx*d/dx), y = Math.round(r-sy*d/dy);
            if (x < 1 || x >= cols-1 || y < 1 || y >= rows-1) break;
            horizon = Math.max(horizon,(z[y*cols+x]-h)/d-sz);
          }
          for (const j of [1,4,12]) {
            const ew = z[r*cols+Math.max(1,c-j)] + z[r*cols+Math.min(cols-2,c+j)] - 2*h;
            const ns = z[Math.max(1,r-j)*cols+c] + z[Math.min(rows-2,r+j)*cols+c] - 2*h;
            occ += clamp((ew/dx+ns/dy)/j,0,1);
          }
        }
        verts[vi++] = xs[c]; verts[vi++] = ys[r]; verts[vi++] = h;
        verts[vi++] = -gx*inv; verts[vi++] = -gy*inv; verts[vi++] = inv;
        verts[vi++] = 1-.17*occ;
        verts[vi++] = .095 + .905*clamp(.5-horizon*5,0,1);
        verts[vi++] = edge ? 1 : 0;
      }
    }
    const idx = new Uint32Array((rows - 1) * (cols - 1) * 6);
    let ii = 0;
    for (let r = 0; r < rows - 1; r++) for (let c = 0; c < cols - 1; c++) {
      const a = r * cols + c;
      idx[ii++] = a; idx[ii++] = a + cols; idx[ii++] = a + 1;
      idx[ii++] = a + 1; idx[ii++] = a + cols; idx[ii++] = a + cols + 1;
    }

    freeMesh(gl,this._terr);
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
    for (const [loc, size, off] of [[0, 3, 0], [1, 3, 12], [2, 3, 24]]) {
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 36, off);
    }
    const ibo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    this._terr = { vao, vbo, ibo, count: idx.length, origin: [...this.origin] };
  }

  _drawTerrain(gl, mu) {
    if (!this._surface) return;
    if (!this._terr || this._terr.origin[0] !== this.origin[0] || this._terr.origin[1] !== this.origin[1]) this._buildTerrain();
    gl.enable(gl.POLYGON_OFFSET_FILL);
    gl.polygonOffset(1, 1);
    this._setMesh(gl, mu, Viewer3D.IDENT, { ambient: 0.32, spec: 0.06, material: 2 });
    gl.bindVertexArray(this._terr.vao);
    gl.drawElements(gl.TRIANGLES, this._terr.count, gl.UNSIGNED_INT, 0);
    gl.disable(gl.POLYGON_OFFSET_FILL);
  }

  _drawVehicle(gl, mu) {
    const frame = this.frame;
    if (!frame || !this._vis.ready) return;
    // In Seeker cam, hide the fuselage itself so we don't clip the nose radome
    const hideSelf = this.cameraMode === "seeker";
    const { pos, f, r, u } = this._vis;
    const k = this.modelScale;
    const stage = frame.stage;
    const draw = (mesh) => { gl.bindVertexArray(mesh.vao); gl.drawArrays(gl.TRIANGLES, 0, mesh.count); };
    const destroyed = this.boom && this._impactAge() > 0.1 && stage === "IMPACT";

    const matOff = this.stealthLivery ? 10 : 0;
    if (!destroyed && !hideSelf) {
      const M = m4basis(pos, f, r, u, k);
      this._setMesh(gl, mu, M, { spec: 0.62, material: 3 + matOff });
      draw(this.meshAirframe);

      // Authentic Block IV/V 3-fin inverted-Y empennage (90° dorsal, -30° & -150° ventral)
      const roll = Math.sin((frame.att.roll || 0)*DEG);
      const hinge = add(pos, scale(f, FIN_HINGE_X * k));
      for (const deg of [90, -30, -150]) {
        const a = deg * DEG, c = Math.cos(a), s = Math.sin(a);
        const span = add(scale(r, c), scale(u, s));
        const normal = sub(scale(u, c), scale(r, s));
        const deflection = clamp(0.18 * roll + 0.30 * f[2] * c, -0.26, 0.26);
        const x = Math.cos(deflection), y = Math.sin(deflection);
        const fin = m4basis(hinge, add(scale(f, x), scale(normal, y)), span, sub(scale(normal, x), scale(f, y)), k);
        this._setMesh(gl, mu, fin, { spec: 0.62, material: 1 + matOff });
        draw(this.meshFin);
      }

      let deploy = stage === "BOOST" || stage === "PRE_LAUNCHED" ? 0 : 1;
      if (this.detach) deploy = clamp((this._vis.t - this.detach.t - 0.3) / 1.5, 0, 1);
      const ease = deploy * deploy * (3 - 2 * deploy);
      const ang = (1 - ease) * WING_STOWED;
      const pivR = WING_PIVOT, pivL = [WING_PIVOT[0], -WING_PIVOT[1], WING_PIVOT[2]];
      this._setMesh(gl, mu, m4mul(M, m4pivotRotZ(pivR, ang)), { spec: 0.62, material: 1 + matOff });
      draw(this.meshWingR);
      this._setMesh(gl, mu, m4mul(M, m4pivotRotZ(pivL, -ang)), { spec: 0.62, material: 1 + matOff });
      draw(this.meshWingL);

      const boosterAttached = stage === "BOOST" || (this.detach && this._vis.t < this.detach.t);
      if (boosterAttached) {
        this._setMesh(gl, mu, M, { spec: 0.45, material: 5 + matOff });
        draw(this.meshBooster);
      }
    }

    // Separated Mk 135 booster falling on 3D aerodynamic drag + gravity ballistic arc
    this._detachedBooster = null;
    if (this.detach && stage !== "BOOST") {
      const bdt = this._vis.t - this.detach.t;
      if (bdt >= 0) {
        const bs = this._simulateBooster(this.detach, bdt);
        if (bs) {
          this._detachedBooster = { bdt, bs };
          const recenter = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -BOOST_CENTER, 0, 0, 1]);
          const M = m4mul(m4basis(bs.pos, bs.f, bs.r, bs.u, k), recenter);
          if (bs.alpha < 0.995) {
            gl.enable(gl.BLEND);
            gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
          }
          this._setMesh(gl, mu, M, { alpha: bs.alpha, spec: 0.45, material: 5 });
          draw(this.meshBooster);
          if (bs.alpha < 0.995) gl.disable(gl.BLEND);
        }
      }
    }

    // Solid-rocket booster exhaust flame during BOOST only
    // (post-separation CRUISE/TERMINAL is subsonic turbofan-powered -> no visible flame)
    if (!destroyed && !hideSelf && stage === "BOOST") {
      const now = this._effectTime();
      const flick = 0.86 + 0.18 * Math.sin(now * 47) + 0.10 * Math.sin(now * 89 + 1.7) + 0.06 * Math.sin(now * 211);
      const fpos = add(pos, scale(f, NOZZLE_X * k));
      let avail = Infinity;
      const gzN = this._groundZAt(fpos[0], fpos[1]);
      if (gzN != null && f[2] > 0.02) avail = Math.max(0, fpos[2] - gzN) / f[2];
      const outerS = clamp(avail / (3.0 * k), 0.15, 1), innerS = clamp(avail / (1.8 * k), 0.15, 1);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
      gl.depthMask(false);
      this._setMesh(gl, mu, m4basis(fpos, scale(f, 3.0 * flick * outerS), scale(r, 0.36), scale(u, 0.36), k), { emissive: 1, alpha: 0.42 });
      draw(this.meshFlameOuter);
      this._setMesh(gl, mu, m4basis(fpos, scale(f, 1.75 * flick * innerS), scale(r, 0.22), scale(u, 0.22), k), { emissive: 1, alpha: 0.88 });
      draw(this.meshFlameInner);
      // Pulsing compression cells inside the longer amber envelope.
      for (let i = 0; i < 4; i++) {
        const width = .138 - .02*i;
        const offset = (.22 + i*.56)*outerS*flick*k;
        const p = add(fpos,scale(f,-offset));
        const m = m4basis(p,f,r,u,.48*outerS*flick*k,width*k,width*k);
        this._setMesh(gl,mu,m,{ emissive:1, alpha:.8-.12*i });
        draw(this.meshFlameInner);
      }

      gl.depthMask(true);
      gl.disable(gl.BLEND);
    }
  }

  // --- 3D Depth-Buffered Ribbons: planned route, flown trail, contrails, AGL line ---
  _drawRibbons(gl) {
    const verts = [];
    const view = this._view;
    const eye = view.eye;
    const pushVert = (p, col) => verts.push(p[0], p[1], p[2], col[0], col[1], col[2], col[3]);

    // Build a camera-facing 3D ribbon strip from a list of { p, col, w } nodes
    const addRibbon = (pts, widthFor, colorFor, dashed = false) => {
      if (!pts || pts.length < 2) return;
      for (let i = 0; i < pts.length - 1; i++) {
        if (dashed && (i % 3 === 2)) continue;
        const p0 = pts[i], p1 = pts[i + 1];
        const seg = sub(p1, p0);
        const toCam = sub(eye, p0);
        const side = norm(cross(seg, toCam));
        const w0 = widthFor(i), w1 = widthFor(i + 1);
        const c0 = colorFor(i), c1 = colorFor(i + 1);
        const s0 = scale(side, w0), s1 = scale(side, w1);
        const a = add(p0, s0), b = sub(p0, s0);
        const c = add(p1, s1), d = sub(p1, s1);
        pushVert(a, c0); pushVert(b, c0); pushVert(c, c1);
        pushVert(b, c0); pushVert(d, c1); pushVert(c, c1);
      }
    };

    const distScale = this.cameraMode === "seeker" ? 1 : clamp(this._sm.dist * 0.0055, 2.5, 420);

    // 1. Planned route corridor (solid cobalt ribbon in 3D space)
    if (this.showPlanned && this.plan && this.plan.length > 1) {
      const colP = hexToRgb01(cssVar("--c-planned"), [0.28, 0.48, 0.85]);
      // Decimate very dense trajectories slightly for ultra-fast GPU upload
      const stride = Math.max(1, Math.floor(this.plan.length / 450));
      const pts = [];
      for (let i = 0; i < this.plan.length; i += stride) pts.push(this.plan[i]);
      if (pts[pts.length - 1] !== this.plan[this.plan.length - 1]) pts.push(this.plan[this.plan.length - 1]);
      addRibbon(pts, () => distScale * 0.85, () => [colP[0], colP[1], colP[2], 0.82], false);
    }

    // 2. Flown flight path (smooth 60 FPS tip, constant arc-length fade, no 10 Hz overshoot)
    if (this.showFlown && this.cameraMode !== "seeker" && this.path.length > 0) {
      const colBoost = hexToRgb01(cssVar("--c-boost"), [0.60, 0.45, 0.82]);
      const colCruise = hexToRgb01(cssVar("--c-actual"), [0.12, 0.72, 0.62]);
      const colTerm = hexToRgb01(cssVar("--c-terminal"), [0.90, 0.35, 0.32]);
      const colOf = (st) => st === "BOOST" ? colBoost : (st === "TERMINAL" || st === "IMPACT") ? colTerm : colCruise;

      const interpLive = this._vis.ready && !!this._prevFrame && this.path.length >= 2;
      const endIdx = interpLive ? this.path.length - 2 : this.path.length - 1;
      const stride = Math.max(1, Math.ceil((endIdx + 1) / 600));
      const close = this._sm.dist < 950;
      const opacity = close ? 0.44 : 0.92;
      const pts = [], cols = [];
      for (let i = 0; i <= endIdx; i++) {
        if (i % stride === 0 || i + 24 >= endIdx || i === endIdx) {
          pts.push(this.path[i].p);
          const rgb = colOf(this.path[i].stage);
          cols.push([rgb[0], rgb[1], rgb[2], opacity]);
        }
      }
      if (this._vis.ready) {
        const tip = this._vis.pos;
        const last = pts[pts.length - 1];
        if (!last || len(sub(tip, last)) > 1e-2) {
          pts.push(tip);
          const rgb = colOf(this.frame?.stage);
          cols.push([rgb[0], rgb[1], rgb[2], opacity]);
        }
      }
      if (pts.length >= 2) {
        if (close) {
          const fadeLen = clamp(this.modelScale * 2.2, 16, 56);
          const last = pts.length - 1;
          const tipRgb = cols[last];
          cols[last][3] = 0;
          let acc = 0;
          for (let i = last; i >= 1; i--) {
            const segLen = len(sub(pts[i], pts[i - 1]));
            if (segLen < 1e-4) { cols[i - 1][3] = 0; continue; }
            if (acc + segLen <= fadeLen) {
              acc += segLen;
              const t = clamp(acc / fadeLen, 0, 1);
              cols[i - 1][3] *= t * t * (3 - 2 * t);
            } else {
              const frac = clamp((fadeLen - acc) / segLen, 0, 1);
              const splitPt = lerp3(pts[i], pts[i - 1], frac);
              const cA = i === last ? tipRgb : cols[i];
              const cB = cols[i - 1];
              const splitCol = [
                cA[0] + (cB[0] - cA[0]) * frac,
                cA[1] + (cB[1] - cA[1]) * frac,
                cA[2] + (cB[2] - cA[2]) * frac,
                cB[3],
              ];
              pts.splice(i, 0, splitPt);
              cols.splice(i, 0, splitCol);
              break;
            }
          }
        }
        addRibbon(pts, () => distScale * (close ? 0.38 : 1.15), (i) => cols[Math.min(i, cols.length - 1)], false);
      }
    }

    // Anchor the newest segment to the interpolated model, even at low frame rates.
    const drawContrail = (trail,tip) => {
      if (trail.length < 2 || this.boom || !this._vis.ready) return;
      const { pos,f,r,u,t } = this._vis, k = this.modelScale;
      const stream = trail.filter(e => e.t < t && t-e.t < 4);
      if (!stream.length) return;
      const pts = stream.map(e => e.p);
      pts.push(add(pos, add(scale(f,tip[0]*k),add(scale(r,tip[1]*k),scale(u,tip[2]*k)))));
      const n = pts.length-1;
      const opacity = i => {
        const e = stream[Math.min(i,n-1)];
        return .42 * e.a * Math.pow(1-(t-e.t)/4,2);
      };
      addRibbon(pts,i => k*(.024+.12*(1-i/n)),i => [.89,.94,1,opacity(i)]);
    };
    if (this.cameraMode !== "seeker") {
      drawContrail(this.contrailL,WINGTIP_L);
      drawContrail(this.contrailR,WINGTIP_R);
    }

    // 4. Vertical AGL laser drop beam from missile straight down to ground
    if (this.frame && this._vis.ready && this.cameraMode !== "seeker") {
      const destroyed = this.boom && this._impactAge() > 0.1 && this.frame.stage === "IMPACT";
      if (!destroyed) {
        const gz = this._groundZAt(this._vis.pos[0], this._vis.pos[1]);
        const groundZ = Math.max(gz ?? -Infinity, this.frame.true.ground_alt != null ? this.frame.true.ground_alt * this.vExag : -Infinity);
        if (Number.isFinite(groundZ) && this._vis.pos[2] > groundZ + 6) {
          const gPt = [this._vis.pos[0], this._vis.pos[1], groundZ + 2];
          addRibbon([this._vis.pos, gPt], () => Math.max(1.2, distScale * 0.32), (i) => i === 0 ? [0.45, 0.85, 1.0, 0.45] : [0.45, 0.85, 1.0, 0.18], false);
        }
      }
    }

    if (!verts.length) return;
    gl.useProgram(this.progRibbon);
    gl.uniformMatrix4fv(this.uni.ribbon.uVP, false, this._vp);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthMask(false);
    gl.bindVertexArray(this.ribbonVAO);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.ribbonVBO);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.DYNAMIC_DRAW);
    gl.drawArrays(gl.TRIANGLES, 0, verts.length / 7);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
  }

  // --- Volumetric sprites: beacons, ground shadow, AGL ring, smoke, explosion ---
  _drawSprites(gl) {
    const view = this._view, frame = this.frame;
    const beamQ = [];
    const addQ = [];
    const nrmQ = [], smokeQ = [];
    const ringQ = [];
    const k = this.modelScale;
    const now = this._effectTime();
    const camR = view.right, camU = view.up;

    const quad = (list, c, ex, ey, rgba) => {
      const p00 = add(add(c, scale(ex, -1)), scale(ey, -1)), p10 = add(add(c, ex), scale(ey, -1));
      const p11 = add(add(c, ex), ey), p01 = add(add(c, scale(ex, -1)), ey);
      const push = (p, uu, vv) => list.push(p[0], p[1], p[2], uu, vv, rgba[0], rgba[1], rgba[2], rgba[3]);
      push(p00, 0, 1); push(p10, 1, 1); push(p11, 1, 0);
      push(p00, 0, 1); push(p11, 1, 0); push(p01, 0, 0);
    };
    const puff = (list, c, rad, rgba) => quad(list, c, scale(camR, rad), scale(camU, rad), rgba);

    // Tactical beacon columns at Start / Target / Pull-up
    const beam = (base, rgb) => {
      if (!base) return;
      const gz = this._groundZAt(base[0], base[1]);
      const anchored = [base[0], base[1], Math.max(base[2], gz ?? base[2])];
      const hgt = clamp(this._sm.dist * 0.42, 420, 15000);
      const wid = clamp(this._sm.dist * 0.011, 12, 280);
      for (const ex of [[wid, 0, 0], [0, wid, 0]]) {
        quad(beamQ, add(anchored, [0, 0, hgt / 2]), ex, [0, 0, hgt / 2], [rgb[0], rgb[1], rgb[2], 0.14]);
      }
      // Subtle pulsing beacon ring on ground
      const rPulse = wid * (2.6 + 0.5 * Math.sin(now * 3.0));
      quad(ringQ, add(anchored, [0, 0, 5]), [rPulse, 0, 0], [0, rPulse, 0], [rgb[0], rgb[1], rgb[2], 0.55]);
    };
    if (this.cameraMode !== "seeker") beam(this.start, [0.22, 0.90, 0.45]);
    if (this.cameraMode !== "seeker") beam(this.target, [1.0, 0.30, 0.24]);
    if (this.cameraMode !== "seeker") beam(this.pullup, [1.0, 0.62, 0.25]);

    if (frame && this._vis.ready) {
      const t = frame.true;
      const { pos, f } = this._vis;
      const destroyed = this.boom && this._impactAge() > 0.1 && frame.stage === "IMPACT";

      // Soft ground shadow + crisp AGL ground laser ring under the missile
      const gzMesh = this._groundZAt(pos[0], pos[1]);
      const groundZ = Math.max(gzMesh ?? -Infinity, t.ground_alt != null ? t.ground_alt * this.vExag : -Infinity);
      if (!destroyed && Number.isFinite(groundZ)) {
        const aglW = Math.max(0, (pos[2] - groundZ) / this.vExag);
        const rad = k * 1.45 * (1 + aglW / 3500);
        const a = clamp(0.45 - aglW / 5500, 0.06, 0.45);
        quad(nrmQ, [pos[0], pos[1], groundZ + Math.max(2, k * 0.08)], [rad, 0, 0], [0, rad * 0.62, 0], [0, 0, 0, a]);

        // Pulsing tactical AGL footprint ring on ground directly beneath the missile
        const ringR = k * (1.2 + 0.18 * Math.sin(now * 4.5));
        const ringCol = frame.stage === "TERMINAL" ? [1.0, 0.36, 0.32, 0.55] : [0.35, 0.85, 1.0, 0.42];
        quad(ringQ, [pos[0], pos[1], groundZ + Math.max(3, k * 0.1)], [ringR, 0, 0], [0, ringR, 0], ringCol);
      }

      // Booster nozzle flare during BOOST only (turbofan cruise has no flame)
      if (!destroyed && this.cameraMode !== "seeker" && frame.stage === "BOOST") {
        const flick = 0.82 + 0.18 * Math.sin(now * 61 + 2.2);
        const fpos = add(pos, scale(f, NOZZLE_X * k));
        puff(addQ, fpos, k * 1.35 * flick, [1.0, 0.58, 0.22, 0.65]);
        puff(addQ, fpos, k * 0.55, [1.0, 0.95, 0.78, 0.90]);
      }

      if (!destroyed && this.cameraMode !== "seeker" && (frame.stage === "CRUISE" || frame.stage === "TERMINAL")) {
        const core = add(pos,scale(f,(TAIL-.014)*k));
        const glow = .72+.08*Math.cos(now*42);
        puff(addQ,core,.18*k,[3.8,1.35,.38,glow]);
        puff(addQ,core,.49*k,[.94,.34,.14,.22]);
      }

      // Volumetric booster smoke plume
      const T = this.boom ? this.boom.t + this._impactAge() : this._vis.t;
      let alive = 0;
      for (const s of this.smoke) {
        const age = T - s.t0;
        if (age < 0 || age > SMOKE_LIFE) continue;
        if (++alive > 1400) break;
        const g = age / SMOKE_LIFE;
        const rad = s.size0 * (1.32 + Math.sqrt(g)*5.8);
        const depth = dot(sub(s.p,view.eye),view.forward);
        if (depth < rad*.4) continue;
        const rise = 6 * age * this.vExag * (0.4 + s.seed * 0.5);
        const drift = 3 * age;
        const a = .5 * (1-g)*(1-g)*clamp(depth/(rad*2.4),0,1);
        const grey = 0.68 + 0.2 * s.seed;
        const curl = Math.sin(3.6*age+s.seed*5)*rad*.27;
        puff(smokeQ,[s.p[0]+drift+curl,s.p[1]-curl,s.p[2]+rise],rad,[grey*.81,grey*.86,grey*.91,a]);
      }
      if (frame.stage === "BOOST") {
        for (const s of this.smoke.slice(-26)) {
          const age = T - s.t0;
          if (age < 0 || age > 0.75) continue;
          puff(addQ, s.p, s.size0 * 1.5, [1.0, 0.56, 0.20, 0.30 * (1 - age / 0.75)]);
        }
      }

      if (this._detachedBooster) {
        const { bdt, bs } = this._detachedBooster;
        if (!bs.impacted && bdt < 1.5) {
          const fade = clamp(1 - bdt / 1.5, 0, 1);
          const nozOff = (NOZZLE_X - BOOST_CENTER) * k;
          for (let j = 0; j < 3; j++) {
            const p = add(bs.pos, scale(bs.f, nozOff - (j + 0.4) * 0.42 * k));
            puff(smokeQ, p, k * (0.28 + 0.16 * j), [0.64, 0.67, 0.70, 0.24 * fade * (1 - 0.22 * j)]);
          }
        } else if (bs.impacted && bs.impactAge < 2.2) {
          const g = bs.impactAge / 2.2;
          for (let j = 0; j < 6; j++) {
            const a = (j / 6) * 2 * Math.PI;
            const spread = k * (0.35 + 1.8 * Math.sqrt(g));
            const dp = [bs.pos[0] + Math.cos(a) * spread, bs.pos[1] + Math.sin(a) * spread, bs.pos[2] + k * (0.15 + 0.85 * g)];
            puff(smokeQ, dp, k * (0.55 + 1.45 * g), [0.44, 0.37, 0.28, 0.42 * (1 - g) * (1 - g)]);
          }
        }
      }

      // Cinematic Impact Detonation: white flash + ground shockwave ring + fireball + smoke column
      if (this.boom) {
        const dt = this._impactAge();
        const gzE = this._groundZAt(this.boom.pos[0], this.boom.pos[1]);
        const bpos = [this.boom.pos[0], this.boom.pos[1], Math.max(this.boom.pos[2], gzE ?? -Infinity)];
        if (dt >= 0 && dt < 4.5) {
          const b = this.boom;
          // Blinding core flash
          if (dt < 0.5) {
            puff(addQ, add(bpos, [0, 0, k * 0.8]), k * (2.5 + 16 * dt), [10.0, 7.4, 4.78, 0.95 * (1 - dt / 0.5)]);
          }
          // Expanding blast shockwave ring along terrain
          if (dt < 1.35) {
            const sg = dt / 1.35;
            const sRad = k * (1.5 + 18 * Math.pow(sg, 0.68));
            quad(ringQ, add(bpos, [0, 0, Math.max(4, k * 0.15)]), [sRad, 0, 0], [0, sRad, 0], [1.0, 0.78, 0.45, 0.82 * (1 - sg)]);
            // Follow the slopes with the dust front instead of burying it in a hill.
            for (let j = 0; j < 32; j++) {
              const a = j*Math.PI/16;
              const x = bpos[0]+sRad*Math.cos(a), y = bpos[1]+sRad*Math.sin(a);
              const h = this._groundZAt(x,y);
              puff(smokeQ,[x,y,h+k*(.4+sg)],k*(.73+sg*2.1),[.4+.07*Math.sin(j),.29,.17,.67*(1-sg)]);
            }
          }
          for (const p of b.parts) {
            const reach = 1 - Math.exp(-dt * 1.85);
            const c = add(bpos, scale(p.dir, p.spd * k * 2.6 * reach));
            if (p.hot && dt < 1.85) {
              const g = dt / 1.85;
              const spark = add(bpos,scale(p.dir,k*p.spd*8*reach));
              spark[2] += k*(.43+dt*2.2-3.8*dt*dt);
              const tail = sub(scale(p.dir,1.2),[0,0,dt]);
              const side = norm(cross(tail,view.forward));
              quad(addQ,spark,scale(tail,.36*k),scale(side,.038*k),[7,2.1,.28,1-g]);
              c[2] += k*(.33+dt*(.7+p.seed));
              const heat = Math.max(0,1-g*1.14);
              puff(addQ,c,k*p.size*(.58+1.75*g),[4.7,.38+heat*1.5,.085,.64*heat]);
            } else if (!p.hot) {
              const g = clamp((dt - 0.14) / 4.2, 0, 1);
              if (g < 1) {
                const dark = .029 + .075*p.seed;
                puff(smokeQ,add(c,[k*g*g,0,k*dt*(1.18+p.seed)]), k*p.size*(.88+3.6*g),
                  [dark,dark*.89,dark*.83,.86*(1-g*g)]);
              }
            }
          }
          quad(nrmQ, add(bpos, [0, 0, Math.max(2, k * 0.08)]), [k * 3.0, 0, 0], [0, k * 3.0, 0], [0, 0, 0, 0.55 * clamp(dt * 3, 0, 1)]);
        } else if (dt >= 4.5) {
          quad(nrmQ, add(bpos, [0, 0, Math.max(2, k * 0.08)]), [k * 3.0, 0, 0], [0, k * 3.0, 0], [0.05, 0.04, 0.04, 0.5]);
        }
      }
    }

    const drawList = (list, additive, mode) => {
      if (!list.length) return;
      gl.useProgram(this.progSprite);
      gl.uniformMatrix4fv(this.uni.sprite.uVP, false, this._vp);
      gl.uniform1i(this.uni.sprite.uMode, mode);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, additive ? gl.ONE : gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.bindVertexArray(this.spriteVAO);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.spriteVBO);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(list), gl.DYNAMIC_DRAW);
      gl.drawArrays(gl.TRIANGLES, 0, list.length / 9);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    };

    drawList(beamQ, true, 1);
    drawList(nrmQ, false, 0);
    drawList(smokeQ, false, 3);
    drawList(ringQ, true, 2);
    drawList(addQ, true, 0);
  }

  // --- 2D Tactical Overlay: Markers + Onboard Seeker HUD ----------------------
  _projectPt(w) {
    const vp = this._vp;
    const x = w[0], y = w[1], z = w[2];
    const cw = vp[3] * x + vp[7] * y + vp[11] * z + vp[15];
    if (cw <= 0.0001) return null;
    const cx = vp[0] * x + vp[4] * y + vp[8] * z + vp[12];
    const cy = vp[1] * x + vp[5] * y + vp[9] * z + vp[13];
    return [(cx / cw * 0.5 + 0.5) * this._W, (0.5 - cy / cw * 0.5) * this._H];
  }

  _drawOverlay(ctx, W, H) {
    if (this.cameraMode === "seeker" && this._vis.ready) {
      this._drawSeekerHud(ctx,W,H);
      if (!this.grid) this._overlayNotice(ctx,W,H,"No DEM loaded");
      return;
    }
    const close = this._vis.ready && this._sm.dist < 950;
    const mark = (w, color, label) => {
      if (!w) return;
      const gz = this._groundZAt(w[0], w[1]);
      const p = this._projectPt([w[0], w[1], Math.max(w[2], gz ?? w[2]) + 15]);
      if (!p || p[0] < -40 || p[0] > W + 40 || p[1] < -40 || p[1] > H + 40) return;
      if (close) {
        // Use a small open marker in the flight view. Keep map labels in overview.
        ctx.save();
        ctx.strokeStyle = color;
        ctx.shadowColor = "#061424";
        ctx.shadowBlur = 2;
        ctx.lineWidth = 1.8;
        ctx.translate(...p);
        ctx.rotate(Math.PI/4);
        ctx.strokeRect(-5,-5,10,10);
        ctx.restore();
        return;
      }
      ctx.save();
      ctx.fillStyle = color; ctx.strokeStyle = MAP_PAINT.paper; ctx.lineWidth = 2.2;
      ctx.beginPath(); ctx.arc(p[0], p[1], 5.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.restore();
      paintMapLabel(ctx, label, p[0] + 10, p[1] - 28, color);
    };
    mark(this.start, cssVar("--c-start") || "#34d15b", "Launch");
    mark(this.target, cssVar("--c-target") || "#ff5247", "Target");

    if (this.pullup) {
      const gz = this._groundZAt(this.pullup[0], this.pullup[1]);
      const p = this._projectPt([this.pullup[0], this.pullup[1], Math.max(this.pullup[2], gz ?? this.pullup[2]) + 15]);
      if (p && p[0] > -40 && p[0] < W + 40 && p[1] > -40 && p[1] < H + 40) {
        const color = cssVar("--c-terminal") || "#ff5a52";
        ctx.save();
        ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 1.6;
        ctx.setLineDash([3, 3]);
        ctx.beginPath(); ctx.arc(p[0], p[1], 6.5, 0, Math.PI * 2); ctx.stroke();
        ctx.setLineDash([]);
        ctx.beginPath(); ctx.arc(p[0], p[1], 2, 0, Math.PI * 2); ctx.fill();
        if (!close) paintMapLabel(ctx, "Pull-up", p[0] + 10, p[1] + 8, color);
        ctx.restore();
      }
    }

    // Show missile callout badge only when zoomed out or in Overview mode (keeps close Chase clean!)
    if (this.frame && this._vis.ready && this.label && this.cameraMode !== "seeker" && (this._sm.dist > 950 || this.cameraMode === "overview")) {
      const p = this._projectPt(this._vis.pos);
      if (p) {
        const stage = this.frame.stage;
        const color = stage === "TERMINAL" || stage === "IMPACT" ? (cssVar("--c-terminal") || "#ff5a52") : "#49e2b4";
        paintMapLabel(ctx, this.label, p[0] + 16, p[1] - 12, color);
      }
    }

    if (!this.grid) this._overlayNotice(ctx, W, H, "No DEM loaded");
  }

  _drawSeekerHud(ctx, W, H) {
    const frame = this.frame;
    if (!frame || !this._vis.ready) return;
    const { forward, right, up } = this._view;
    const cx = W/2, cy = H/2;
    const unit = clamp(Math.min(W/760,H/480),.65,1.35);
    const compact = W < 450 || H < 300;
    const ink = "#aaffd8", hot = "#ffce74", dark = "rgba(3,24,27,.77)";
    const mono = cssVar("--font-mono") || "monospace";
    const segment = (a,b,x,y) => { ctx.moveTo(a,b); ctx.lineTo(x,y); };
    const label = (str,x,y,size = 11) => {
      ctx.font = "600 " + Math.round(size*unit) + "px " + mono;
      ctx.fillText(str,x,y);
    };
    const box = (x,y,w,h,text) => {
      ctx.save();
      ctx.fillStyle = dark;
      ctx.fillRect(x-w/2,y-h/2,w,h);
      ctx.strokeRect(x-w/2,y-h/2,w,h);
      ctx.fillStyle = ctx.strokeStyle;
      label(text,x,y,14);
      ctx.restore();
    };
    ctx.save();
    ctx.strokeStyle = ctx.fillStyle = ink;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.lineWidth = Math.max(1,1.25*unit);
    ctx.shadowColor = "rgba(0,16,21,.94)";
    ctx.shadowBlur = 2;
    ctx.shadowOffsetY = 1;
    const side = Math.max(42, W*.108);
    const top = Math.min(H*.32, (W < 505 ? 89 : 56) + 18*unit);
    const half = Math.min(W*.31,214*unit);
    const focal = cy / Math.tan(.5*this._sm.fovDeg*DEG);
    const heading = Math.hypot(forward[0],forward[1]) < .001
      ? frame.att.yaw || 0 : Math.atan2(forward[0],forward[1])/DEG;
    const format = n => String((Math.round(n)+720)%360).padStart(3,"0");

    // Vertical components of the actual view basis give the exact screen
    // normal of the horizon, including bank lag and head movement.
    const pitch = Math.asin(clamp(forward[2],-1,1));
    ctx.save();
    ctx.beginPath();
    ctx.rect(side+40*unit,top+30*unit,Math.max(0,W-2*side-80*unit),Math.max(0,H-top-94*unit));
    ctx.clip();
    ctx.translate(cx,cy);
    ctx.rotate(Math.atan2(right[2],up[2]));
    for (let deg = -90; deg <= 90; deg += 5) {
      const diff = pitch-deg*DEG;
      if (Math.abs(diff) >= Math.PI/2) continue;
      const y = focal*Math.tan(diff);
      if (Math.abs(y) > H*.48) continue;
      const major = deg%10 === 0;
      const span = Math.min(W*.21,(deg === 0 ? 138 : major ? 79 : 54)*unit);
      const gap = 25*unit;
      ctx.globalAlpha = deg === 0 ? 1 : major ? .88 : .6;
      ctx.setLineDash(deg < 0 ? [5*unit,4*unit] : []);
      ctx.beginPath();
      for (const s of [-1,1]) {
        segment(s*gap,y,s*span,y);
        if (deg) ctx.lineTo(s*span,y+Math.sign(deg)*4*unit);
        if (major && !compact) label(String(deg),s*(span+16*unit),y);
      }
      ctx.stroke();
    }
    ctx.restore();

    ctx.beginPath();
    ctx.arc(cx,cy,4*unit,0,2*Math.PI);
    for (const s of [-1,1]) segment(cx+s*7*unit,cy,cx+s*20*unit,cy);
    segment(cx,cy-7*unit,cx,cy-13*unit);
    ctx.stroke();

    // Compass scale, with an amber bearing cue pinned to the nearest edge.
    const xScale = half/35;
    ctx.beginPath();
    segment(cx-half,top,cx+half,top);
    for (let tick = Math.ceil((heading-35)/5)*5; tick <= heading+35; tick += 5) {
      const x = cx+(tick-heading)*xScale;
      segment(x,top,x,top+(tick%10 ? 4 : 8)*unit);
      if (!(tick%10)) label(format(tick),x,top+16*unit,10);
    }
    ctx.stroke();
    box(cx,top-11*unit,49*unit,21*unit,format(heading));
    let warningY = H*.78;
    if (this.target) {
      const p = this._world(frame.true.lat,frame.true.lon,frame.true.alt);
      const delta = sub(this.target,p);
      const bearing = wrapAng(Math.atan2(delta[0],delta[1])-heading*DEG);
      const x = cx+clamp(bearing/DEG,-35,35)*xScale;
      ctx.save();
      ctx.fillStyle = ctx.strokeStyle = hot;
      ctx.beginPath();
      ctx.moveTo(x,top+1);
      ctx.lineTo(x-5*unit,top+10*unit);
      ctx.lineTo(x+5*unit,top+10*unit);
      ctx.fill();
      const ground = this._groundZAt(...this.target);
      const point = this._projectPt([this.target[0],this.target[1],Math.max(ground,this.target[2])+2]);
      const range = Math.hypot(delta[0],delta[1],delta[2]/this.vExag);
      const text = range >= 1000 ? (range/1000).toFixed(2)+" KM" : Math.round(range)+" M";
      if (point && point[0] > 26*unit && point[0] < W-26*unit && point[1] > top+25*unit && point[1] < H-24*unit) {
        if (Math.abs(point[0]-cx) < 108*unit && Math.abs(point[1]-warningY) < 55*unit) {
          warningY = Math.max(top+44*unit, H*.34);
        }
        ctx.translate(...point);
        ctx.scale(unit,unit);
        ctx.lineWidth = 1.7;
        ctx.beginPath();
        ctx.moveTo(0,-13); ctx.lineTo(13,0); ctx.lineTo(0,13); ctx.lineTo(-13,0); ctx.closePath();
        for (const a of [-1,1]) for (const b of [-1,1]) {
          segment(11*a,18*b,18*a,18*b); ctx.lineTo(18*a,11*b);
        }
        ctx.stroke();
        ctx.font = "bold 12px "+mono;
        ctx.fillText(text,0,point[1] > H-48*unit ? -30 : 30);
      } else label("TGT  "+text,cx,H-22*unit,12);
      ctx.restore();
    }

    const tape = (x,sign,value,step,title,subtext) => {
      const extent = Math.min(90*unit,H*.17);
      const line = x+sign*35*unit;
      ctx.beginPath();
      segment(line,cy-extent,line,cy+extent);
      for (let tick = Math.ceil(value/step-4); tick <= value/step+4; tick++) {
        const y = cy+(value/step-tick)*extent/4;
        if (tick < 0 && sign > 0 || Math.abs(y-cy)<14*unit) continue;
        segment(line,y,line-sign*(tick%2 ? 5 : 10)*unit,y);
        if (!(tick%2)) label(String(tick*step),x-sign*3*unit,y);
      }
      ctx.stroke();
      box(x,cy,67*unit,24*unit,String(Math.round(value)));
      label(title,x,cy-extent-15*unit,11);
      label(subtext,x,cy+extent+15*unit,12);
    };
    const speed = readSpeed(frame), agl = readAGL(frame);
    const estimated = frame.vel?.airspeed == null && frame.vel?.tas == null;
    const liveMach = frame.prop?.mach ?? frame.vel?.mach;
    const mach = liveMach ?? speed / 340.3;
    tape(side, 1, speed * 1.94384, 10, estimated ? "EST KT" : "TAS KT", (liveMach == null ? "M~" : "M ") + mach.toFixed(2));
    tape(W-side,-1,frame.true.alt,frame.true.alt < 2000 ? 25 : 100,"ALT M",agl == null ? "AGL —" : "AGL "+Math.round(agl));

    if (agl != null && agl < 75 && !this.boom && frame.stage !== "PRE_LAUNCHED") {
      ctx.strokeStyle = "#ff9e76";
      ctx.globalAlpha = this._motionQuery.matches ? 1 : .78+.22*Math.sin(this._effectTime()*9);
      box(cx,warningY,131*unit,25*unit,"TERRAIN");
    }
    ctx.restore();
  }

  _overlayNotice(ctx, W, H, text) {
    ctx.save();
    ctx.font = "12px " + (cssVar("--font-mono") || "monospace");
    const width = ctx.measureText(text).width + 28;
    ctx.fillStyle = "rgba(13, 19, 30, 0.85)";
    ctx.beginPath(); ctx.roundRect((W - width) / 2, H / 2 - 18, width, 32, 6); ctx.fill();
    ctx.fillStyle = "#e1e7f0";
    ctx.textAlign = "center"; ctx.fillText(text, W / 2, H / 2 + 3);
    ctx.restore();
  }
}
