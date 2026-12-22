// Game-grade 3D Flight Viewer — self-contained WebGL2 renderer.
//
// Features:
//  - Missile-locked dynamic cameras: Chase (Ace Combat/DCS follow cam behind the
//    missile heading with speed-based FOV & shake), Orbit (world-azimuth orbit
//    locked to the drawn missile object), Seeker (onboard nose cam with fighter
//    HUD reticle), and Overview (strategic whole-mission framing).
//  - Bulletproof spring-arm multi-sample terrain collision: ray-marches the exact
//    rendered terrain mesh triangles from missile to eye so the camera NEVER clips
//    under mountains or stares into void, plus a seamless horizon ground apron.
//  - Smooth 60-120 FPS interpolation of missile position & attitude between
//    incoming 10 Hz live telemetry frames (snaps cleanly when scrubbing replays).
//  - Game-like effects: detailed Tomahawk Block V + swinging wings + Mk-111 booster
//    separation physics, flickering dual-cone Mach plume, glowing turbofan exhaust
//    core, dynamic point-light bounce on terrain below, 3D depth-buffered wingtip
//    contrails & stage-colored flight ribbons, AGL laser ring, and multi-stage
//    shockwave/fireball impact detonation.

import { cssVar, clamp } from "./util.js";
import { MESH_VS, MESH_FS, SKY_VS, SKY_FS, RIBBON_VS, RIBBON_FS, SPRITE_VS, SPRITE_FS } from "./scene_shaders.js";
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
  gl.attachShader(p, mk(gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(p, mk(gl.FRAGMENT_SHADER, fsSrc));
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
  revolve(profile, seg, defCol) {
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
        const p00 = [x0, r0 * ca0, r0 * sa0], p01 = [x0, r0 * ca1, r0 * sa1];
        const p10 = [x1, r1 * ca0, r1 * sa0], p11 = [x1, r1 * ca1, r1 * sa1];
        const n00 = norm([-m0, ca0, sa0]), n01 = norm([-m0, ca1, sa1]);
        const n10 = norm([-m1, ca0, sa0]), n11 = norm([-m1, ca1, sa1]);
        this.vert(p00, n00, c0); this.vert(p10, n10, c1); this.vert(p11, n11, c1);
        this.vert(p00, n00, c0); this.vert(p11, n11, c1); this.vert(p01, n01, c0);
      }
    }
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

// --- Tomahawk Block V (body frame, metres: x=nose fwd, y=right, z=up) ---------
const R = 0.26;
const NOSE = 2.95, TAIL = -2.66;
const BOOST_TAIL = -3.78, NOZZLE_X = -4.02;
const BOOST_CENTER = (TAIL + NOZZLE_X) / 2;
const DRAG_TAU = 2.2;
const BODY_COL = [0.68, 0.72, 0.75];
const TRIM_COL = [0.52, 0.56, 0.60];
const DARK_COL = [0.15, 0.18, 0.21];
const BAND_COL = [0.82, 0.62, 0.22];

function buildAirframe() {
  const mb = new MeshBuilder();
  const radome = [0.22, 0.27, 0.30];
  mb.revolve([
    [NOSE, 0.004, [0.12, 0.15, 0.18]], [NOSE - 0.06, 0.09, radome], [NOSE - 0.18, 0.16, radome],
    [NOSE - 0.42, 0.218, radome], [NOSE - 0.76, 0.248, BODY_COL], [NOSE - 0.86, 0.252, BAND_COL],
    [NOSE - 0.94, 0.254, BODY_COL], [NOSE - 1.38, R, BODY_COL], [TAIL + 0.36, R, BODY_COL],
    [TAIL + 0.08, 0.23, TRIM_COL], [TAIL, 0.215, DARK_COL], [TAIL, 0.135, DARK_COL],
    [TAIL + 0.08, 0.135, DARK_COL], [TAIL + 0.08, 0.001, DARK_COL],
  ], 48);
  // x-cruciform tail fins
  for (const ang of [45, 135, 225, 315]) {
    const c = Math.cos(ang * DEG), s = Math.sin(ang * DEG);
    const at = (x, sp) => [x, c * (R * 0.55 + sp), s * (R * 0.55 + sp)];
    mb.plate([at(-1.98, 0), at(-2.42, 0.58), at(-2.63, 0.58), at(-2.63, 0)], [0, -s, c], 0.036, TRIM_COL);
  }
  // ventral turbofan inlet scoop + dorsal avionics spine fairing
  mb.plate([[-1.26, 0, -R + 0.02], [-1.58, 0, -0.47], [-2.16, 0, -0.47], [-2.26, 0, -R + 0.02]], [0, 1, 0], 0.24, DARK_COL);
  mb.plate([[1.20, 0, R - 0.03], [0.90, 0, R + 0.065], [-1.75, 0, R + 0.065], [-2.05, 0, R - 0.03]], [0, 1, 0], 0.12, TRIM_COL);
  return mb;
}
function buildWing(side) {
  const mb = new MeshBuilder();
  const wz = -0.02, half = 1.40;
  mb.plate([
    [0.58, side * 0.10, wz], [0.28, side * half, wz],
    [-0.16, side * half, wz], [-0.12, side * 0.10, wz],
  ], [0, 0, 1], 0.036, BODY_COL);
  return mb;
}
function buildBooster() {
  const mb = new MeshBuilder();
  const col = [0.36, 0.38, 0.42];
  mb.revolve([
    [TAIL, 0.23, col], [TAIL - 0.08, R + 0.01, col], [TAIL - 0.22, R + 0.01, BAND_COL],
    [TAIL - 0.29, R + 0.01, col], [BOOST_TAIL + 0.18, R + 0.01, col],
    [BOOST_TAIL, 0.21, DARK_COL], [NOZZLE_X, 0.165, DARK_COL],
  ], 32);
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
  mb.quad([-S, -S, 0], [S, -S, 0], [S, S, 0], [-S, S, 0], [0.24, 0.29, 0.25], [0, 0, 1]);
  return mb;
}

const WING_PIVOT = [0.58, 0.10, -0.02];
const WING_STOWED = 82 * DEG;
const WINGTIP_L = [-0.02, -1.38, -0.02];
const WINGTIP_R = [-0.02, 1.38, -0.02];

// =================================================================================
// Viewer3D
// =================================================================================
export class Viewer3D {
  constructor(canvas) {
    this.canvas = canvas;
    this.grid = null;
    this.origin = null;
    this.mPerLat = 111320;
    this.mPerLon = 111320;
    this.plan = null;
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

    // Realistic terrain vertical scale + crisp balanced missile scale
    this.vExag = 1.65;
    this.modelScale = 22;

    // Camera targets & smoothed state
    this.cam = {
      userAz: -0.34,     // relative tail-quarter angle in chase mode (0 = dead astern)
      worldAz: -0.7,     // compass azimuth in orbit / overview mode
      el: 0.23,          // elevation above horizon (rad)
      dist: 340,         // boom length from missile object
      target: [0, 0, 200],
    };
    this._sm = {
      az: -0.7,
      el: 0.23,
      dist: 340,
      chaseYaw: 0,       // smoothed world-tail azimuth behind missile heading
      target: [0, 0, 200],
      eyeLift: 0,        // smoothed spring-arm vertical lift over mountain ridges
      fovDeg: 50,
    };

    // Smooth visual missile interpolation state (constant-velocity between 10 Hz frames)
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
    this._planRibbon = null;
    this._elevRange = [0, 2000];

    this._initGL();
    this._initOverlay();
    this._wire();
    this._loop();
    this._ro = new ResizeObserver(() => { this._dirty = true; });
    this._ro.observe(this.canvas);
  }

  _initGL() {
    const gl = this.canvas.getContext("webgl2", { antialias: true, alpha: false, powerPreference: "high-performance" });
    this.gl = gl;
    if (!gl) return;
    this.progMesh = compile(gl, MESH_VS, MESH_FS);
    this.progSky = compile(gl, SKY_VS, SKY_FS);
    this.progRibbon = compile(gl, RIBBON_VS, RIBBON_FS);
    this.progSprite = compile(gl, SPRITE_VS, SPRITE_FS);

    this.uni = {
      mesh: Object.fromEntries([
        "uVP", "uModel", "uSun", "uCamPos", "uFogColor", "uFogDensity",
        "uEmissive", "uAlpha", "uAmbient", "uSpec", "uMaterial", "uPaint",
        "uLightPos", "uLightColor", "uLightRadius", "uElevRange",
      ].map((n) => [n, gl.getUniformLocation(this.progMesh, n)])),
      sky: Object.fromEntries(["uCamF", "uCamR", "uCamU", "uTanF", "uAspect", "uSun", "uTime"].map((n) => [n, gl.getUniformLocation(this.progSky, n)])),
      ribbon: Object.fromEntries(["uVP"].map((n) => [n, gl.getUniformLocation(this.progRibbon, n)])),
      sprite: Object.fromEntries(["uVP", "uMode"].map((n) => [n, gl.getUniformLocation(this.progSprite, n)])),
    };

    // Sky fullscreen triangle
    this.skyVAO = gl.createVertexArray();
    gl.bindVertexArray(this.skyVAO);
    const sb = gl.createBuffer();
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

    this.paintTexture = buildModelPaint(gl);
    this.meshAirframe = buildAirframe().upload(gl);
    this.meshWingR = buildWing(1).upload(gl);
    this.meshWingL = buildWing(-1).upload(gl);
    this.meshBooster = buildBooster().upload(gl);
    this.meshFlameOuter = buildFlame([1.0, 0.50, 0.14]).upload(gl);
    this.meshFlameInner = buildFlame([1.0, 0.96, 0.78]).upload(gl);
    this.meshApron = buildApron().upload(gl);

    this.sun = norm([-0.62, 0.48, 0.62]);
    this.fogColor = [0.64, 0.74, 0.84];
    this.canvas.addEventListener("webglcontextlost", (e) => e.preventDefault());
  }

  _initOverlay() {
    this.overlay = document.createElement("canvas");
    Object.assign(this.overlay.style, { position: "absolute", inset: "0", width: "100%", height: "100%", pointerEvents: "none", zIndex: "1" });
    (this.canvas.parentElement || this.canvas.closest(".instr"))?.appendChild(this.overlay);
  }

  // --- public camera mode API -------------------------------------------------
  setCameraMode(mode) {
    if (!["chase", "orbit", "seeker", "overview"].includes(mode)) return;
    this.cameraMode = mode;
    if (mode === "overview") {
      this.follow = false;
      this.frameCamera();
    } else {
      this.follow = true;
      if (mode === "chase") {
        this.cam.userAz = -0.34;
        this.cam.el = 0.23;
        this.cam.dist = clamp(this.cam.dist, 180, 900);
        if (this.cam.dist > 800) this.cam.dist = 340;
      } else if (mode === "orbit") {
        this.cam.el = clamp(this.cam.el, 0.14, 1.15);
        if (this.cam.dist > 2500) this.cam.dist = 420;
      }
      if (this.frame) {
        const st = this._vehicleState(this.frame);
        this.cam.target = st.pos;
      }
    }
    this.onModeChange?.(mode);
    this._dirty = true;
  }

  resetView() {
    this.cameraMode = "chase";
    this.follow = true;
    this.cam.userAz = -0.34;
    this.cam.el = 0.23;
    this.cam.dist = 340;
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
    if (this.plan) pts.push(...this.plan);
    if (this.start) pts.push(this.start);
    if (this.target) pts.push(this.target);
    if (!pts.length) { this.resetView(); return; }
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
    this.cam.el = 0.58;
    this.cam.dist = clamp(span * 1.15, 1600, 260000);
    this.onModeChange?.("overview");
    this._dirty = true;
  }

  // --- data contract ----------------------------------------------------------
  setDEM(grid) {
    this.grid = grid;
    if (!this.origin && grid) { const b = grid.bounds; this._setOrigin((b.north + b.south) / 2, (b.west + b.east) / 2); }
    if (grid) this._elevRange = [grid.z_min * this.vExag, grid.z_max * this.vExag];
    this._terr = null;
    this._dirty = true;
    this._fetchFineGrid(grid);
  }
  async _fetchFineGrid(grid) {
    if (!grid?.name || Math.max(grid.rows || 0, grid.cols || 0) >= 320) return;
    const want = (this._finePending = grid.name);
    try {
      const res = await fetch(`/api/dems/${encodeURIComponent(grid.name)}/grid?max_size=420`);
      if (!res.ok) return;
      const fine = await res.json();
      if (this._finePending === want && this.grid?.name === grid.name) {
        this.grid = fine;
        this._elevRange = [fine.z_min * this.vExag, fine.z_max * this.vExag];
        this._terr = null;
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
    this._terr = null;
    this._dirty = true;
  }
  setTarget(gps) { if (gps) { this.target = this._world(gps[0], gps[1], gps[2]); this._dirty = true; } }
  setPullup(gps) { this.pullup = gps ? this._world(gps[0], gps[1], gps[2] || 0) : null; this._dirty = true; }
  setPlan(traj) {
    if (traj && traj.length) {
      // Lift planned route slightly above ground mesh so the guidance corridor reads cleanly
      this.plan = traj.map((p) => {
        const w = this._world(p[0], p[1], p[2]);
        const gz = this._groundZAt(w[0], w[1]);
        return [w[0], w[1], Math.max(w[2], gz ?? w[2]) + 45 * this.vExag];
      });
    } else {
      this.plan = null;
    }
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
      if (dtArr > 4 && dtArr < 500) {
        this._frameIntervalMs = clamp(this._frameIntervalMs * 0.75 + dtArr * 0.25, 16, 350);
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
      this._vis = { ready: true, pos: [...st.pos], f: [...st.f], r: [...st.r], u: [...st.u], t: frame.t };
      this._sm.chaseYaw = this._tailAzimuth(st.f, frame.att.yaw);
      this._sm.target = [...st.pos];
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
    if (prev && prev.stage !== "IMPACT" && frame.stage === "IMPACT") {
      this._markBoom(frame);
      this._shake = Math.max(this._shake, 1.4);
    }
    if (this.follow) this.cam.target = st.pos;
    this._dirty = true;
  }

  setPathFrames(frames) {
    this.path = [];
    this.detach = null; this.boom = null; this.smoke = [];
    this.contrailL = []; this.contrailR = [];
    let prev = null;
    for (const f of frames) {
      this.frame = f;
      this.path.push(this._pathEntry(f));
      const st = this._vehicleState(f);
      if (f.stage === "BOOST") this._emitSmoke(prev, f, st);
      else if (f.stage === "CRUISE" || f.stage === "TERMINAL") this._emitContrails(f, st);
      if (prev && prev.stage === "BOOST" && f.stage !== "BOOST") this._markDetach(f, st);
      if (prev && prev.stage !== "IMPACT" && f.stage === "IMPACT") this._markBoom(f);
      prev = f;
    }
    if (frames.length) {
      const st = this._vehicleState(this.frame);
      this._prevFrame = this.frame;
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
    const gIntensity = clamp(Math.abs(frame.att.roll || 0) / 30 + (frame.stage === "TERMINAL" ? 0.55 : 0.28), 0.25, 1.0);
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
    this.boom = { t: frame.t, pos, parts };
  }

  _emitSmoke(prev, frame, st) {
    const k = this.modelScale;
    const nozzle = add(st.pos, scale(st.f, NOZZLE_X * k));
    const pSt = prev ? this._vehicleState(prev) : st;
    const pNozzle = add(pSt.pos, scale(pSt.f, NOZZLE_X * k));
    const dt = prev ? Math.max(0.001, frame.t - prev.t) : 0.05;
    const n = clamp(Math.round(dt * 30), 1, 24);
    for (let i = 0; i < n; i++) {
      const a = (i + 1) / n;
      const p = lerp3(pNozzle, nozzle, a);
      const j = () => (Math.random() - 0.5) * 0.28 * k;
      this.smoke.push({ p: [p[0] + j(), p[1] + j(), p[2] + j()], t0: frame.t - dt * (1 - a), size0: (0.34 + Math.random() * 0.24) * k, seed: Math.random() });
    }
    if (this.smoke.length > 2200) this.smoke.splice(0, this.smoke.length - 2200);
  }

  // --- interaction ------------------------------------------------------------
  _wire() {
    const c = this.canvas;
    let dragging = false, lx = 0, ly = 0;
    c.style.touchAction = "none";
    c.addEventListener("pointerdown", (e) => {
      dragging = true; lx = e.clientX; ly = e.clientY;
      c.setPointerCapture(e.pointerId);
    });
    c.addEventListener("pointermove", (e) => {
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
    c.addEventListener("pointerup", endDrag);
    c.addEventListener("pointercancel", endDrag);
    c.addEventListener("lostpointercapture", () => { dragging = false; });
    c.addEventListener("wheel", (e) => {
      e.preventDefault();
      if (this.cameraMode === "seeker") this.setCameraMode("chase");
      this.cam.dist = clamp(this.cam.dist * (1 + Math.sign(e.deltaY) * 0.12), 110, 260000);
      this._dirty = true;
    }, { passive: false });
    window.addEventListener("themechange", () => { this._dirty = true; });
  }

  // Exact triangle-interpolated drawn terrain height (already vExag-scaled) matching _buildTerrain()
  _groundZAt(x, y) {
    const g = this.grid;
    if (!g || !this.origin) return null;
    const b = g.bounds;
    const lat = this.origin[0] + y / this.mPerLat;
    const lon = this.origin[1] + x / this.mPerLon;
    const rf = ((b.north - lat) / (b.north - b.south)) * (g.rows - 1);
    const cf = ((lon - b.west) / (b.east - b.west)) * (g.cols - 1);
    if (!(rf >= 0 && cf >= 0 && rf <= g.rows - 1 && cf <= g.cols - 1)) return null;
    const r0 = Math.min(Math.floor(rf), g.rows - 2);
    const c0 = Math.min(Math.floor(cf), g.cols - 2);
    const fr = rf - r0, fc = cf - c0;
    const e = g.elev, C = g.cols;
    const z00 = e[r0 * C + c0], z01 = e[r0 * C + c0 + 1];
    const z10 = e[(r0 + 1) * C + c0], z11 = e[(r0 + 1) * C + c0 + 1];
    // Matches _buildTerrain diagonal: (0,0)-(1,0)-(0,1) for fr+fc<=1, else (0,1)-(1,0)-(1,1)
    let z;
    if (fr + fc <= 1) {
      z = z00 + (z10 - z00) * fr + (z01 - z00) * fc;
    } else {
      z = z11 + (z01 - z11) * (1 - fr) + (z10 - z11) * (1 - fc);
    }
    return z * this.vExag;
  }

  _reach(f, aft) {
    return Math.max(f[2], 0) * aft + Math.max(-f[2], 0) * NOSE + (1 - Math.abs(f[2])) * 1.15 + 0.15;
  }

  _drawnPos(pos, f, k, aft) {
    const gz = this._groundZAt(pos[0], pos[1]);
    if (gz == null) return pos;
    const minZ = gz + k * this._reach(f, aft);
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

  // Spring-arm multi-sample terrain collision: guarantees unobstructed line of sight
  // from eye -> missile and keeps the near plane strictly above every mountain ridge.
  _resolveTerrainCollision(target, idealEye, dist, dt) {
    const eye = [...idealEye];
    const baseClear = Math.max(22, dist * 0.045);

    // 1. Sample ground at eye + 4 surrounding safety offsets (prevents ridge clipping the near plane)
    const pad = Math.max(18, dist * 0.035);
    let maxEyeGz = -Infinity;
    for (const [ox, oy] of [[0, 0], [pad, 0], [-pad, 0], [0, pad], [0, -pad]]) {
      const gz = this._groundZAt(eye[0] + ox, eye[1] + oy);
      if (gz != null && gz > maxEyeGz) maxEyeGz = gz;
    }
    let neededLift = 0;
    if (Number.isFinite(maxEyeGz)) {
      neededLift = Math.max(neededLift, (maxEyeGz + baseClear) - eye[2]);
    }

    // 2. Ray-march 12 points along the camera boom from target -> eye so no mountain peak
    //    stands between the camera and the missile.
    const steps = 12;
    for (let i = 2; i <= steps; i++) {
      const frac = i / steps;
      const sx = target[0] + (eye[0] - target[0]) * frac;
      const sy = target[1] + (eye[1] - target[1]) * frac;
      const sz = target[2] + (eye[2] - target[2]) * frac;
      const gz = this._groundZAt(sx, sy);
      if (gz != null) {
        const margin = baseClear * (0.4 + 0.6 * frac);
        const deficit = (gz + margin) - sz;
        if (deficit > 0) {
          // Lift at the eye proportional to 1/frac so the ray clears the ridge smoothly
          neededLift = Math.max(neededLift, deficit / frac);
        }
      }
    }

    // Fast upward recovery (never dip under rock!), gentle downward relaxation after passing a peak
    const liftRate = neededLift > this._sm.eyeLift ? 22 : 4.5;
    const alpha = this._motionQuery.matches ? 1 : 1 - Math.exp(-liftRate * dt);
    this._sm.eyeLift += (neededLift - this._sm.eyeLift) * alpha;
    // Hard safety floor right at eye even during smoothing
    const hardFloor = Number.isFinite(maxEyeGz) ? maxEyeGz + baseClear * 0.85 : -Infinity;
    eye[2] = Math.max(eye[2] + this._sm.eyeLift, hardFloor);
    return eye;
  }

  _stepSimulationAndCamera(now) {
    const dt = this._lastNow == null ? 1 / 60 : clamp((now - this._lastNow) / 1000, 0.001, 0.05);
    this._lastNow = now;
    const instant = this._motionQuery.matches;
    let moving = false;

    // 1. Constant-velocity frame-to-frame interpolation between 10 Hz frames
    if (this.frame) {
      const st1 = this._vehicleState(this.frame);
      if (!this._prevFrame || instant) {
        this._vis = { ready: true, pos: [...st1.pos], f: [...st1.f], r: [...st1.r], u: [...st1.u], t: this.frame.t };
      } else {
        const st0 = this._vehicleState(this._prevFrame);
        const dp = len(sub(st1.pos, st0.pos));
        if (dp > 8000) {
          this._vis = { ready: true, pos: [...st1.pos], f: [...st1.f], r: [...st1.r], u: [...st1.u], t: this.frame.t };
        } else {
          const alpha = clamp((now - this._lastFrameMs) / Math.max(16, this._frameIntervalMs), 0, 1);
          const fI = norm(lerp3(st0.f, st1.f, alpha));
          const rRaw = norm(lerp3(st0.r, st1.r, alpha));
          const uI = norm(cross(rRaw, fI));
          const rI = norm(cross(fI, uI));
          this._vis.ready = true;
          this._vis.pos = lerp3(st0.pos, st1.pos, alpha);
          this._vis.f = fI;
          this._vis.r = rI;
          this._vis.u = uI;
          this._vis.t = this.frame.t;
          if (alpha < 1 && dp > 0.15) moving = true;
        }
      }
      if (this.follow) this.cam.target = this._vis.pos;
    }

    // 2. Smooth camera heading & orbit
    const camAlpha = instant ? 1 : 1 - Math.exp(-14 * dt);
    const tgtAlpha = instant ? 1 : 1 - Math.exp(-16 * dt);

    if (this.cameraMode === "chase" && this._vis.ready) {
      // Smoothly track behind the missile's horizontal flight vector (vertical-safe tail azimuth)
      const tailAz = this._tailAzimuth(this._vis.f, this.frame?.att?.yaw);
      const dYaw = wrapAng(tailAz - this._sm.chaseYaw);
      const yawAlpha = instant ? 1 : 1 - Math.exp(-4.2 * dt);
      if (Math.abs(dYaw) > 0.0005) { this._sm.chaseYaw = wrapAng(this._sm.chaseYaw + dYaw * yawAlpha); moving = true; }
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
      this._sm.target = (dtgt > 15000 || (this.cameraMode === "chase" && dtgt < 120))
        ? [...this.cam.target]
        : lerp3(this._sm.target, this.cam.target, tgtAlpha);
      moving = true;
    }

    // Dynamic speed-linked FOV surge in Chase & Seeker modes
    const spd = this.frame?.vel?.ground_speed || 0;
    const wantFov = (this.cameraMode === "chase" || this.cameraMode === "seeker")
      ? clamp(47 + (spd / 280) * 9 + (this.frame?.stage === "BOOST" ? 4 : 0), 47, 60)
      : 48;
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
    const tNow = this._effectTime();
    let shakeAmt = this._shake;
    if (this.frame?.stage === "BOOST" && !this._motionQuery.matches) shakeAmt = Math.max(shakeAmt, 0.16);

    if (this.cameraMode === "seeker" && this._vis.ready) {
      // Mounted just dorsal-forward of nose looking along missile forward vector
      const k = this.modelScale;
      const eye = add(this._vis.pos, add(scale(this._vis.f, (NOSE + 0.5) * k), scale(this._vis.u, 0.55 * k)));
      const gz = this._groundZAt(eye[0], eye[1]);
      if (gz != null) eye[2] = Math.max(eye[2], gz + 8);
      const forward = this._vis.f;
      const right = this._vis.r;
      const up = this._vis.u;
      return { eye, forward, right, up };
    }

    const { az, el, dist } = this._sm;
    // In Chase mode, frame the missile slightly below center with gentle forward look-ahead
    let lookTarget = [...this._sm.target];
    if (this.cameraMode === "chase" && this._vis.ready) {
      const k = this.modelScale;
      lookTarget = add(lookTarget, add(scale(this._vis.f, k * 1.35), [0, 0, k * 0.45]));
    }

    const dir = [Math.cos(el) * Math.cos(az), Math.cos(el) * Math.sin(az), Math.sin(el)];
    const idealEye = add(lookTarget, scale(dir, dist));
    let eye = this._resolveTerrainCollision(lookTarget, idealEye, dist, dt);

    // Subtle handheld / shockwave camera shake
    if (shakeAmt > 0.005 && !this._motionQuery.matches) {
      const amp = shakeAmt * Math.min(dist * 0.014, 18);
      eye = [
        eye[0] + Math.sin(tNow * 53.1) * amp,
        eye[1] + Math.cos(tNow * 67.3) * amp,
        eye[2] + Math.sin(tNow * 41.7 + 1.3) * amp * 0.8,
      ];
    }

    const forward = norm(sub(lookTarget, eye));
    let right = norm(cross(forward, [0, 0, 1]));
    let up = cross(right, forward);

    // Subtle dynamic bank-follow in Chase mode (immersive fighter-sim feel!)
    if (this.cameraMode === "chase" && this.frame && !this._motionQuery.matches) {
      const camBank = clamp((this.frame.att.roll || 0) * 0.14, -8, 8) * DEG;
      if (Math.abs(camBank) > 0.001) {
        const c = Math.cos(camBank), s = Math.sin(camBank);
        const r2 = add(scale(right, c), scale(up, s));
        const u2 = sub(scale(up, c), scale(right, s));
        right = r2; up = u2;
      }
    }

    return { eye, forward, right, up };
  }

  _effectTime() { return this._motionQuery.matches ? (this.frame?.t || 0) : performance.now() / 1000; }

  _animating() {
    if (this._motionQuery.matches) return false;
    const f = this.frame;
    if (!f) return false;
    if (f.stage === "BOOST" || f.stage === "CRUISE" || f.stage === "TERMINAL") return true;
    if (this.detach && f.t - this.detach.t < 10.5) return true;
    if (this.boom && f.t - this.boom.t < 4.5) return true;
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
    this.gl?.deleteTexture(this.paintTexture);
    this.overlay?.remove();
  }

  // --- render pipeline --------------------------------------------------------
  _fit() {
    const rect = this.canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(rect.width * dpr)), h = Math.max(1, Math.round(rect.height * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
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

    const view = this._basis(dt);
    const fovY = this._sm.fovDeg * DEG;
    const near = clamp(this._sm.dist * 0.004, 1.0, 250);
    const far = 4.0e6;
    const proj = m4persp(fovY, W / H, near, far);
    const vp = m4mul(proj, m4view(view.eye, view.forward, view.right, view.up));
    this._vp = vp; this._view = view; this._W = W; this._H = H;
    // Keep zoomed-out / high-altitude views 100% crisp and fog-free;
    // only allow subtle far-horizon atmospheric depth at low grazing angles.
    const zoomT = clamp((this._sm.dist - 4500) / 14000, 0, 1);
    const zoomFade = 1 - zoomT * zoomT * (3 - 2 * zoomT);
    const pitchT = clamp((this._sm.el - 0.16) / 0.28, 0, 1);
    const pitchFade = 1 - pitchT * pitchT * (3 - 2 * pitchT);
    const fogDensity = (zoomFade * pitchFade) / 360000;
    const now = this._effectTime();

    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.disable(gl.CULL_FACE);
    gl.clearColor(0.05, 0.08, 0.13, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    // 1. Sky dome with drifting clouds & solar scattering
    gl.disable(gl.DEPTH_TEST);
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
      } else if (this.boom && this.frame.t - this.boom.t >= 0 && this.frame.t - this.boom.t < 2.2) {
        const bdt = this.frame.t - this.boom.t;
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
    gl.uniform3fv(mu.uFogColor, this.fogColor);
    gl.uniform1f(mu.uFogDensity, fogDensity);
    gl.uniform3fv(mu.uLightPos, lightPos);
    gl.uniform3fv(mu.uLightColor, lightCol);
    gl.uniform1f(mu.uLightRadius, lightRad);
    gl.uniform2fv(mu.uElevRange, this._elevRange);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.paintTexture);
    gl.uniform1i(mu.uPaint, 0);

    if (this.showTerrain) {
      this._drawApron(gl, mu);
      this._drawTerrain(gl, mu);
    }
    this._drawVehicle(gl, mu);

    // 3. Depth-buffered 3D ribbons (planned corridor, flown path, wingtip contrails, AGL laser)
    this._drawRibbons(gl);

    // 4. Volumetric sprites (beacons, ground shadow, AGL ring, plumes, smoke, shockwave/fireball)
    this._drawSprites(gl);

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
    const M = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, this._sm.target[0], this._sm.target[1], z, 1]);
    gl.enable(gl.POLYGON_OFFSET_FILL);
    gl.polygonOffset(3, 3);
    this._setMesh(gl, mu, M, { ambient: 0.35, spec: 0.02, material: 4 });
    gl.bindVertexArray(this.meshApron.vao);
    gl.drawArrays(gl.TRIANGLES, 0, this.meshApron.count);
    gl.disable(gl.POLYGON_OFFSET_FILL);
  }

  _buildTerrain() {
    const gl = this.gl, grid = this.grid;
    const { rows, cols, bounds: b } = grid;
    const elev = grid.elev;
    const zSpan = Math.max(1, grid.z_max - grid.z_min);
    const latStep = (b.north - b.south) / (rows - 1);
    const lonStep = (b.east - b.west) / (cols - 1);
    const dyM = latStep * this.mPerLat, dxM = lonStep * this.mPerLon;

    const verts = new Float32Array(rows * cols * 9);
    let vi = 0;
    const zAt = (r, c) => elev[clamp(r, 0, rows - 1) * cols + clamp(c, 0, cols - 1)];
    for (let r = 0; r < rows; r++) {
      const lat = b.north - r * latStep;
      const y = (lat - this.origin[0]) * this.mPerLat;
      for (let c = 0; c < cols; c++) {
        const lon = b.west + c * lonStep;
        const x = (lon - this.origin[1]) * this.mPerLon;
        const z = zAt(r, c);
        const dzdx = ((zAt(r, c + 1) - zAt(r, c - 1)) * this.vExag) / (2 * dxM);
        const dzdy = ((zAt(r - 1, c) - zAt(r + 1, c)) * this.vExag) / (2 * dyM);
        const nl = Math.hypot(dzdx, dzdy, 1);
        const h = (z - grid.z_min) / zSpan;
        const slope = 1 - 1 / nl;
        const [cr, cg, cb] = terrainColor(h, slope, r * cols + c);
        verts[vi++] = x; verts[vi++] = y; verts[vi++] = z * this.vExag;
        verts[vi++] = -dzdx / nl; verts[vi++] = -dzdy / nl; verts[vi++] = 1 / nl;
        verts[vi++] = cr; verts[vi++] = cg; verts[vi++] = cb;
      }
    }
    const idx = new Uint32Array((rows - 1) * (cols - 1) * 6);
    let ii = 0;
    for (let r = 0; r < rows - 1; r++) for (let c = 0; c < cols - 1; c++) {
      const a = r * cols + c;
      idx[ii++] = a; idx[ii++] = a + cols; idx[ii++] = a + 1;
      idx[ii++] = a + 1; idx[ii++] = a + cols; idx[ii++] = a + cols + 1;
    }

    if (this._terr) {
      gl.deleteVertexArray(this._terr.vao);
      gl.deleteBuffer(this._terr.vbo);
      gl.deleteBuffer(this._terr.ibo);
    }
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
    if (!this.grid || !this.origin) return;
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
    const destroyed = this.boom && frame.t - this.boom.t > 0.1 && stage === "IMPACT";

    if (!destroyed && !hideSelf) {
      const M = m4basis(pos, f, r, u, k);
      this._setMesh(gl, mu, M, { spec: 0.65, material: 3 });
      draw(this.meshAirframe);

      let deploy = stage === "BOOST" || stage === "PRE_LAUNCHED" ? 0 : 1;
      if (this.detach) deploy = clamp((frame.t - this.detach.t - 0.3) / 1.5, 0, 1);
      const ease = deploy * deploy * (3 - 2 * deploy);
      const ang = (1 - ease) * WING_STOWED;
      const pivR = WING_PIVOT, pivL = [WING_PIVOT[0], -WING_PIVOT[1], WING_PIVOT[2]];
      this._setMesh(gl, mu, m4mul(M, m4pivotRotZ(pivR, ang)), { spec: 0.65, material: 1 });
      draw(this.meshWingR);
      this._setMesh(gl, mu, m4mul(M, m4pivotRotZ(pivL, -ang)), { spec: 0.65, material: 1 });
      draw(this.meshWingL);

      if (stage === "BOOST") {
        this._setMesh(gl, mu, M, { spec: 0.45 });
        draw(this.meshBooster);
      }
    }

    // Separated Mk-111 booster tumbling away on a ballistic arc
    if (this.detach && stage !== "BOOST") {
      const dt = frame.t - this.detach.t;
      if (dt >= 0 && dt < 10) {
        const d = this.detach;
        const [ve, vn, vu] = d.vel;
        const gzB = this._groundZAt(d.pos[0], d.pos[1]);
        let tLand = Infinity;
        if (gzB != null) {
          const h = Math.max(0, d.pos[2] - (gzB + 0.45 * k)) / this.vExag;
          tLand = (vu + Math.sqrt(vu * vu + 2 * G * h)) / G;
        }
        const te = Math.min(dt, tLand);
        const hf = DRAG_TAU * (1 - Math.exp(-te / DRAG_TAU));
        const bpos = [d.pos[0] + ve * hf, d.pos[1] + vn * hf, d.pos[2] + (vu * te - 0.5 * G * te * te) * this.vExag];
        const a = 1.8 * te, ca = Math.cos(a), sa = Math.sin(a);
        const f2 = add(scale(d.f, ca), scale(d.u, sa));
        const u2 = sub(scale(d.u, ca), scale(d.f, sa));
        const recenter = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -BOOST_CENTER, 0, 0, 1]);
        const M = m4mul(m4basis(bpos, f2, d.r, u2, k), recenter);
        const alpha = dt < 6 ? 1 : clamp(1 - (dt - 6) / 4, 0, 1);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        this._setMesh(gl, mu, M, { alpha, spec: 0.45 });
        draw(this.meshBooster);
        gl.disable(gl.BLEND);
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

    const distScale = clamp(this._sm.dist * 0.0055, 2.5, 420);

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

    // 2. Flown flight path (solid stage-colored glowing 3D ribbon)
    if (this.showFlown && this.path.length > 1) {
      const colBoost = hexToRgb01(cssVar("--c-boost"), [0.60, 0.45, 0.82]);
      const colCruise = hexToRgb01(cssVar("--c-actual"), [0.12, 0.72, 0.62]);
      const colTerm = hexToRgb01(cssVar("--c-terminal"), [0.90, 0.35, 0.32]);
      const colOf = (st) => st === "BOOST" ? colBoost : (st === "TERMINAL" || st === "IMPACT") ? colTerm : colCruise;

      const stride = Math.max(1, Math.floor(this.path.length / 600));
      const pts = [], cols = [];
      for (let i = 0; i < this.path.length; i += stride) {
        pts.push(this.path[i].p);
        const rgb = colOf(this.path[i].stage);
        cols.push([rgb[0], rgb[1], rgb[2], 0.92]);
      }
      if (this._vis.ready) {
        pts.push(this._vis.pos);
        const rgb = colOf(this.frame?.stage);
        cols.push([rgb[0], rgb[1], rgb[2], 0.95]);
      }
      addRibbon(pts, () => distScale * 1.15, (i) => cols[Math.min(i, cols.length - 1)], false);
    }

    // 3. Wingtip contrail ribbons (game-like aerodynamic vapor streams!)
    const drawContrail = (trail) => {
      if (trail.length < 2) return;
      const pts = trail.map((e) => e.p);
      const n = trail.length;
      addRibbon(
        pts,
        (i) => this.modelScale * (0.04 + 0.14 * (1 - i / n)),
        (i) => {
          const frac = i / Math.max(1, n - 1);
          const alpha = frac * frac * 0.38 * (trail[i]?.a ?? 0.5);
          return [0.92, 0.96, 1.0, alpha];
        },
        false,
      );
    };
    if (this.cameraMode !== "seeker") {
      drawContrail(this.contrailL);
      drawContrail(this.contrailR);
    }

    // 4. Vertical AGL laser drop beam from missile straight down to ground
    if (this.frame && this._vis.ready && this.cameraMode !== "seeker") {
      const destroyed = this.boom && this.frame.t - this.boom.t > 0.1 && this.frame.stage === "IMPACT";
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
    const nrmQ = [];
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
    beam(this.start, [0.22, 0.90, 0.45]);
    beam(this.target, [1.0, 0.30, 0.24]);
    beam(this.pullup, [1.0, 0.62, 0.25]);

    if (frame && this._vis.ready) {
      const t = frame.true;
      const { pos, f } = this._vis;
      const destroyed = this.boom && frame.t - this.boom.t > 0.1 && frame.stage === "IMPACT";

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

      // Volumetric booster smoke plume
      const T = frame.t;
      let alive = 0;
      for (const s of this.smoke) {
        const age = T - s.t0;
        if (age < 0 || age > SMOKE_LIFE) continue;
        if (++alive > 1400) break;
        const g = age / SMOKE_LIFE;
        const rad = s.size0 * (1 + g * 5.8);
        const rise = 6 * age * this.vExag * (0.4 + s.seed * 0.5);
        const drift = 3 * age;
        const a = 0.34 * (1 - g) * (1 - g);
        const grey = 0.68 + 0.2 * s.seed;
        puff(nrmQ, [s.p[0] + drift * (s.seed - 0.5), s.p[1] + drift * (0.5 - s.seed), s.p[2] + rise], rad, [grey, grey, grey, a]);
      }
      if (frame.stage === "BOOST") {
        for (const s of this.smoke.slice(-26)) {
          const age = T - s.t0;
          if (age < 0 || age > 0.75) continue;
          puff(addQ, s.p, s.size0 * 1.5, [1.0, 0.56, 0.20, 0.30 * (1 - age / 0.75)]);
        }
      }

      // Cinematic Impact Detonation: white flash + ground shockwave ring + fireball + smoke column
      if (this.boom) {
        const dt = T - this.boom.t;
        const gzE = this._groundZAt(this.boom.pos[0], this.boom.pos[1]);
        const bpos = [this.boom.pos[0], this.boom.pos[1], Math.max(this.boom.pos[2], gzE ?? -Infinity)];
        if (dt >= 0 && dt < 4.5) {
          const b = this.boom;
          // Blinding core flash
          if (dt < 0.5) {
            puff(addQ, add(bpos, [0, 0, k * 0.8]), k * (2.5 + 16 * dt), [1.0, 0.94, 0.78, 0.95 * (1 - dt / 0.5)]);
          }
          // Expanding blast shockwave ring along terrain
          if (dt < 1.35) {
            const sg = dt / 1.35;
            const sRad = k * (1.5 + 18 * Math.pow(sg, 0.68));
            quad(ringQ, add(bpos, [0, 0, Math.max(4, k * 0.15)]), [sRad, 0, 0], [0, sRad, 0], [1.0, 0.78, 0.45, 0.82 * (1 - sg)]);
          }
          for (const p of b.parts) {
            const reach = 1 - Math.exp(-dt * 1.85);
            const c = add(bpos, scale(p.dir, p.spd * k * 2.6 * reach));
            if (p.hot && dt < 1.85) {
              const g = dt / 1.85;
              puff(addQ, c, k * p.size * (0.55 + 1.6 * g), [1.0, 0.48 + 0.42 * (1 - g), 0.12, 0.62 * (1 - g)]);
            } else if (!p.hot) {
              const g = clamp((dt - 0.14) / 4.2, 0, 1);
              if (g < 1) {
                const dark = 0.14 + 0.22 * p.seed;
                puff(nrmQ, add(c, [0, 0, k * dt * 1.15]), k * p.size * (0.75 + 2.8 * g), [dark, dark, dark, 0.58 * (1 - g)]);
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
    const mark = (w, color, label) => {
      if (!w) return;
      const gz = this._groundZAt(w[0], w[1]);
      const p = this._projectPt([w[0], w[1], Math.max(w[2], gz ?? w[2]) + 15]);
      if (!p || p[0] < -40 || p[0] > W + 40 || p[1] < -40 || p[1] > H + 40) return;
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
        paintMapLabel(ctx, "Pull-up", p[0] + 10, p[1] + 8, color);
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

    // Fighter-jet onboard Seeker HUD reticle when in Seeker mode
    if (this.cameraMode === "seeker") {
      this._drawSeekerHud(ctx, W, H);
    }

    if (!this.grid) this._overlayNotice(ctx, W, H, "No DEM loaded");
  }

  _drawSeekerHud(ctx, W, H) {
    const cx = W / 2, cy = H / 2;
    const hudCol = this.frame?.stage === "TERMINAL" ? "rgba(255, 102, 92, 0.88)" : "rgba(74, 240, 178, 0.82)";
    ctx.save();
    ctx.strokeStyle = hudCol;
    ctx.fillStyle = hudCol;
    ctx.lineWidth = 1.4;
    ctx.font = `600 11px ${cssVar("--font-mono") || "monospace"}`;

    // Center boresight cross + brackets
    const r = 18;
    ctx.beginPath();
    ctx.arc(cx, cy, 4, 0, Math.PI * 2);
    ctx.moveTo(cx - r, cy); ctx.lineTo(cx - 7, cy);
    ctx.moveTo(cx + 7, cy); ctx.lineTo(cx + r, cy);
    ctx.moveTo(cx, cy - r); ctx.lineTo(cx, cy - 7);
    ctx.moveTo(cx, cy + 7); ctx.lineTo(cx, cy + r);
    ctx.stroke();

    // Pitch ladder ticks rotated by roll
    if (this.frame) {
      const roll = -(this.frame.att.roll || 0) * DEG;
      const pitch = this.frame.att.pitch || 0;
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(roll);
      const pxPerDeg = H / 48;
      for (const deg of [-20, -10, 0, 10, 20]) {
        const y = (pitch - deg) * pxPerDeg;
        if (Math.abs(y) > H * 0.34) continue;
        const w = deg === 0 ? 74 : 40;
        if (deg < 0) ctx.setLineDash([4, 4]); else ctx.setLineDash([]);
        ctx.beginPath();
        ctx.moveTo(-w, y); ctx.lineTo(-22, y);
        ctx.moveTo(22, y); ctx.lineTo(w, y);
        ctx.stroke();
      }
      ctx.restore();

      // Target lock diamond projected onto Seeker HUD
      if (this.target) {
        const tp = this._projectPt(this.target);
        if (tp && tp[0] > 20 && tp[0] < W - 20 && tp[1] > 20 && tp[1] < H - 20) {
          ctx.save();
          ctx.strokeStyle = "rgba(255, 92, 82, 0.92)";
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.moveTo(tp[0], tp[1] - 11); ctx.lineTo(tp[0] + 11, tp[1]);
          ctx.lineTo(tp[0], tp[1] + 11); ctx.lineTo(tp[0] - 11, tp[1]);
          ctx.closePath();
          ctx.stroke();
          ctx.restore();
        }
      }
    }

    // Seeker mode badge (placed cleanly below top floating camera controls)
    ctx.textAlign = "center";
    ctx.fillText(this.frame?.stage === "TERMINAL" ? "SEEKER LOCK · TERMINAL" : "ONBOARD OPTICAL / TERCOM VIEW", cx, 62);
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

const TERRAIN_STOPS = [
  [0.00, 0.17, 0.26, 0.15],
  [0.18, 0.26, 0.34, 0.19],
  [0.38, 0.37, 0.40, 0.26],
  [0.58, 0.44, 0.41, 0.32],
  [0.75, 0.48, 0.47, 0.42],
  [0.89, 0.56, 0.57, 0.55],
  [1.00, 0.72, 0.74, 0.76],
];
function terrainColor(h, slope, seed) {
  let lo = TERRAIN_STOPS[0], hi = TERRAIN_STOPS[TERRAIN_STOPS.length - 1];
  for (let i = 0; i < TERRAIN_STOPS.length - 1; i++) {
    if (h >= TERRAIN_STOPS[i][0] && h <= TERRAIN_STOPS[i + 1][0]) { lo = TERRAIN_STOPS[i]; hi = TERRAIN_STOPS[i + 1]; break; }
  }
  const f = clamp((h - lo[0]) / Math.max(1e-6, hi[0] - lo[0]), 0, 1);
  let r = lo[1] + (hi[1] - lo[1]) * f;
  let g = lo[2] + (hi[2] - lo[2]) * f;
  let b = lo[3] + (hi[3] - lo[3]) * f;
  const rock = Math.pow(clamp(slope * 2.5, 0, 1), 1.45) * 0.72;
  r = r + (0.38 - r) * rock; g = g + (0.36 - g) * rock; b = b + (0.35 - b) * rock;
  const n = (((seed * 2654435761) >>> 0) % 1000) / 1000 * 0.06 - 0.03;
  return [clamp(r + n, 0, 1), clamp(g + n, 0, 1), clamp(b + n, 0, 1)];
}
