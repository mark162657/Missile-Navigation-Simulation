// Game-grade WebGL2 shaders for the 3D flight viewer:
//  - MESH_VS / MESH_FS     : PBR airframe, FBM mountain terrain with contours & dynamic
//                            rocket/explosion bounce lighting, seamless horizon apron,
//                            and Rayleigh/Mie atmospheric haze.
//  - SKY_VS / SKY_FS       : Physical sky dome with drifting volumetric clouds & sun disc.
//  - RIBBON_VS / RIBBON_FS : Depth-buffered 3D flight paths, contrails, and guidance corridors.
//  - SPRITE_VS / SPRITE_FS : Volumetric smoke/fireball puffs, vertical beacons, shockwave rings.

export const MESH_VS = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNrm;
layout(location=2) in vec3 aCol;
uniform mat4 uVP, uModel;
out vec3 vNrm, vCol, vWorld, vLocal;
void main() {
  vec4 world = uModel * vec4(aPos, 1.0);
  vWorld = world.xyz;
  vLocal = aPos;
  vNrm = mat3(uModel) * aNrm;
  vCol = aCol;
  gl_Position = uVP * world;
}`;

export const MESH_FS = `#version 300 es
precision highp float;
uniform vec3 uSun, uCamPos, uFogColor;
uniform float uFogDensity, uEmissive, uAlpha, uAmbient, uSpec;
uniform int uMaterial;
uniform sampler2D uPaint;
uniform vec3 uLightPos, uLightColor;
uniform float uLightRadius;
uniform vec2 uElevRange; // (zMinWorld, zMaxWorld)

in vec3 vNrm, vCol, vWorld, vLocal;
out vec4 frag;

const float PI = 3.14159265;

vec3 toneMap(vec3 color) {
  return pow(clamp((color * (2.51 * color + 0.03)) /
    (color * (2.43 * color + 0.59) + 0.14), 0.0, 1.0), vec3(1.0 / 2.2));
}

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}

float noise(vec2 p) {
  vec2 cell = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash(cell), hash(cell + vec2(1.0, 0.0)), f.x),
    mix(hash(cell + vec2(0.0, 1.0)), hash(cell + vec2(1.0, 1.0)), f.x),
    f.y
  );
}

float fbm(vec2 p) {
  float v = 0.0, a = 0.5;
  mat2 rot = mat2(0.8, 0.6, -0.6, 0.8);
  for (int i = 0; i < 4; i++) {
    v += a * noise(p);
    p = rot * p * 2.04 + vec2(13.7, 9.2);
    a *= 0.5;
  }
  return v;
}

void main() {
  vec3 n = normalize(vNrm);
  if (!gl_FrontFacing) n = -n;

  vec3 toCam = uCamPos - vWorld;
  float distToEye = length(toCam);
  vec3 view = toCam / max(distToEye, 1e-4);

  vec3 base = pow(max(vCol, vec3(0.0)), vec3(2.2));
  float roughness = clamp(0.88 - uSpec * 0.85, 0.18, 0.96);
  float metallic = 0.0;

  if (uMaterial == 1 || uMaterial == 3) {
    // Sleek missile fuselage & wing panels with subtle recessed seams
    float ring = abs(fract(vLocal.x * 0.85 + 0.2) - 0.5);
    float seam = 1.0 - smoothstep(0.005, 0.015, ring);
    base *= 1.0 - seam * 0.18;
    roughness = mix(0.32, 0.62, seam);
    metallic = 0.35;
    if (uMaterial == 3) {
      vec2 uv = vec2(clamp((vLocal.x + 3.0) / 6.0, 0.0, 1.0), fract(atan(vLocal.z, vLocal.y) / (2.0 * PI) + 0.5));
      vec4 paint = texture(uPaint, uv);
      base = mix(base, pow(paint.rgb, vec3(2.2)), paint.a);
      roughness = mix(roughness, 0.58, paint.a);
    }
  } else if (uMaterial == 2) {
    // Rich game-like mountain terrain: FBM biome variation, rocky cliffs, alpine snow, subtle contours
    float hNorm = clamp((vWorld.z - uElevRange.x) / max(1.0, uElevRange.y - uElevRange.x), 0.0, 1.0);
    float macro = fbm(vWorld.xy * 0.00055);
    float mid = fbm(vWorld.xy * 0.0032);
    float fine = noise(vWorld.xy * 0.022);

    // Subtle procedural micro-normal perturbation so slopes catch sunlight realistically
    float eps = 18.0;
    float nx = noise((vWorld.xy + vec2(eps, 0.0)) * 0.009) - noise((vWorld.xy - vec2(eps, 0.0)) * 0.009);
    float ny = noise((vWorld.xy + vec2(0.0, eps)) * 0.009) - noise((vWorld.xy - vec2(0.0, eps)) * 0.009);
    float detailFade = 1.0 - smoothstep(1500.0, 14000.0, distToEye);
    n = normalize(n + vec3(nx, ny, 0.0) * 0.22 * detailFade);

    float slope = 1.0 - clamp(n.z, 0.0, 1.0);
    float rockMask = smoothstep(0.06, 0.28, slope);
    float snowMask = smoothstep(0.72, 0.92, hNorm + (macro - 0.5) * 0.14) * (1.0 - smoothstep(0.24, 0.45, slope));

    vec3 valleyGreen = pow(mix(vec3(0.16, 0.26, 0.14), vec3(0.29, 0.36, 0.19), macro), vec3(2.2));
    vec3 aridSlope   = pow(mix(vec3(0.39, 0.36, 0.26), vec3(0.49, 0.43, 0.32), mid), vec3(2.2));
    vec3 cliffStone  = pow(mix(vec3(0.27, 0.26, 0.25), vec3(0.45, 0.43, 0.40), mid), vec3(2.2));
    vec3 alpineSnow  = pow(vec3(0.84, 0.87, 0.91), vec3(2.2));

    vec3 biome = mix(valleyGreen, aridSlope, smoothstep(0.18, 0.65, hNorm + (macro - 0.5) * 0.2));
    biome = mix(biome, cliffStone, rockMask * 0.82);
    biome = mix(biome, alpineSnow, snowMask * 0.85);
    base = mix(base, biome, 0.72);
    base *= mix(0.84, 1.14, fine * 0.55 + mid * 0.45);

    // Subtle tactical elevation contour lines (stay crisp even when zoomed out)
    float contourStep = max(45.0, (uElevRange.y - uElevRange.x) / 28.0);
    float cPhase = abs(fract(vWorld.z / contourStep + 0.5) - 0.5);
    float cLine = (1.0 - smoothstep(0.0, 0.032, cPhase)) * 0.11 * (1.0 - smoothstep(70000.0, 320000.0, distToEye));
    base *= (1.0 - cLine);

    roughness = mix(0.92, 0.72, snowMask);
  } else if (uMaterial == 4) {
    // Seamless horizon apron extending beyond the DEM edge so there's never a void
    float m = fbm(vWorld.xy * 0.00025);
    base = pow(mix(vec3(0.20, 0.25, 0.22), vec3(0.28, 0.32, 0.27), m), vec3(2.2));
    roughness = 0.96;
  }

  vec3 halfVec = normalize(view + uSun);
  float nv = max(dot(n, view), 0.001);
  float nl = max(dot(n, uSun), 0.0);
  float nh = max(dot(n, halfVec), 0.0);
  float vh = max(dot(view, halfVec), 0.0);

  float a = roughness * roughness, a2 = a * a;
  float denom = nh * nh * (a2 - 1.0) + 1.0;
  float D = a2 / max(PI * denom * denom, 0.0001);
  float kG = (roughness + 1.0) * (roughness + 1.0) / 8.0;
  float G = (nv / (nv * (1.0 - kG) + kG)) * (nl / (nl * (1.0 - kG) + kG));
  vec3 F0 = mix(vec3(0.04), base, metallic);
  vec3 F = F0 + (vec3(1.0) - F0) * pow(1.0 - vh, 5.0);

  vec3 specular = D * G * F / max(4.0 * nv * nl, 0.001);
  vec3 diffuse = (vec3(1.0) - F) * (1.0 - metallic) * base / PI;
  vec3 sunCol = vec3(3.35, 3.05, 2.65);
  vec3 direct = (diffuse + specular) * sunCol * nl;

  // Sky/ground hemisphere ambient + subtle backlit bounce
  float hemi = n.z * 0.5 + 0.5;
  vec3 ambSky = mix(vec3(0.16, 0.15, 0.14), vec3(0.46, 0.62, 0.86), hemi);
  vec3 rim = vec3(0.28, 0.42, 0.62) * pow(1.0 - nv, 3.6) * (0.25 + uSpec * 0.75);

  vec3 color = direct + base * ambSky * (0.48 + uAmbient) + rim;

  // Dynamic point light (booster flame / impact detonation illuminating nearby terrain & fuselage)
  if (uLightRadius > 0.0) {
    vec3 toLight = uLightPos - vWorld;
    float ld = length(toLight);
    if (ld < uLightRadius) {
      float att = pow(1.0 - ld / uLightRadius, 2.0);
      float lnl = max(dot(n, toLight / max(ld, 1e-3)), 0.15);
      color += base * uLightColor * att * lnl * 2.4;
    }
  }

  color = mix(color, vCol * 2.4, uEmissive);

  // Gentle grazing-angle horizon haze only at low altitude (zero fog when zoomed out)
  vec3 rayDir = -view;
  float sunAlign = max(dot(rayDir, uSun), 0.0);
  vec3 fogTint = mix(uFogColor, vec3(0.95, 0.82, 0.64), pow(max(sunAlign, 1e-5), 5.0) * 0.35);
  float fog = 0.0;
  if (uMaterial == 4) {
    float camH = max(abs(uCamPos.z - uElevRange.x), 8000.0);
    fog = clamp(smoothstep(max(camH * 3.2, 220000.0), max(camH * 10.5, 1150000.0), distToEye), 0.0, 0.92);
  } else if (uMaterial == 2) {
    float heightFactor = exp(-max(0.0, vWorld.z - uElevRange.x) * 0.00018);
    float g = 1.0 - clamp(view.z, 0.0, 1.0);
    float graze = g * g;
    float farD = max(0.0, distToEye - 16000.0);
    float fogArg = farD * uFogDensity * (0.65 + 0.35 * heightFactor);
    if (fogArg > 1e-5) {
      fog = clamp((1.0 - exp(-pow(fogArg, 1.15))) * graze, 0.0, 0.32);
    }
  } else {
    float farD = max(0.0, distToEye - 12000.0);
    float fogArg = farD * uFogDensity * 0.45;
    if (fogArg > 1e-5) {
      fog = clamp(1.0 - exp(-pow(fogArg, 1.15)), 0.0, 0.22);
    }
  }
  color = mix(color, fogTint, fog * (1.0 - uEmissive));

  frag = vec4(toneMap(color), uAlpha);
}`;

export const SKY_VS = `#version 300 es
layout(location=0) in vec2 aXY;
uniform vec3 uCamF, uCamR, uCamU;
uniform float uTanF, uAspect;
out vec3 vDir;
void main() {
  vDir = uCamF + uCamR * (aXY.x * uTanF * uAspect) + uCamU * (aXY.y * uTanF);
  gl_Position = vec4(aXY, 0.99999, 1.0);
}`;

export const SKY_FS = `#version 300 es
precision highp float;
uniform vec3 uSun;
uniform float uTime;
in vec3 vDir;
out vec4 frag;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
    mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x),
    f.y
  );
}
float clouds(vec2 p) {
  float v = 0.0, w = 0.5;
  mat2 m = mat2(0.8, 0.6, -0.6, 0.8);
  for (int i = 0; i < 5; i++) {
    v += noise(p) * w;
    p = m * p * 2.05 + vec2(7.6, 3.1);
    w *= 0.5;
  }
  return v;
}

void main() {
  vec3 dir = normalize(vDir);
  vec3 zenith  = vec3(0.09, 0.24, 0.50);
  vec3 midSky  = vec3(0.28, 0.49, 0.74);
  vec3 horizon = vec3(0.64, 0.74, 0.84);
  vec3 ground  = vec3(0.22, 0.27, 0.25);

  float sunDot = max(dot(dir, uSun), 0.0);
  vec3 horizonWarm = mix(horizon, vec3(0.92, 0.80, 0.66), pow(sunDot, 4.0) * 0.45);

  vec3 color;
  if (dir.z >= 0.0) {
    float t1 = pow(dir.z, 0.42);
    float t2 = pow(dir.z, 0.85);
    color = mix(horizonWarm, midSky, t1);
    color = mix(color, zenith, t2);
  } else {
    color = mix(horizonWarm, ground, clamp(-dir.z * 6.5, 0.0, 1.0));
  }

  // Soft sunlit high-altitude cloud deck
  if (dir.z > 0.015) {
    vec2 plane = dir.xy / (dir.z + 0.16) * 2.4 + vec2(uTime * 0.008, uTime * 0.003);
    float c1 = clouds(plane);
    float c2 = clouds(plane * 1.9 + vec2(4.2, -2.7));
    float density = smoothstep(0.46, 0.74, c1 * 0.75 + c2 * 0.25);
    density *= smoothstep(0.015, 0.16, dir.z) * (1.0 - smoothstep(0.65, 0.98, dir.z) * 0.35);
    vec3 cloudLight = mix(vec3(0.76, 0.82, 0.89), vec3(1.0, 0.96, 0.89), 0.45 + pow(sunDot, 3.0) * 0.55);
    color = mix(color, cloudLight, density * 0.68);
  }

  // Solar scattering glow + crisp sun disc
  color += vec3(1.0, 0.84, 0.60) * pow(sunDot, 10.0) * 0.22;
  color += vec3(1.0, 0.93, 0.78) * pow(sunDot, 120.0) * 0.45;
  color += vec3(1.0, 0.96, 0.86) * pow(sunDot, 1600.0) * 4.5;

  color = clamp((color * (2.51 * color + 0.03)) /
    (color * (2.43 * color + 0.59) + 0.14), 0.0, 1.0);
  frag = vec4(pow(color, vec3(1.0 / 2.2)), 1.0);
}`;

export const RIBBON_VS = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec4 aCol;
uniform mat4 uVP;
out vec4 vCol;
void main() {
  vCol = aCol;
  gl_Position = uVP * vec4(aPos, 1.0);
}`;

export const RIBBON_FS = `#version 300 es
precision highp float;
in vec4 vCol;
out vec4 frag;
void main() {
  frag = vCol;
}`;

export const SPRITE_VS = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec2 aUV;
layout(location=2) in vec4 aCol;
uniform mat4 uVP;
out vec2 vUV;
out vec4 vCol;
void main() {
  vUV = aUV;
  vCol = aCol;
  gl_Position = uVP * vec4(aPos, 1.0);
}`;

export const SPRITE_FS = `#version 300 es
precision highp float;
uniform int uMode; // 0 = soft radial puff, 1 = vertical beam, 2 = crisp ring (shockwave / laser reticle)
in vec2 vUV;
in vec4 vCol;
out vec4 frag;
void main() {
  float a;
  if (uMode == 1) {
    float dx = abs(vUV.x * 2.0 - 1.0);
    a = pow(max(0.0, 1.0 - dx), 2.2) * (1.0 - vUV.y);
  } else if (uMode == 2) {
    float d = length(vUV * 2.0 - 1.0);
    if (d > 1.0) discard;
    float outer = smoothstep(0.72, 0.90, d) * (1.0 - smoothstep(0.92, 1.0, d));
    float inner = exp(-d * d * 14.0) * 0.35;
    a = clamp(outer + inner, 0.0, 1.0);
  } else {
    float d = length(vUV * 2.0 - 1.0);
    if (d > 1.0) discard;
    a = exp(-d * d * 3.2) * (1.0 - d * d * 0.55);
  }
  frag = vec4(vCol.rgb, vCol.a * a);
}`;
