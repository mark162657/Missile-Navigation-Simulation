// Linear scene lighting. The final pass handles the display transfer function.
// A periodic, mipmapped noise atlas keeps the detail stable on distant slopes.
const ATMOSPHERE = `
uniform sampler2D uNoise;
uniform float uOutputScale;
vec3 horizon(float mu) {
  return mix(vec3(.53,.72,.99), vec3(1.36,.99,.62), pow(mu, 5.0)*.76);
}
vec4 scene(vec3 rgb, float a) {
  return vec4(max(rgb, vec3(0.0)) * uOutputScale, a);
}
`;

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
uniform vec3 uSun, uCamPos;
uniform float uFogDensity, uEmissive, uAlpha, uAmbient, uSpec;
uniform int uMaterial;
uniform sampler2D uPaint;
uniform vec3 uLightPos, uLightColor;
uniform float uLightRadius;
uniform vec2 uElevRange; // (zMinWorld, zMaxWorld)

in vec3 vNrm, vCol, vWorld, vLocal;
out vec4 frag;

const float PI = 3.14159265;

${ATMOSPHERE}

void main() {
  vec3 n = normalize(vNrm);
  vec3 delta = uCamPos - vWorld;
  float distToEye = max(.001, length(delta));
  vec3 view = delta / distToEye;
  bool stealthBlack = uMaterial >= 10;
  int matId = stealthBlack ? uMaterial - 10 : uMaterial;
  bool land = matId == 2 || matId == 4;
  // Model transforms have a reflected right axis. Orient two-sided plates by view.
  if (!land && dot(n,view) < 0.0) n = -n;
  vec3 base = max(vCol,vec3(0.0));
  base *= base;
  float roughness = clamp(.88 - uSpec*.85, .16,.96);
  float metallic = 0.0, shadow = 1.0, ao = 1.0, mist = 0.0;
  if (land) {
    // Terrain vertex colours encode sky visibility, sun visibility and apron fade.
    ao = vCol.r;
    shadow = vCol.g;
    vec3 p = vWorld / 1050.0;
    vec3 w = n*n;
    w *= w;
    w /= max(dot(w,vec3(1.0)),.001);
    vec4 rock = texture(uNoise,p.yz)*w.x + texture(uNoise,p.xz)*w.y + texture(uNoise,p.xy)*w.z;
    vec4 macro = texture(uNoise,p.xy*.16);
    // Use different orientations and scales to break up visible repeats.
    mat2 twist = mat2(.8,.6,-.6,.8);
    vec4 grains = texture(uNoise,twist*(p.xy*5.41) + .13);
    vec4 chips = texture(uNoise,twist*(p.xy+p.zz*vec2(.38,-.63))*1.83 + macro.r*.1);
    float fracture = abs(chips.r-.5)*2.0;
    float fissure = 1.0-smoothstep(.018,.136,fracture);
    float detail = 1.0 - smoothstep(2300.0,26000.0,distToEye);
    float h = clamp((vWorld.z-uElevRange.x)/max(1.0,uElevRange.y-uElevRange.x),0.0,1.0);
    float slope = 1.0 - clamp(n.z,0.0,1.0);
    float cliff = smoothstep(.068,.32,slope + (rock.r-.5)*.18);
    float strata = vWorld.z*.074 + 12.0*rock.r + 8.0*macro.r + 4.8*chips.r;
    float band = sin(strata) * smoothstep(.21,.64,rock.r) * (1.0-smoothstep(.45,3.0,fwidth(strata)));
    float scree = abs(rock.a-.5)*.45 + (grains.a-.5)*.21;
    float tree = smoothstep(.32,.64,macro.r*.45 + rock.r*.38 + grains.r*.17);
    vec3 meadow = mix(vec3(.112,.156,.043),vec3(.013,.046,.024),tree);
    vec3 foothill = mix(vec3(.13,.105,.061),vec3(.32,.226,.107),rock.r);
    vec3 stone = mix(vec3(.023,.025,.029),vec3(.205,.18,.158),rock.r*.77+scree);
    stone *= 1.0 + .105*band;
    stone *= (.68 + .68*chips.r) * (1.0-.29*fissure*detail);
    float snow = smoothstep(.73,.91,h + (rock.r-.5)*.26 + (macro.r-.5)*.28 - slope*.60);
    float basin = (1.0-smoothstep(.006,.038,h))*(1.0-smoothstep(.001,.015,slope))
      * smoothstep(10.0,100.0,uElevRange.y-uElevRange.x)*(1.0-vCol.b);
    base = mix(meadow,foothill,smoothstep(.22,.66,h+(macro.r-.5)*.54));
    base = mix(base,stone,cliff);
    base = mix(base,vec3(.77,.82,.91),snow);
    base *= clamp(.55 + .61*rock.r + .32*macro.r + .32*(grains.a-.5),.45,1.46);
    base = mix(base,vec3(.025,.098,.119),basin*.86);
    roughness = mix(.92-.21*snow,.24,basin);
    // Atlas GB stores analytical derivatives of the noise octaves.
    vec2 grad = (rock.gb-.5) + (grains.gb-.5)*.53;
    vec3 bump = vec3(grad,cliff*(band*.079 + (chips.r-.5)*.61));
    n = normalize(n+(bump-n*dot(bump,n))*detail*mix(.36,.77,cliff)*(1.0-.94*basin));
    ao *= 1.0 - clamp((.46-rock.r)*.62,0.0,.24)*detail;
    mist = exp(-h*4.5)*(.32+.68*macro.r);
  } else if (matId == 1 || matId == 3 || matId == 5) {
    float phase = vLocal.x*1.15+.12;
    float aa = clamp(fwidth(phase),.001,.5);
    float seam = (1.0-smoothstep(.002,.005+aa,abs(fract(phase)-.5))) * min(1.0,.016/aa);
    if (stealthBlack && matId != 5) {
      bool isBand = (vCol.r - vCol.b) > .35;
      if (!isBand) {
        base = mix(vec3(.014,.016,.020), base*.16, .28);
      }
      metallic = .24;
      roughness = .19 + .22*seam;
    } else {
      metallic = matId == 5 ? .22 : .32;
      roughness = (matId == 5 ? .38 : .34) + .24*seam;
    }
    base *= 1.0-.52*seam;
    if (matId == 3) {
      vec2 uv = vec2((vLocal.x+2.75)/5.75,atan(vLocal.z,vLocal.y+1e-7)/(2.0*PI)+.5);
      vec4 paint = texture(uPaint,uv);
      float rCyl = length(vLocal.yz);
      float onHull = smoothstep(.14,.21,rCyl) * step(vLocal.x, 2.38);
      float pAlpha = paint.a * onHull;
      base = mix(base,paint.rgb*paint.rgb,pAlpha);
      roughness += .14*pAlpha;
    }
    if (vLocal.x < -2.48 && matId == 3) {
      float tint = .5+.5*sin(vLocal.x*48.0+vLocal.z*7.0);
      base = mix(base,mix(vec3(.07,.09,.15),vec3(.30,.15,.06),tint),.62);
      metallic = .78;
      roughness = .23;
    }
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
  vec3 F = F0 + (vec3(1.0) - F0) * pow(max(0.0,1.0 - vh), 5.0);

  vec3 specular = D * G * F / max(4.0 * nv * nl, 0.001);
  vec3 diffuse = (vec3(1.0) - F) * (1.0 - metallic) * base / PI;
  vec3 sunCol = vec3(4.25, 3.62, 2.89);
  vec3 direct = (diffuse + specular) * sunCol * nl;

  // Sky/ground hemisphere ambient + subtle backlit bounce
  float hemi = n.z * 0.5 + 0.5;
  vec3 ambSky = mix(vec3(0.16, 0.15, 0.14), vec3(0.46, 0.62, 0.86), hemi);
  vec3 rim = vec3(0.28, 0.42, 0.62) * pow(max(0.0,1.0 - nv), 3.6) * (0.25 + uSpec * 0.75);

  vec3 color = direct * shadow + base * ambSky * (.22 + uAmbient) * ao + rim * (land ? .052 : 1.0);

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

  color = mix(color, vCol * 3.6, uEmissive);

  if (land) {
    float mu = clamp(dot(-view,uSun),0.0,1.0);
    float grazing = pow(1.0-clamp(view.z,0.0,1.0),2.0);
    float optical = max(0.0,distToEye-470.0)*uFogDensity*(.09+.91*grazing);
    float valley = mist*grazing*(1.0-exp(-distToEye*.00018))*uFogDensity*6600.0;
    vec3 extinction = exp(-vec3(.82,1.0,1.26)*optical-valley);
    color = mix(horizon(mu),color,extinction);
  }
  frag = scene(color,uAlpha);
}`;

export const SKY_VS = `#version 300 es
layout(location=0) in vec2 aXY;
uniform vec3 uCamF, uCamR, uCamU;
uniform float uTanF, uAspect;
out vec3 vDir;
void main() {
  vDir = uCamF + uCamR * (aXY.x * uTanF * uAspect) + uCamU * (aXY.y * uTanF);
  gl_Position = vec4(aXY, 1.0, 1.0);
}`;

export const SKY_FS = `#version 300 es
precision highp float;
uniform vec3 uSun;
uniform float uTime;
in vec3 vDir;
out vec4 frag;

${ATMOSPHERE}
void main() {
  vec3 d = normalize(vDir);
  float mu = clamp(dot(d,uSun),0.0,1.0);
  float z = max(0.0,d.z);
  vec3 sky = mix(horizon(mu), vec3(.098,.29,.64),smoothstep(.0,.46,sqrt(z)));
  sky = mix(sky,vec3(.018,.078,.245),smoothstep(.09,1.0,z));
  sky = mix(sky,vec3(.062,.093,.087),smoothstep(0.0,.22,-d.z));
  vec2 ray = d.xy/(z+.105);
  vec2 uv = ray*.35 + vec2(.003,.0008)*uTime;
  vec4 lower = texture(uNoise,uv);
  float upper = texture(uNoise,ray*vec2(.37,.94)-vec2(.0009,.0016)*uTime).r;
  float turbulence = texture(uNoise,uv*3.71+lower.r*.11).r;
  float density = lower.r*.74+turbulence*.26;
  float cloud = smoothstep(.45,.68,density)*smoothstep(.015,.19,z);
  float fringe = smoothstep(.42,.56,density)*(1.0-smoothstep(.56,.72,density));
  float light = clamp(.55 + dot(lower.gb-.5,uSun.xy)*1.67 + .29*turbulence,0.0,1.0);
  vec3 vapour = mix(vec3(.19,.25,.36),vec3(1.52,1.43,1.28),light);
  vapour += vec3(1.0,.88,.69)*fringe*(.39+3.7*pow(mu,9.0));
  sky = mix(sky,vec3(.86,.94,1.13),smoothstep(.52,.73,upper)*.36*smoothstep(.03,.21,z));
  sky = mix(sky,vapour,cloud*.96);
  sky += vec3(1.0,.84,.59)*(.32*pow(mu,11.0)+1.36*pow(mu,270.0)
    + 9.0*smoothstep(.99991,.999977,mu))*(1.0-.85*cloud);
  frag = scene(sky,1.0);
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
uniform float uOutputScale;
out vec4 frag;
void main() {
  frag = vec4(vCol.rgb*vCol.rgb*uOutputScale,vCol.a);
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
uniform sampler2D uNoise;
uniform int uMode; // 0 = soft radial puff, 1 = vertical beam, 2 = crisp ring (shockwave / laser reticle)
in vec2 vUV;
in vec4 vCol;
uniform float uOutputScale;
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
  } else if (uMode == 3) {
    vec2 p = vUV*2.0-1.0;
    vec4 billow = texture(uNoise,vUV*.62+vCol.rg);
    float r = length(p)+.42*(billow.r-.5);
    a = (1.0-smoothstep(.17,1.0,r))*(.32+billow.r);
    frag = vec4(vCol.rgb*(1.12-.38*p.y+.35*(billow.g-.5))*uOutputScale,a*vCol.a);
    return;
  } else {
    float d = length(vUV * 2.0 - 1.0);
    if (d > 1.0) discard;
    a = exp(-d * d * 3.2) * (1.0 - d * d * 0.55);
  }
  frag = vec4(vCol.rgb*uOutputScale, vCol.a * a);
}`;

export const POST_VS = `#version 300 es
layout(location=0) in vec2 aXY;
out vec2 uv;
void main() {
  uv = aXY*.5+.5;
  gl_Position = vec4(aXY,0.0,1.0);
}`;

export const BLOOM_FS = `#version 300 es
precision highp float;
uniform sampler2D uScene;
uniform float uOutputScale;
in vec2 uv;
out vec4 frag;
vec3 bright(vec2 offset) {
  vec3 c = texture(uScene,uv+offset).rgb;
  float peak = max(c.r,max(c.g,c.b));
  return c*max(0.0,1.0-1.08*uOutputScale/max(.0001,peak));
}
void main() {
  vec2 d = 1.0/vec2(textureSize(uScene,0));
  frag = vec4((bright(d)+bright(-d)+bright(vec2(d.x,-d.y))+bright(vec2(-d.x,d.y)))*.25,1.0);
}`;

export const POST_FS = `#version 300 es
precision highp float;
uniform sampler2D uScene, uBloom;
uniform float uOutputScale, uVignette, uFlash, uTime;
uniform vec4 uHeat;
in vec2 uv;
out vec4 frag;
void main() {
  vec2 d = 1.38/vec2(textureSize(uBloom,0));
  vec3 glow = .28*texture(uBloom,uv).rgb;
  glow += .18*(texture(uBloom,uv+d).rgb+texture(uBloom,uv-d).rgb
    +texture(uBloom,uv+vec2(d.x,-d.y)).rgb+texture(uBloom,uv+vec2(-d.x,d.y)).rgb);
  vec2 heat = (uv-uHeat.xy)*uHeat.zw;
  float wave = max(0.0,1.0-dot(heat,heat))*step(.001,uHeat.z);
  vec2 shift = vec2(sin(uv.y*360.0+uTime*24.0),cos(uv.x*224.0-uTime*31.0));
  vec3 c = (texture(uScene,uv+wave*.0025*shift).rgb+.34*glow)/uOutputScale;
  c = min(c,vec3(30.0))*.92+uFlash*vec3(1.0,.83,.56);
  c = (c*(2.51*c+.03))/(c*(2.43*c+.59)+.14);
  vec2 q = 2.0*uv-1.0;
  c = (c-.18)*1.036+.18;
  c *= 1.0-uVignette*smoothstep(.36,1.95,dot(q,q));
  frag = vec4(pow(clamp(c,0.0,1.0),vec3(1.0/2.2)),1.0);
}`;
