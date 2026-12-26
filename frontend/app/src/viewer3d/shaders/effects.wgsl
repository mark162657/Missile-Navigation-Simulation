// Linear-HDR 3D depth-tested ribbons (planned/flown/EKF/contrails/AGL)
// and volumetric billboard sprites:
//   mode 0 = ribbon (sRGB->linear squared color)
//   mode 1 = soft radial puff (nozzle glow / flash / ground shadow / sparks)
//   mode 2 = crisp ring (shockwave / blast radius / AGL reticle)
//   mode 3 = billowing noise-atlas smoke (booster plume / blast dust / smoke column)
//   mode 4 = vertical tactical beacon beam

struct EffectUniforms {
    vp: mat4x4<f32>,
    mode_pad: vec4<f32>, // x = mode (0..4)
};

@group(0) @binding(0)
var<uniform> u: EffectUniforms;
@group(1) @binding(0)
var noise_tex: texture_2d<f32>;
@group(1) @binding(1)
var noise_sampler: sampler;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) col: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) col: vec4<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    out.clip = u.vp * vec4<f32>(in.pos, 1.0);
    out.uv = in.uv;
    out.col = in.col;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let mode = i32(round(u.mode_pad.x));
    // Sample noise unconditionally for WGSL uniform control flow
    let billow = textureSample(noise_tex, noise_sampler, in.uv * 0.62 + in.col.rg);

    if (mode == 0) {
        if (in.col.a < 0.004) { discard; }
        return vec4<f32>(in.col.rgb * in.col.rgb, in.col.a);
    }

    if (mode == 3) {
        let p = in.uv * 2.0 - vec2<f32>(1.0);
        let r = length(p) + 0.42 * (billow.r - 0.5);
        let a = (1.0 - smoothstep(0.17, 1.0, r)) * (0.32 + billow.r) * in.col.a;
        if (a < 0.004) { discard; }
        let rgb = in.col.rgb * (1.12 - 0.38 * p.y + 0.35 * (billow.g - 0.5));
        return vec4<f32>(max(rgb, vec3<f32>(0.0)), a);
    }

    var a = in.col.a;
    if (mode == 1) {
        let d = length(in.uv * 2.0 - vec2<f32>(1.0));
        if (d > 1.0) { discard; }
        a *= exp(-d * d * 3.2) * (1.0 - d * d * 0.55);
    } else if (mode == 2) {
        let d = length(in.uv * 2.0 - vec2<f32>(1.0));
        if (d > 1.0) { discard; }
        let ring = smoothstep(0.72, 0.90, d) * (1.0 - smoothstep(0.92, 1.0, d));
        let inner = exp(-d * d * 14.0) * 0.35;
        a *= clamp(ring + inner, 0.0, 1.0);
    } else if (mode == 4) {
        let dx = abs(in.uv.x * 2.0 - 1.0);
        a *= pow(max(0.0, 1.0 - dx), 2.2) * (1.0 - in.uv.y);
    }
    if (a < 0.004) { discard; }
    return vec4<f32>(max(in.col.rgb, vec3<f32>(0.0)), a);
}
