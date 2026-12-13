// 3D depth-tested ribbons (planned/flown/EKF trajectories, contrails, AGL line)
// and volumetric billboard sprites (smoke, fireball, ground shadow, blast-radius & AGL rings).

struct EffectUniforms {
    vp: mat4x4<f32>,
    mode_pad: vec4<f32>, // x = mode: 0=ribbon, 1=soft radial puff, 2=crisp ring
};

@group(0) @binding(0)
var<uniform> u: EffectUniforms;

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
    var a = in.col.a;
    if (mode == 1) {
        let d = length(in.uv * 2.0 - vec2<f32>(1.0));
        if (d > 1.0) { discard; }
        a *= exp(-d * d * 3.1) * (1.0 - d * d * 0.55);
    } else if (mode == 2) {
        let d = length(in.uv * 2.0 - vec2<f32>(1.0));
        if (d > 1.0) { discard; }
        let ring = smoothstep(0.76, 0.90, d) * (1.0 - smoothstep(0.93, 1.0, d));
        let center_glow = exp(-d * d * 18.0) * 0.22;
        a *= clamp(ring + center_glow, 0.0, 1.0);
    }
    if (a < 0.004) { discard; }
    return vec4<f32>(in.col.rgb, a);
}
