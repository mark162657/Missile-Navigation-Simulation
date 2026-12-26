// HDR post-process + blit into egui's render pass:
// 5-tap bloom upsample, exhaust heat shimmer, impact flash, ACES filmic tone map,
// subtle contrast curve, vignette, and display transfer handling.

struct BlitUniforms {
    // x = target_is_srgb (0/1), y = vignette, z = flash, w = elapsed time (s)
    flags: vec4<f32>,
    // xy = exhaust screen uv (0..1, top-down), zw = (aspect/radius, 1/radius) or 0 when inactive
    heat: vec4<f32>,
};

@group(0) @binding(0)
var scene_tex: texture_2d<f32>;
@group(0) @binding(1)
var bloom_tex: texture_2d<f32>;
@group(0) @binding(2)
var src_sampler: sampler;
@group(0) @binding(3)
var<uniform> u: BlitUniforms;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
    var xy = vec2<f32>(-1.0, -1.0);
    var uv = vec2<f32>(0.0, 1.0);
    if (idx == 1u) {
        xy = vec2<f32>(3.0, -1.0);
        uv = vec2<f32>(2.0, 1.0);
    } else if (idx == 2u) {
        xy = vec2<f32>(-1.0, 3.0);
        uv = vec2<f32>(0.0, -1.0);
    }
    var out: VsOut;
    out.pos = vec4<f32>(xy, 0.0, 1.0);
    out.uv = uv;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let b_dims = vec2<f32>(textureDimensions(bloom_tex, 0));
    let d = 1.38 / max(b_dims, vec2<f32>(1.0));
    var glow = 0.28 * textureSample(bloom_tex, src_sampler, in.uv).rgb;
    glow += 0.18 * (
        textureSample(bloom_tex, src_sampler, in.uv + d).rgb
        + textureSample(bloom_tex, src_sampler, in.uv - d).rgb
        + textureSample(bloom_tex, src_sampler, in.uv + vec2<f32>(d.x, -d.y)).rgb
        + textureSample(bloom_tex, src_sampler, in.uv + vec2<f32>(-d.x, d.y)).rgb
    );

    let time = u.flags.w;
    let heat_d = (in.uv - u.heat.xy) * u.heat.zw;
    let wave = max(0.0, 1.0 - dot(heat_d, heat_d)) * step(0.001, u.heat.z);
    let shift = vec2<f32>(
        sin(in.uv.y * 360.0 + time * 24.0),
        cos(in.uv.x * 224.0 - time * 31.0),
    );
    let uv_warped = clamp(in.uv + wave * 0.0025 * shift, vec2<f32>(0.0005), vec2<f32>(0.9995));

    var c = max(textureSample(scene_tex, src_sampler, uv_warped).rgb, vec3<f32>(0.0)) + 0.34 * max(glow, vec3<f32>(0.0));
    c = min(c, vec3<f32>(30.0)) * 0.92 + u.flags.z * vec3<f32>(1.0, 0.83, 0.56);
    // ACES Filmic tone mapping (Narkowicz fit)
    c = (c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14);
    // Subtle contrast curve & vignette matching web2
    let q = 2.0 * in.uv - vec2<f32>(1.0);
    c = (c - vec3<f32>(0.18)) * 1.036 + vec3<f32>(0.18);
    c *= 1.0 - u.flags.y * smoothstep(0.36, 1.95, dot(q, q));
    c = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));

    // When rendering into an sRGB swapchain, the GPU encodes linear -> sRGB automatically.
    // When rendering into a linear Rgba8Unorm target, apply gamma 2.2 encoding here.
    if (u.flags.x < 0.5) {
        c = pow(c, vec3<f32>(1.0 / 2.2));
    }
    return vec4<f32>(c, 1.0);
}
