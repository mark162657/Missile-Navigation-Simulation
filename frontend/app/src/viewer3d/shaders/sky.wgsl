// Physical linear-HDR atmospheric sky dome with mipmapped noise-atlas cumulus + cirrus deck,
// sunlit cloud fringes, Mie scattering halo, and blooming solar disc.

struct SkyUniforms {
    cam_f_tan: vec4<f32>,   // xyz = camera forward, w = tan(fov_y / 2)
    cam_r_asp: vec4<f32>,   // xyz = camera right,   w = aspect
    cam_u_time: vec4<f32>,  // xyz = camera up,      w = elapsed time (s)
    sun_int: vec4<f32>,     // xyz = normalized sun, w = sun intensity
    zenith: vec4<f32>,      // rgb = zenith sky color (linear)
    horizon: vec4<f32>,     // rgb = horizon sky color (linear)
    sun_tint: vec4<f32>,    // rgb = warm horizon/sun scatter tint (linear)
};

@group(0) @binding(0)
var<uniform> u: SkyUniforms;
@group(0) @binding(1)
var noise_tex: texture_2d<f32>;
@group(0) @binding(2)
var noise_sampler: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ray_dir: vec3<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
    var xy = vec2<f32>(-1.0, -1.0);
    if (idx == 1u) {
        xy = vec2<f32>(3.0, -1.0);
    } else if (idx == 2u) {
        xy = vec2<f32>(-1.0, 3.0);
    }
    var out: VsOut;
    out.pos = vec4<f32>(xy, 0.0, 1.0);
    out.ray_dir = u.cam_f_tan.xyz
        + u.cam_r_asp.xyz * (xy.x * u.cam_f_tan.w * u.cam_r_asp.w)
        + u.cam_u_time.xyz * (xy.y * u.cam_f_tan.w);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let d = normalize(in.ray_dir);
    let sun = normalize(u.sun_int.xyz);
    let sun_int = u.sun_int.w;
    let time = u.cam_u_time.w;
    let mu = clamp(dot(d, sun), 0.0, 1.0);
    let z = max(0.0, d.z);

    let horizon_col = mix(u.horizon.rgb, u.sun_tint.rgb, pow(mu, 5.0) * 0.76 * clamp(sun_int, 0.25, 1.25));
    let mid_sky = mix(u.horizon.rgb * vec3<f32>(0.18, 0.40, 0.65), u.zenith.rgb * 2.6, 0.35);
    var sky = mix(horizon_col, mid_sky, smoothstep(0.0, 0.46, sqrt(z)));
    sky = mix(sky, u.zenith.rgb, smoothstep(0.09, 1.0, z));
    sky = mix(sky, vec3<f32>(0.062, 0.093, 0.087), smoothstep(0.0, 0.22, -d.z));

    // Layered cumulus + high cirrus clouds driven by the periodic noise+gradient atlas
    let ray = d.xy / (z + 0.105);
    let uv = ray * 0.35 + vec2<f32>(0.003, 0.0008) * time;
    let lower = textureSample(noise_tex, noise_sampler, uv);
    let upper = textureSample(noise_tex, noise_sampler, ray * vec2<f32>(0.37, 0.94) - vec2<f32>(0.0009, 0.0016) * time).r;
    let turbulence = textureSample(noise_tex, noise_sampler, uv * 3.71 + vec2<f32>(lower.r * 0.11)).r;
    let density = lower.r * 0.74 + turbulence * 0.26;
    let cloud = smoothstep(0.45, 0.68, density) * smoothstep(0.015, 0.19, z);
    let fringe = smoothstep(0.42, 0.56, density) * (1.0 - smoothstep(0.56, 0.72, density));
    let light = clamp(0.55 + dot(lower.gb - vec2<f32>(0.5), sun.xy) * 1.67 + 0.29 * turbulence, 0.0, 1.0);
    let shadow_tint = mix(vec3<f32>(0.12, 0.16, 0.24), u.horizon.rgb * 0.42, 0.5);
    let lit_tint = mix(vec3<f32>(1.15, 1.18, 1.24), u.sun_tint.rgb * 1.16, clamp(sun_int, 0.2, 1.1));
    var vapour = mix(shadow_tint, lit_tint, light);
    vapour += u.sun_tint.rgb * 0.78 * fringe * (0.39 + 3.7 * pow(mu, 9.0)) * sun_int;

    sky = mix(sky, mix(u.horizon.rgb * 1.3, vec3<f32>(0.86, 0.94, 1.13), 0.5), smoothstep(0.52, 0.73, upper) * 0.36 * smoothstep(0.03, 0.21, z));
    sky = mix(sky, vapour, cloud * 0.96);

    // Mie halo + HDR solar disc (triggers smooth post-process bloom!)
    sky += u.sun_tint.rgb * 0.85 * (
        0.32 * pow(mu, 11.0)
        + 1.36 * pow(mu, 270.0)
        + 9.0 * smoothstep(0.99991, 0.999977, mu)
    ) * (1.0 - 0.85 * cloud) * sun_int;

    return vec4<f32>(max(sky, vec3<f32>(0.0)), 1.0);
}
