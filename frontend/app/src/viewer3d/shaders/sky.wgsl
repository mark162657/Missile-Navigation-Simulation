// Physical atmospheric Rayleigh/Mie sky dome with drifting high-altitude clouds.

struct SkyUniforms {
    cam_f_tan: vec4<f32>,   // xyz = camera forward, w = tan(fov_y / 2)
    cam_r_asp: vec4<f32>,   // xyz = camera right,   w = aspect
    cam_u_time: vec4<f32>,  // xyz = camera up,      w = elapsed time (s)
    sun_int: vec4<f32>,     // xyz = normalized sun, w = sun intensity
    zenith: vec4<f32>,      // rgb = zenith sky color
    horizon: vec4<f32>,     // rgb = horizon sky color
    sun_tint: vec4<f32>,    // rgb = warm horizon/sun scatter tint
};

@group(0) @binding(0)
var<uniform> u: SkyUniforms;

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

fn hash21(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453123);
}

fn noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let s = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i), hash21(i + vec2<f32>(1.0, 0.0)), s.x),
        mix(hash21(i + vec2<f32>(0.0, 1.0)), hash21(i + vec2<f32>(1.0, 1.0)), s.x),
        s.y,
    );
}

fn fbm_clouds(p_in: vec2<f32>) -> f32 {
    var p = p_in;
    var v = 0.0;
    var a = 0.5;
    let rot = mat2x2<f32>(0.8, 0.6, -0.6, 0.8);
    for (var i = 0; i < 5; i = i + 1) {
        v += a * noise2(p);
        p = rot * p * 2.04 + vec2<f32>(7.6, 3.1);
        a *= 0.5;
    }
    return v;
}

fn aces_tonemap(c: vec3<f32>) -> vec3<f32> {
    return clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dir = normalize(in.ray_dir);
    let sun = normalize(u.sun_int.xyz);
    let sun_dot = max(dot(dir, sun), 0.0);

    let horizon_warm = mix(u.horizon.rgb, u.sun_tint.rgb, pow(sun_dot, 3.5) * 0.48);
    let mid_sky = mix(u.horizon.rgb, u.zenith.rgb, 0.45);
    let below_col = u.horizon.rgb * 0.42;

    var color: vec3<f32>;
    if (dir.z >= 0.0) {
        let t1 = pow(dir.z, 0.42);
        let t2 = pow(dir.z, 0.88);
        color = mix(horizon_warm, mid_sky, t1);
        color = mix(color, u.zenith.rgb, t2);
    } else {
        color = mix(horizon_warm, below_col, clamp(-dir.z * 7.0, 0.0, 1.0));
    }

    // Layered sunlit cirrus / cumulus deck
    if (dir.z > 0.015) {
        let plane = dir.xy / (dir.z + 0.17) * 2.3 + vec2<f32>(u.cam_u_time.w * 0.0045, u.cam_u_time.w * 0.002);
        let c1 = fbm_clouds(plane);
        let c2 = fbm_clouds(plane * 2.1 + vec2<f32>(4.2, -2.7));
        var density = smoothstep(0.47, 0.76, c1 * 0.74 + c2 * 0.26);
        density *= smoothstep(0.015, 0.16, dir.z) * (1.0 - smoothstep(0.65, 0.98, dir.z) * 0.35);
        let cloud_col = mix(u.horizon.rgb * 1.08, u.sun_tint.rgb * 1.25, 0.35 + pow(sun_dot, 2.5) * 0.65);
        color = mix(color, cloud_col, density * 0.58);
    }

    // Mie solar glow + crisp solar disc
    color += u.sun_tint.rgb * pow(sun_dot, 12.0) * 0.24 * u.sun_int.w;
    color += vec3<f32>(1.0, 0.94, 0.80) * pow(sun_dot, 140.0) * 0.48 * u.sun_int.w;
    color += vec3<f32>(1.0, 0.97, 0.90) * pow(sun_dot, 1800.0) * 4.2 * u.sun_int.w;

    let mapped = pow(aces_tonemap(color), vec3<f32>(1.0 / 2.2));
    return vec4<f32>(mapped, 1.0);
}
