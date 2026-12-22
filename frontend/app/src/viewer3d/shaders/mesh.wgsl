// GGX PBR shader for the Tomahawk airframe, folding wings, Mk-111 booster, and emissive plumes.

struct MeshUniforms {
    vp: mat4x4<f32>,
    model: mat4x4<f32>,
    sun_dir: vec4<f32>,    // xyz = sun
    cam_pos: vec4<f32>,    // xyz = camera eye
    fog_col_dens: vec4<f32>,
    sun_col: vec4<f32>,
    params: vec4<f32>,     // x = emissive, y = alpha, z = roughness, w = metallic
    light_pos_rad: vec4<f32>,
    light_col: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u: MeshUniforms;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) col: vec3<f32>,
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) local_p: vec3<f32>,
    @location(2) nrm: vec3<f32>,
    @location(3) col: vec3<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    let w = u.model * vec4<f32>(in.pos, 1.0);
    let n3 = mat3x3<f32>(u.model[0].xyz, u.model[1].xyz, u.model[2].xyz) * in.nrm;
    var out: VsOut;
    out.clip = u.vp * w;
    out.world = w.xyz;
    out.local_p = in.pos;
    out.nrm = normalize(n3);
    out.col = in.col;
    return out;
}

const PI: f32 = 3.14159265;

fn aces_tonemap(c: vec3<f32>) -> vec3<f32> {
    return clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let emissive = u.params.x;
    let alpha = u.params.y;
    if (emissive > 0.9) {
        let glow = pow(aces_tonemap(in.col * 2.4), vec3<f32>(1.0 / 2.2));
        return vec4<f32>(glow, alpha);
    }

    let n = normalize(in.nrm);
    let sun = normalize(u.sun_dir.xyz);
    let to_cam = u.cam_pos.xyz - in.world;
    let dist_eye = length(to_cam);
    let view = to_cam / max(dist_eye, 1e-4);

    // Subtle fuselage panel rings
    let ring = abs(fract(in.local_p.x * 0.85 + 0.2) - 0.5);
    let seam = 1.0 - smoothstep(0.005, 0.016, ring);
    var base = pow(max(in.col, vec3<f32>(0.0)), vec3<f32>(2.2)) * (1.0 - seam * 0.16);

    let rough = clamp(mix(u.params.z, 0.65, seam), 0.12, 0.96);
    let metallic = u.params.w;

    let half_v = normalize(view + sun);
    let nv = max(dot(n, view), 0.001);
    let nl = max(dot(n, sun), 0.0);
    let nh = max(dot(n, half_v), 0.0);
    let vh = max(dot(view, half_v), 0.0);

    let a = rough * rough;
    let a2 = a * a;
    let denom = nh * nh * (a2 - 1.0) + 1.0;
    let d_term = a2 / max(PI * denom * denom, 0.0001);
    let k_g = (rough + 1.0) * (rough + 1.0) / 8.0;
    let g_term = (nv / (nv * (1.0 - k_g) + k_g)) * (nl / (nl * (1.0 - k_g) + k_g));
    let f0 = mix(vec3<f32>(0.04), base, metallic);
    let f_term = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - vh, 5.0);

    let spec = d_term * g_term * f_term / max(4.0 * nv * nl, 0.001);
    let diff = (vec3<f32>(1.0) - f_term) * (1.0 - metallic) * base / PI;
    let direct = (diff + spec) * u.sun_col.rgb * nl * 2.4;

    let hemi = n.z * 0.5 + 0.5;
    let amb = mix(vec3<f32>(0.18, 0.18, 0.19), vec3<f32>(0.52, 0.66, 0.88), hemi);
    let rim = vec3<f32>(0.36, 0.52, 0.74) * pow(1.0 - nv, 3.2) * 0.45;

    var color = direct + base * amb * 0.65 + rim;

    if (u.light_pos_rad.w > 0.0) {
        let to_l = u.light_pos_rad.xyz - in.world;
        let ld = length(to_l);
        if (ld < u.light_pos_rad.w) {
            let att = pow(1.0 - ld / u.light_pos_rad.w, 2.0);
            color += base * u.light_col.rgb * att * 2.2;
        }
    }

    let far_d = max(0.0, dist_eye - 12000.0);
    let fog_arg = far_d * u.fog_col_dens.w * 0.45;
    if (fog_arg > 1e-5) {
        let fog = 1.0 - exp(-pow(fog_arg, 1.15));
        color = mix(color, u.fog_col_dens.rgb, clamp(fog, 0.0, 0.22));
    }

    let mapped = pow(aces_tonemap(color), vec3<f32>(1.0 / 2.2));
    return vec4<f32>(mapped, alpha);
}
