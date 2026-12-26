// Linear-HDR GGX PBR shader for the BGM-109E Tomahawk Block V / Va airframe,
// 3D airfoil wings, 3-fin inverted-Y tail, Mk 135 booster, and emissive plumes/shock diamonds.
// Supports both US Navy Block Vb Haze Gray (FS 36375) and 2026 Block Va Stealth Black coatings.

struct MeshUniforms {
    vp: mat4x4<f32>,
    model: mat4x4<f32>,
    sun_dir: vec4<f32>,      // xyz = sun
    cam_pos: vec4<f32>,      // xyz = camera eye
    fog_col_dens: vec4<f32>, // rgb = horizon tint, w = fog density
    sun_col: vec4<f32>,      // rgb = linear sun radiance
    params: vec4<f32>,       // x = emissive, y = alpha, z = spec (0..1), w = material (0=flame, 1=wing/fin, 3=airframe, 5=booster; +10 for Block Va Stealth Black)
    light_pos_rad: vec4<f32>,
    light_col: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u: MeshUniforms;
@group(1) @binding(0)
var paint_tex: texture_2d<f32>;
@group(1) @binding(1)
var paint_sampler: sampler;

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

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let emissive = u.params.x;
    let alpha = u.params.y;
    let spec_param = u.params.z;
    let mat_raw = i32(round(u.params.w));
    let stealth_black = mat_raw >= 10;
    let material = select(mat_raw, mat_raw - 10, stealth_black);

    // Cylindrical livery mapping across the 5.56m fuselage (unconditional for WGSL uniform flow)
    let paint_uv = vec2<f32>(
        (in.local_p.x + 2.75) / 5.75,
        atan2(in.local_p.z, in.local_p.y + 1e-7) / (2.0 * PI) + 0.5,
    );
    let paint = textureSample(paint_tex, paint_sampler, paint_uv);

    if (emissive > 0.95) {
        return vec4<f32>(max(in.col * 3.6, vec3<f32>(0.0)), alpha);
    }

    var n = normalize(in.nrm);
    let sun = normalize(u.sun_dir.xyz);
    let to_cam = u.cam_pos.xyz - in.world;
    let dist_eye = max(0.001, length(to_cam));
    let view = to_cam / dist_eye;

    if (dot(n, view) < 0.0) {
        n = -n;
    }

    var base = max(in.col, vec3<f32>(0.0));
    base *= base;
    var roughness = clamp(0.88 - spec_param * 0.85, 0.16, 0.96);
    var metallic = 0.0;

    if (material == 1 || material == 3 || material == 5) {
        let phase = in.local_p.x * 1.15 + 0.12;
        let aa = clamp(fwidth(phase), 0.001, 0.5);
        let seam = (1.0 - smoothstep(0.002, 0.005 + aa, abs(fract(phase) - 0.5))) * min(1.0, 0.016 / aa);

        // 2026 Block Va Maritime Strike Tomahawk glossy low-observable black coating
        // (keeps yellow ordnance bands, white booster & dark cavities intact!)
        if (stealth_black && material != 5) {
            let is_band = (in.col.r - in.col.b) > 0.35;
            if (!is_band) {
                base = mix(vec3<f32>(0.014, 0.016, 0.020), base * 0.16, 0.28);
            }
            metallic = 0.24;
            roughness = 0.19 + 0.22 * seam;
        } else {
            metallic = select(0.32, 0.22, material == 5);
            roughness = select(0.34, 0.38, material == 5) + 0.24 * seam;
        }

        base *= 1.0 - 0.52 * seam;

        // Cylindrical stenciling & panel-rivet detailing on the fuselage cylinder
        if (material == 3) {
            let r_cyl = length(in.local_p.yz);
            let on_hull = smoothstep(0.14, 0.21, r_cyl) * step(in.local_p.x, 2.38);
            let p_lin = paint.rgb * paint.rgb;
            let p_alpha = paint.a * on_hull;
            base = mix(base, p_lin, p_alpha);
            roughness += 0.14 * p_alpha;
        }

        // Heat-blued titanium aft exhaust ring (excluding white Mk 135 booster exterior)
        if (in.local_p.x < -2.48 && material == 3) {
            let tint = 0.5 + 0.5 * sin(in.local_p.x * 48.0 + in.local_p.z * 7.0);
            base = mix(base, mix(vec3<f32>(0.07, 0.09, 0.15), vec3<f32>(0.30, 0.15, 0.06), tint), 0.62);
            metallic = 0.78;
            roughness = 0.23;
        }
    }

    let half_v = normalize(view + sun);
    let nv = max(dot(n, view), 0.001);
    let nl = max(dot(n, sun), 0.0);
    let nh = max(dot(n, half_v), 0.0);
    let vh = max(dot(view, half_v), 0.0);

    let a = roughness * roughness;
    let a2 = a * a;
    let denom = nh * nh * (a2 - 1.0) + 1.0;
    let d_term = a2 / max(PI * denom * denom, 0.0001);
    let k_g = (roughness + 1.0) * (roughness + 1.0) / 8.0;
    let g_term = (nv / (nv * (1.0 - k_g) + k_g)) * (nl / (nl * (1.0 - k_g) + k_g));
    let f0 = mix(vec3<f32>(0.04), base, metallic);
    let f_term = f0 + (vec3<f32>(1.0) - f0) * pow(max(0.0, 1.0 - vh), 5.0);

    let spec = d_term * g_term * f_term / max(4.0 * nv * nl, 0.001);
    let diff = (vec3<f32>(1.0) - f_term) * (1.0 - metallic) * base / PI;
    let direct = (diff + spec) * u.sun_col.rgb * nl;

    let hemi = n.z * 0.5 + 0.5;
    let amb_sky = mix(vec3<f32>(0.16, 0.15, 0.14), vec3<f32>(0.48, 0.64, 0.88), hemi);
    let rim_boost = select(1.0, 1.45, stealth_black);
    let rim = vec3<f32>(0.30, 0.45, 0.66) * pow(max(0.0, 1.0 - nv), 3.4) * (0.28 + spec_param * 0.72) * rim_boost;

    var color = direct + base * amb_sky * 0.68 + rim;

    if (u.light_pos_rad.w > 0.0) {
        let to_l = u.light_pos_rad.xyz - in.world;
        let ld = length(to_l);
        if (ld < u.light_pos_rad.w) {
            let att = pow(1.0 - ld / u.light_pos_rad.w, 2.0);
            let lnl = max(dot(n, to_l / max(ld, 1e-3)), 0.15);
            color += base * u.light_col.rgb * att * lnl * 2.4;
        }
    }

    color = mix(color, in.col * 3.6, emissive);
    return vec4<f32>(max(color, vec3<f32>(0.0)), alpha);
}
