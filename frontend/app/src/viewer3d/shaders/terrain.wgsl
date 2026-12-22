// High-craft satellite-draped 3D terrain + realistic animated Fresnel ocean/sea shader.
// Supports 4 visual modes:
//   0 = Satellite Drape (Esri imagery + DEM relief shading + realistic ocean water)
//   1 = Hybrid (Satellite + crisp topographic contours + enhanced relief)
//   2 = Topo Relief (Offline cartographic arid/alpine terrain + ocean blue + contours)
//   3 = Tactical Dark (Dark engineering elevation contours)

struct TerrainUniforms {
    vp: mat4x4<f32>,
    cam_pos_exag: vec4<f32>,  // xyz = cam_pos, w = v_exag
    sun_dir_time: vec4<f32>,  // xyz = sun dir, w = elapsed time (s)
    fog_col_dens: vec4<f32>,  // rgb = fog color, w = fog density
    sun_col_amb: vec4<f32>,   // rgb = sun color, w = ambient boost
    light_pos_rad: vec4<f32>, // xyz = dynamic light pos, w = radius
    light_col: vec4<f32>,     // rgb = dynamic light color
    merc_bounds: vec4<f32>,   // x = mx0, y = my0, z = 1/(mx1-mx0), w = 1/(my1-my0)
    elev_params: vec4<f32>,   // x = z_min, y = z_max, z = contour_step, w = has_sat_tex
    mode_flags: vec4<f32>,    // x = mode (0..3), y = contours (0/1), z = is_apron (0/1), w = water_level_bias
};

@group(0) @binding(0)
var<uniform> u: TerrainUniforms;

@group(1) @binding(0)
var sat_tex: texture_2d<f32>;
@group(1) @binding(1)
var sat_sampler: sampler;

struct VsIn {
    @location(0) pos: vec3<f32>,          // ENU meters (unscaled Z)
    @location(1) nrm_unscaled: vec3<f32>, // DEM normal at v_exag = 1.0
    @location(2) uv_merc: vec2<f32>,      // normalized Web Mercator (0..1)
    @location(3) elev_water: vec2<f32>,   // x = true elev (m), y = DEM water_mask (0..1)
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) uv_merc: vec2<f32>,
    @location(3) elev_water: vec2<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    let exag = u.cam_pos_exag.w;
    let world = vec3<f32>(in.pos.x, in.pos.y, in.pos.z * exag);
    // Exact normal transform under vertical scaling (1, 1, exag): inverse transpose scales z by 1/exag,
    // equivalently scales (nx, ny) by exag before normalizing.
    let nrm = normalize(vec3<f32>(in.nrm_unscaled.x * exag, in.nrm_unscaled.y * exag, in.nrm_unscaled.z));

    var out: VsOut;
    out.clip = u.vp * vec4<f32>(world, 1.0);
    out.world = world;
    out.nrm = nrm;
    out.uv_merc = in.uv_merc;
    out.elev_water = in.elev_water;
    return out;
}

const PI: f32 = 3.14159265;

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

fn fbm4(p_in: vec2<f32>) -> f32 {
    var p = p_in;
    var v = 0.0;
    var a = 0.5;
    let rot = mat2x2<f32>(0.8, 0.6, -0.6, 0.8);
    for (var i = 0; i < 4; i = i + 1) {
        v += a * noise2(p);
        p = rot * p * 2.03 + vec2<f32>(13.7, 9.2);
        a *= 0.5;
    }
    return v;
}

fn aces_tonemap(c: vec3<f32>) -> vec3<f32> {
    return clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let sun = normalize(u.sun_dir_time.xyz);
    let time = u.sun_dir_time.w;
    let to_cam = u.cam_pos_exag.xyz - in.world;
    let dist_eye = length(to_cam);
    let view = to_cam / max(dist_eye, 1e-4);

    var n = normalize(in.nrm);
    let elev_m = in.elev_water.x;
    var water_mask = clamp(in.elev_water.y, 0.0, 1.0);
    let mode = i32(round(u.mode_flags.x));
    let show_contours = u.mode_flags.y > 0.5;
    let is_apron = u.mode_flags.z > 0.5;

    // Sample satellite imagery with exact Web Mercator UVs (always sampled uniformly for WGSL control flow)
    let sat_uv = vec2<f32>(
        (in.uv_merc.x - u.merc_bounds.x) * u.merc_bounds.z,
        (in.uv_merc.y - u.merc_bounds.y) * u.merc_bounds.w,
    );
    let sat_sample = textureSample(sat_tex, sat_sampler, clamp(sat_uv, vec2<f32>(0.002), vec2<f32>(0.998)));
    let has_sat = (u.elev_params.w > 0.5)
        && !is_apron
        && sat_uv.x >= 0.001 && sat_uv.x <= 0.999
        && sat_uv.y >= 0.001 && sat_uv.y <= 0.999
        && sat_sample.a > 0.5;

    let slope = 1.0 - clamp(n.z, 0.0, 1.0);

    // Enhance water detection using satellite color on flat terrain (catches inland lakes & coastal bays too!)
    if (has_sat && slope < 0.045) {
        let sc = sat_sample.rgb;
        let lum = dot(sc, vec3<f32>(0.299, 0.587, 0.114));
        let blue_dom = (sc.b - sc.r) > 0.045 && sc.b >= sc.g * 0.92 && lum < 0.44;
        let dark_water = lum < 0.17 && sc.b >= sc.r * 1.05 && elev_m < 40.0;
        if (blue_dom || dark_water) {
            water_mask = max(water_mask, smoothstep(0.045, 0.01, slope) * 0.92);
        }
    }

    // Horizon apron beyond the DEM edge (smoothly blends into far sky horizon without fogging the DEM)
    if (is_apron) {
        let m = fbm4(in.world.xy * 0.00018);
        let sea_apron = mix(vec3<f32>(0.08, 0.12, 0.16), vec3<f32>(0.13, 0.17, 0.19), m);
        let land_apron = mix(vec3<f32>(0.24, 0.21, 0.16), vec3<f32>(0.34, 0.29, 0.22), m);
        let inland = smoothstep(5.0, 80.0, u.elev_params.x);
        let base_apron = mix(sea_apron, land_apron, inland);
        let ray_dir = -view;
        let sun_align = max(dot(ray_dir, sun), 0.0);
        let fog_tint = mix(u.fog_col_dens.rgb, vec3<f32>(0.96, 0.84, 0.66), pow(sun_align, 4.5) * 0.35);
        let cam_h = max(abs(u.cam_pos_exag.z - u.elev_params.x), 8000.0);
        let edge_fade = smoothstep(max(cam_h * 3.2, 220000.0), max(cam_h * 10.5, 1150000.0), dist_eye);
        let col = mix(base_apron, fog_tint, clamp(edge_fade, 0.0, 0.92));
        return vec4<f32>(pow(aces_tonemap(col), vec3<f32>(1.0 / 2.2)), 1.0);
    }

    // Procedural micro-detail normal for close-up land crispness
    let detail_fade = 1.0 - smoothstep(1800.0, 22000.0, dist_eye);
    let eps = 24.0;
    let dnx = noise2((in.world.xy + vec2<f32>(eps, 0.0)) * 0.0075) - noise2((in.world.xy - vec2<f32>(eps, 0.0)) * 0.0075);
    let dny = noise2((in.world.xy + vec2<f32>(0.0, eps)) * 0.0075) - noise2((in.world.xy - vec2<f32>(0.0, eps)) * 0.0075);
    let land_n = normalize(n + vec3<f32>(dnx, dny, 0.0) * 0.24 * detail_fade);

    // Offline / fallback natural earth palette (NEVER green grass for sea level!)
    let z_land_min = max(0.0, u.elev_params.x);
    let z_span = max(120.0, u.elev_params.y - z_land_min);
    let h_norm = clamp((elev_m - z_land_min) / z_span, 0.0, 1.0);
    let macro_n = fbm4(in.world.xy * 0.00045);
    let mid_n = fbm4(in.world.xy * 0.0028);
    let fine_n = noise2(in.world.xy * 0.018);

    let coastal_sand = pow(mix(vec3<f32>(0.48, 0.44, 0.34), vec3<f32>(0.36, 0.38, 0.28), macro_n), vec3<f32>(2.2));
    let arid_plateau = pow(mix(vec3<f32>(0.44, 0.38, 0.29), vec3<f32>(0.54, 0.45, 0.34), mid_n), vec3<f32>(2.2));
    let highland_rock = pow(mix(vec3<f32>(0.31, 0.29, 0.27), vec3<f32>(0.47, 0.43, 0.39), mid_n), vec3<f32>(2.2));
    let alpine_snow = pow(vec3<f32>(0.85, 0.88, 0.92), vec3<f32>(2.2));

    let rock_mask = smoothstep(0.07, 0.26, slope);
    let snow_mask = smoothstep(0.76, 0.94, h_norm + (macro_n - 0.5) * 0.12) * (1.0 - smoothstep(0.24, 0.46, slope)) * step(1800.0, elev_m);

    var proc_land = mix(coastal_sand, arid_plateau, smoothstep(0.04, 0.48, h_norm + (macro_n - 0.5) * 0.15));
    proc_land = mix(proc_land, highland_rock, rock_mask * 0.85);
    proc_land = mix(proc_land, alpine_snow, snow_mask * 0.86);
    proc_land *= mix(0.86, 1.13, fine_n * 0.5 + mid_n * 0.5);

    // Choose base land albedo according to render mode
    var land_albedo = proc_land;
    var relief_weight = 1.0;
    var land_rough = mix(0.90, 0.68, snow_mask);

    if (mode == 0 && has_sat) {
        // Pure Satellite Drape: real imagery + soft DEM 3D ridge shading
        let sat_lin = pow(max(sat_sample.rgb, vec3<f32>(0.005)), vec3<f32>(2.15));
        land_albedo = sat_lin * mix(0.92, 1.08, fine_n * detail_fade + 0.5 * (1.0 - detail_fade));
        relief_weight = 0.62;
        land_rough = 0.88;
    } else if (mode == 1 && has_sat) {
        // Hybrid: crisp satellite slightly tinted by relief + contours
        let sat_lin = pow(max(sat_sample.rgb, vec3<f32>(0.005)), vec3<f32>(2.15));
        land_albedo = mix(sat_lin, proc_land, 0.18);
        relief_weight = 0.78;
        land_rough = 0.86;
    } else if (mode == 3) {
        // Tactical Dark engineering terrain
        let dark_base = mix(vec3<f32>(0.025, 0.032, 0.044), vec3<f32>(0.095, 0.118, 0.145), h_norm);
        land_albedo = mix(dark_base, vec3<f32>(0.14, 0.16, 0.19), rock_mask * 0.4);
        relief_weight = 0.85;
        land_rough = 0.92;
    }

    // Topographic elevation contour lines
    if ((show_contours || mode == 1 || mode == 3) && water_mask < 0.35) {
        let step_m = max(25.0, u.elev_params.z);
        let phase = abs(fract(elev_m / step_m + 0.5) - 0.5);
        let major_phase = abs(fract(elev_m / (step_m * 5.0) + 0.5) - 0.5);
        let fade = 1.0 - smoothstep(70000.0, 320000.0, dist_eye);
        let minor_line = (1.0 - smoothstep(0.0, 0.030, phase)) * fade;
        let major_line = (1.0 - smoothstep(0.0, 0.022, major_phase)) * fade;
        if (mode == 3) {
            land_albedo += vec3<f32>(0.08, 0.24, 0.38) * minor_line * 0.45;
            land_albedo += vec3<f32>(0.18, 0.48, 0.72) * major_line * 0.75;
        } else {
            let strength = select(0.16, 0.24, mode == 1);
            land_albedo *= 1.0 - minor_line * strength - major_line * (strength * 0.8);
        }
    }

    // --- Land PBR lighting --------------------------------------------------
    let nl_land = max(dot(land_n, sun), 0.0);
    let soft_nl = mix(0.45 + 0.55 * nl_land, nl_land, relief_weight);
    let hemi_land = land_n.z * 0.5 + 0.5;
    let amb_land = mix(vec3<f32>(0.14, 0.15, 0.16), vec3<f32>(0.42, 0.56, 0.78), hemi_land);
    // Subtle ridge/valley AO from slope
    let ao = 1.0 - slope * 0.18;
    var land_col = land_albedo * (u.sun_col_amb.rgb * soft_nl * 0.92 + amb_land * (0.48 + u.sun_col_amb.w) * ao);

    // --- Realistic Animated Ocean / Sea Water Shading -----------------------
    var water_col = vec3<f32>(0.0);
    if (water_mask > 0.01) {
        // Two scrolling wave scales for natural ocean shimmer (scales smoothly with distance)
        let w_scale = mix(0.018, 0.0022, smoothstep(800.0, 28000.0, dist_eye));
        let uv1 = in.world.xy * w_scale + vec2<f32>(time * 0.22, time * 0.14);
        let uv2 = in.world.xy * (w_scale * 2.15) + vec2<f32>(-time * 0.16, time * 0.26);
        let wx = (noise2(uv1 + vec2<f32>(0.35, 0.0)) - noise2(uv1 - vec2<f32>(0.35, 0.0)))
               + (noise2(uv2 + vec2<f32>(0.35, 0.0)) - noise2(uv2 - vec2<f32>(0.35, 0.0))) * 0.55;
        let wy = (noise2(uv1 + vec2<f32>(0.0, 0.35)) - noise2(uv1 - vec2<f32>(0.0, 0.35)))
               + (noise2(uv2 + vec2<f32>(0.0, 0.35)) - noise2(uv2 - vec2<f32>(0.0, 0.35))) * 0.55;
        let ripple_amp = mix(0.085, 0.025, smoothstep(3000.0, 60000.0, dist_eye));
        let wn = normalize(vec3<f32>(wx * ripple_amp, wy * ripple_amp, 1.0));

        let nv_w = max(dot(wn, view), 0.002);
        let fresnel = 0.02 + 0.98 * pow(1.0 - nv_w, 5.0);

        // Deep ocean color: use satellite ocean bathymetry when available, else rich maritime teal-navy
        var deep_water = select(vec3<f32>(0.014, 0.055, 0.105), vec3<f32>(0.008, 0.024, 0.048), mode == 3);
        let shallow_water = select(vec3<f32>(0.045, 0.145, 0.195), vec3<f32>(0.018, 0.055, 0.088), mode == 3);
        if (has_sat && (mode == 0 || mode == 1)) {
            let sat_w = pow(max(sat_sample.rgb, vec3<f32>(0.004)), vec3<f32>(2.15));
            deep_water = mix(deep_water, sat_w * 0.95, 0.72);
        }
        let shore_factor = 1.0 - smoothstep(0.25, 0.92, water_mask);
        let body_col = mix(deep_water, shallow_water, shore_factor * 0.65);

        // Sky reflection on water surface
        let refl_dir = reflect(-view, wn);
        let sky_refl = mix(u.fog_col_dens.rgb * 0.95, vec3<f32>(0.18, 0.38, 0.68), clamp(refl_dir.z * 2.2, 0.0, 1.0));

        // Crisp sun specular sparkle on ocean waves
        let half_v = normalize(view + sun);
        let nh_w = max(dot(wn, half_v), 0.0);
        let glint = pow(nh_w, 220.0) * 2.8 + pow(nh_w, 32.0) * 0.16;
        let sun_spec = u.sun_col_amb.rgb * glint * max(dot(wn, sun), 0.0);

        let nl_w = max(dot(wn, sun), 0.0);
        water_col = mix(body_col * (0.45 + 0.75 * nl_w), sky_refl, clamp(fresnel * 0.85, 0.05, 0.88)) + sun_spec;

        // Subtle shoreline foam accent right at land-water boundary
        let foam_band = smoothstep(0.22, 0.45, water_mask) * (1.0 - smoothstep(0.55, 0.82, water_mask));
        water_col = mix(water_col, vec3<f32>(0.62, 0.68, 0.72), foam_band * 0.18 * detail_fade);
    }

    var color = mix(land_col, water_col, smoothstep(0.18, 0.68, water_mask));

    // Dynamic point light (booster launch glow / impact fireball illuminating terrain & sea)
    if (u.light_pos_rad.w > 0.0) {
        let to_light = u.light_pos_rad.xyz - in.world;
        let ld = length(to_light);
        if (ld < u.light_pos_rad.w) {
            let att = pow(1.0 - ld / u.light_pos_rad.w, 2.0);
            let lnl = max(dot(land_n, to_light / max(ld, 1e-3)), 0.18);
            color += max(land_albedo, vec3<f32>(0.08)) * u.light_col.rgb * att * lnl * 2.6;
        }
    }

    // Gentle grazing-angle horizon haze only at low altitude (zero fog when zoomed out)
    let far_d = max(0.0, dist_eye - 16000.0);
    let h_decay = exp(-max(0.0, elev_m - z_land_min) * 0.00016);
    let fog_arg = far_d * u.fog_col_dens.w * (0.62 + 0.38 * h_decay);
    if (fog_arg > 1e-5) {
        let ray_dir = -view;
        let sun_align = max(dot(ray_dir, sun), 0.0);
        let fog_tint = mix(u.fog_col_dens.rgb, vec3<f32>(0.96, 0.84, 0.66), pow(sun_align, 5.0) * 0.35);
        let g = 1.0 - clamp(view.z, 0.0, 1.0);
        let graze = g * g;
        let fog = (1.0 - exp(-pow(fog_arg, 1.15))) * graze;
        color = mix(color, fog_tint, clamp(fog, 0.0, 0.32));
    }

    let mapped = pow(aces_tonemap(color), vec3<f32>(1.0 / 2.2));
    return vec4<f32>(mapped, 1.0);
}
