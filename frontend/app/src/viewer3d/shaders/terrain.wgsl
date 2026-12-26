// Linear-HDR PBR 3D terrain shader combining:
//   - Satellite imagery draping (Esri World Imagery) & 4 visual styles (Satellite, Hybrid, Topo, Tactical Dark)
//   - Periodic mipmapped FBM + analytical derivative noise atlas (triplanar rock strata, fissures, scree, bump)
//   - Per-vertex baked sky AO and live v_exag-aware directional horizon self-shadowing
//   - Realistic animated Fresnel ocean / Caspian Sea water with sun glint & shoreline foam
//   - Grazing-angle aerial perspective & valley mist matching the sky dome

struct TerrainUniforms {
    vp: mat4x4<f32>,
    cam_pos_exag: vec4<f32>,  // xyz = cam_pos, w = v_exag
    sun_dir_time: vec4<f32>,  // xyz = sun dir, w = elapsed time (s)
    fog_col_dens: vec4<f32>,  // rgb = horizon fog tint (linear), w = fog density
    sun_col_amb: vec4<f32>,   // rgb = sun radiance (linear), w = ambient boost
    light_pos_rad: vec4<f32>, // xyz = dynamic light pos, w = radius
    light_col: vec4<f32>,     // rgb = dynamic light color
    merc_bounds: vec4<f32>,   // x = mx0, y = my0, z = 1/(mx1-mx0), w = 1/(my1-my0)
    elev_params: vec4<f32>,   // x = z_min, y = z_max, z = contour_step, w = has_sat_tex
    mode_flags: vec4<f32>,    // x = mode (0..3), y = contours (0/1), z = is_apron (0/1), w = sun_tint_scale
};

@group(0) @binding(0)
var<uniform> u: TerrainUniforms;

@group(1) @binding(0)
var sat_tex: texture_2d<f32>;
@group(1) @binding(1)
var sat_sampler: sampler;

@group(2) @binding(0)
var noise_tex: texture_2d<f32>;
@group(2) @binding(1)
var noise_sampler: sampler;

struct VsIn {
    @location(0) pos: vec3<f32>,          // ENU meters (unscaled Z)
    @location(1) nrm_unscaled: vec3<f32>, // DEM normal at v_exag = 1.0
    @location(2) uv_merc: vec2<f32>,      // normalized Web Mercator (0..1)
    @location(3) elev_water: vec2<f32>,   // x = true elev (m), y = DEM water_mask (0..1)
    @location(4) ao_shadow: vec2<f32>,    // x = baked sky AO (0..1), y = sun-ray max terrain slope (unscaled Z)
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) uv_merc: vec2<f32>,
    @location(3) elev_water: vec2<f32>,
    @location(4) ao_shadow: vec2<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    let exag = u.cam_pos_exag.w;
    let world = vec3<f32>(in.pos.x, in.pos.y, in.pos.z * exag);
    let nrm = normalize(vec3<f32>(in.nrm_unscaled.x * exag, in.nrm_unscaled.y * exag, in.nrm_unscaled.z));

    var out: VsOut;
    out.clip = u.vp * vec4<f32>(world, 1.0);
    out.world = world;
    out.nrm = nrm;
    out.uv_merc = in.uv_merc;
    out.elev_water = in.elev_water;
    out.ao_shadow = in.ao_shadow;
    return out;
}

const PI: f32 = 3.14159265;

fn horizon_color(mu: f32) -> vec3<f32> {
    return mix(u.fog_col_dens.rgb, vec3<f32>(1.36, 0.99, 0.62) * max(u.mode_flags.w, 0.35), pow(mu, 5.0) * 0.72);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let sun = normalize(u.sun_dir_time.xyz);
    let time = u.sun_dir_time.w;
    let exag = u.cam_pos_exag.w;
    let to_cam = u.cam_pos_exag.xyz - in.world;
    let dist_eye = max(0.001, length(to_cam));
    let view = to_cam / dist_eye;

    var n = normalize(in.nrm);
    let elev_m = in.elev_water.x;
    var water_mask = clamp(in.elev_water.y, 0.0, 1.0);
    let mode = i32(round(u.mode_flags.x));
    let show_contours = u.mode_flags.y > 0.5;
    let is_apron = u.mode_flags.z > 0.5;

    // Sample satellite imagery & periodic noise atlas uniformly for WGSL control flow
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

    // Triplanar periodic noise atlas samples (eliminates stretching on steep cliff walls)
    let p = in.world / 1050.0;
    var w = n * n;
    w *= w;
    w /= max(dot(w, vec3<f32>(1.0)), 0.001);
    let rock = textureSample(noise_tex, noise_sampler, p.yz) * w.x
             + textureSample(noise_tex, noise_sampler, p.xz) * w.y
             + textureSample(noise_tex, noise_sampler, p.xy) * w.z;
    let macro_n = textureSample(noise_tex, noise_sampler, p.xy * 0.16);
    let twist = mat2x2<f32>(0.8, 0.6, -0.6, 0.8);
    let grains = textureSample(noise_tex, noise_sampler, twist * (p.xy * 5.41) + vec2<f32>(0.13));
    let chips = textureSample(noise_tex, noise_sampler, twist * (p.xy + p.zz * vec2<f32>(0.38, -0.63)) * 1.83 + vec2<f32>(macro_n.r * 0.1));

    // Ocean wave samples (sampled uniformly outside water branch)
    let w_scale = mix(0.0028, 0.00035, smoothstep(800.0, 28000.0, dist_eye));
    let w_n1 = textureSample(noise_tex, noise_sampler, in.world.xy * w_scale + vec2<f32>(time * 0.018, time * 0.011));
    let w_n2 = textureSample(noise_tex, noise_sampler, in.world.xy * (w_scale * 2.35) + vec2<f32>(-time * 0.014, time * 0.022));

    let slope = 1.0 - clamp(n.z, 0.0, 1.0);
    let detail = 1.0 - smoothstep(2300.0, 26000.0, dist_eye);
    let z_land_min = max(0.0, u.elev_params.x);
    let z_span = max(120.0, u.elev_params.y - z_land_min);
    let h = clamp((elev_m - z_land_min) / z_span, 0.0, 1.0);

    // Enhance water detection using satellite color on flat terrain
    if (has_sat && slope < 0.045) {
        let sc = sat_sample.rgb;
        let lum = dot(sc, vec3<f32>(0.299, 0.587, 0.114));
        let blue_dom = (sc.b - sc.r) > 0.045 && sc.b >= sc.g * 0.92 && lum < 0.44;
        let dark_water = lum < 0.17 && sc.b >= sc.r * 1.05 && elev_m < 40.0;
        if (blue_dom || dark_water) {
            water_mask = max(water_mask, smoothstep(0.045, 0.01, slope) * 0.92);
        }
    }

    // Horizon apron beyond the DEM edge (smoothly blends into horizon sky)
    if (is_apron) {
        let sea_apron = mix(vec3<f32>(0.024, 0.068, 0.105), vec3<f32>(0.045, 0.095, 0.125), macro_n.r);
        let land_apron = mix(vec3<f32>(0.095, 0.092, 0.062), vec3<f32>(0.18, 0.145, 0.095), macro_n.r * 0.6 + rock.r * 0.4);
        let inland = smoothstep(5.0, 80.0, u.elev_params.x);
        var base_apron = mix(sea_apron, land_apron, inland);
        if (mode == 3) {
            base_apron = vec3<f32>(0.018, 0.024, 0.034);
        }
        let nl_a = max(sun.z, 0.0);
        var col_a = base_apron * (u.sun_col_amb.rgb * nl_a / PI + vec3<f32>(0.36, 0.48, 0.68) * (0.28 + u.sun_col_amb.w));
        let mu = clamp(dot(-view, sun), 0.0, 1.0);
        let grazing = pow(1.0 - clamp(view.z, 0.0, 1.0), 2.0);
        let optical = max(0.0, dist_eye - 470.0) * max(u.fog_col_dens.w, 1.0 / 280000.0) * (0.14 + 0.86 * grazing);
        let cam_h = max(abs(u.cam_pos_exag.z - u.elev_params.x * exag), 8000.0);
        let far_fade = smoothstep(max(cam_h * 3.0, 180000.0), max(cam_h * 9.5, 950000.0), dist_eye);
        let ext = exp(-vec3<f32>(0.82, 1.0, 1.26) * optical);
        col_a = mix(horizon_color(mu), col_a, ext * (1.0 - far_fade * 0.92));
        return vec4<f32>(max(col_a, vec3<f32>(0.0)), 1.0);
    }

    // Geological strata, fissures, scree, biome blending (matching web2's game-like detail!)
    let fracture = abs(chips.r - 0.5) * 2.0;
    let fissure = 1.0 - smoothstep(0.018, 0.136, fracture);
    let cliff = smoothstep(0.068, 0.32, slope + (rock.r - 0.5) * 0.18);
    let strata = in.world.z * 0.074 + 12.0 * rock.r + 8.0 * macro_n.r + 4.8 * chips.r;
    let band = sin(strata) * smoothstep(0.21, 0.64, rock.r) * (1.0 - smoothstep(0.45, 3.0, fwidth(strata)));
    let scree = abs(rock.a - 0.5) * 0.45 + (grains.a - 0.5) * 0.21;
    let tree = smoothstep(0.32, 0.64, macro_n.r * 0.45 + rock.r * 0.38 + grains.r * 0.17);

    // Arid/coastal warm valleys on low-elevation arid DEMs, richer meadow-foothill transitions on alpine DEMs
    let meadow = mix(vec3<f32>(0.125, 0.148, 0.058), vec3<f32>(0.032, 0.064, 0.032), tree);
    let foothill = mix(vec3<f32>(0.145, 0.112, 0.065), vec3<f32>(0.33, 0.232, 0.112), rock.r);
    var stone = mix(vec3<f32>(0.048, 0.046, 0.045), vec3<f32>(0.225, 0.192, 0.162), rock.r * 0.77 + scree);
    stone *= 1.0 + 0.105 * band;
    stone *= (0.68 + 0.68 * chips.r) * (1.0 - 0.29 * fissure * detail);
    let snow = smoothstep(0.75, 0.92, h + (rock.r - 0.5) * 0.22 + (macro_n.r - 0.5) * 0.22 - slope * 0.58)
        * smoothstep(1400.0, 2100.0, elev_m);

    var proc_land = mix(meadow, foothill, smoothstep(0.14, 0.56, h + (macro_n.r - 0.5) * 0.44));
    proc_land = mix(proc_land, stone, cliff);
    proc_land = mix(proc_land, vec3<f32>(0.77, 0.82, 0.91), snow);
    proc_land *= clamp(0.58 + 0.58 * rock.r + 0.30 * macro_n.r + 0.28 * (grains.a - 0.5), 0.48, 1.44);

    // Analytical micro-normal perturbation from noise atlas derivatives (GB channels)
    let grad = (rock.gb - vec2<f32>(0.5)) + (grains.gb - vec2<f32>(0.5)) * 0.53;
    let bump = vec3<f32>(grad, cliff * (band * 0.079 + (chips.r - 0.5) * 0.61));
    let bump_strength = detail * mix(0.36, 0.77, cliff) * (1.0 - 0.92 * water_mask);
    let land_n = normalize(n + (bump - n * dot(bump, n)) * bump_strength);

    // Choose albedo according to active terrain style
    var land_albedo = proc_land;
    var relief_weight = 1.0;
    var land_rough = clamp(0.92 - 0.21 * snow, 0.24, 0.95);

    if (mode == 0 && has_sat) {
        let sat_lin = pow(max(sat_sample.rgb, vec3<f32>(0.005)), vec3<f32>(2.15));
        land_albedo = sat_lin * clamp(0.86 + 0.24 * rock.r + 0.14 * (grains.a - 0.5), 0.76, 1.18);
        relief_weight = 0.68;
        land_rough = 0.88;
    } else if (mode == 1 && has_sat) {
        let sat_lin = pow(max(sat_sample.rgb, vec3<f32>(0.005)), vec3<f32>(2.15));
        land_albedo = mix(sat_lin, proc_land, 0.20);
        relief_weight = 0.82;
        land_rough = 0.86;
    } else if (mode == 3) {
        let dark_base = mix(vec3<f32>(0.025, 0.032, 0.044), vec3<f32>(0.095, 0.118, 0.145), h);
        land_albedo = mix(dark_base, vec3<f32>(0.14, 0.16, 0.19), cliff * 0.4);
        relief_weight = 0.88;
        land_rough = 0.92;
    }

    // Optional topographic elevation contour lines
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

    // Baked sky AO + live v_exag-scaled horizon self-shadowing
    var ao = clamp(in.ao_shadow.x, 0.25, 1.0);
    ao *= 1.0 - clamp((0.46 - rock.r) * 0.62, 0.0, 0.24) * detail;
    let sun_horiz_len = max(length(sun.xy), 0.001);
    let sun_slope = sun.z / sun_horiz_len;
    let horizon_excess = in.ao_shadow.y * exag - sun_slope;
    let raw_shadow = 0.14 + 0.86 * clamp(0.5 - horizon_excess * 4.5, 0.0, 1.0);
    // Keep satellite imagery nicely legible in shadow while dramatic in Topo mode
    let shadow = mix(1.0, raw_shadow, relief_weight);

    // --- Land GGX PBR lighting ----------------------------------------------
    let half_v = normalize(view + sun);
    let nv = max(dot(land_n, view), 0.001);
    let nl = max(dot(land_n, sun), 0.0);
    let nh = max(dot(land_n, half_v), 0.0);
    let vh = max(dot(view, half_v), 0.0);

    let a = land_rough * land_rough;
    let a2 = a * a;
    let denom = nh * nh * (a2 - 1.0) + 1.0;
    let d_term = a2 / max(PI * denom * denom, 0.0001);
    let k_g = (land_rough + 1.0) * (land_rough + 1.0) / 8.0;
    let g_term = (nv / (nv * (1.0 - k_g) + k_g)) * (nl / (nl * (1.0 - k_g) + k_g));
    let f0 = vec3<f32>(0.04);
    let f_term = f0 + (vec3<f32>(1.0) - f0) * pow(max(0.0, 1.0 - vh), 5.0);

    let spec = d_term * g_term * f_term / max(4.0 * nv * nl, 0.001);
    let diff = (vec3<f32>(1.0) - f_term) * land_albedo / PI;
    let soft_nl = mix(0.42 + 0.58 * nl, nl, relief_weight);
    let direct = (diff + spec) * u.sun_col_amb.rgb * soft_nl;

    let hemi = land_n.z * 0.5 + 0.5;
    let amb_sky = mix(vec3<f32>(0.16, 0.15, 0.14), vec3<f32>(0.46, 0.62, 0.86), hemi);
    let rim = vec3<f32>(0.28, 0.42, 0.62) * pow(max(0.0, 1.0 - nv), 3.6) * 0.052;
    let land_col = direct * shadow + land_albedo * amb_sky * (0.48 + u.sun_col_amb.w) * ao + rim;

    // --- Realistic Animated Ocean / Sea Water Shading -----------------------
    var water_col = vec3<f32>(0.0);
    if (water_mask > 0.01) {
        let wave_grad = (w_n1.gb - vec2<f32>(0.5)) + (w_n2.gb - vec2<f32>(0.5)) * 0.62;
        let ripple_amp = mix(0.24, 0.06, smoothstep(3000.0, 60000.0, dist_eye));
        let wn = normalize(vec3<f32>(wave_grad * ripple_amp, 1.0));

        let nv_w = max(dot(wn, view), 0.002);
        let fresnel = 0.02 + 0.98 * pow(1.0 - nv_w, 5.0);

        var deep_water = select(vec3<f32>(0.014, 0.055, 0.105), vec3<f32>(0.008, 0.024, 0.048), mode == 3);
        let shallow_water = select(vec3<f32>(0.045, 0.145, 0.195), vec3<f32>(0.018, 0.055, 0.088), mode == 3);
        if (has_sat && (mode == 0 || mode == 1)) {
            let sat_w = pow(max(sat_sample.rgb, vec3<f32>(0.004)), vec3<f32>(2.15));
            deep_water = mix(deep_water, sat_w * 0.95, 0.72);
        }
        let shore_factor = 1.0 - smoothstep(0.25, 0.92, water_mask);
        let body_col = mix(deep_water, shallow_water, shore_factor * 0.65);

        let refl_dir = reflect(-view, wn);
        let sky_refl = mix(u.fog_col_dens.rgb * 0.95, vec3<f32>(0.18, 0.38, 0.68), clamp(refl_dir.z * 2.2, 0.0, 1.0));

        let half_w = normalize(view + sun);
        let nh_w = max(dot(wn, half_w), 0.0);
        let glint = pow(nh_w, 240.0) * 3.4 + pow(nh_w, 32.0) * 0.18;
        let sun_spec = u.sun_col_amb.rgb * glint * max(dot(wn, sun), 0.0);

        let nl_w = max(dot(wn, sun), 0.0);
        water_col = mix(body_col * (0.45 + 0.75 * nl_w), sky_refl, clamp(fresnel * 0.85, 0.05, 0.88)) + sun_spec;

        let foam_band = smoothstep(0.22, 0.45, water_mask) * (1.0 - smoothstep(0.55, 0.82, water_mask));
        water_col = mix(water_col, vec3<f32>(0.62, 0.68, 0.72), foam_band * 0.18 * detail);
    }

    var color = mix(land_col, water_col, smoothstep(0.18, 0.68, water_mask));

    // Dynamic point light (booster launch flame / impact fireball illuminating terrain & sea)
    if (u.light_pos_rad.w > 0.0) {
        let to_light = u.light_pos_rad.xyz - in.world;
        let ld = length(to_light);
        if (ld < u.light_pos_rad.w) {
            let att = pow(1.0 - ld / u.light_pos_rad.w, 2.0);
            let lnl = max(dot(land_n, to_light / max(ld, 1e-3)), 0.15);
            color += max(land_albedo, vec3<f32>(0.08)) * u.light_col.rgb * att * lnl * 2.4;
        }
    }

    // Physical grazing-angle aerial perspective + soft valley mist (stays clear in Overview!)
    let mu = clamp(dot(-view, sun), 0.0, 1.0);
    let grazing = pow(1.0 - clamp(view.z, 0.0, 1.0), 2.0);
    let optical = max(0.0, dist_eye - 470.0) * u.fog_col_dens.w * (0.09 + 0.91 * grazing);
    let mist = exp(-h * 4.5) * (0.32 + 0.68 * macro_n.r) * (1.0 - water_mask);
    let valley = mist * grazing * (1.0 - exp(-dist_eye * 0.00018)) * u.fog_col_dens.w * 6600.0;
    let extinction = exp(-vec3<f32>(0.82, 1.0, 1.26) * optical - vec3<f32>(valley));
    color = mix(horizon_color(mu), color, extinction);

    return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}
