// Blit the resolved 4x MSAA 3D viewport texture into egui's render pass.

struct BlitUniforms {
    target_is_srgb: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0)
var src_tex: texture_2d<f32>;
@group(0) @binding(1)
var src_sampler: sampler;
@group(0) @binding(2)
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
    var c = textureSample(src_tex, src_sampler, in.uv);
    if (u.target_is_srgb > 0.5) {
        c = vec4<f32>(pow(max(c.rgb, vec3<f32>(0.0)), vec3<f32>(2.2)), c.a);
    }
    return c;
}
