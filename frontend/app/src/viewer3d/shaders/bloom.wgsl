// Quarter-resolution HDR bright-pass filter feeding the post-process bloom upsample.

@group(0) @binding(0)
var scene_tex: texture_2d<f32>;
@group(0) @binding(1)
var scene_sampler: sampler;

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

fn bright(uv: vec2<f32>) -> vec3<f32> {
    let c = max(textureSample(scene_tex, scene_sampler, uv).rgb, vec3<f32>(0.0));
    let peak = max(c.r, max(c.g, c.b));
    return c * max(0.0, 1.0 - 1.08 / max(0.0001, peak));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(scene_tex, 0));
    let d = 1.0 / max(dims, vec2<f32>(1.0));
    let sum = bright(in.uv + d)
        + bright(in.uv - d)
        + bright(in.uv + vec2<f32>(d.x, -d.y))
        + bright(in.uv + vec2<f32>(-d.x, d.y));
    return vec4<f32>(sum * 0.25, 1.0);
}
