use crate::tile_cache::SatelliteMosaic;
use crate::viewer3d::mesh_gen::{
    EffectVertex, MeshVertex, TerrainVertex, build_airframe_mesh, build_booster_mesh,
    build_fin_mesh, build_flame_mesh, build_horizon_apron, build_wing_mesh,
};
use bytemuck::{Pod, Zeroable};
use eframe::wgpu;
use eframe::wgpu::util::DeviceExt;
use std::collections::HashMap;

pub const MSAA_SAMPLES: u32 = 4;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct SkyUniforms {
    pub cam_f_tan: [f32; 4],
    pub cam_r_asp: [f32; 4],
    pub cam_u_time: [f32; 4],
    pub sun_int: [f32; 4],
    pub zenith: [f32; 4],
    pub horizon: [f32; 4],
    pub sun_tint: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct TerrainUniforms {
    pub vp: [[f32; 4]; 4],
    pub cam_pos_exag: [f32; 4],
    pub sun_dir_time: [f32; 4],
    pub fog_col_dens: [f32; 4],
    pub sun_col_amb: [f32; 4],
    pub light_pos_rad: [f32; 4],
    pub light_col: [f32; 4],
    pub merc_bounds: [f32; 4],
    pub elev_params: [f32; 4],
    pub mode_flags: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct MeshUniforms {
    pub vp: [[f32; 4]; 4],
    pub model: [[f32; 4]; 4],
    pub sun_dir: [f32; 4],
    pub cam_pos: [f32; 4],
    pub fog_col_dens: [f32; 4],
    pub sun_col: [f32; 4],
    pub params: [f32; 4],
    pub light_pos_rad: [f32; 4],
    pub light_col: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct EffectUniforms {
    pub vp: [[f32; 4]; 4],
    pub mode_pad: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct BlitUniforms {
    /// x = target_is_srgb, y = vignette, z = flash, w = elapsed time (s)
    pub flags: [f32; 4],
    /// xy = exhaust screen uv (0..1, top-down), zw = (aspect/radius, 1/radius) or 0
    pub heat: [f32; 4],
}

pub struct StaticMesh {
    pub vbo: wgpu::Buffer,
    pub count: u32,
}

pub struct GpuTerrain {
    pub version: u64,
    pub vbo: wgpu::Buffer,
    pub ibo: wgpu::Buffer,
    pub index_count: u32,
    pub apron_vbo: wgpu::Buffer,
    pub apron_ibo: wgpu::Buffer,
    pub apron_count: u32,
    pub sat_id: u64,
    pub sat_bg: wgpu::BindGroup,
    pub merc_bounds: [f32; 4],
    pub has_sat: bool,
}

pub struct ViewportTarget {
    pub width: u32,
    pub height: u32,
    pub msaa_view: wgpu::TextureView,
    pub resolve_view: wgpu::TextureView,
    pub depth_view: wgpu::TextureView,
    pub bloom_view: wgpu::TextureView,
    pub bloom_bg: wgpu::BindGroup,
    pub blit_ubuf: wgpu::Buffer,
    pub blit_bg: wgpu::BindGroup,
}

#[allow(dead_code)]
pub struct Gpu3dResources {
    pub target_format: wgpu::TextureFormat,
    pub offscreen_format: wgpu::TextureFormat,

    pub noise_bgl: wgpu::BindGroupLayout,
    pub noise_bg: wgpu::BindGroup,
    pub paint_bgl: wgpu::BindGroupLayout,
    pub paint_bg_gray: wgpu::BindGroup,
    pub paint_bg_stealth: wgpu::BindGroup,

    pub sky_pipeline: wgpu::RenderPipeline,
    pub sky_ubuf: wgpu::Buffer,
    pub sky_bg: wgpu::BindGroup,

    pub terrain_pipeline: wgpu::RenderPipeline,
    pub terrain_ubuf_main: wgpu::Buffer,
    pub terrain_bg_main: wgpu::BindGroup,
    pub terrain_ubuf_apron: wgpu::Buffer,
    pub terrain_bg_apron: wgpu::BindGroup,
    pub sat_bgl: wgpu::BindGroupLayout,
    pub sat_sampler: wgpu::Sampler,
    pub fallback_sat_bg: wgpu::BindGroup,

    pub mesh_pipeline_opaque: wgpu::RenderPipeline,
    pub mesh_pipeline_alpha: wgpu::RenderPipeline,
    pub mesh_pipeline_additive: wgpu::RenderPipeline,
    pub mesh_bgl: wgpu::BindGroupLayout,

    pub effect_pipeline_alpha: wgpu::RenderPipeline,
    pub effect_pipeline_additive: wgpu::RenderPipeline,
    pub effect_bgl: wgpu::BindGroupLayout,

    pub bloom_pipeline: wgpu::RenderPipeline,
    pub bloom_bgl: wgpu::BindGroupLayout,

    pub blit_pipeline: wgpu::RenderPipeline,
    pub blit_bgl: wgpu::BindGroupLayout,
    pub blit_sampler: wgpu::Sampler,

    pub mesh_airframe: StaticMesh,
    pub mesh_fin: StaticMesh,
    pub mesh_wing_r: StaticMesh,
    pub mesh_wing_l: StaticMesh,
    pub mesh_booster: StaticMesh,
    pub mesh_flame_outer: StaticMesh,
    pub mesh_flame_inner: StaticMesh,

    /// Reusable dynamic vertex buffer for ribbons & volumetric sprites
    pub dyn_effect_vbo: wgpu::Buffer,
    pub dyn_effect_cap: usize,

    pub terrains: HashMap<u64, GpuTerrain>,
    pub viewports: HashMap<u64, ViewportTarget>,
}

impl Gpu3dResources {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, target_format: wgpu::TextureFormat) -> Self {
        let offscreen_format = wgpu::TextureFormat::Rgba16Float;
        let depth_format = wgpu::TextureFormat::Depth32Float;

        // --- Shared periodic mipmapped FBM + gradient noise atlas (256x256) ---
        let noise_bgl = texture_2d_bgl(device, "noise_bgl");
        let noise_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("noise_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let noise_rgba = build_noise_atlas_rgba();
        let noise_bg = create_texture_bg(device, queue, &noise_bgl, &noise_sampler, 256, 256, &noise_rgba);

        // --- Procedural US Navy BGM-109E Block Vb (Gray) & Block Va MST (Stealth Black) liveries ---
        let paint_bgl = texture_2d_bgl(device, "paint_bgl");
        let paint_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("paint_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let paint_gray_rgba = build_tomahawk_livery_rgba(false);
        let paint_bg_gray = create_texture_bg(device, queue, &paint_bgl, &paint_sampler, 2048, 512, &paint_gray_rgba);
        let paint_stealth_rgba = build_tomahawk_livery_rgba(true);
        let paint_bg_stealth = create_texture_bg(device, queue, &paint_bgl, &paint_sampler, 2048, 512, &paint_stealth_rgba);

        // --- Sky pipeline (linear HDR + noise atlas clouds) ---
        let sky_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sky_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/sky.wgsl").into()),
        });
        let sky_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                tex_entry(1, wgpu::ShaderStages::FRAGMENT),
                sampler_entry(2, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let sky_ubuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sky_ubuf"),
            size: std::mem::size_of::<SkyUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Reuse the noise atlas texture view inside sky_bg by creating a dedicated view
        let noise_tex_sky = create_mipmapped_rgba_tex(device, queue, "sky_noise_tex", 256, 256, &noise_rgba);
        let noise_view_sky = noise_tex_sky.create_view(&Default::default());
        let sky_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sky_bg"),
            layout: &sky_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: sky_ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&noise_view_sky) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&noise_sampler) },
            ],
        });
        let sky_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sky_pl"),
            bind_group_layouts: &[&sky_bgl],
            push_constant_ranges: &[],
        });
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky_pipeline"),
            layout: Some(&sky_pl),
            vertex: wgpu::VertexState {
                module: &sky_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &sky_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: offscreen_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Always,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: MSAA_SAMPLES,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });

        // --- Terrain pipeline (Reversed-Z GreaterEqual + Satellite + Noise Atlas) ---
        let terrain_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("terrain_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/terrain.wgsl").into()),
        });
        let terrain_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("terrain_bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });
        let sat_bgl = texture_2d_bgl(device, "sat_bgl");
        let sat_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sat_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            lod_min_clamp: 0.0,
            lod_max_clamp: 32.0,
            anisotropy_clamp: 16,
            ..Default::default()
        });
        let fallback_sat_bg = create_texture_bg(device, queue, &sat_bgl, &sat_sampler, 1, 1, &[0, 0, 0, 0]);

        let mk_terr_ubuf = |lbl| {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(lbl),
                size: std::mem::size_of::<TerrainUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(lbl),
                layout: &terrain_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buf.as_entire_binding(),
                }],
            });
            (buf, bg)
        };
        let (terrain_ubuf_main, terrain_bg_main) = mk_terr_ubuf("terrain_main");
        let (terrain_ubuf_apron, terrain_bg_apron) = mk_terr_ubuf("terrain_apron");

        let terrain_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("terrain_pl"),
            bind_group_layouts: &[&terrain_bgl, &sat_bgl, &noise_bgl],
            push_constant_ranges: &[],
        });
        let terrain_vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<TerrainVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 12, shader_location: 1 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 24, shader_location: 2 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 32, shader_location: 3 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 40, shader_location: 4 },
            ],
        };
        let terrain_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("terrain_pipeline"),
            layout: Some(&terrain_pl),
            vertex: wgpu::VertexState {
                module: &terrain_shader,
                entry_point: Some("vs_main"),
                buffers: &[terrain_vbuf_layout],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &terrain_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: offscreen_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::GreaterEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: MSAA_SAMPLES,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });

        // --- PBR Mesh pipelines (opaque, alpha, additive flame + livery paint_bgl) ---
        let mesh_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mesh_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/mesh.wgsl").into()),
        });
        let mesh_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mesh_bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });
        let mesh_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mesh_pl"),
            bind_group_layouts: &[&mesh_bgl, &paint_bgl],
            push_constant_ranges: &[],
        });
        let mk_mesh_pipe = |label: &str, blend: Option<wgpu::BlendState>, depth_write: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&mesh_pl),
                vertex: wgpu::VertexState {
                    module: &mesh_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<MeshVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[
                            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
                            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 12, shader_location: 1 },
                            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 24, shader_location: 2 },
                        ],
                    }],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &mesh_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: offscreen_format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: depth_format,
                    depth_write_enabled: depth_write,
                    depth_compare: wgpu::CompareFunction::GreaterEqual,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: MSAA_SAMPLES,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview: None,
                cache: None,
            })
        };
        let additive_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::OVER,
        };
        let mesh_pipeline_opaque = mk_mesh_pipe("mesh_opaque", None, true);
        let mesh_pipeline_alpha = mk_mesh_pipe("mesh_alpha", Some(wgpu::BlendState::ALPHA_BLENDING), false);
        let mesh_pipeline_additive = mk_mesh_pipe("mesh_add", Some(additive_blend), false);

        // --- Effects (ribbons, billowing smoke, sprites) pipelines ---
        let effect_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("effect_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/effects.wgsl").into()),
        });
        let effect_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("effect_bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });
        let effect_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("effect_pl"),
            bind_group_layouts: &[&effect_bgl, &noise_bgl],
            push_constant_ranges: &[],
        });
        let mk_eff_pipe = |label: &str, blend: wgpu::BlendState| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&effect_pl),
                vertex: wgpu::VertexState {
                    module: &effect_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<EffectVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[
                            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
                            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 12, shader_location: 1 },
                            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 20, shader_location: 2 },
                        ],
                    }],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &effect_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: offscreen_format,
                        blend: Some(blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: depth_format,
                    depth_write_enabled: false,
                    depth_compare: wgpu::CompareFunction::GreaterEqual,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: MSAA_SAMPLES,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview: None,
                cache: None,
            })
        };
        let effect_pipeline_alpha = mk_eff_pipe("eff_alpha", wgpu::BlendState::ALPHA_BLENDING);
        let effect_pipeline_additive = mk_eff_pipe("eff_add", additive_blend);

        // --- Quarter-res HDR Bloom pass ---
        let bloom_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bloom_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/bloom.wgsl").into()),
        });
        let bloom_bgl = texture_2d_bgl(device, "bloom_bgl");
        let bloom_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bloom_pl"),
            bind_group_layouts: &[&bloom_bgl],
            push_constant_ranges: &[],
        });
        let bloom_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("bloom_pipeline"),
            layout: Some(&bloom_pl),
            vertex: wgpu::VertexState {
                module: &bloom_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &bloom_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: offscreen_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // --- Post-process & Blit pipeline into egui render pass ---
        let blit_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("blit_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/blit.wgsl").into()),
        });
        let blit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blit_bgl"),
            entries: &[
                tex_entry(0, wgpu::ShaderStages::FRAGMENT),
                tex_entry(1, wgpu::ShaderStages::FRAGMENT),
                sampler_entry(2, wgpu::ShaderStages::FRAGMENT),
                uniform_entry(3, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let blit_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("blit_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let blit_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("blit_pl"),
            bind_group_layouts: &[&blit_bgl],
            push_constant_ranges: &[],
        });
        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blit_pipeline"),
            layout: Some(&blit_pl),
            vertex: wgpu::VertexState {
                module: &blit_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &blit_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let upload = |label: &str, verts: &[MeshVertex]| StaticMesh {
            vbo: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(verts),
                usage: wgpu::BufferUsages::VERTEX,
            }),
            count: verts.len() as u32,
        };

        let dyn_effect_cap = 49_152;
        let dyn_effect_vbo = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dyn_effect_vbo"),
            size: (dyn_effect_cap * std::mem::size_of::<EffectVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            target_format,
            offscreen_format,
            noise_bgl,
            noise_bg,
            paint_bgl,
            paint_bg_gray,
            paint_bg_stealth,
            sky_pipeline,
            sky_ubuf,
            sky_bg,
            terrain_pipeline,
            terrain_ubuf_main,
            terrain_bg_main,
            terrain_ubuf_apron,
            terrain_bg_apron,
            sat_bgl,
            sat_sampler,
            fallback_sat_bg,
            mesh_pipeline_opaque,
            mesh_pipeline_alpha,
            mesh_pipeline_additive,
            mesh_bgl,
            effect_pipeline_alpha,
            effect_pipeline_additive,
            effect_bgl,
            bloom_pipeline,
            bloom_bgl,
            blit_pipeline,
            blit_bgl,
            blit_sampler,
            mesh_airframe: upload("airframe", &build_airframe_mesh()),
            mesh_fin: upload("fin", &build_fin_mesh()),
            mesh_wing_r: upload("wing_r", &build_wing_mesh(1.0)),
            mesh_wing_l: upload("wing_l", &build_wing_mesh(-1.0)),
            mesh_booster: upload("booster", &build_booster_mesh()),
            mesh_flame_outer: upload("flame_outer", &build_flame_mesh([1.0, 0.50, 0.14])),
            mesh_flame_inner: upload("flame_inner", &build_flame_mesh([1.0, 0.96, 0.78])),
            dyn_effect_vbo,
            dyn_effect_cap,
            terrains: HashMap::new(),
            viewports: HashMap::new(),
        }
    }

    pub fn ensure_viewport(&mut self, device: &wgpu::Device, id: u64, width: u32, height: u32) -> &ViewportTarget {
        let w = width.max(2);
        let h = height.max(2);
        let needs_rebuild = match self.viewports.get(&id) {
            Some(v) => v.width != w || v.height != h,
            None => true,
        };
        if needs_rebuild {
            let bloom_w = w.div_ceil(4).max(1);
            let bloom_h = h.div_ceil(4).max(1);
            let msaa_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("vp_msaa_hdr"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: MSAA_SAMPLES,
                dimension: wgpu::TextureDimension::D2,
                format: self.offscreen_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let resolve_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("vp_resolve_hdr"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.offscreen_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let bloom_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("vp_bloom_hdr"),
                size: wgpu::Extent3d { width: bloom_w, height: bloom_h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.offscreen_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("vp_depth"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: MSAA_SAMPLES,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let msaa_view = msaa_tex.create_view(&Default::default());
            let resolve_view = resolve_tex.create_view(&Default::default());
            let bloom_view = bloom_tex.create_view(&Default::default());
            let depth_view = depth_tex.create_view(&Default::default());
            let bloom_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("vp_bloom_bg"),
                layout: &self.bloom_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&resolve_view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.blit_sampler) },
                ],
            });
            let blit_ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("vp_blit_ubuf"),
                contents: bytemuck::bytes_of(&BlitUniforms {
                    flags: [if self.target_format.is_srgb() { 1.0 } else { 0.0 }, 0.17, 0.0, 0.0],
                    heat: [0.0; 4],
                }),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let blit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("vp_blit_bg"),
                layout: &self.blit_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&resolve_view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&bloom_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.blit_sampler) },
                    wgpu::BindGroupEntry { binding: 3, resource: blit_ubuf.as_entire_binding() },
                ],
            });
            self.viewports.insert(
                id,
                ViewportTarget {
                    width: w,
                    height: h,
                    msaa_view,
                    resolve_view,
                    depth_view,
                    bloom_view,
                    bloom_bg,
                    blit_ubuf,
                    blit_bg,
                },
            );
        }
        self.viewports.get(&id).unwrap()
    }

    pub fn upload_terrain(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        viewport_id: u64,
        version: u64,
        verts: &[TerrainVertex],
        indices: &[u32],
        z_min: f32,
        mosaic: Option<&SatelliteMosaic>,
    ) {
        let vbo = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("terrain_vbo"),
            contents: bytemuck::cast_slice(verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let ibo = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("terrain_ibo"),
            contents: bytemuck::cast_slice(indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let (ap_v, ap_i) = build_horizon_apron(z_min - 40.0);
        let apron_vbo = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("apron_vbo"),
            contents: bytemuck::cast_slice(&ap_v),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let apron_ibo = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("apron_ibo"),
            contents: bytemuck::cast_slice(&ap_i),
            usage: wgpu::BufferUsages::INDEX,
        });

        let (sat_id, sat_bg, merc_bounds, has_sat) = if let Some(m) = mosaic {
            let bg = create_texture_bg(device, queue, &self.sat_bgl, &self.sat_sampler, m.width, m.height, &m.rgba);
            let mb = [
                m.merc_x0 as f32,
                m.merc_y0 as f32,
                (1.0 / (m.merc_x1 - m.merc_x0).max(1e-9)) as f32,
                (1.0 / (m.merc_y1 - m.merc_y0).max(1e-9)) as f32,
            ];
            (m.id, bg, mb, true)
        } else {
            let bg = create_texture_bg(device, queue, &self.sat_bgl, &self.sat_sampler, 1, 1, &[0, 0, 0, 0]);
            (0, bg, [0.0, 0.0, 1.0, 1.0], false)
        };

        self.terrains.insert(
            viewport_id,
            GpuTerrain {
                version,
                vbo,
                ibo,
                index_count: indices.len() as u32,
                apron_vbo,
                apron_ibo,
                apron_count: ap_i.len() as u32,
                sat_id,
                sat_bg,
                merc_bounds,
                has_sat,
            },
        );
    }

    pub fn update_satellite_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        viewport_id: u64,
        mosaic: &SatelliteMosaic,
    ) {
        if let Some(t) = self.terrains.get_mut(&viewport_id) {
            if t.sat_id == mosaic.id {
                return;
            }
            t.sat_bg = create_texture_bg(
                device,
                queue,
                &self.sat_bgl,
                &self.sat_sampler,
                mosaic.width,
                mosaic.height,
                &mosaic.rgba,
            );
            t.sat_id = mosaic.id;
            t.merc_bounds = [
                mosaic.merc_x0 as f32,
                mosaic.merc_y0 as f32,
                (1.0 / (mosaic.merc_x1 - mosaic.merc_x0).max(1e-9)) as f32,
                (1.0 / (mosaic.merc_y1 - mosaic.merc_y0).max(1e-9)) as f32,
            ];
            t.has_sat = true;
        }
    }

    pub fn ensure_effect_buffer(&mut self, device: &wgpu::Device, count: usize) {
        if count <= self.dyn_effect_cap {
            return;
        }
        self.dyn_effect_cap = (count * 2).max(4096);
        self.dyn_effect_vbo = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dyn_effect_vbo"),
            size: (self.dyn_effect_cap * std::mem::size_of::<EffectVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
    }
}

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn tex_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn texture_2d_bgl(device: &wgpu::Device, label: &str) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[
            tex_entry(0, wgpu::ShaderStages::FRAGMENT),
            sampler_entry(1, wgpu::ShaderStages::FRAGMENT),
        ],
    })
}

fn downsample_rgba_2x(src: &[u8], w: u32, h: u32) -> (u32, u32, Vec<u8>) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut dst = vec![0u8; (nw * nh * 4) as usize];
    for y in 0..nh {
        let sy0 = (y * 2).min(h - 1);
        let sy1 = (sy0 + 1).min(h - 1);
        for x in 0..nw {
            let sx0 = (x * 2).min(w - 1);
            let sx1 = (sx0 + 1).min(w - 1);
            let i00 = ((sy0 * w + sx0) * 4) as usize;
            let i10 = ((sy0 * w + sx1) * 4) as usize;
            let i01 = ((sy1 * w + sx0) * 4) as usize;
            let i11 = ((sy1 * w + sx1) * 4) as usize;
            let o = ((y * nw + x) * 4) as usize;
            for c in 0..4 {
                let sum = src[i00 + c] as u32
                    + src[i10 + c] as u32
                    + src[i01 + c] as u32
                    + src[i11 + c] as u32;
                dst[o + c] = ((sum + 2) / 4) as u8;
            }
        }
    }
    (nw, nh, dst)
}

fn create_mipmapped_rgba_tex(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> wgpu::Texture {
    let w0 = width.max(1);
    let h0 = height.max(1);
    let mip_levels = if w0 > 1 || h0 > 1 {
        ((w0.max(h0) as f32).log2().floor() as u32) + 1
    } else {
        1
    };
    let size = wgpu::Extent3d {
        width: w0,
        height: h0,
        depth_or_array_layers: 1,
    };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: mip_levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    let mut cur_w = w0;
    let mut cur_h = h0;
    let mut owned: Vec<u8> = Vec::new();
    for level in 0..mip_levels {
        let data: &[u8] = if level == 0 { rgba } else { &owned };
        let mip_size = wgpu::Extent3d {
            width: cur_w,
            height: cur_h,
            depth_or_array_layers: 1,
        };
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: level,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * cur_w),
                rows_per_image: Some(cur_h),
            },
            mip_size,
        );
        if level + 1 < mip_levels {
            let (nw, nh, next) = downsample_rgba_2x(data, cur_w, cur_h);
            cur_w = nw;
            cur_h = nh;
            owned = next;
        }
    }
    tex
}

fn create_texture_bg(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> wgpu::BindGroup {
    let tex = create_mipmapped_rgba_tex(device, queue, "tex_2d", width, height, rgba);
    let view = tex.create_view(&Default::default());
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tex_2d_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
        ],
    })
}

/// Periodic 256x256 FBM + analytical derivative + white-noise atlas matching web2's `buildNoise`.
fn build_noise_atlas_rgba() -> Vec<u8> {
    const N: usize = 256;
    let mut rng_a: u32 = 519;
    let mut next_rng = || -> f32 {
        rng_a = rng_a.wrapping_add(0x6D2B_79F5);
        let mut t = (rng_a ^ (rng_a >> 15)).wrapping_mul(1 | rng_a);
        t = (t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t))) ^ t;
        ((t ^ (t >> 14)) as f32) / 4294967296.0
    };

    let mut field = vec![0.0f32; N * N * 3];
    let mut cells = 4usize;
    let mut gain = 0.46f32;
    while cells <= 128 {
        let mut lattice = vec![0.0f32; cells * cells];
        for v in &mut lattice {
            *v = next_rng();
        }
        let at = |x: usize, y: usize| lattice[(y % cells) * cells + (x % cells)];
        for y in 0..N {
            let fy_full = (y * cells) as f32 / N as f32;
            let j = fy_full.floor() as usize;
            let v = fy_full - j as f32;
            let fy = v * v * (3.0 - 2.0 * v);
            for x in 0..N {
                let fx_full = (x * cells) as f32 / N as f32;
                let i = fx_full.floor() as usize;
                let u = fx_full - i as f32;
                let fx = u * u * (3.0 - 2.0 * u);
                let a = at(i, j);
                let b = at(i + 1, j);
                let c = at(i, j + 1);
                let d = at(i + 1, j + 1);
                let top = a + (b - a) * fx;
                let bottom = c + (d - c) * fx;
                let k = (y * N + x) * 3;
                field[k] += gain * (top + fy * (bottom - top) - 0.5);
                let weight = gain * cells as f32 * 0.22;
                field[k + 1] += weight * u * (1.0 - u) * ((b - a) * (1.0 - fy) + (d - c) * fy);
                field[k + 2] += weight * v * (1.0 - v) * (bottom - top);
            }
        }
        cells *= 2;
        gain *= 0.55;
    }

    let mut pixels = vec![0u8; N * N * 4];
    for i in 0..N * N {
        for j in 0..3 {
            pixels[4 * i + j] = (128.0 + 316.0 * field[3 * i + j]).clamp(0.0, 255.0) as u8;
        }
        pixels[4 * i + 3] = (next_rng() * 255.0).clamp(0.0, 255.0) as u8;
    }
    pixels
}

/// Procedural 2048x512 authentic US Navy BGM-109E Tomahawk Block V / Va livery:
/// - Panel seams, circumferential section fastener rows, longitudinal dorsal rivet line
/// - Authentic US NAVY / BGM-109E BLK V (or MST) low-vis tactical stencils
/// - Inspection hatches, intake fastener ring, lifting marks, and aft exhaust warning markings
fn build_tomahawk_livery_rgba(stealth_black: bool) -> Vec<u8> {
    const W: usize = 2048;
    const H: usize = 512;
    let mut buf = vec![0u8; W * H * 4];

    let blend_px = |buf: &mut [u8], x: i32, y: i32, col: [u8; 4]| {
        if x < 0 || y < 0 || x >= W as i32 || y >= H as i32 {
            return;
        }
        let idx = ((y as usize) * W + (x as usize)) * 4;
        let sa = col[3] as f32 / 255.0;
        let da = buf[idx + 3] as f32 / 255.0;
        let out_a = sa + da * (1.0 - sa);
        if out_a <= 1e-5 {
            return;
        }
        for c in 0..3 {
            let sc = col[c] as f32;
            let dc = buf[idx + c] as f32;
            buf[idx + c] = ((sc * sa + dc * da * (1.0 - sa)) / out_a).clamp(0.0, 255.0) as u8;
        }
        buf[idx + 3] = (out_a * 255.0).clamp(0.0, 255.0) as u8;
    };

    let fill_rect = |buf: &mut [u8], x0: i32, y0: i32, w: i32, h: i32, col: [u8; 4]| {
        for y in y0.max(0)..(y0 + h).min(H as i32) {
            for x in x0.max(0)..(x0 + w).min(W as i32) {
                blend_px(buf, x, y, col);
            }
        }
    };

    let stroke_rect = |buf: &mut [u8], x0: i32, y0: i32, w: i32, h: i32, t: i32, col: [u8; 4]| {
        fill_rect(buf, x0, y0, w, t, col);
        fill_rect(buf, x0, y0 + h - t, w, t, col);
        fill_rect(buf, x0, y0 + t, t, h - 2 * t, col);
        fill_rect(buf, x0 + w - t, y0 + t, t, h - 2 * t, col);
    };

    // High-contrast low-vis ink & highlights tuned for Haze Gray vs 2026 Stealth Black MST
    let (ink, subtle, seam_dark, seam_hi, accent) = if stealth_black {
        (
            [0x9a, 0xa2, 0xaa, 0xc8], // Muted tactical low-vis light gray stencil on black
            [0x6e, 0x76, 0x80, 0x8a],
            [0x08, 0x0a, 0x0d, 0xd8],
            [0x46, 0x4e, 0x58, 0x70],
            [0xc8, 0xa8, 0x3a, 0xd0], // Subtle olive-yellow ordnance band/accents
        )
    } else {
        (
            [0x1e, 0x26, 0x2e, 0xd4], // Matte dark-slate US Navy tactical stencil
            [0x32, 0x3c, 0x46, 0x98],
            [0x24, 0x2d, 0x36, 0xb2],
            [0xf0, 0xf4, 0xf8, 0x62],
            [0xe6, 0xb2, 0x28, 0xd8], // Ordnance yellow caution marks
        )
    };

    // UV.x = (local_x + 2.75) / 5.75 -> x_px = 0 at tail (-2.75), 2048 at nose (+3.00)
    let x_of = |body_x: f32| -> i32 { (((body_x + 2.75) / 5.75) * W as f32).round() as i32 };

    // 1. Circumferential modular section seams & micro-rivet rows
    for bx in [-2.35f32, -1.55, -1.14, -0.30, 0.36, 1.05, 1.62, 2.12] {
        let sx = x_of(bx);
        fill_rect(&mut buf, sx, 0, 3, H as i32, seam_dark);
        fill_rect(&mut buf, sx + 3, 0, 2, H as i32, seam_hi);
        let mut y = 4;
        while y < H as i32 {
            fill_rect(&mut buf, sx - 6, y, 2, 2, subtle);
            fill_rect(&mut buf, sx + 7, y, 2, 2, subtle);
            y += 14;
        }
    }

    // 2. Longitudinal dorsal & lateral fastener seams (visible along top spine in US Navy photo)
    for y_row in [128i32, 384] {
        fill_rect(&mut buf, x_of(-2.20), y_row - 1, x_of(2.05) - x_of(-2.20), 2, seam_dark);
        let mut x = x_of(-2.15);
        while x < x_of(2.00) {
            fill_rect(&mut buf, x, y_row - 6, 2, 2, subtle);
            fill_rect(&mut buf, x, y_row + 5, 2, 2, subtle);
            x += 18;
        }
    }

    // 3. Thin dark demarcation rings bordering the yellow HE warhead band (+1.44..+1.52)
    fill_rect(&mut buf, x_of(1.522), 0, 4, H as i32, seam_dark);
    fill_rect(&mut buf, x_of(1.434), 0, 4, H as i32, seam_dark);

    // On Stealth Black MST: add thin olive-yellow circumferential handling band mid-aft
    if stealth_black {
        fill_rect(&mut buf, x_of(-1.32), 0, 14, H as i32, accent);
        fill_rect(&mut buf, x_of(-1.33), 0, 3, H as i32, seam_dark);
        fill_rect(&mut buf, x_of(-1.28), 0, 3, H as i32, seam_dark);
    }

    // 4. Side-facing stencils & inspection panels on starboard (y=256) and port (y=476)
    // With flip-Y at the end: v=0.50 (y=256) is starboard (+Y), v=0.0/1.0 is port (-Y), v=0.75 (y=384) is dorsal (+Z), v=0.25 (y=128) is ventral (-Z).
    for &yc in &[256i32, 476] {

        // Forward US NAVY stencil (warhead / mid-fwd body)
        draw_bitmap_text(&mut buf, x_of(0.58), yc - 14, "U.S. NAVY", 4, ink, &fill_rect);
        // Model designation block
        let desig = if stealth_black { "BGM-109E MST" } else { "BGM-109E BLK V" };
        draw_bitmap_text(&mut buf, x_of(0.58), yc + 18, desig, 2, subtle, &fill_rect);

        // Avionics / warhead access hatch outline with corner fasteners
        let hx = x_of(1.12);
        stroke_rect(&mut buf, hx, yc - 24, 96, 48, 2, subtle);
        for fx in [hx + 6, hx + 86] {
            for fy in [yc - 18, yc + 14] {
                fill_rect(&mut buf, fx, fy, 4, 4, ink);
            }
        }

        // Aft propulsion inspection hatch + DANGER EXHAUST warning block
        let ax = x_of(-1.82);
        stroke_rect(&mut buf, ax, yc - 22, 118, 44, 2, subtle);
        fill_rect(&mut buf, ax + 10, yc - 12, 10, 24, accent);
        draw_bitmap_text(&mut buf, ax + 28, yc - 8, "EXHAUST", 2, subtle, &fill_rect);

        // Lifting station index ticks & small LIFT placard
        for lx in [x_of(0.92), x_of(-0.94)] {
            fill_rect(&mut buf, lx - 2, yc - 34, 4, 16, accent);
            fill_rect(&mut buf, lx - 10, yc - 26, 20, 3, ink);
        }

        // Tailcone warning bar near fin actuator zone
        fill_rect(&mut buf, x_of(-2.22), yc - 18, 8, 36, accent);
    }

    // 5. Dorsal "NO STEP" stencils along upper spine (y = 384 -> dorsal +Z after flip)
    for bx in [0.65f32, -0.58] {
        let sx = x_of(bx);
        stroke_rect(&mut buf, sx - 6, 372, 114, 24, 2, subtle);
        draw_bitmap_text(&mut buf, sx, 377, "NO STEP", 2, ink, &fill_rect);
    }

    // Flip Y to match cylindrical atan2 orientation
    let row_bytes = W * 4;
    for r in 0..H / 2 {
        let a = r * row_bytes;
        let b = (H - 1 - r) * row_bytes;
        for i in 0..row_bytes {
            buf.swap(a + i, b + i);
        }
    }
    buf
}

fn draw_bitmap_text<F>(buf: &mut [u8], mut x: i32, y: i32, text: &str, scale: i32, col: [u8; 4], fill_rect: &F)
where
    F: Fn(&mut [u8], i32, i32, i32, i32, [u8; 4]),
{
    for ch in text.chars() {
        let rows: [u8; 7] = match ch {
            'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
            'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
            'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
            'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
            'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
            'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
            'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
            'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
            'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
            'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
            'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
            'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
            'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
            'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
            'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
            'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
            'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
            '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
            '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
            '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
            '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
            '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b10001, 0b01110],
            _ => [0; 7],
        };
        for (ry, bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (bits & (1 << (4 - rx))) != 0 {
                    fill_rect(buf, x + rx * scale, y + (ry as i32) * scale, scale, scale, col);
                }
            }
        }
        x += 6 * scale;
    }
}
