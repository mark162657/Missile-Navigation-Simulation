use crate::tile_cache::SatelliteMosaic;
use crate::viewer3d::mesh_gen::{
    EffectVertex, MeshVertex, TerrainVertex, build_airframe_mesh, build_booster_mesh,
    build_flame_mesh, build_horizon_apron, build_wing_mesh,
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
    pub target_is_srgb: f32,
    pub _pad: [f32; 3],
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
    pub blit_bg: wgpu::BindGroup,
}

#[allow(dead_code)]
pub struct Gpu3dResources {
    pub target_format: wgpu::TextureFormat,
    pub offscreen_format: wgpu::TextureFormat,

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

    pub blit_pipeline: wgpu::RenderPipeline,
    pub blit_bgl: wgpu::BindGroupLayout,
    pub blit_sampler: wgpu::Sampler,
    pub blit_ubuf: wgpu::Buffer,

    pub mesh_airframe: StaticMesh,
    pub mesh_wing_r: StaticMesh,
    pub mesh_wing_l: StaticMesh,
    pub mesh_booster: StaticMesh,
    pub mesh_flame_outer: StaticMesh,
    pub mesh_flame_inner: StaticMesh,

    /// Reusable dynamic vertex buffers for ribbons/sprites/meshes (avoids per-frame reallocs)
    pub dyn_effect_vbo: wgpu::Buffer,
    pub dyn_effect_cap: usize,

    pub terrains: HashMap<u64, GpuTerrain>,
    pub viewports: HashMap<u64, ViewportTarget>,
}

impl Gpu3dResources {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, target_format: wgpu::TextureFormat) -> Self {
        let offscreen_format = wgpu::TextureFormat::Rgba8Unorm;
        let depth_format = wgpu::TextureFormat::Depth32Float;

        // --- Sky pipeline ---
        let sky_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sky_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/sky.wgsl").into()),
        });
        let sky_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky_bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });
        let sky_ubuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sky_ubuf"),
            size: std::mem::size_of::<SkyUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sky_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sky_bg"),
            layout: &sky_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: sky_ubuf.as_entire_binding(),
            }],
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

        // --- Terrain pipeline (Reversed-Z GreaterEqual!) ---
        let terrain_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("terrain_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/terrain.wgsl").into()),
        });
        let terrain_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("terrain_bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });
        let sat_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sat_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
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
            bind_group_layouts: &[&terrain_bgl, &sat_bgl],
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

        // --- PBR Mesh pipelines (opaque, alpha, additive flame) ---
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
            bind_group_layouts: &[&mesh_bgl],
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

        // --- Effects (ribbons & sprites) pipelines ---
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
            bind_group_layouts: &[&effect_bgl],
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

        // --- Blit pipeline into egui render pass ---
        let blit_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("blit_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/blit.wgsl").into()),
        });
        let blit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blit_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                uniform_entry(2, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let blit_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("blit_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let blit_ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("blit_ubuf"),
            contents: bytemuck::bytes_of(&BlitUniforms {
                target_is_srgb: if target_format.is_srgb() { 1.0 } else { 0.0 },
                _pad: [0.0; 3],
            }),
            usage: wgpu::BufferUsages::UNIFORM,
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

        let dyn_effect_cap = 32_768;
        let dyn_effect_vbo = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dyn_effect_vbo"),
            size: (dyn_effect_cap * std::mem::size_of::<EffectVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            target_format,
            offscreen_format,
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
            blit_pipeline,
            blit_bgl,
            blit_sampler,
            blit_ubuf,
            mesh_airframe: upload("airframe", &build_airframe_mesh()),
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
            let msaa_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("vp_msaa"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: MSAA_SAMPLES,
                dimension: wgpu::TextureDimension::D2,
                format: self.offscreen_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let resolve_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("vp_resolve"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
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
            let depth_view = depth_tex.create_view(&Default::default());
            let blit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("vp_blit_bg"),
                layout: &self.blit_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&resolve_view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.blit_sampler) },
                    wgpu::BindGroupEntry { binding: 2, resource: self.blit_ubuf.as_entire_binding() },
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
        let (ap_v, ap_i) = build_horizon_apron(z_min - 55.0);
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

fn create_texture_bg(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> wgpu::BindGroup {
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
        label: Some("sat_drape_tex"),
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

    let view = tex.create_view(&Default::default());
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sat_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
        ],
    })
}
