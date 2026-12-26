#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod backend_client;
mod dem_mmap;
mod log_store;
mod models;
mod screens;
mod theme;
mod tile_cache;
mod viewer3d;
mod widgets;

use crate::app::GncStudioApp;
use crate::viewer3d::gpu::Gpu3dResources;
use eframe::egui;
use eframe::wgpu;

fn load_app_icon() -> egui::IconData {
    let png_bytes = include_bytes!("../assets/icon_256.png");
    let img = image::load_from_memory(png_bytes)
        .expect("embedded app icon PNG")
        .into_rgba8();
    let (width, height) = img.dimensions();
    egui::IconData {
        rgba: img.into_raw(),
        width,
        height,
    }
}

fn main() -> eframe::Result {
    let mut wgpu_options = eframe::egui_wgpu::WgpuConfiguration::default();
    wgpu_options.wgpu_setup = eframe::egui_wgpu::WgpuSetup::CreateNew(
        eframe::egui_wgpu::WgpuSetupCreateNew {
            instance_descriptor: wgpu::InstanceDescriptor {
                backends: wgpu::Backends::PRIMARY,
                ..Default::default()
            },
            power_preference: wgpu::PowerPreference::HighPerformance,
            device_descriptor: std::sync::Arc::new(|adapter| wgpu::DeviceDescriptor {
                label: Some("missile_gnc_studio_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults()
                    .using_resolution(adapter.limits()),
                memory_hints: wgpu::MemoryHints::Performance,
            }),
            ..Default::default()
        },
    );

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Missile GNC Studio")
            .with_icon(std::sync::Arc::new(load_app_icon()))
            .with_inner_size([1480.0, 920.0])
            .with_min_inner_size([1024.0, 660.0]),
        renderer: eframe::Renderer::Wgpu,
        wgpu_options,
        ..Default::default()
    };

    eframe::run_native(
        "Missile GNC Studio",
        native_options,
        Box::new(|cc| {
            if let Some(render_state) = &cc.wgpu_render_state {
                let resources = Gpu3dResources::new(
                    &render_state.device,
                    &render_state.queue,
                    render_state.target_format,
                );
                render_state
                    .renderer
                    .write()
                    .callback_resources
                    .insert(resources);
            }
            Ok(Box::new(GncStudioApp::new(cc)))
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dem_mmap::DemMmap;
    use crate::log_store::scan_missions;
    use crate::models::{DemMeta, GeoBounds, terminal_pullup_gps};
    use std::path::Path;
    use std::time::Instant;

    #[test]
    fn test_wgpu_shaders_and_pipelines_compile() {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }));
        let Some(adapter) = adapter else {
            // Headless environment without GPU adapter
            return;
        };
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("test_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .expect("Failed to create wgpu test device");

        let _res = Gpu3dResources::new(&device, &queue, wgpu::TextureFormat::Bgra8UnormSrgb);
    }

    #[test]
    fn test_iran_dem_mmap_ocean_and_caspian_water_detection() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
        let npy = root.join("data/dem/cache/merged_dem_iran_N31_N41_E44_E54_filled.f32.npy");
        if !npy.exists() {
            return;
        }
        let meta = DemMeta {
            name: "merged_dem_iran_N31_N41_E44_E54_filled.tif".into(),
            width: 39601,
            height: 39601,
            crs: "EPSG:4326".into(),
            bounds: GeoBounds {
                west: 43.99986111111111,
                south: 30.999861111111116,
                east: 55.000138888888884,
                north: 42.00013888888889,
            },
            resolution_deg: 11.0 / 39600.0,
            nodata: Some(-32768.0),
            tif_path: None,
            cache_path: Some(npy.to_string_lossy().into()),
            cache_ready: true,
            transform: None,
            error: None,
        };
        let t0 = Instant::now();
        let dem = DemMmap::open(meta, &npy).expect("open Iran mmap");
        let patch = dem.sample_3d_patch(&dem.meta.bounds, 200);
        let dt = t0.elapsed();
        let water_count = patch.water_mask.iter().filter(|&&w| w > 0.5).count();
        let land_count = patch.water_mask.iter().filter(|&&w| w < 0.2).count();
        assert!(water_count > 1000, "Expected Caspian Sea & Persian Gulf water cells, got {water_count}");
        assert!(land_count > 10000, "Expected mountain/plateau land cells, got {land_count}");
        assert!(dt.as_secs_f32() < 2.0, "DEM mmap + 3D patch should be fast, took {dt:?}");
    }

    #[test]
    fn test_parallel_mission_log_scan() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
        let t0 = Instant::now();
        let list = scan_missions(root);
        let dt = t0.elapsed();
        assert!(dt.as_secs_f32() < 3.0, "Parallel scan took too long: {dt:?}");
        if !list.is_empty() {
            assert!(list[0].samples > 0);
        }
    }

    #[test]
    fn test_terminal_pullup_geometry() {
        let traj = vec![[35.0, 50.0, 1000.0], [35.2, 50.0, 1000.0], [35.4, 50.0, 1000.0]];
        let pu = terminal_pullup_gps(880.0, 4.0, -30.0, &traj, [35.4, 50.0, 1000.0]);
        assert!(pu.is_some());
    }

    #[test]
    fn test_wgpu_iran_terrain_renders_ground_pixels() {
        use crate::viewer3d::gpu::{SkyUniforms, TerrainUniforms};
        use crate::viewer3d::mesh_gen::build_terrain_mesh;
        use glam::{Mat4, Vec3};

        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
        let npy = root.join("data/dem/cache/merged_dem_iran_N31_N41_E44_E54_filled.f32.npy");
        if !npy.exists() {
            return;
        }
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..Default::default()
        });
        let Some(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        })) else {
            return;
        };
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("terrain_render_test_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .expect("device");

        let meta = DemMeta {
            name: "merged_dem_iran_N31_N41_E44_E54_filled.tif".into(),
            width: 39601,
            height: 39601,
            crs: "EPSG:4326".into(),
            bounds: GeoBounds {
                west: 43.99986111111111,
                south: 30.999861111111116,
                east: 55.000138888888884,
                north: 42.00013888888889,
            },
            resolution_deg: 11.0 / 39600.0,
            nodata: Some(-32768.0),
            tif_path: None,
            cache_path: Some(npy.to_string_lossy().into()),
            cache_ready: true,
            transform: None,
            error: None,
        };
        let dem = DemMmap::open(meta, &npy).expect("open Iran DEM");

        // Exact corridor from screenshot: ~32.13N..32.58N, 51.39E..51.41E
        let corridor = GeoBounds {
            west: 51.39,
            south: 32.13,
            east: 51.41,
            north: 32.58,
        }
        .padded(0.38, 0.28)
        .clamp_to(&dem.meta.bounds);
        let (lat0, lon0) = corridor.center();
        let patch = dem.sample_3d_patch(&corridor, 256);
        let (verts, indices) = build_terrain_mesh(&patch, lat0, lon0);

        let mut res = Gpu3dResources::new(&device, &queue, wgpu::TextureFormat::Rgba8Unorm);
        res.upload_terrain(&device, &queue, 202, 1, &verts, &indices, patch.z_min, None);

        // Camera chasing missile at 32.56N, 51.407E, ALT 2241m (AGL ~617m), v_exag=1.5
        let m_per_lon = 111_320.0 * lat0.to_radians().cos();
        let v_exag = 1.5f32;
        let tgt = Vec3::new(
            ((51.407 - lon0) * m_per_lon) as f32,
            ((32.56 - lat0) * 111_320.0) as f32,
            2241.0 * v_exag,
        );
        let el = 0.24f32;
        let az = -0.36f32;
        let dist = 360.0f32;
        let dir = Vec3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin());
        let eye = tgt + dir * dist;
        let forward = (tgt - eye).normalize();
        let right = forward.cross(Vec3::Z).normalize();
        let up = right.cross(forward).normalize();
        let fov_y = 48.0f32.to_radians();
        let near = 1.0f32;
        let proj = Mat4::perspective_infinite_reverse_rh(fov_y, 1.0, near);
        let vp = proj * Mat4::look_to_rh(eye, forward, up);

        let sun = Vec3::new(-0.62, 0.48, 0.62).normalize();
        let sky = SkyUniforms {
            cam_f_tan: [forward.x, forward.y, forward.z, (fov_y * 0.5).tan()],
            cam_r_asp: [right.x, right.y, right.z, 1.0],
            cam_u_time: [up.x, up.y, up.z, 1.0],
            sun_int: [sun.x, sun.y, sun.z, 1.0],
            zenith: [0.018, 0.078, 0.245, 1.0],
            horizon: [0.53, 0.72, 0.99, 1.0],
            sun_tint: [1.36, 0.99, 0.62, 1.0],
        };
        queue.write_buffer(&res.sky_ubuf, 0, bytemuck::bytes_of(&sky));

        let tu_main = TerrainUniforms {
            vp: vp.to_cols_array_2d(),
            cam_pos_exag: [eye.x, eye.y, eye.z, v_exag],
            sun_dir_time: [sun.x, sun.y, sun.z, 1.0],
            fog_col_dens: [0.53, 0.72, 0.99, 1.0 / 24_500.0],
            sun_col_amb: [4.25, 3.62, 2.89, 0.08],
            light_pos_rad: [0.0; 4],
            light_col: [0.0; 4],
            merc_bounds: [0.0, 0.0, 1.0, 1.0],
            elev_params: [patch.z_min, patch.z_max, 100.0, 0.0],
            mode_flags: [0.0, 0.0, 0.0, 1.0],
        };
        queue.write_buffer(&res.terrain_ubuf_main, 0, bytemuck::bytes_of(&tu_main));
        let mut tu_apron = tu_main;
        tu_apron.mode_flags[2] = 1.0;
        queue.write_buffer(&res.terrain_ubuf_apron, 0, bytemuck::bytes_of(&tu_apron));

        let size = 64u32; // bytes_per_row = 64 * 4 = 256 (aligned!)
        res.ensure_viewport(&device, 202, size, size);
        let out_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("t_out"),
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_view = out_tex.create_view(&Default::default());

        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (size * size * 4) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let target = res.viewports.get(&202).unwrap();
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("test_hdr_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.msaa_view,
                    resolve_target: Some(&target.resolve_view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &target.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&res.sky_pipeline);
            pass.set_bind_group(0, &res.sky_bg, &[]);
            pass.draw(0..3, 0..1);

            let terr = res.terrains.get(&202).unwrap();
            pass.set_pipeline(&res.terrain_pipeline);
            pass.set_bind_group(2, &res.noise_bg, &[]);
            pass.set_bind_group(0, &res.terrain_bg_apron, &[]);
            pass.set_bind_group(1, &res.fallback_sat_bg, &[]);
            pass.set_vertex_buffer(0, terr.apron_vbo.slice(..));
            pass.set_index_buffer(terr.apron_ibo.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..terr.apron_count, 0, 0..1);

            pass.set_bind_group(0, &res.terrain_bg_main, &[]);
            pass.set_bind_group(1, &terr.sat_bg, &[]);
            pass.set_vertex_buffer(0, terr.vbo.slice(..));
            pass.set_index_buffer(terr.ibo.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..terr.index_count, 0, 0..1);
        }
        {
            let mut bpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("test_bloom_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.bloom_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            bpass.set_pipeline(&res.bloom_pipeline);
            bpass.set_bind_group(0, &target.bloom_bg, &[]);
            bpass.draw(0..3, 0..1);
        }
        {
            let mut ppass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("test_post_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &out_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            ppass.set_pipeline(&res.blit_pipeline);
            ppass.set_bind_group(0, &target.blit_bg, &[]);
            ppass.draw(0..3, 0..1);
        }
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &out_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size * 4),
                    rows_per_image: Some(size),
                },
            },
            wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
        );
        queue.submit(Some(enc.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().expect("map readback");
        let data = slice.get_mapped_range();

        let px = |x: u32, y: u32| -> [u8; 4] {
            let i = ((y * size + x) * 4) as usize;
            [data[i], data[i + 1], data[i + 2], data[i + 3]]
        };
        let top_px = px(32, 4);
        let mid_px = px(32, 32);
        let bot_px = px(32, 56);
        // Sample across the top sky band so a single sunlit cloud puff doesn't mask blue sky
        let blue_sky_px = (0..size)
            .filter(|&x| {
                let c = px(x, 2);
                c[2] > c[0] && c[2] > 140
            })
            .count();
        eprintln!(
            "Iran 3D test pixels — top(sky)={top_px:?}, mid(terrain)={mid_px:?}, bot(terrain)={bot_px:?}, blue_sky={blue_sky_px}/{size}, z=[{:.0},{:.0}]",
            patch.z_min, patch.z_max
        );
        // Bottom half MUST be warm desert/montane terrain (R > B), NOT sky below_col!
        assert!(
            bot_px[0] > bot_px[2],
            "Expected warm Iran ground at bottom of viewport, got {bot_px:?}"
        );
        assert_ne!(
            [bot_px[0], bot_px[1], bot_px[2]],
            [166, 178, 187],
            "Ground was missing (showing sky below_col)"
        );
        // Top sky band should contain blue sky (even with volumetric clouds present)
        assert!(
            blue_sky_px >= (size as usize) / 4,
            "Expected blue sky pixels along top band, got {blue_sky_px}/{size} (sample {top_px:?})"
        );
    }
}
