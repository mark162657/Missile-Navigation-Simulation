use crate::dem_mmap::DemMmap;
use crate::log_store::{build_assessment, delete_mission_log, export_report_json, load_mission_csv};
use crate::models::{
    DemMeta, FlightStats, GeoBounds, MissionData, MissionSummary, compute_flight_stats, fmt_dist,
    fmt_lat, fmt_lon, fmt_time, short_mission_id,
};
use crate::theme::{
    Palette, horizontal_splitter_bar, kv_row, primary_button, section_heading, seg_button,
    stat_box, status_pill, vertical_splitter,
};
use crate::tile_cache::TileCache;
use crate::viewer3d::{CameraMode, Viewer3D};
use crate::widgets::charts::show_debrief_charts;
use crate::widgets::map2d::Map2DWidget;
use eframe::egui::{self, Color32, CornerRadius, FontId, Pos2, Rect, ScrollArea, Sense, Stroke, Vec2};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutcomeFilter {
    All,
    Hit,
    Miss,
    Cfit,
    Timeout,
}

pub enum ReportCommand {
    None,
    RefreshList,
    EnsureDemForPoint(String),
    Toast(String, bool),
}

pub struct ReportScreen {
    pub data: Option<MissionData>,
    pub stats: FlightStats,
    pub compare_data: Option<MissionData>,

    // Playback state
    pub play_idx: usize,
    pub sim_time: f64,
    pub playing: bool,
    pub speed: f64,
    last_wall: Instant,
    last_pushed_idx: isize,

    // Library filter
    search: String,
    filter: OutcomeFilter,
    show_library: bool,
    confirm_delete_id: Option<String>,

    // Draggable layout splitters
    stage_height_px: f32,
    map_ratio: f32,
    rail_width_px: f32,

    pub map: Map2DWidget,
    pub viewer3d: Viewer3D,
}

impl ReportScreen {
    pub fn new() -> Self {
        let mut viewer3d = Viewer3D::new(303);
        viewer3d.camera_mode = CameraMode::Chase;
        Self {
            data: None,
            stats: FlightStats::default(),
            compare_data: None,
            play_idx: 0,
            sim_time: 0.0,
            playing: false,
            speed: 1.0,
            last_wall: Instant::now(),
            last_pushed_idx: -1,
            search: String::new(),
            filter: OutcomeFilter::All,
            show_library: true,
            confirm_delete_id: None,
            stage_height_px: 420.0,
            map_ratio: 0.42,
            rail_width_px: 248.0,
            map: Map2DWidget::new(303),
            viewer3d,
        }
    }

    pub fn load_mission_data(
        &mut self,
        data: MissionData,
        dems: &[DemMeta],
        mounted_dem: Option<&DemMmap>,
        tile_cache: &mut TileCache,
    ) -> Option<String> {
        self.playing = false;
        self.play_idx = 0;
        self.sim_time = data.frames.first().map(|f| f.t).unwrap_or(0.0);
        self.last_pushed_idx = -1;
        self.stats = compute_flight_stats(&data.frames);

        // Identify which DEM contains this flight
        let s0 = data.frames.first().map(|f| [f.truth.lat, f.truth.lon, f.truth.alt]);
        let needed_dem = data.dem_name.clone().or_else(|| {
            let s = s0?;
            dems.iter()
                .find(|d| d.bounds.contains(s[0], s[1]))
                .map(|d| d.name.clone())
        });

        let tgt = data
            .result
            .as_ref()
            .and_then(|r| r.target_gps)
            .or_else(|| data.trajectory.as_ref().and_then(|t| t.last().copied()))
            .or_else(|| data.frames.last().map(|f| [f.truth.lat, f.truth.lon, f.truth.alt]));

        let blast = data
            .result
            .as_ref()
            .and_then(|r| r.blast_radius_m)
            .unwrap_or(40.0) as f32;

        self.viewer3d.reset_flight();
        self.viewer3d.clear_origin();
        if let Some(d) = mounted_dem {
            if needed_dem.as_deref() == Some(d.meta.name.as_str()) {
                let bounds = frames_bounds(&data.frames);
                self.viewer3d.sync_terrain(d, Some(&bounds), tile_cache, 460);
            }
        }
        self.viewer3d.set_endpoints(s0, tgt, None, blast);
        self.viewer3d.set_plan(data.trajectory.as_deref());
        if let Some(first) = data.frames.first() {
            self.viewer3d.set_replay_frames(std::slice::from_ref(first));
            self.last_pushed_idx = 0;
        }
        self.viewer3d.reset_view();

        let pts: Vec<[f64; 3]> = data
            .frames
            .iter()
            .step_by((data.frames.len() / 150).max(1))
            .map(|f| [f.truth.lat, f.truth.lon, f.truth.alt])
            .collect();
        self.map.invalidate_dem();
        self.map.fit_points(&pts, Vec2::new(620.0, 420.0));

        self.data = Some(data);
        needed_dem
    }

    pub fn sync_mounted_dem(&mut self, dem: &DemMmap, tile_cache: &mut TileCache) {
        if let Some(data) = &self.data {
            let bounds = frames_bounds(&data.frames);
            self.viewer3d.sync_terrain(dem, Some(&bounds), tile_cache, 460);
            self.map.invalidate_dem();
        }
    }

    fn seek_to_index(&mut self, idx: usize) {
        let Some(data) = &self.data else { return };
        if data.frames.is_empty() {
            return;
        }
        let clamped = idx.min(data.frames.len() - 1);
        self.play_idx = clamped;
        self.sim_time = data.frames[clamped].t;
        if clamped as isize == self.last_pushed_idx + 1 {
            self.viewer3d.push_frame(&data.frames[clamped]);
        } else {
            self.viewer3d.set_replay_frames(&data.frames[..=clamped]);
        }
        self.last_pushed_idx = clamped as isize;
    }

    fn seek_to_time(&mut self, t: f64) {
        let Some(data) = &self.data else { return };
        if data.frames.is_empty() {
            return;
        }
        let idx = data.frames.partition_point(|f| f.t < t).min(data.frames.len() - 1);
        self.seek_to_index(idx);
    }

    fn step_playback(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_wall).as_secs_f64().clamp(0.0, 0.1);
        self.last_wall = now;

        if !self.playing {
            return;
        }
        let (total_len, target_idx) = {
            let Some(data) = &self.data else {
                self.playing = false;
                return;
            };
            if data.frames.len() < 2 {
                self.playing = false;
                return;
            }
            self.sim_time += dt * self.speed;
            let mut idx = self.play_idx;
            while idx + 1 < data.frames.len() && data.frames[idx + 1].t <= self.sim_time {
                idx += 1;
            }
            (data.frames.len(), idx)
        };
        if target_idx != self.play_idx {
            self.seek_to_index(target_idx);
        }
        if self.play_idx >= total_len - 1 {
            self.playing = false;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn show(
        &mut self,
        ctx: &egui::Context,
        p: &Palette,
        project_root: &Path,
        missions: &[MissionSummary],
        dems: &[DemMeta],
        active_dem: Option<&Arc<DemMmap>>,
        tile_cache: &mut TileCache,
    ) -> ReportCommand {
        let mut cmd = ReportCommand::None;
        self.step_playback();
        self.viewer3d.poll_mosaic(tile_cache);
        if self.playing {
            ctx.request_repaint();
        }

        // Left Collapsible Mission Library Sidebar (instant search, outcome filter, 2-flight comparison)
        if self.show_library {
            egui::SidePanel::left("rp_mission_library")
                .resizable(true)
                .default_width(275.0)
                .width_range(220.0..=380.0)
                .frame(egui::Frame::new().fill(p.panel).stroke(Stroke::new(1.0, p.border)))
                .show(ctx, |ui| {
                    egui::Frame::new().inner_margin(egui::Margin::same(10)).show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new(format!("Flights ({})", missions.len())).size(12.5).strong().color(p.ink));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if seg_button(ui, p, "Hide", false).clicked() {
                                    self.show_library = false;
                                }
                                if seg_button(ui, p, "Refresh", false).clicked() {
                                    cmd = ReportCommand::RefreshList;
                                }
                            });
                        });
                        ui.add_space(4.0);
                        ui.add(egui::TextEdit::singleline(&mut self.search).hint_text("Filter timestamp…").desired_width(ui.available_width()));
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing.x = 3.0;
                            for (f, lbl) in [
                                (OutcomeFilter::All, "All"),
                                (OutcomeFilter::Hit, "HIT"),
                                (OutcomeFilter::Miss, "MISS"),
                                (OutcomeFilter::Cfit, "CFIT"),
                                (OutcomeFilter::Timeout, "TIME"),
                            ] {
                                if seg_button(ui, p, lbl, self.filter == f).clicked() {
                                    self.filter = f;
                                }
                            }
                        });
                        if self.compare_data.is_some() {
                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                status_pill(ui, "Comparing 2 flights", p.compare, p.compare.gamma_multiply(0.18));
                                if seg_button(ui, p, "Clear", false).clicked() {
                                    self.compare_data = None;
                                    self.viewer3d.set_compare_frames(None);
                                }
                            });
                        }
                        ui.separator();

                        ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                            let q = self.search.trim().to_lowercase();
                            for m in missions {
                                let out = m.outcome_label();
                                let pass_f = match self.filter {
                                    OutcomeFilter::All => true,
                                    OutcomeFilter::Hit => out == "HIT",
                                    OutcomeFilter::Miss => out == "MISS",
                                    OutcomeFilter::Cfit => out == "CFIT",
                                    OutcomeFilter::Timeout => out == "TIMEOUT" || out == "ABORTED",
                                };
                                if !pass_f {
                                    continue;
                                }
                                if !q.is_empty() && !m.short_label().to_lowercase().contains(&q) && !out.to_lowercase().contains(&q) {
                                    continue;
                                }
                                let is_cur = self.data.as_ref().map_or(false, |d| d.id == m.id);
                                let is_cmp = self.compare_data.as_ref().map_or(false, |d| d.id == m.id);
                                let (oc_fg, oc_bg) = p.outcome_color(&out);

                                egui::Frame::new()
                                    .fill(if is_cur { p.surface_active } else { p.surface })
                                    .stroke(Stroke::new(1.0, if is_cur { p.accent } else { p.border }))
                                    .corner_radius(CornerRadius::same(5))
                                    .inner_margin(egui::Margin::symmetric(8, 6))
                                    .show(ui, |ui| {
                                        ui.horizontal(|ui| {
                                            if ui
                                                .add(
                                                    egui::Label::new(
                                                        egui::RichText::new(m.short_label())
                                                            .font(FontId::monospace(11.0))
                                                            .color(p.ink),
                                                    )
                                                    .sense(Sense::click()),
                                                )
                                                .clicked()
                                            {
                                                match load_mission_csv(project_root, m) {
                                                    Ok(md) => {
                                                        if let Some(dn) = self.load_mission_data(
                                                            md,
                                                            dems,
                                                            active_dem.map(|a| a.as_ref()),
                                                            tile_cache,
                                                        ) {
                                                            cmd = ReportCommand::EnsureDemForPoint(dn);
                                                        }
                                                    }
                                                    Err(e) => cmd = ReportCommand::Toast(e, true),
                                                }
                                            }
                                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                status_pill(ui, &out, oc_fg, oc_bg);
                                            });
                                        });
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                egui::RichText::new(format!("{} · {}", fmt_time(m.duration_s), fmt_dist(m.distance_flown_m)))
                                                    .font(FontId::monospace(10.5))
                                                    .color(p.ink_muted),
                                            );
                                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                if self.confirm_delete_id.as_deref() == Some(m.id.as_str()) {
                                                    if seg_button(ui, p, "Confirm?", true).clicked() {
                                                        self.confirm_delete_id = None;
                                                        match delete_mission_log(m) {
                                                            Ok(()) => cmd = ReportCommand::RefreshList,
                                                            Err(e) => cmd = ReportCommand::Toast(e, true),
                                                        }
                                                    }
                                                } else if ui.small_button("×").on_hover_text("Delete log").clicked() {
                                                    self.confirm_delete_id = Some(m.id.clone());
                                                }
                                                if ui
                                                    .selectable_label(is_cmp, egui::RichText::new("Cmp").size(10.5))
                                                    .on_hover_text("Overlay flight for comparison")
                                                    .clicked()
                                                {
                                                    if is_cmp {
                                                        self.compare_data = None;
                                                        self.viewer3d.set_compare_frames(None);
                                                    } else if let Ok(md) = load_mission_csv(project_root, m) {
                                                        self.viewer3d.set_compare_frames(Some(&md.frames));
                                                        self.compare_data = Some(md);
                                                    }
                                                }
                                            });
                                        });
                                    });
                                ui.add_space(4.0);
                            }
                        });
                    });
                });
        }

        // Main Report Area
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(p.bg))
            .show(ctx, |ui| {
                // Compact top bar inside Report
                egui::Frame::new()
                    .fill(p.surface)
                    .stroke(Stroke::new(1.0, p.border))
                    .inner_margin(egui::Margin::symmetric(12, 5))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            if !self.show_library && seg_button(ui, p, "Show Library", false).clicked() {
                                self.show_library = true;
                            }
                            let title = self
                                .data
                                .as_ref()
                                .map(|d| format!("Mission {}", short_mission_id(&d.id)))
                                .unwrap_or_else(|| "Select a mission from the library".into());
                            ui.label(egui::RichText::new(title).size(12.5).strong().color(p.ink));

                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if let Some(data) = &self.data {
                                    if primary_button(ui, p, "Export JSON", true).clicked() {
                                        let json = export_report_json(data);
                                        let default_name = format!("report_{}.json", data.id);
                                        if let Some(path) = rfd::FileDialog::new()
                                            .set_file_name(&default_name)
                                            .add_filter("JSON", &["json"])
                                            .save_file()
                                        {
                                            match std::fs::write(&path, json) {
                                                Ok(()) => cmd = ReportCommand::Toast(format!("Saved {}", path.display()), false),
                                                Err(e) => cmd = ReportCommand::Toast(format!("Export failed: {e}"), true),
                                            }
                                        }
                                    }
                                    if seg_button(ui, p, "Copy Summary", false).clicked() {
                                        let outcome = data
                                            .result
                                            .as_ref()
                                            .and_then(|r| r.outcome.as_deref())
                                            .unwrap_or("UNKNOWN");
                                        let txt = format!(
                                            "Mission {}\nOutcome: {}\n{}\n",
                                            data.id,
                                            outcome.to_uppercase(),
                                            build_assessment(outcome, data.result.as_ref(), &self.stats)
                                        );
                                        ctx.copy_text(txt);
                                        cmd = ReportCommand::Toast("Summary copied to clipboard".into(), false);
                                    }
                                }
                            });
                        });
                    });

                if self.data.is_none() {
                    ui.centered_and_justified(|ui| {
                        ui.label(
                            egui::RichText::new("Select a recorded flight on the left or complete a live mission to debrief.")
                                .size(13.0)
                                .color(p.ink_muted),
                        );
                    });
                    return;
                }

                ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                    // 1. Synchronized Replay Stage (2D Map | 3D Replay | Playhead Rail) with draggable splitters
                    let stage_h = self.stage_height_px.clamp(240.0, 760.0);
                    let (stage_rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), stage_h), Sense::hover());
                    let max_rail = (stage_rect.width() * 0.40).max(200.0);
                    let rail_w = self.rail_width_px.clamp(180.0, max_rail);
                    let avail_view = (stage_rect.width() - rail_w).max(320.0);
                    let map_w = (avail_view * self.map_ratio).clamp(160.0, (avail_view - 160.0).max(160.0));
                    let x_split1 = stage_rect.left() + map_w;
                    let x_split2 = stage_rect.right() - rail_w;

                    let r_map = Rect::from_min_max(stage_rect.left_top(), Pos2::new(x_split1 - 3.0, stage_rect.bottom()));
                    let r_3d = Rect::from_min_max(Pos2::new(x_split1 + 3.0, stage_rect.top()), Pos2::new(x_split2 - 3.0, stage_rect.bottom()));
                    let r_rail = Rect::from_min_max(Pos2::new(x_split2 + 3.0, stage_rect.top()), stage_rect.right_bottom());

                    let dem_ref = active_dem.map(|a| a.as_ref());
                    let data = self.data.as_ref().unwrap();
                    let slice = &data.frames[..=self.play_idx.min(data.frames.len() - 1)];
                    let s0 = data.frames.first().map(|f| [f.truth.lat, f.truth.lon, f.truth.alt]);
                    let tgt = data
                        .result
                        .as_ref()
                        .and_then(|r| r.target_gps)
                        .or_else(|| data.frames.last().map(|f| [f.truth.lat, f.truth.lon, f.truth.alt]));
                    let blast_r = data.result.as_ref().and_then(|r| r.blast_radius_m).unwrap_or(40.0);
                    let cmp_frames = self.compare_data.as_ref().map(|c| c.frames.as_slice());

                    ui.scope_builder(egui::UiBuilder::new().max_rect(r_map), |ui| {
                        self.map.show(
                            ui, p, dem_ref, tile_cache, s0, tgt, None, blast_r,
                            data.trajectory.as_deref(), slice, cmp_frames, None, false, "TLAM", "",
                        );
                    });

                    ui.scope_builder(egui::UiBuilder::new().max_rect(r_3d), |ui| {
                        self.viewer3d.show(ui, p);
                    });

                    // Playhead Telemetry Rail
                    ui.scope_builder(egui::UiBuilder::new().max_rect(r_rail), |ui| {
                        egui::Frame::new().fill(p.panel).inner_margin(egui::Margin::same(10)).show(ui, |ui| {
                            let cur = &self.data.as_ref().unwrap().frames[self.play_idx.min(self.data.as_ref().unwrap().frames.len() - 1)];
                            let sc = p.stage_color(&cur.stage);
                            ui.horizontal(|ui| {
                                ui.label(egui::RichText::new("Playhead State").size(12.0).strong().color(p.ink));
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    status_pill(ui, &cur.stage, sc, sc.gamma_multiply(0.18));
                                });
                            });
                            ui.add_space(4.0);
                            kv_row(ui, p, "Time", &fmt_time(cur.t), None);
                            kv_row(ui, p, "Latitude", &fmt_lat(cur.truth.lat), None);
                            kv_row(ui, p, "Longitude", &fmt_lon(cur.truth.lon), None);
                            kv_row(ui, p, "Altitude MSL", &format!("{:.0} m", cur.truth.alt), None);
                            kv_row(ui, p, "Height AGL", &cur.truth.agl.map(|a| format!("{a:.0} m")).unwrap_or_else(|| "—".into()), None);
                            kv_row(ui, p, "Ground Speed", &format!("{:.0} m/s", cur.vel.ground_speed), None);
                            kv_row(ui, p, "Vertical Speed", &format!("{:+.1} m/s", cur.vel.up), None);
                            kv_row(ui, p, "Heading / FPA", &format!("{:.1}° · {:+.1}°", cur.att.yaw, cur.att.fpa), None);
                            let pe_col = if cur.err.pos_m > 100.0 { p.danger } else if cur.err.pos_m > 50.0 { p.warn } else { p.ok };
                            kv_row(ui, p, "Position Error", &format!("{:.1} m", cur.err.pos_m), Some(pe_col));
                            kv_row(ui, p, "Altitude Error", &format!("{:+.1} m", cur.err.alt_m), None);
                            kv_row(ui, p, "To Target", &cur.progress.to_target_m.map(fmt_dist).unwrap_or_else(|| "—".into()), None);
                        });
                    });

                    // Vertical splitters: Map | 3D | Playhead Rail
                    let (dx1, rst1) = vertical_splitter(ui, p, "rp_map_3d_split", x_split1, stage_rect.top(), stage_rect.bottom());
                    if let Some(d) = dx1 {
                        self.map_ratio = ((map_w + d) / avail_view).clamp(0.18, 0.72);
                    }
                    if rst1 {
                        self.map_ratio = 0.42;
                    }
                    let (dx2, rst2) = vertical_splitter(ui, p, "rp_3d_rail_split", x_split2, stage_rect.top(), stage_rect.bottom());
                    if let Some(d) = dx2 {
                        self.rail_width_px = (rail_w - d).clamp(180.0, max_rail);
                    }
                    if rst2 {
                        self.rail_width_px = 248.0;
                    }

                    // Horizontal splitter to resize Replay Stage height!
                    let (dy, rsth) = horizontal_splitter_bar(ui, p, "rp_stage_h_split");
                    if let Some(d) = dy {
                        self.stage_height_px = (self.stage_height_px + d).clamp(240.0, 760.0);
                    }
                    if rsth {
                        self.stage_height_px = 420.0;
                    }

                    // 2. Stage-Colored Timeline Scrubber Bar
                    self.show_timeline_bar(ui, p);

                    // 3. Verdict, Metrics, Synchronized Debrief Charts & Assessment
                    egui::Frame::new().inner_margin(egui::Margin::same(16)).show(ui, |ui| {
                        self.show_debrief_body(ui, p);
                    });
                });
            });

        cmd
    }

    fn show_timeline_bar(&mut self, ui: &mut egui::Ui, p: &Palette) {
        let (frame_count, dur, cur_t, segs) = {
            let Some(data) = &self.data else { return };
            let dur = data.frames.last().map(|f| f.t).unwrap_or(1.0).max(0.01);
            let cur_t = data.frames.get(self.play_idx).map(|f| f.t).unwrap_or(0.0);
            let mut segs: Vec<(f32, f32, Color32)> = Vec::new();
            if !data.frames.is_empty() {
                let mut s_start = 0usize;
                let mut cur_st = data.frames[0].stage.as_str();
                for i in 1..=data.frames.len() {
                    let st = data.frames.get(i).map(|f| f.stage.as_str());
                    if st != Some(cur_st) {
                        let t0 = (data.frames[s_start].t / dur) as f32;
                        let t1 = (data.frames[(i - 1).min(data.frames.len() - 1)].t / dur) as f32;
                        segs.push((t0, t1, p.stage_color(cur_st)));
                        if let Some(ns) = st {
                            s_start = i;
                            cur_st = ns;
                        }
                    }
                }
            }
            (data.frames.len(), dur, cur_t, segs)
        };

        let mut seek_frac: Option<f64> = None;
        let mut restart_to_zero = false;

        egui::Frame::new()
            .fill(p.surface)
            .stroke(Stroke::new(1.0, p.border))
            .inner_margin(egui::Margin::symmetric(12, 8))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let play_lbl = if self.playing { "Pause" } else { "Play" };
                    if primary_button(ui, p, play_lbl, true).clicked() {
                        if !self.playing && self.play_idx + 1 >= frame_count {
                            restart_to_zero = true;
                        }
                        self.playing = !self.playing;
                        self.last_wall = Instant::now();
                    }
                    if seg_button(ui, p, "-5s", false).clicked() {
                        self.playing = false;
                        seek_frac = Some(((cur_t - 5.0) / dur).clamp(0.0, 1.0));
                    }
                    if seg_button(ui, p, "+5s", false).clicked() {
                        self.playing = false;
                        seek_frac = Some(((cur_t + 5.0) / dur).clamp(0.0, 1.0));
                    }

                    // Custom interactive scrubber track
                    let track_w = (ui.available_width() - 320.0).max(160.0);
                    let (track_r, resp) = ui.allocate_exact_size(Vec2::new(track_w, 24.0), Sense::click_and_drag());
                    let painter = ui.painter();
                    painter.rect_filled(track_r, CornerRadius::same(4), p.sunken);
                    for (t0, t1, col) in &segs {
                        let sr = Rect::from_min_max(
                            Pos2::new(track_r.left() + track_r.width() * t0, track_r.top() + 1.0),
                            Pos2::new(track_r.left() + track_r.width() * t1, track_r.bottom() - 1.0),
                        );
                        painter.rect_filled(sr, 0.0, col.gamma_multiply(0.24));
                    }
                    let frac = (cur_t / dur).clamp(0.0, 1.0) as f32;
                    let head_x = track_r.left() + track_r.width() * frac;
                    painter.rect_filled(
                        Rect::from_min_max(track_r.left_top(), Pos2::new(head_x, track_r.bottom())),
                        CornerRadius::same(4),
                        p.accent.gamma_multiply(0.22),
                    );
                    painter.line_segment(
                        [Pos2::new(head_x, track_r.top() - 2.0), Pos2::new(head_x, track_r.bottom() + 2.0)],
                        Stroke::new(2.0, p.accent),
                    );
                    painter.rect_stroke(track_r, CornerRadius::same(4), Stroke::new(1.0, p.border), egui::StrokeKind::Inside);

                    if resp.clicked() || resp.dragged() {
                        if let Some(pos) = resp.interact_pointer_pos() {
                            self.playing = false;
                            seek_frac = Some(((pos.x - track_r.left()) / track_r.width()).clamp(0.0, 1.0) as f64);
                        }
                    }

                    ui.label(
                        egui::RichText::new(format!("{} / {}", fmt_time(cur_t), fmt_time(dur)))
                            .font(FontId::monospace(11.5))
                            .color(p.ink),
                    );

                    for spd in [0.5, 1.0, 2.0, 5.0, 10.0] {
                        let lbl = if spd < 1.0 { "0.5×".into() } else { format!("{spd:.0}×") };
                        if seg_button(ui, p, &lbl, (self.speed - spd).abs() < 0.01).clicked() {
                            self.speed = spd;
                        }
                    }
                });
            });

        if restart_to_zero {
            self.seek_to_index(0);
        }
        if let Some(f) = seek_frac {
            self.seek_to_time(f * dur);
        }
    }

    fn show_debrief_body(&mut self, ui: &mut egui::Ui, p: &Palette) {
        let Some(data) = &self.data else { return };
        let r = data.result.as_ref();
        let outcome = r
            .and_then(|x| x.outcome.as_deref())
            .unwrap_or("TIMEOUT")
            .to_uppercase();
        let (oc_fg, oc_bg) = p.outcome_color(&outcome);
        let s = &self.stats;

        // Clean Verdict Banner (restrained typographic engineering debrief, no circular score ring!)
        egui::Frame::new()
            .fill(p.surface)
            .stroke(Stroke::new(1.0, p.border))
            .corner_radius(CornerRadius::same(6))
            .inner_margin(egui::Margin::symmetric(16, 12))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    status_pill(ui, &outcome, oc_fg, oc_bg);
                    ui.add_space(6.0);
                    ui.vertical(|ui| {
                        let headline = match outcome.as_str() {
                            "HIT" => "Target Neutralized",
                            "MISS" => "Impact Outside Lethal Radius",
                            "CFIT" => "Controlled Flight Into Terrain",
                            "TIMEOUT" => "Flight Time Ceiling Reached",
                            _ => "Mission Terminated",
                        };
                        ui.label(egui::RichText::new(headline).size(15.0).strong().color(p.ink));
                        ui.label(
                            egui::RichText::new(build_assessment(&outcome, r, s))
                                .size(12.0)
                                .color(p.ink_2),
                        );
                    });
                });
            });

        ui.add_space(12.0);

        // 8 Factual Engineering Metric Tiles
        egui::Grid::new("rp_metric_grid")
            .num_columns(4)
            .spacing([10.0, 10.0])
            .show(ui, |ui| {
                let miss_v = r.and_then(|x| x.miss_distance_m).map(fmt_dist).unwrap_or_else(|| "—".into());
                let miss_sub = match (r.and_then(|x| x.miss_distance_m), r.and_then(|x| x.blast_radius_m)) {
                    (Some(m), Some(b)) => if m <= b { format!("within {b:.0} m blast") } else { format!("outside {b:.0} m blast") },
                    _ => "radial miss".into(),
                };
                stat_box(ui, p, "Miss Distance", &miss_v, &miss_sub);
                stat_box(
                    ui,
                    p,
                    "Impact Angle",
                    &r.and_then(|x| x.impact_angle_deg).map(|a| format!("{a:.1}°")).unwrap_or_else(|| "—".into()),
                    "flight path at impact",
                );
                stat_box(
                    ui,
                    p,
                    "Impact Speed",
                    &r.and_then(|x| x.impact_speed_ms).map(|v| format!("{v:.0} m/s")).unwrap_or_else(|| "—".into()),
                    &r.and_then(|x| x.impact_speed_ms).map(|v| format!("Mach {:.2}", v / 340.3)).unwrap_or_default(),
                );
                stat_box(
                    ui,
                    p,
                    "Warhead",
                    r.and_then(|x| x.detonated).map(|d| if d { "Detonated" } else { "Dud" }).unwrap_or("—"),
                    r.and_then(|x| x.warhead_name.as_deref()).unwrap_or(""),
                );
                ui.end_row();

                stat_box(ui, p, "Flight Time", &fmt_time(r.and_then(|x| x.flight_time_s).unwrap_or(s.duration_s)), &format!("{} samples", s.samples));
                stat_box(ui, p, "Distance Flown", &fmt_dist(r.and_then(|x| x.distance_flown_m).unwrap_or(s.distance_flown_m)), "ground track");
                stat_box(ui, p, "Peak Nav Error", &format!("{:.1} m", s.max_pos_error_m), &format!("mean {:.1} m", s.mean_pos_error_m));
                stat_box(ui, p, "Min Cruise AGL", &format!("{:.1} m", s.min_agl_m), &format!("peak {:.0} m MSL", s.max_alt_m));
                ui.end_row();
            });

        ui.add_space(16.0);
        section_heading(ui, p, "Synchronized Flight Analysis (click any chart to scrub)");

        let cur_t = data.frames.get(self.play_idx).map(|f| f.t).unwrap_or(0.0);
        let cmp = self.compare_data.as_ref().map(|c| c.frames.as_slice());
        if let Some(seek_t) = show_debrief_charts(ui, p, &data.frames, cmp, cur_t) {
            self.playing = false;
            self.seek_to_time(seek_t);
        }
    }
}

fn frames_bounds(frames: &[crate::models::TelemetryFrame]) -> GeoBounds {
    let mut b = GeoBounds {
        west: 180.0,
        east: -180.0,
        south: 90.0,
        north: -90.0,
    };
    for f in frames {
        b.south = b.south.min(f.truth.lat);
        b.north = b.north.max(f.truth.lat);
        b.west = b.west.min(f.truth.lon);
        b.east = b.east.max(f.truth.lon);
    }
    b
}
