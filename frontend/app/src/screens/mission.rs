use crate::backend_client::{BackendClient, LiveCommand};
use crate::dem_mmap::DemMmap;
use crate::models::{ArmedMission, GeoBounds, TelemetryFrame, fmt_dist, fmt_lat, fmt_lon, fmt_time};
use crate::theme::{
    Palette, danger_button, kv_row, primary_button, section_heading, seg_button, status_pill,
    value_bar, vertical_splitter,
};
use crate::tile_cache::TileCache;
use crate::viewer3d::{CameraMode, Viewer3D};
use crate::widgets::charts::show_live_deviation_charts;
use crate::widgets::map2d::Map2DWidget;
use crate::widgets::pfd::PfdWidget;
use eframe::egui::{self, FontId, ScrollArea, Vec2};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageLayout {
    Split,
    Focus3D,
    FocusMap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MonitorTab {
    Navigation,
    Controls,
    Weather,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunState {
    Empty,
    Ready,
    Running,
    Paused,
    Done,
}

pub enum MissionCommand {
    None,
    GoPlanning,
    GoReport,
}

pub struct MissionScreen {
    pub stage_layout: StageLayout,
    stage_split_ratio: f32,
    pfd_width_px: f32,
    charts_ratio: f32,
    mon_tab: MonitorTab,
    pub run_state: RunState,
    pub view_factor: f64,
    pub armed: Option<ArmedMission>,
    pub frames: Vec<TelemetryFrame>,
    pub initial_dist_m: Option<f64>,

    pub viewer3d: Viewer3D,
    pub map: Map2DWidget,
    pub pfd: PfdWidget,
}

impl MissionScreen {
    pub fn new() -> Self {
        let mut viewer3d = Viewer3D::new(202);
        viewer3d.camera_mode = CameraMode::Chase;
        Self {
            stage_layout: StageLayout::Split,
            stage_split_ratio: 0.58,
            pfd_width_px: 255.0,
            charts_ratio: 0.36,
            mon_tab: MonitorTab::Navigation,
            run_state: RunState::Empty,
            view_factor: 1.0,
            armed: None,
            frames: Vec::new(),
            initial_dist_m: None,
            viewer3d,
            map: Map2DWidget::new(202),
            pfd: PfdWidget::default(),
        }
    }

    pub fn arm_mission(
        &mut self,
        mission: ArmedMission,
        dem: Option<&DemMmap>,
        tile_cache: &mut TileCache,
    ) {
        self.frames.clear();
        self.initial_dist_m = None;
        self.viewer3d.reset_flight();
        self.viewer3d.clear_origin();
        let blast = mission
            .profile
            .warhead
            .as_ref()
            .map(|w| w.blast_radius_m as f32)
            .unwrap_or(mission.config.detonation_radius_m as f32);

        if let Some(d) = dem {
            let bounds = mission_bounds(&mission.trajectory, mission.start_gps, mission.target_gps);
            self.viewer3d.sync_terrain(d, Some(&bounds), tile_cache, 480);
        }
        self.viewer3d.set_endpoints(
            Some(mission.start_gps),
            Some(mission.target_gps),
            mission.pullup_gps,
            blast,
        );
        self.viewer3d.set_plan(Some(&mission.trajectory));
        self.viewer3d.reset_view();

        self.map.invalidate_dem();
        self.map.fit_points(&mission.trajectory, Vec2::new(720.0, 480.0));

        self.armed = Some(mission);
        self.run_state = RunState::Ready;
    }

    pub fn launch_live(&mut self, backend: &mut BackendClient) {
        let Some(m) = &self.armed else { return };
        self.frames.clear();
        self.initial_dist_m = None;
        self.viewer3d.reset_flight();
        self.viewer3d.set_camera_mode(CameraMode::Chase);
        self.run_state = RunState::Running;

        let spec = serde_json::json!({
            "profile": m.profile.name,
            "config": {
                "dem_name": m.dem_name,
                "start_gps": m.start_gps,
                "target_gps": m.target_gps,
                "trajectory": m.trajectory,
                "engine": m.config.engine,
                "downsample_k": m.config.downsample_k,
                "heuristic_weight": m.config.heuristic_weight,
                "impact_angle_deg": m.config.impact_angle_deg,
                "detonation_radius_m": m.config.detonation_radius_m,
                "wind_speed_ref_ms": m.config.wind_speed_ref_ms,
                "wind_from_deg": m.config.wind_from_deg,
                "max_flight_time_s": m.config.max_flight_time_s,
                "view_factor": self.view_factor,
            }
        });
        backend.start_live(spec);
    }

    pub fn abort_live(&mut self, backend: &mut BackendClient) {
        backend.stop_live();
        self.run_state = if self.armed.is_some() { RunState::Ready } else { RunState::Empty };
    }

    pub fn push_live_frame(&mut self, frame: TelemetryFrame) {
        if let Some(d) = frame.progress.to_target_m {
            self.initial_dist_m = Some(self.initial_dist_m.map_or(d, |cur| cur.max(d)));
        }
        self.viewer3d.push_frame(&frame);
        self.frames.push(frame);
    }

    pub fn show(
        &mut self,
        ctx: &egui::Context,
        p: &Palette,
        active_dem: Option<&Arc<DemMmap>>,
        backend: &mut BackendClient,
        tile_cache: &mut TileCache,
    ) -> MissionCommand {
        let mut cmd = MissionCommand::None;
        self.viewer3d.poll_mosaic(tile_cache);
        if self.viewer3d.patch.is_none() {
            if let (Some(m), Some(d)) = (&self.armed, active_dem) {
                let bounds = mission_bounds(&m.trajectory, m.start_gps, m.target_gps);
                self.viewer3d.sync_terrain(d, Some(&bounds), tile_cache, 480);
            }
        }

        // Top Stage Banner & Live Transport Controls
        egui::TopBottomPanel::top("mc_stage_banner")
            .exact_height(46.0)
            .frame(egui::Frame::new().fill(p.panel).stroke(egui::Stroke::new(1.0, p.border)))
            .show(ctx, |ui| {
                egui::Frame::new().inner_margin(egui::Margin::symmetric(12, 6)).show(ui, |ui| {
                    cmd = self.show_stage_and_transport_bar(ui, p, backend);
                });
            });

        // Bottom Instrument Deck (PFD | Live Flight Monitor | Deviation Charts)
        egui::TopBottomPanel::bottom("mc_instrument_deck")
            .resizable(true)
            .default_height(255.0)
            .height_range(185.0..=440.0)
            .frame(egui::Frame::new().fill(p.panel).stroke(egui::Stroke::new(1.0, p.border)))
            .show(ctx, |ui| {
                let full = ui.available_rect_before_wrap();
                let max_pfd = (full.width() * 0.42).max(200.0);
                let pfd_w = self.pfd_width_px.clamp(170.0, max_pfd);
                let max_charts = (full.width() - pfd_w - 190.0).max(200.0);
                let charts_w = (full.width() * self.charts_ratio).clamp(200.0, max_charts);
                let x_split1 = full.left() + pfd_w;
                let x_split2 = (full.right() - charts_w).max(x_split1 + 170.0);

                let r_pfd = egui::Rect::from_min_max(full.left_top(), egui::pos2(x_split1 - 3.0, full.bottom()));
                let r_mon = egui::Rect::from_min_max(egui::pos2(x_split1 + 3.0, full.top()), egui::pos2(x_split2 - 3.0, full.bottom()));
                let r_cht = egui::Rect::from_min_max(egui::pos2(x_split2 + 3.0, full.top()), full.right_bottom());

                let last_frame = self.frames.last();

                // 1. PFD Bay
                ui.scope_builder(egui::UiBuilder::new().max_rect(r_pfd), |ui| {
                    self.pfd.show(ui, p, last_frame);
                });

                // 2. Flight Monitor Bay
                ui.scope_builder(egui::UiBuilder::new().max_rect(r_mon), |ui| {
                    egui::Frame::new()
                        .fill(p.surface)
                        .inner_margin(egui::Margin::symmetric(10, 4))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(egui::RichText::new("Flight Monitor").size(11.5).strong().color(p.ink));
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    for (tab, lbl) in [
                                        (MonitorTab::Weather, "Weather"),
                                        (MonitorTab::Controls, "Controls"),
                                        (MonitorTab::Navigation, "Navigation"),
                                    ] {
                                        if seg_button(ui, p, lbl, self.mon_tab == tab).clicked() {
                                            self.mon_tab = tab;
                                        }
                                    }
                                });
                            });
                        });
                    ui.separator();
                    ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                        egui::Frame::new().inner_margin(egui::Margin::symmetric(12, 6)).show(ui, |ui| {
                            self.show_monitor_body(ui, p);
                        });
                    });
                });

                // 3. Deviation Charts Bay
                ui.scope_builder(egui::UiBuilder::new().max_rect(r_cht), |ui| {
                    egui::Frame::new()
                        .fill(p.surface)
                        .inner_margin(egui::Margin::symmetric(10, 4))
                        .show(ui, |ui| {
                            ui.label(egui::RichText::new("Deviation & Guidance Telemetry").size(11.5).strong().color(p.ink));
                        });
                    ui.separator();
                    egui::Frame::new().inner_margin(egui::Margin::same(8)).show(ui, |ui| {
                        show_live_deviation_charts(ui, p, &self.frames);
                    });
                });

                // Draggable splitters for PFD | Monitor | Charts
                let (dx1, rst1) = vertical_splitter(ui, p, "mc_pfd_split", x_split1, full.top(), full.bottom());
                if let Some(d) = dx1 {
                    self.pfd_width_px = (pfd_w + d).clamp(170.0, max_pfd);
                }
                if rst1 {
                    self.pfd_width_px = 255.0;
                }
                let (dx2, rst2) = vertical_splitter(ui, p, "mc_charts_split", x_split2, full.top(), full.bottom());
                if let Some(d) = dx2 {
                    self.charts_ratio = ((charts_w - d) / full.width().max(1.0)).clamp(0.18, 0.58);
                }
                if rst2 {
                    self.charts_ratio = 0.36;
                }
            });

        // Main Visual Stage: 3D Flight View + 2D Tactical Map
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(p.bg))
            .show(ctx, |ui| {
                let dem_ref = active_dem.map(|d| d.as_ref());
                let start = self.armed.as_ref().map(|a| a.start_gps);
                let target = self.armed.as_ref().map(|a| a.target_gps);
                let pullup = self.armed.as_ref().and_then(|a| a.pullup_gps);
                let plan = self.armed.as_ref().map(|a| a.trajectory.as_slice());
                let blast_r = self
                    .armed
                    .as_ref()
                    .and_then(|a| a.profile.warhead.as_ref())
                    .map(|w| w.blast_radius_m)
                    .unwrap_or(25.0);
                let info = if let Some(f) = self.frames.last() {
                    format!("ALT {:.0} m · SPD {:.0} m/s · ERR {:.1} m", f.truth.alt, f.vel.ground_speed, f.err.pos_m)
                } else if self.armed.is_some() {
                    "Route armed — press Launch".into()
                } else {
                    "No route armed — configure in Planning".into()
                };

                match self.stage_layout {
                    StageLayout::Focus3D => {
                        self.viewer3d.show(ui, p);
                    }
                    StageLayout::FocusMap => {
                        self.map.show(
                            ui, p, dem_ref, tile_cache, start, target, pullup, blast_r, plan,
                            &self.frames, None, None, false, "TLAM-01", &info,
                        );
                    }
                    StageLayout::Split => {
                        let full = ui.available_rect_before_wrap();
                        let split_x = full.left() + (full.width() * self.stage_split_ratio).clamp(200.0, (full.width() - 200.0).max(200.0));
                        let left_r = egui::Rect::from_min_max(full.left_top(), egui::pos2(split_x - 3.0, full.bottom()));
                        let right_r = egui::Rect::from_min_max(egui::pos2(split_x + 3.0, full.top()), full.right_bottom());
                        ui.scope_builder(egui::UiBuilder::new().max_rect(left_r), |ui| {
                            self.viewer3d.show(ui, p);
                        });
                        ui.scope_builder(egui::UiBuilder::new().max_rect(right_r), |ui| {
                            self.map.show(
                                ui, p, dem_ref, tile_cache, start, target, pullup, blast_r, plan,
                                &self.frames, None, None, false, "TLAM-01", &info,
                            );
                        });
                        let (dx, reset) = vertical_splitter(ui, p, "mc_3d_map_split", split_x, full.top(), full.bottom());
                        if let Some(d) = dx {
                            self.stage_split_ratio = ((split_x - full.left() + d) / full.width().max(1.0)).clamp(0.18, 0.82);
                        }
                        if reset {
                            self.stage_split_ratio = 0.58;
                        }
                    }
                }
            });

        cmd
    }

    fn show_stage_and_transport_bar(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        backend: &mut BackendClient,
    ) -> MissionCommand {
        let mut cmd = MissionCommand::None;
        let stage = self
            .frames
            .last()
            .map(|f| f.stage.clone())
            .unwrap_or_else(|| "PRE_LAUNCHED".to_string());
        let t_str = self
            .frames
            .last()
            .map(|f| fmt_time(f.t))
            .unwrap_or_else(|| "00:00.0".into());
        let rem_str = self
            .frames
            .last()
            .and_then(|f| f.progress.to_target_m)
            .map(fmt_dist)
            .unwrap_or_else(|| "—".into());
        let fuel_pct: Option<f64> = self
            .frames
            .last()
            .and_then(|f| f.prop.as_ref())
            .and_then(|prop| match (prop.fuel_kg, prop.fuel_capacity_kg) {
                (Some(fuel), Some(cap)) if cap > 0.0 => Some((fuel / cap * 100.0).clamp(0.0, 100.0)),
                _ => None,
            });
        let st_col = p.stage_color(&stage);

        ui.horizontal(|ui| {
            status_pill(ui, &stage, st_col, st_col.gamma_multiply(0.18));

            // Compact 4-stage timeline pips
            let stages = ["BOOST", "CRUISE", "TERMINAL", "IMPACT"];
            let cur_idx = stages.iter().position(|&s| s == stage.as_str());
            for (i, &s) in stages.iter().enumerate() {
                let active = cur_idx == Some(i);
                let past = cur_idx.map_or(false, |ci| i < ci);
                let c = if active { st_col } else if past { p.ink_2 } else { p.ink_muted.gamma_multiply(0.5) };
                ui.label(egui::RichText::new(s).font(FontId::monospace(10.0)).color(c));
                if i < stages.len() - 1 {
                    ui.label(egui::RichText::new("·").color(p.border_strong));
                }
            }

            ui.separator();
            ui.label(egui::RichText::new(format!("T+ {t_str}   TGT {rem_str}")).font(FontId::monospace(11.5)).color(p.ink));

            if let Some(pct) = fuel_pct {
                ui.label(
                    egui::RichText::new(format!("FUEL {pct:.0}%"))
                        .font(FontId::monospace(11.0))
                        .color(if pct < 15.0 { p.danger } else { p.ink_muted }),
                );
            }

            // Right-aligned transport + layout switcher
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                // Main Launch / Abort / Relaunch button
                match self.run_state {
                    RunState::Empty => {
                        if seg_button(ui, p, "Plan Mission", false).clicked() {
                            cmd = MissionCommand::GoPlanning;
                        }
                    }
                    RunState::Ready | RunState::Done => {
                        let lbl = if self.run_state == RunState::Done { "Relaunch" } else { "Launch" };
                        if primary_button(ui, p, lbl, self.armed.is_some() && backend.connected).clicked() {
                            self.launch_live(backend);
                        }
                        if self.run_state == RunState::Done {
                            if seg_button(ui, p, "Final Report ->", false).clicked() {
                                cmd = MissionCommand::GoReport;
                            }
                        }
                    }
                    RunState::Running => {
                        if danger_button(ui, p, "Abort").clicked() {
                            self.abort_live(backend);
                        }
                        if seg_button(ui, p, "Pause", false).clicked() {
                            self.run_state = RunState::Paused;
                            backend.send_live_cmd(LiveCommand::Pause);
                        }
                    }
                    RunState::Paused => {
                        if danger_button(ui, p, "Abort").clicked() {
                            self.abort_live(backend);
                        }
                        if primary_button(ui, p, "Resume", true).clicked() {
                            self.run_state = RunState::Running;
                            backend.send_live_cmd(LiveCommand::Resume);
                        }
                    }
                }

                ui.separator();
                // Live Mid-Flight Speed Switcher (works dynamically during flight!)
                for spd in [20.0, 10.0, 5.0, 2.0, 1.0, 0.5] {
                    let lbl = if spd < 1.0 { "0.5×".to_string() } else { format!("{spd:.0}×") };
                    let sel = (self.view_factor - spd).abs() < 0.01;
                    if seg_button(ui, p, &lbl, sel).clicked() {
                        self.view_factor = spd;
                        if matches!(self.run_state, RunState::Running | RunState::Paused) {
                            backend.send_live_cmd(LiveCommand::Speed(spd));
                        }
                    }
                }

                ui.separator();
                for (lay, lbl) in [
                    (StageLayout::FocusMap, "Map"),
                    (StageLayout::Focus3D, "3D"),
                    (StageLayout::Split, "Split"),
                ] {
                    if seg_button(ui, p, lbl, self.stage_layout == lay).clicked() {
                        self.stage_layout = lay;
                    }
                }
            });
        });
        cmd
    }

    fn show_monitor_body(&self, ui: &mut egui::Ui, p: &Palette) {
        let Some(f) = self.frames.last() else {
            ui.centered_and_justified(|ui| {
                let msg = if self.armed.is_some() {
                    "Route armed. Press Launch to start 500 Hz live telemetry."
                } else {
                    "No mission armed. Plan a route in Planning first."
                };
                ui.label(egui::RichText::new(msg).size(12.0).color(p.ink_muted));
            });
            return;
        };

        match self.mon_tab {
            MonitorTab::Navigation => {
                section_heading(ui, p, "Fused Estimate & Accuracy");
                kv_row(ui, p, "Est Position", &format!("{}  {}", fmt_lat(f.est.lat), fmt_lon(f.est.lon)), None);
                kv_row(ui, p, "Est Altitude", &format!("{:.1} m MSL", f.est.alt), None);
                let pe_col = if f.err.pos_m > 100.0 { p.danger } else if f.err.pos_m > 50.0 { p.warn } else { p.ok };
                kv_row(ui, p, "Position Error", &format!("{:.1} m", f.err.pos_m), Some(pe_col));
                let ae_col = if f.err.alt_m.abs() > 30.0 { p.warn } else { p.ok };
                kv_row(ui, p, "Altitude Error", &format!("{:+.1} m", f.err.alt_m), Some(ae_col));
                kv_row(ui, p, "GPS / TERCOM", &format!("{} · {}", if f.flags.gps { "GPS VALID" } else { "NO GPS" }, if f.flags.tercom { "TERCOM FIX" } else { "STANDBY" }), Some(if f.flags.gps { p.ok } else { p.danger }));
                kv_row(ui, p, "Flown / Remaining", &format!("{} / {}", fmt_dist(f.progress.traveled_m), f.progress.to_target_m.map(fmt_dist).unwrap_or_else(|| "—".into())), None);

                if let Some(k) = &f.kalman {
                    ui.add_space(4.0);
                    egui::CollapsingHeader::new("Kalman Filter · State & 1σ Covariance")
                        .default_open(true)
                        .show(ui, |ui| {
                            kv_row(ui, p, "ENU Pos (m)", &format!("{:.0} · {:.0} · {:.0}", k.state.east_m, k.state.north_m, k.state.up_m), None);
                            kv_row(ui, p, "ENU Vel (m/s)", &format!("{:.1} · {:.1} · {:.1}", k.state.vel_east_ms, k.state.vel_north_ms, k.state.vel_up_ms), None);
                            kv_row(ui, p, "Pos σ E·N·U", &format!("{:.2} · {:.2} · {:.2} m", k.sigma.pos_e_m, k.sigma.pos_n_m, k.sigma.pos_u_m), None);
                            kv_row(ui, p, "Horiz / 3D σ", &format!("{:.2} m / {:.2} m", k.pos_sigma_h_m, k.pos_sigma_3d_m), Some(if k.pos_sigma_h_m > 30.0 { p.warn } else { p.ok }));
                            kv_row(ui, p, "Vel 3D σ", &format!("{:.3} m/s", k.vel_sigma_3d_ms), None);
                        });
                }
                if let Some(t) = &f.tercom {
                    egui::CollapsingHeader::new("TERCOM · Terrain Contour Matching")
                        .default_open(false)
                        .show(ui, |ui| {
                            value_bar(ui, p, "Correlation (NCC)", t.correlation, 0.0, 1.0, 3, if t.matched { p.ok } else { p.accent });
                            kv_row(ui, p, "Status", if t.active { "FIX ACCEPTED" } else if t.suitable { "SEARCHING" } else { "TERRAIN FLAT" }, Some(if t.active { p.ok } else { p.warn }));
                            kv_row(ui, p, "Roughness / Thresh", &format!("{:.1} m σ / {:.1} m σ", t.roughness_m, t.threshold_m), None);
                            kv_row(ui, p, "Fixes / Window", &format!("{} · {} px", t.fixes, t.search_size), None);
                        });
                }
                if let Some(n) = &f.nav {
                    egui::CollapsingHeader::new("GPS · INS Rates")
                        .default_open(false)
                        .show(ui, |ui| {
                            if n.gps_period_s > 0.0 {
                                kv_row(ui, p, "GPS Rate / Fixes", &format!("{:.1} Hz · {}", 1.0 / n.gps_period_s, n.gps_fixes), None);
                            }
                            if n.ins_period_s > 0.0 {
                                kv_row(ui, p, "INS Rate", &format!("{:.0} Hz", 1.0 / n.ins_period_s), None);
                            }
                            if let Some(d) = n.ins_distance_m {
                                kv_row(ui, p, "INS Integrated", &fmt_dist(d), None);
                            }
                        });
                }
            }
            MonitorTab::Controls => {
                section_heading(ui, p, "Guidance & Attitude");
                let ctrl_phase = f
                    .ctrl
                    .as_ref()
                    .filter(|c| !c.phase.is_empty())
                    .map(|c| c.phase.as_str())
                    .unwrap_or(f.stage.as_str());
                let guidance_law = f
                    .ctrl
                    .as_ref()
                    .filter(|c| !c.guidance_law.is_empty())
                    .map(|c| c.guidance_law.as_str())
                    .unwrap_or_else(|| match ctrl_phase {
                        "BOOST" => "Boost Pitch-Over + Pure Pursuit",
                        "TERMINAL" => "Impact-Angle Optimal + PN",
                        "CRUISE" => "L1 Path Follower + AutoPilot",
                        _ => "—",
                    });
                kv_row(ui, p, "Flight Stage", &f.stage, Some(p.stage_color(&f.stage)));
                kv_row(ui, p, "Guidance Law", guidance_law, Some(p.stage_color(ctrl_phase)));
                kv_row(ui, p, "Heading / FPA", &format!("{:.1}°  ·  {:+.2}°", f.att.yaw, f.att.fpa), None);
                kv_row(ui, p, "Pitch / Roll", &format!("{:+.2}°  ·  {:+.2}°", f.att.pitch, f.att.roll), None);
                kv_row(ui, p, "Vel E · N · U", &format!("{:.1} · {:.1} · {:+.1} m/s", f.vel.east, f.vel.north, f.vel.up), None);

                if let Some(c) = &f.ctrl {
                    if ctrl_phase == "BOOST" {
                        section_heading(ui, p, "Boost Actuation");
                        kv_row(ui, p, "Propulsion", "Solid Booster · Full Thrust (TVC)", Some(p.boost));
                    } else {
                        section_heading(ui, p, "Autopilot Commands");
                        value_bar(ui, p, "Throttle", c.throttle, 0.0, 1.0, 2, p.accent);
                        value_bar(ui, p, "Turn accel (m/s²)", c.accel_turn, -50.0, 50.0, 2, p.cruise);
                        value_bar(ui, p, "Climb accel (m/s²)", c.accel_climb, -50.0, 50.0, 2, p.boost);
                        match (c.target_alt, c.target_spd) {
                            (Some(ta), Some(ts)) => {
                                kv_row(ui, p, "Target Alt / Spd", &format!("{ta:.0} m · {ts:.1} m/s"), None);
                            }
                            (None, Some(ts)) => {
                                kv_row(ui, p, "Target Speed", &format!("{ts:.1} m/s"), None);
                            }
                            _ => {}
                        }
                        if let Some(vs) = c.vs_cmd {
                            kv_row(ui, p, "V/S Command", &format!("{vs:+.1} m/s"), None);
                        }
                    }

                    // Phase-correlated active PID controllers
                    if !c.pids.is_empty() {
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new("Active PID Controllers")
                                    .size(11.0)
                                    .strong()
                                    .color(p.ink_muted),
                            );
                            let st_col = p.stage_color(ctrl_phase);
                            status_pill(ui, ctrl_phase, st_col, st_col.gamma_multiply(0.18));
                        });
                        for (idx, pid) in c.pids.iter().enumerate() {
                            let title = if pid.subtitle.is_empty() {
                                pid.name.clone()
                            } else {
                                format!("{} · {}", pid.name, pid.subtitle)
                            };
                            let id_key = if pid.id.is_empty() {
                                format!("pid_{ctrl_phase}_{idx}")
                            } else {
                                pid.id.clone()
                            };
                            egui::CollapsingHeader::new(title)
                                .id_salt(("active_pid", id_key))
                                .default_open(true)
                                .show(ui, |ui| {
                                    show_pid(ui, p, pid);
                                });
                        }
                    } else {
                        // Legacy fallback if backend did not populate `pids`
                        if let Some(pid) = &c.alt_pid {
                            egui::CollapsingHeader::new("Cruise Altitude PID · Vertical-Speed Hold")
                                .id_salt("legacy_alt_pid")
                                .default_open(true)
                                .show(ui, |ui| {
                                    show_pid(ui, p, pid);
                                });
                        }
                        if let Some(pid) = &c.spd_pid {
                            egui::CollapsingHeader::new("Cruise Speed PID · Throttle Hold")
                                .id_salt("legacy_spd_pid")
                                .default_open(true)
                                .show(ui, |ui| {
                                    show_pid(ui, p, pid);
                                });
                        }
                    }
                }
            }
            MonitorTab::Weather => {
                section_heading(ui, p, "Atmosphere & Wind");
                if let Some(m) = &self.armed {
                    kv_row(ui, p, "Reference Wind", &format!("{:.1} m/s", m.config.wind_speed_ref_ms), None);
                    let dir = m.config.wind_from_deg.map(|d| format!("{d:.0}°")).unwrap_or_else(|| "auto crosswind".into());
                    kv_row(ui, p, "Wind Direction", &dir, None);
                    kv_row(ui, p, "Turbulence", "Dryden gusts (ISA)", None);
                }
                kv_row(ui, p, "Altitude MSL", &format!("{:.0} m", f.truth.alt), None);
                kv_row(ui, p, "Height AGL", &f.truth.agl.map(|a| format!("{a:.0} m")).unwrap_or_else(|| "—".into()), None);
                kv_row(ui, p, "Ground Elev", &f.truth.ground_alt.map(|g| format!("{g:.0} m")).unwrap_or_else(|| "—".into()), None);
                if let Some(prop) = &f.prop {
                    section_heading(ui, p, "Propulsion & Airframe");
                    if let Some(m) = prop.mach {
                        kv_row(ui, p, "Mach Number", &format!("M {m:.3}"), None);
                    }
                    if let Some(mass) = prop.mass_kg {
                        kv_row(ui, p, "Current Mass", &format!("{mass:.1} kg"), None);
                    }
                    if let (Some(fk), Some(cap)) = (prop.fuel_kg, prop.fuel_capacity_kg) {
                        value_bar(ui, p, "Fuel Remaining (kg)", fk, 0.0, cap.max(1.0), 1, p.ok);
                    }
                }
            }
        }
    }
}

fn show_pid(ui: &mut egui::Ui, p: &Palette, pid: &crate::models::PidSnapshot) {
    let out_lbl = if pid.unit.is_empty() {
        "Output".to_string()
    } else {
        format!("Output ({})", pid.unit)
    };
    let err_str = if pid.err_unit.is_empty() {
        format!("{:+.3} · {:+.3}", pid.error, pid.integral)
    } else {
        format!("{:+.3} {} · {:+.3}", pid.error, pid.err_unit, pid.integral)
    };
    let lim_str = if pid.unit.is_empty() {
        format!("{:.2} … {:.2}", pid.out_min, pid.out_max)
    } else {
        format!("{:.2} … {:.2} {}", pid.out_min, pid.out_max, pid.unit)
    };
    kv_row(ui, p, "Kp · Ki · Kd", &format!("{:.3} · {:.3} · {:.3}", pid.kp, pid.ki, pid.kd), None);
    value_bar(ui, p, "P term", pid.p, pid.out_min, pid.out_max, 3, p.accent);
    value_bar(ui, p, "I term", pid.i, pid.out_min, pid.out_max, 3, p.warn);
    value_bar(ui, p, "D term", pid.d, pid.out_min, pid.out_max, 3, p.boost);
    value_bar(ui, p, &out_lbl, pid.out, pid.out_min, pid.out_max, 3, p.ok);
    kv_row(ui, p, "Error / Integral", &err_str, None);
    kv_row(ui, p, "Output Limits", &lim_str, None);
}

fn mission_bounds(traj: &[[f64; 3]], start: [f64; 3], target: [f64; 3]) -> GeoBounds {
    let mut b = GeoBounds {
        west: start[1].min(target[1]),
        east: start[1].max(target[1]),
        south: start[0].min(target[0]),
        north: start[0].max(target[0]),
    };
    for pt in traj {
        b.south = b.south.min(pt[0]);
        b.north = b.north.max(pt[0]);
        b.west = b.west.min(pt[1]);
        b.east = b.east.max(pt[1]);
    }
    b
}
