use crate::backend_client::BackendClient;
use crate::dem_mmap::DemMmap;
use crate::models::{
    ArmedMission, DemMeta, EngineStatus, GeoBounds, MAX_FLIGHT_TIME_S, MAX_IMPACT_DEG,
    MIN_IMPACT_DEG, MissileBasic, MissileProfile, MissionConfig, PlanRequest, PlanResponse,
    RECOMMENDED_IMPACT_DEG, fmt_dist, fmt_lat, fmt_lon, haversine_m, route_length_m,
    terminal_pullup_gps,
};
use crate::theme::{
    Palette, danger_button, kv_row, primary_button, section_heading, seg_button, stat_box,
    status_pill, vertical_splitter,
};
use crate::tile_cache::TileCache;
use crate::viewer3d::{CameraMode, Viewer3D};
use crate::widgets::charts::show_route_elevation_profile;
use crate::widgets::map2d::{Map2DWidget, MapAction};
use eframe::egui::{self, Color32, FontId, ScrollArea, Vec2};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanStageMode {
    Map2D,
    Split,
    Preview3D,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InspectorTab {
    RouteEngine,
    MissionMissile,
    Terrain,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DockTab {
    Profile,
    Console,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PinMode {
    Launch,
    Target,
}

pub enum PlanningCommand {
    None,
    SelectDem(String),
    EnsureCache(String),
    ArmAndLaunch(ArmedMission),
}

pub struct ProfileDraft {
    pub name: String,
    pub cruise_speed: f64,
    pub max_speed: f64,
    pub min_speed: f64,
    pub max_g_force: f64,
    pub sustained_turn_rate: f64,
    pub max_range: f64,
    pub cruise_agl_min: f64,
    pub cruise_agl_max: f64,
    pub min_altitude: f64,
    pub max_altitude: f64,
}

pub struct PlanningScreen {
    pub stage_mode: PlanStageMode,
    split_ratio: f32,
    inspector_tab: InspectorTab,
    dock_tab: DockTab,
    dock_collapsed: bool,
    pin_mode: PinMode,

    pub map: Map2DWidget,
    pub viewer3d: Viewer3D,

    pub selected_dem_name: Option<String>,
    pub selected_profile_name: Option<String>,
    pub start_gps: Option<[f64; 3]>,
    pub target_gps: Option<[f64; 3]>,
    pub pullup_gps: Option<[f64; 3]>,
    pub config: MissionConfig,
    pub wind_dir_text: String,
    hw_customized: bool,

    pub plan: Option<PlanResponse>,
    pub profile_pts: Vec<[f64; 3]>,
    pub pullup_dist_km: Option<f64>,
    pub hover_marker: Option<[f64; 3]>,

    pub planning_in_flight: bool,
    pub plan_seq: u64,
    pub console_lines: Vec<(String, Color32)>,
    pub profile_draft: Option<ProfileDraft>,
}

impl PlanningScreen {
    pub fn new() -> Self {
        let mut viewer3d = Viewer3D::new(101);
        viewer3d.camera_mode = CameraMode::Overview;
        Self {
            stage_mode: PlanStageMode::Map2D,
            split_ratio: 0.52,
            inspector_tab: InspectorTab::RouteEngine,
            dock_tab: DockTab::Profile,
            dock_collapsed: false,
            pin_mode: PinMode::Launch,
            map: Map2DWidget::new(101),
            viewer3d,
            selected_dem_name: None,
            selected_profile_name: None,
            start_gps: None,
            target_gps: None,
            pullup_gps: None,
            config: MissionConfig::default(),
            wind_dir_text: String::new(),
            hw_customized: false,
            plan: None,
            profile_pts: Vec::new(),
            pullup_dist_km: None,
            hover_marker: None,
            planning_in_flight: false,
            plan_seq: 0,
            console_lines: vec![(
                "[gnc] ready — select DEM, place launch & target pins, then compute route.".into(),
                Color32::from_rgb(155, 168, 186),
            )],
            profile_draft: None,
        }
    }

    pub fn log_line(&mut self, msg: impl Into<String>, col: Color32) {
        self.console_lines.push((msg.into(), col));
        if self.console_lines.len() > 250 {
            self.console_lines.remove(0);
        }
    }

    pub fn on_dem_changed(&mut self, dem: &DemMmap, tile_cache: &mut TileCache) {
        let b = &dem.meta.bounds;
        if let Some(s) = self.start_gps {
            if !b.contains(s[0], s[1]) {
                self.start_gps = None;
            }
        }
        if let Some(t) = self.target_gps {
            if !b.contains(t[0], t[1]) {
                self.target_gps = None;
            }
        }
        self.plan = None;
        self.profile_pts.clear();
        self.pullup_gps = None;
        self.pullup_dist_km = None;
        self.map.initialized = false;
        self.map.invalidate_dem();
        self.viewer3d.clear_origin();
        self.viewer3d.set_plan(None);
        self.viewer3d.sync_terrain(dem, None, tile_cache, 320);
        self.viewer3d.frame_overview();
    }

    pub fn apply_plan_result(
        &mut self,
        res: PlanResponse,
        dem: Option<&DemMmap>,
        profile: Option<&MissileProfile>,
        tile_cache: &mut TileCache,
        p: &Palette,
    ) {
        self.planning_in_flight = false;
        for line in &res.log {
            let col = if line.contains("[done]") { p.ok } else { p.ink_2 };
            self.log_line(line.clone(), col);
        }
        if let Some(d) = dem {
            self.profile_pts = d.sample_route_profile(&res.trajectory);
            let bounds = route_bounds(&res.trajectory);
            self.viewer3d.clear_origin();
            self.viewer3d.sync_terrain(d, Some(&bounds), tile_cache, 440);
        } else {
            self.profile_pts.clear();
        }
        self.viewer3d.set_plan(Some(&res.trajectory));
        self.plan = Some(res);
        self.recompute_pullup(profile);
        self.sync_viewer_endpoints(profile);
        self.viewer3d.frame_overview();
        if let Some(pl) = &self.plan {
            self.map.fit_points(&pl.trajectory, Vec2::new(800.0, 520.0));
        }
    }

    pub fn recompute_pullup(&mut self, profile: Option<&MissileProfile>) {
        self.pullup_gps = None;
        self.pullup_dist_km = None;
        let (Some(prof), Some(plan), Some(tgt)) = (profile, &self.plan, self.target_gps) else {
            return;
        };
        if let Some(pu) = terminal_pullup_gps(
            prof.basic.cruise_speed,
            prof.basic.max_g_force,
            self.config.impact_angle_deg,
            &plan.trajectory,
            tgt,
        ) {
            self.pullup_gps = Some(pu);
            // Distance along trajectory to pullup point
            let mut acc = 0.0;
            let mut best_d = f64::INFINITY;
            let mut best_km = 0.0;
            for (i, pt) in plan.trajectory.iter().enumerate() {
                if i > 0 {
                    let pr = plan.trajectory[i - 1];
                    acc += haversine_m(pr[0], pr[1], pt[0], pt[1]);
                }
                let d = haversine_m(pt[0], pt[1], pu[0], pu[1]);
                if d < best_d {
                    best_d = d;
                    best_km = acc / 1000.0;
                }
            }
            self.pullup_dist_km = Some(best_km);
        }
    }

    fn sync_viewer_endpoints(&mut self, profile: Option<&MissileProfile>) {
        let blast = profile
            .and_then(|pr| pr.warhead.as_ref())
            .map(|w| w.blast_radius_m as f32)
            .unwrap_or(self.config.detonation_radius_m as f32);
        self.viewer3d
            .set_endpoints(self.start_gps, self.target_gps, self.pullup_gps, blast);
    }

    pub fn build_armed_mission(&self, profile: &MissileProfile) -> Option<ArmedMission> {
        let plan = self.plan.as_ref()?;
        let start = self.start_gps?;
        let target = self.target_gps?;
        let dem_name = self.selected_dem_name.clone()?;
        Some(ArmedMission {
            dem_name,
            start_gps: start,
            target_gps: target,
            trajectory: plan.trajectory.clone(),
            pullup_gps: self.pullup_gps,
            profile: profile.clone(),
            config: self.config.clone(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn show(
        &mut self,
        ctx: &egui::Context,
        p: &Palette,
        dems: &[DemMeta],
        active_dem: Option<&Arc<DemMmap>>,
        profiles: &[MissileProfile],
        engines: Option<&EngineStatus>,
        backend: &BackendClient,
        tile_cache: &mut TileCache,
    ) -> PlanningCommand {
        let mut cmd = PlanningCommand::None;

        // Keep 3D satellite mosaic updated if background stitching finished
        self.viewer3d.poll_mosaic(tile_cache);
        let active_profile = self
            .selected_profile_name
            .as_deref()
            .and_then(|n| profiles.iter().find(|pr| pr.name == n))
            .or_else(|| profiles.first());

        // Right Inspector Panel
        egui::SidePanel::right("plan_inspector")
            .resizable(true)
            .default_width(370.0)
            .width_range(310.0..=520.0)
            .frame(egui::Frame::new().fill(p.panel).stroke(egui::Stroke::new(1.0, p.border)))
            .show(ctx, |ui| {
                // Clean 3-tab bar
                egui::Frame::new()
                    .fill(p.surface)
                    .inner_margin(egui::Margin::symmetric(8, 6))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            if seg_button(ui, p, "Route & Engine", self.inspector_tab == InspectorTab::RouteEngine).clicked() {
                                self.inspector_tab = InspectorTab::RouteEngine;
                            }
                            if seg_button(ui, p, "Mission & Missile", self.inspector_tab == InspectorTab::MissionMissile).clicked() {
                                self.inspector_tab = InspectorTab::MissionMissile;
                            }
                            if seg_button(ui, p, "Terrain", self.inspector_tab == InspectorTab::Terrain).clicked() {
                                self.inspector_tab = InspectorTab::Terrain;
                            }
                        });
                    });
                ui.separator();

                ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                    egui::Frame::new().inner_margin(egui::Margin::same(12)).show(ui, |ui| {
                        match self.inspector_tab {
                            InspectorTab::RouteEngine => {
                                let c = self.show_route_tab(ui, p, dems, active_dem, active_profile, engines, backend);
                                if !matches!(c, PlanningCommand::None) {
                                    cmd = c;
                                }
                            }
                            InspectorTab::MissionMissile => {
                                self.show_mission_tab(ui, p, profiles, backend);
                            }
                            InspectorTab::Terrain => {
                                let c = self.show_terrain_tab(ui, p, dems, active_dem);
                                if !matches!(c, PlanningCommand::None) {
                                    cmd = c;
                                }
                            }
                        }
                    });
                });
            });

        // Bottom Collapsible Dock: Elevation Profile | Pathfinding Console
        let dock_h = if self.dock_collapsed { 30.0 } else { 196.0 };
        egui::TopBottomPanel::bottom("plan_dock")
            .resizable(!self.dock_collapsed)
            .default_height(dock_h)
            .height_range(if self.dock_collapsed { 30.0..=30.0 } else { 120.0..=340.0 })
            .frame(egui::Frame::new().fill(p.panel).stroke(egui::Stroke::new(1.0, p.border)))
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(p.surface)
                    .inner_margin(egui::Margin::symmetric(10, 4))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            if seg_button(ui, p, "Elevation Profile", self.dock_tab == DockTab::Profile).clicked() {
                                self.dock_tab = DockTab::Profile;
                                self.dock_collapsed = false;
                            }
                            if seg_button(ui, p, "Console", self.dock_tab == DockTab::Console).clicked() {
                                self.dock_tab = DockTab::Console;
                                self.dock_collapsed = false;
                            }
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                let toggle_lbl = if self.dock_collapsed { "Expand" } else { "Collapse" };
                                if seg_button(ui, p, toggle_lbl, false).clicked() {
                                    self.dock_collapsed = !self.dock_collapsed;
                                }
                                if self.dock_tab == DockTab::Console && !self.dock_collapsed {
                                    if seg_button(ui, p, "Clear", false).clicked() {
                                        self.console_lines.clear();
                                    }
                                }
                            });
                        });
                    });

                if !self.dock_collapsed {
                    ui.separator();
                    egui::Frame::new().inner_margin(egui::Margin::same(8)).show(ui, |ui| {
                        match self.dock_tab {
                            DockTab::Profile => {
                                let (agl_min, agl_max) = active_profile
                                    .map(|pr| (pr.basic.cruise_agl_min, pr.basic.cruise_agl_max))
                                    .unwrap_or((20.0, 70.0));
                                let traj = self
                                    .plan
                                    .as_ref()
                                    .map(|pl| pl.trajectory.as_slice())
                                    .unwrap_or(&[]);
                                self.hover_marker = show_route_elevation_profile(
                                    ui,
                                    p,
                                    &self.profile_pts,
                                    traj,
                                    agl_min,
                                    agl_max,
                                    self.pullup_dist_km,
                                );
                                self.viewer3d.hover_marker = self.hover_marker;
                            }
                            DockTab::Console => {
                                ScrollArea::vertical()
                                    .stick_to_bottom(true)
                                    .auto_shrink([false, false])
                                    .show(ui, |ui| {
                                        for (line, col) in &self.console_lines {
                                            ui.label(
                                                egui::RichText::new(line)
                                                    .font(FontId::monospace(11.5))
                                                    .color(*col),
                                            );
                                        }
                                    });
                            }
                        }
                    });
                }
            });

        // Main Stage: 2D Map | Split 2D+3D | 3D Preview
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(p.bg))
            .show(ctx, |ui| {
                // Stage mode header strip
                egui::Frame::new()
                    .fill(p.surface)
                    .stroke(egui::Stroke::new(1.0, p.border))
                    .inner_margin(egui::Margin::symmetric(10, 4))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Viewport").size(11.5).color(p.ink_muted));
                            if seg_button(ui, p, "2D Map", self.stage_mode == PlanStageMode::Map2D).clicked() {
                                self.stage_mode = PlanStageMode::Map2D;
                            }
                            if seg_button(ui, p, "Split 2D + 3D", self.stage_mode == PlanStageMode::Split).clicked() {
                                self.stage_mode = PlanStageMode::Split;
                            }
                            if seg_button(ui, p, "3D Preview", self.stage_mode == PlanStageMode::Preview3D).clicked() {
                                self.stage_mode = PlanStageMode::Preview3D;
                            }
                            if let (Some(d), Some(s), Some(t)) = (active_dem, self.start_gps, self.target_gps) {
                                if seg_button(ui, p, "Focus 3D Corridor", false).clicked() {
                                    let b = GeoBounds {
                                        west: s[1].min(t[1]),
                                        east: s[1].max(t[1]),
                                        south: s[0].min(t[0]),
                                        north: s[0].max(t[0]),
                                    };
                                    self.viewer3d.clear_origin();
                                    self.viewer3d.sync_terrain(d, Some(&b), tile_cache, 440);
                                    self.sync_viewer_endpoints(active_profile);
                                    self.viewer3d.frame_overview();
                                    if self.stage_mode == PlanStageMode::Map2D {
                                        self.stage_mode = PlanStageMode::Split;
                                    }
                                }
                            }
                            ui.separator();
                            ui.label(
                                egui::RichText::new(match self.pin_mode {
                                    PinMode::Launch => "Click map to place Launch (or drag existing pins)",
                                    PinMode::Target => "Click map to place Target (or drag existing pins)",
                                })
                                .size(11.5)
                                .color(p.ink_muted),
                            );
                        });
                    });

                let dem_ref = active_dem.map(|d| d.as_ref());
                let blast_r = active_profile
                    .and_then(|pr| pr.warhead.as_ref())
                    .map(|w| w.blast_radius_m)
                    .unwrap_or(self.config.detonation_radius_m);
                let plan_slice = self.plan.as_ref().map(|pl| pl.trajectory.as_slice());

                match self.stage_mode {
                    PlanStageMode::Map2D => {
                        let act = self.map.show(
                            ui,
                            p,
                            dem_ref,
                            tile_cache,
                            self.start_gps,
                            self.target_gps,
                            self.pullup_gps,
                            blast_r,
                            plan_slice,
                            &[],
                            None,
                            self.hover_marker,
                            true,
                            "",
                            "",
                        );
                        self.handle_map_action(act, dem_ref, active_profile);
                    }
                    PlanStageMode::Preview3D => {
                        self.viewer3d.show(ui, p);
                    }
                    PlanStageMode::Split => {
                        let full = ui.available_rect_before_wrap();
                        let split_x = full.left() + (full.width() * self.split_ratio).clamp(200.0, (full.width() - 200.0).max(200.0));
                        let left_r = egui::Rect::from_min_max(full.left_top(), egui::pos2(split_x - 3.0, full.bottom()));
                        let right_r = egui::Rect::from_min_max(egui::pos2(split_x + 3.0, full.top()), full.right_bottom());
                        let mut act = MapAction::None;
                        ui.scope_builder(egui::UiBuilder::new().max_rect(left_r), |ui| {
                            act = self.map.show(
                                ui,
                                p,
                                dem_ref,
                                tile_cache,
                                self.start_gps,
                                self.target_gps,
                                self.pullup_gps,
                                blast_r,
                                plan_slice,
                                &[],
                                None,
                                self.hover_marker,
                                true,
                                "",
                                "",
                            );
                        });
                        ui.scope_builder(egui::UiBuilder::new().max_rect(right_r), |ui| {
                            self.viewer3d.show(ui, p);
                        });
                        let (dx, reset) = vertical_splitter(ui, p, "plan_2d_3d_split", split_x, full.top(), full.bottom());
                        if let Some(d) = dx {
                            self.split_ratio = ((split_x - full.left() + d) / full.width().max(1.0)).clamp(0.18, 0.82);
                        }
                        if reset {
                            self.split_ratio = 0.52;
                        }
                        self.handle_map_action(act, dem_ref, active_profile);
                    }
                }
            });

        cmd
    }

    fn handle_map_action(
        &mut self,
        act: MapAction,
        dem: Option<&DemMmap>,
        profile: Option<&MissileProfile>,
    ) {
        let lookup_alt = |lat: f64, lon: f64| -> f64 {
            dem.and_then(|d| d.elevation_at(lat, lon)).unwrap_or(0.0) as f64
        };
        match act {
            MapAction::None => {}
            MapAction::Clicked(lat, lon) => {
                if let Some(d) = dem {
                    if !d.meta.bounds.contains(lat, lon) {
                        self.log_line("[warn] clicked outside DEM footprint.", Color32::from_rgb(235, 180, 56));
                        return;
                    }
                }
                let alt = lookup_alt(lat, lon);
                match self.pin_mode {
                    PinMode::Launch => {
                        self.start_gps = Some([lat, lon, alt]);
                        if self.target_gps.is_none() {
                            self.pin_mode = PinMode::Target;
                        }
                    }
                    PinMode::Target => {
                        self.target_gps = Some([lat, lon, alt]);
                    }
                }
                self.recompute_pullup(profile);
                self.sync_viewer_endpoints(profile);
            }
            MapAction::DraggedStart(lat, lon) => {
                self.start_gps = Some([lat, lon, lookup_alt(lat, lon)]);
                self.sync_viewer_endpoints(profile);
            }
            MapAction::DraggedTarget(lat, lon) => {
                self.target_gps = Some([lat, lon, lookup_alt(lat, lon)]);
                self.recompute_pullup(profile);
                self.sync_viewer_endpoints(profile);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn show_route_tab(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        dems: &[DemMeta],
        active_dem: Option<&Arc<DemMmap>>,
        active_profile: Option<&MissileProfile>,
        engines: Option<&EngineStatus>,
        backend: &BackendClient,
    ) -> PlanningCommand {
        let mut cmd = PlanningCommand::None;

        // DEM Tile Selector
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("DEM Terrain Tile").size(11.5).color(p.ink_muted));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if let Some(d) = active_dem {
                    let mpx = d.meta.pixel_count() as f64 / 1e6;
                    status_pill(ui, &format!("{mpx:.0}M px"), p.ink_2, p.surface);
                }
            });
        });
        let cur_label = self
            .selected_dem_name
            .as_deref()
            .and_then(|n| dems.iter().find(|d| d.name == n))
            .map(|d| d.pretty_name())
            .unwrap_or_else(|| "Select DEM…".into());
        egui::ComboBox::from_id_salt("plan_dem_sel")
            .selected_text(cur_label)
            .width(ui.available_width())
            .show_ui(ui, |ui| {
                for d in dems {
                    let selected = self.selected_dem_name.as_deref() == Some(d.name.as_str());
                    let lbl = format!("{} ({:.0}M px)", d.pretty_name(), d.pixel_count() as f64 / 1e6);
                    if ui.selectable_label(selected, lbl).clicked() {
                        self.selected_dem_name = Some(d.name.clone());
                        cmd = PlanningCommand::SelectDem(d.name.clone());
                    }
                }
            });

        // Endpoints
        section_heading(ui, p, "Endpoints");
        ui.horizontal(|ui| {
            if seg_button(ui, p, "Place Launch", self.pin_mode == PinMode::Launch).clicked() {
                self.pin_mode = PinMode::Launch;
            }
            if seg_button(ui, p, "Place Target", self.pin_mode == PinMode::Target).clicked() {
                self.pin_mode = PinMode::Target;
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if seg_button(ui, p, "Swap", false).clicked() {
                    std::mem::swap(&mut self.start_gps, &mut self.target_gps);
                    self.recompute_pullup(active_profile);
                    self.sync_viewer_endpoints(active_profile);
                }
            });
        });

        ui.add_space(4.0);
        if gps_editor(ui, p, "Launch", p.launch, &mut self.start_gps) {
            self.sync_viewer_endpoints(active_profile);
        }
        if gps_editor(ui, p, "Target", p.target, &mut self.target_gps) {
            self.recompute_pullup(active_profile);
            self.sync_viewer_endpoints(active_profile);
        }

        if let (Some(s), Some(t)) = (self.start_gps, self.target_gps) {
            let direct = haversine_m(s[0], s[1], t[0], t[1]);
            ui.label(
                egui::RichText::new(format!("Direct great-circle distance: {}", fmt_dist(direct)))
                    .font(FontId::monospace(11.0))
                    .color(p.ink_muted),
            );
        }

        // Pathfinding Engine
        section_heading(ui, p, "Pathfinding Engine");
        let rust_info = engines.and_then(|e| e.engines.get("rust"));
        let cpp_info = engines.and_then(|e| e.engines.get("cpp"));

        ui.horizontal(|ui| {
            let is_rust = self.config.engine == "rust";
            let r_ok = rust_info.map_or(true, |i| i.available);
            let c_ok = cpp_info.map_or(true, |i| i.available);
            if seg_button(ui, p, if r_ok { "Rust · CFA*" } else { "Rust (unbuilt)" }, is_rust).clicked() {
                self.config.engine = "rust".into();
                if !self.hw_customized {
                    self.config.heuristic_weight = 1.1;
                }
            }
            if seg_button(ui, p, if c_ok { "C++ · A*" } else { "C++ (unbuilt)" }, !is_rust).clicked() {
                self.config.engine = "cpp".into();
                if !self.hw_customized {
                    self.config.heuristic_weight = 2.0;
                }
            }
        });

        if let Some(info) = engines.and_then(|e| e.engines.get(&self.config.engine)) {
            if !info.available {
                ui.label(
                    egui::RichText::new(info.error.as_deref().unwrap_or("Selected native engine is unavailable."))
                        .size(11.0)
                        .color(p.warn),
                );
            }
        }

        // CFA* Downsample k
        if self.config.engine == "rust" {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Downsample (k)").size(11.5).color(p.ink_muted));
                for k in [1u32, 2, 4, 8, 16] {
                    if seg_button(ui, p, &format!("{k}×"), self.config.downsample_k == k).clicked() {
                        self.config.downsample_k = k;
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut self.config.downsample_k).range(1..=256).prefix("k = "));
                if let Some(d) = active_dem {
                    let k = self.config.downsample_k.max(1) as usize;
                    if k == 1 {
                        ui.label(egui::RichText::new("Full-resolution Rust A*").size(11.0).color(p.ink_muted));
                    } else {
                        let cw = (d.cols + k - 1) / k;
                        let ch = (d.rows + k - 1) / k;
                        let res_m = d.meta.resolution_deg * 111_320.0 * k as f64;
                        ui.label(
                            egui::RichText::new(format!("{cw}×{ch} coarse · ~{res_m:.0} m/cell"))
                                .font(FontId::monospace(10.5))
                                .color(p.ink_muted),
                        );
                    }
                }
            });
        }

        // Heuristic weight w
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Heuristic weight (w)").size(11.5).color(p.ink_muted));
            let resp = ui.add(egui::Slider::new(&mut self.config.heuristic_weight, 1.0..=4.0).step_by(0.1));
            if resp.changed() {
                self.hw_customized = true;
            }
        });

        ui.add_space(8.0);
        let can_plan = backend.connected && self.selected_dem_name.is_some() && self.start_gps.is_some() && self.target_gps.is_some();
        if self.planning_in_flight {
            if danger_button(ui, p, "Cancel Pathfinding (running…)").clicked() {
                self.planning_in_flight = false;
                self.plan_seq += 1;
                self.log_line("[abort] cancelled pending plan request.", p.warn);
            }
        } else {
            let lbl = if self.config.engine == "rust" {
                if self.config.downsample_k >= 2 { "Compute Route (Rust CFA*)" } else { "Compute Route (Rust A*)" }
            } else {
                "Compute Route (C++ A*)"
            };
            if primary_button(ui, p, lbl, can_plan).clicked() {
                if let (Some(dem_name), Some(start), Some(target)) = (
                    self.selected_dem_name.clone(),
                    self.start_gps,
                    self.target_gps,
                ) {
                    self.plan_seq += 1;
                    self.planning_in_flight = true;
                    let req = PlanRequest {
                        dem_name: dem_name.clone(),
                        start_gps: start,
                        target_gps: target,
                        engine: self.config.engine.clone(),
                        heuristic_weight: self.config.heuristic_weight,
                        downsample_k: self.config.downsample_k,
                    };
                    self.log_line(
                        format!(
                            "[plan] {} · {} → {} (w={:.1}, k={})",
                            dem_name,
                            fmt_lat(start[0]),
                            fmt_lat(target[0]),
                            req.heuristic_weight,
                            req.downsample_k
                        ),
                        p.accent,
                    );
                    backend.run_plan(self.plan_seq, req);
                }
            }
        }

        // Route Summary Metrics
        if let Some(plan) = &self.plan {
            ui.add_space(8.0);
            let rlen = plan.route_length_m.unwrap_or_else(|| route_length_m(&plan.trajectory));
            let direct = plan.direct_distance_m.unwrap_or_else(|| {
                haversine_m(plan.start_gps[0], plan.start_gps[1], plan.target_gps[0], plan.target_gps[1])
            });
            let detour = if direct > 1.0 { ((rlen / direct) - 1.0) * 100.0 } else { 0.0 };
            let max_range_m = active_profile.map(|pr| pr.basic.max_range * 1000.0).unwrap_or(1_600_000.0);
            let range_pct = (rlen / max_range_m.max(1.0)) * 100.0;

            egui::Grid::new("plan_stats_grid")
                .num_columns(2)
                .spacing([8.0, 8.0])
                .show(ui, |ui| {
                    stat_box(ui, p, "Route Length", &fmt_dist(rlen), &format!("+{detour:.1}% vs direct"));
                    stat_box(ui, p, "Solve Time", &format!("{:.2} s", plan.elapsed_s), &format!("{} · {} wpts", plan.algorithm, plan.waypoints));
                    ui.end_row();
                    stat_box(ui, p, "Range Used", &format!("{range_pct:.1}%"), &format!("of {:.0} km max", max_range_m / 1000.0));
                    stat_box(
                        ui,
                        p,
                        "Elev Band",
                        &format!("{:.0}–{:.0} m", plan.min_elev_m.unwrap_or(0.0), plan.max_elev_m.unwrap_or(0.0)),
                        "along route",
                    );
                    ui.end_row();
                });

            if rlen > max_range_m {
                ui.add_space(4.0);
                ui.label(
                    egui::RichText::new("Warning: Planned route exceeds selected missile max range.")
                        .size(11.5)
                        .color(p.danger),
                );
            }

            ui.add_space(10.0);
            if let Some(prof) = active_profile {
                if primary_button(ui, p, "Arm & Open Mission Control ->", true).clicked() {
                    if let Some(armed) = self.build_armed_mission(prof) {
                        cmd = PlanningCommand::ArmAndLaunch(armed);
                    }
                }
            }
        }

        cmd
    }

    fn show_mission_tab(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        profiles: &[MissileProfile],
        backend: &BackendClient,
    ) {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Missile Profile").size(11.5).color(p.ink_muted));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if self.profile_draft.is_none() {
                    if seg_button(ui, p, "+ New / Copy", false).clicked() {
                        let base = self
                            .selected_profile_name
                            .as_deref()
                            .and_then(|n| profiles.iter().find(|pr| pr.name == n))
                            .or_else(|| profiles.first());
                        self.profile_draft = Some(ProfileDraft {
                            name: base.map(|b| format!("{} Copy", b.name)).unwrap_or_else(|| "Custom Missile".into()),
                            cruise_speed: base.map(|b| b.basic.cruise_speed).unwrap_or(880.0),
                            max_speed: base.map(|b| b.basic.max_speed).unwrap_or(920.0),
                            min_speed: base.map(|b| b.basic.min_speed).unwrap_or(400.0),
                            max_g_force: base.map(|b| b.basic.max_g_force).unwrap_or(4.0),
                            sustained_turn_rate: base.map(|b| b.basic.sustained_turn_rate).unwrap_or(5.0),
                            max_range: base.map(|b| b.basic.max_range).unwrap_or(1600.0),
                            cruise_agl_min: base.map(|b| b.basic.cruise_agl_min).unwrap_or(20.0),
                            cruise_agl_max: base.map(|b| b.basic.cruise_agl_max).unwrap_or(70.0),
                            min_altitude: base.map(|b| b.basic.min_altitude).unwrap_or(30.0),
                            max_altitude: base.map(|b| b.basic.max_altitude).unwrap_or(1500.0),
                        });
                    }
                }
            });
        });

        let cur_name = self
            .selected_profile_name
            .clone()
            .or_else(|| profiles.first().map(|pr| pr.name.clone()))
            .unwrap_or_else(|| "No profile".into());
        egui::ComboBox::from_id_salt("plan_prof_sel")
            .selected_text(&cur_name)
            .width(ui.available_width())
            .show_ui(ui, |ui| {
                for pr in profiles {
                    let sel = self.selected_profile_name.as_deref() == Some(pr.name.as_str());
                    if ui.selectable_label(sel, &pr.name).clicked() {
                        self.selected_profile_name = Some(pr.name.clone());
                        self.recompute_pullup(Some(pr));
                        self.sync_viewer_endpoints(Some(pr));
                    }
                }
            });

        let base_prof = self
            .selected_profile_name
            .as_deref()
            .and_then(|n| profiles.iter().find(|pr| pr.name == n))
            .or_else(|| profiles.first());

        let mut close_draft = false;
        if let Some(draft) = &mut self.profile_draft {
            ui.add_space(6.0);
            egui::Frame::new()
                .fill(p.sunken)
                .stroke(egui::Stroke::new(1.0, p.border))
                .corner_radius(egui::CornerRadius::same(5))
                .inner_margin(egui::Margin::same(8))
                .show(ui, |ui| {
                    ui.label(egui::RichText::new("New Missile Profile").size(12.0).strong().color(p.ink));
                    ui.horizontal(|ui| {
                        ui.label("Name");
                        ui.text_edit_singleline(&mut draft.name);
                    });
                    egui::Grid::new("prof_draft_grid").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
                        ui.label("Cruise km/h"); ui.add(egui::DragValue::new(&mut draft.cruise_speed).range(100.0..=4000.0)); ui.end_row();
                        ui.label("Max km/h"); ui.add(egui::DragValue::new(&mut draft.max_speed).range(100.0..=5000.0)); ui.end_row();
                        ui.label("Min km/h"); ui.add(egui::DragValue::new(&mut draft.min_speed).range(50.0..=2000.0)); ui.end_row();
                        ui.label("Max g"); ui.add(egui::DragValue::new(&mut draft.max_g_force).range(0.5..=25.0).speed(0.1)); ui.end_row();
                        ui.label("Turn deg/s"); ui.add(egui::DragValue::new(&mut draft.sustained_turn_rate).range(0.5..=40.0).speed(0.1)); ui.end_row();
                        ui.label("Range km"); ui.add(egui::DragValue::new(&mut draft.max_range).range(10.0..=10000.0)); ui.end_row();
                        ui.label("AGL min m"); ui.add(egui::DragValue::new(&mut draft.cruise_agl_min).range(5.0..=500.0)); ui.end_row();
                        ui.label("AGL max m"); ui.add(egui::DragValue::new(&mut draft.cruise_agl_max).range(10.0..=1000.0)); ui.end_row();
                        ui.label("Min alt m"); ui.add(egui::DragValue::new(&mut draft.min_altitude).range(0.0..=5000.0)); ui.end_row();
                        ui.label("Max alt m"); ui.add(egui::DragValue::new(&mut draft.max_altitude).range(100.0..=25000.0)); ui.end_row();
                    });
                    ui.add_space(6.0);
                    let mut do_save = false;
                    ui.horizontal(|ui| {
                        if primary_button(ui, p, "Save Profile", !draft.name.trim().is_empty()).clicked() {
                            do_save = true;
                        }
                        if seg_button(ui, p, "Cancel", false).clicked() {
                            close_draft = true;
                        }
                    });
                    if do_save {
                        let new_prof = MissileProfile {
                            name: draft.name.trim().to_string(),
                            basic: MissileBasic {
                                cruise_speed: draft.cruise_speed,
                                min_speed: draft.min_speed,
                                max_speed: draft.max_speed,
                                max_acceleration: base_prof.map(|b| b.basic.max_acceleration).unwrap_or(39.24),
                                min_altitude: draft.min_altitude,
                                max_altitude: draft.max_altitude,
                                max_g_force: draft.max_g_force,
                                max_longitudinal_g_boost: base_prof.map(|b| b.basic.max_longitudinal_g_boost).unwrap_or(20.0),
                                sustained_turn_rate: draft.sustained_turn_rate,
                                sustained_g_force: base_prof.map(|b| b.basic.sustained_g_force).unwrap_or(1.8),
                                evasive_turn_rate: base_prof.map(|b| b.basic.evasive_turn_rate).unwrap_or(9.0),
                                max_range: draft.max_range,
                                cruise_agl_min: draft.cruise_agl_min,
                                cruise_agl_max: draft.cruise_agl_max,
                            },
                            detailed: base_prof.map(|b| b.detailed.clone()).unwrap_or_default(),
                            warhead: base_prof.and_then(|b| b.warhead.clone()),
                        };
                        self.selected_profile_name = Some(new_prof.name.clone());
                        backend.save_profile(new_prof);
                        close_draft = true;
                    }
                });
        } else if let Some(pr) = base_prof {
            ui.add_space(6.0);
            let b = &pr.basic;
            let d = &pr.detailed;
            let w = pr.warhead.as_ref();
            kv_row(ui, p, "Cruise / Max", &format!("{:.0} / {:.0} km/h", b.cruise_speed, b.max_speed), None);
            kv_row(ui, p, "Max load / Turn", &format!("{:.1} g · {:.1}°/s", b.max_g_force, b.sustained_turn_rate), None);
            kv_row(ui, p, "Max range", &format!("{:.0} km", b.max_range), None);
            kv_row(ui, p, "Cruise AGL band", &format!("{:.0}–{:.0} m", b.cruise_agl_min, b.cruise_agl_max), None);
            kv_row(ui, p, "Launch mass / Fuel", &format!("{:.0} kg / {:.0} kg", d.mass_kg, d.fuel_capacity_kg), None);
            kv_row(ui, p, "IMU / GPS rate", &format!("{} · {:.0} Hz", d.imu_grade, d.gps_update_rate_hz), None);
            if let Some(wh) = w {
                kv_row(ui, p, "Warhead / Blast", &format!("{} · {:.0} m", wh.warhead_name, wh.blast_radius_m), None);
            }
        }
        if close_draft {
            self.profile_draft = None;
        }

        // Mission Parameters
        section_heading(ui, p, "Mission Parameters");
        let mut impact_changed = false;
        egui::Grid::new("plan_cfg_grid").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
            ui.label(egui::RichText::new("Impact angle (°)").size(12.0).color(p.ink_muted));
            let r = ui.add(
                egui::DragValue::new(&mut self.config.impact_angle_deg)
                    .range(-MAX_IMPACT_DEG..=-MIN_IMPACT_DEG)
                    .speed(0.5)
                    .suffix("°"),
            );
            if r.changed() {
                impact_changed = true;
            }
            ui.end_row();

            ui.label(egui::RichText::new("Detonation radius (m)").size(12.0).color(p.ink_muted));
            ui.add(egui::DragValue::new(&mut self.config.detonation_radius_m).range(1.0..=500.0).suffix(" m"));
            ui.end_row();

            ui.label(egui::RichText::new("Wind ref speed (m/s)").size(12.0).color(p.ink_muted));
            ui.add(egui::DragValue::new(&mut self.config.wind_speed_ref_ms).range(0.0..=60.0).speed(0.5).suffix(" m/s"));
            ui.end_row();

            ui.label(egui::RichText::new("Wind from (° / blank=auto)").size(12.0).color(p.ink_muted));
            let wr = ui.add(egui::TextEdit::singleline(&mut self.wind_dir_text).hint_text("auto").desired_width(90.0));
            if wr.changed() {
                let t = self.wind_dir_text.trim();
                self.config.wind_from_deg = if t.is_empty() { None } else { t.parse::<f64>().ok() };
            }
            ui.end_row();

            ui.label(egui::RichText::new("Max flight time (s)").size(12.0).color(p.ink_muted));
            ui.add(egui::DragValue::new(&mut self.config.max_flight_time_s).range(10.0..=MAX_FLIGHT_TIME_S).suffix(" s"));
            ui.end_row();
        });

        let mag = self.config.impact_angle_deg.abs();
        if mag > RECOMMENDED_IMPACT_DEG {
            ui.add_space(4.0);
            ui.label(
                egui::RichText::new(format!(
                    "Steeper than recommended {RECOMMENDED_IMPACT_DEG:.0}° — energy-marginal terminal dive."
                ))
                .size(11.0)
                .color(p.warn),
            );
        }
        if impact_changed {
            self.recompute_pullup(base_prof);
            self.sync_viewer_endpoints(base_prof);
        }
    }

    fn show_terrain_tab(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        dems: &[DemMeta],
        active_dem: Option<&Arc<DemMmap>>,
    ) -> PlanningCommand {
        let mut cmd = PlanningCommand::None;
        let meta = self
            .selected_dem_name
            .as_deref()
            .and_then(|n| dems.iter().find(|d| d.name == n));
        let Some(m) = meta else {
            ui.label(egui::RichText::new("No DEM tile selected.").color(p.ink_muted));
            return cmd;
        };
        section_heading(ui, p, "Selected DEM Tile");
        kv_row(ui, p, "File", &m.name, None);
        kv_row(ui, p, "Dimensions", &format!("{} × {} px", m.width, m.height), None);
        kv_row(ui, p, "Total cells", &format!("{:.1} M px", m.pixel_count() as f64 / 1e6), None);
        kv_row(
            ui,
            p,
            "Resolution",
            &format!("{:.1}\" · ~{:.0} m", m.resolution_deg * 3600.0, m.resolution_deg * 111_320.0),
            None,
        );
        kv_row(ui, p, "Latitude", &format!("{:.2}° – {:.2}°", m.bounds.south, m.bounds.north), None);
        kv_row(ui, p, "Longitude", &format!("{:.2}° – {:.2}°", m.bounds.west, m.bounds.east), None);
        if let Some(d) = active_dem {
            kv_row(ui, p, "Elevation range", &format!("{:.0} – {:.0} m MSL", d.z_min, d.z_max), None);
            kv_row(ui, p, "Memmap status", "Mounted (zero-copy .f32.npy)", Some(p.ok));
        } else {
            kv_row(ui, p, "Memmap status", "Cache not built yet", Some(p.warn));
            ui.add_space(6.0);
            if primary_button(ui, p, "Build Fast Memmap Cache", true).clicked() {
                cmd = PlanningCommand::EnsureCache(m.name.clone());
            }
        }
        if m.is_large() {
            ui.add_space(8.0);
            ui.label(
                egui::RichText::new("Large continental DEM (500M+ px): Rust CFA* with k >= 4 is strongly recommended to keep RAM and search time low.")
                    .size(11.5)
                    .color(p.warn),
            );
        }
        cmd
    }
}

fn gps_editor(ui: &mut egui::Ui, p: &Palette, title: &str, dot: Color32, gps: &mut Option<[f64; 3]>) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        let (r, _) = ui.allocate_exact_size(Vec2::splat(8.0), egui::Sense::hover());
        ui.painter().circle_filled(r.center(), 3.5, dot);
        ui.label(egui::RichText::new(title).size(12.0).strong().color(p.ink));
        if let Some(v) = gps {
            ui.label(
                egui::RichText::new(format!("{}  {}", fmt_lat(v[0]), fmt_lon(v[1])))
                    .font(FontId::monospace(10.5))
                    .color(p.ink_muted),
            );
        } else {
            ui.label(egui::RichText::new("not placed").size(11.0).color(p.ink_muted));
        }
    });
    if let Some(v) = gps {
        ui.horizontal(|ui| {
            changed |= ui.add(egui::DragValue::new(&mut v[0]).speed(0.001).prefix("Lat ").fixed_decimals(4)).changed();
            changed |= ui.add(egui::DragValue::new(&mut v[1]).speed(0.001).prefix("Lon ").fixed_decimals(4)).changed();
            changed |= ui.add(egui::DragValue::new(&mut v[2]).speed(1.0).prefix("Alt ").suffix("m").fixed_decimals(0)).changed();
        });
    }
    ui.add_space(3.0);
    changed
}

fn route_bounds(traj: &[[f64; 3]]) -> GeoBounds {
    let mut b = GeoBounds {
        west: 180.0,
        east: -180.0,
        south: 90.0,
        north: -90.0,
    };
    for p in traj {
        b.south = b.south.min(p[0]);
        b.north = b.north.max(p[0]);
        b.west = b.west.min(p[1]);
        b.east = b.east.max(p[1]);
    }
    b
}
