use crate::backend_client::{BackendClient, BackendEvent, find_project_root};
use crate::dem_mmap::DemMmap;
use crate::log_store::{load_mission_csv, scan_missions};
use crate::models::{
    DemMeta, EngineStatus, MissileProfile, MissionData, MissionSummary, ThemeMode, Workspace,
};
use crate::screens::mission::{MissionCommand, MissionScreen, RunState};
use crate::screens::planning::{PlanningCommand, PlanningScreen};
use crate::screens::report::{ReportCommand, ReportScreen};
use crate::theme::{Palette, apply_theme, install_native_fonts, seg_button, status_pill};
use crate::tile_cache::TileCache;
use eframe::egui::{self, Color32, CornerRadius, FontId, Margin, Pos2, Rect, Stroke, Vec2};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

struct Toast {
    text: String,
    is_error: bool,
    created: Instant,
}

pub struct GncStudioApp {
    project_root: PathBuf,
    workspace: Workspace,
    theme_mode: ThemeMode,
    palette: Palette,

    backend: BackendClient,
    tile_cache: TileCache,

    dems: Vec<DemMeta>,
    mounted_dems: HashMap<String, Arc<DemMmap>>,
    profiles: Vec<MissileProfile>,
    engines: Option<EngineStatus>,
    missions: Vec<MissionSummary>,

    planning: PlanningScreen,
    mission: MissionScreen,
    report: ReportScreen,

    toasts: Vec<Toast>,
    initial_report_loaded: bool,
    topbar_icon: Option<egui::TextureHandle>,
}

impl GncStudioApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        install_native_fonts(&cc.egui_ctx);
        let theme_mode = ThemeMode::Dark;
        let palette = apply_theme(&cc.egui_ctx, theme_mode);

        let topbar_icon = image::load_from_memory(include_bytes!("../assets/icon_topbar_64.png"))
            .ok()
            .map(|img| {
                let rgba = img.into_rgba8();
                let (w, h) = rgba.dimensions();
                let ci = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba);
                cc.egui_ctx
                    .load_texture("app_topbar_icon", ci, egui::TextureOptions::LINEAR)
            });

        let project_root = find_project_root();
        let backend = BackendClient::start(project_root.clone());
        let tile_cache = TileCache::new(&project_root);
        let missions = scan_missions(&project_root);

        Self {
            project_root,
            workspace: Workspace::Planning,
            theme_mode,
            palette,
            backend,
            tile_cache,
            dems: Vec::new(),
            mounted_dems: HashMap::new(),
            profiles: Vec::new(),
            engines: None,
            missions,
            planning: PlanningScreen::new(),
            mission: MissionScreen::new(),
            report: ReportScreen::new(),
            toasts: Vec::new(),
            initial_report_loaded: false,
            topbar_icon,
        }
    }

    fn toast(&mut self, text: impl Into<String>, is_error: bool) {
        self.toasts.push(Toast {
            text: text.into(),
            is_error,
            created: Instant::now(),
        });
        if self.toasts.len() > 4 {
            self.toasts.remove(0);
        }
    }

    fn mount_dem_if_ready(&mut self, dem_name: &str) -> Option<Arc<DemMmap>> {
        if let Some(existing) = self.mounted_dems.get(dem_name) {
            return Some(existing.clone());
        }
        let meta = self.dems.iter().find(|d| d.name == dem_name)?.clone();
        let cache_path = meta.resolved_cache_path(&self.project_root);
        if !cache_path.exists() {
            return None;
        }
        match DemMmap::open(meta, &cache_path) {
            Ok(arc) => {
                self.mounted_dems.insert(dem_name.to_string(), arc.clone());
                Some(arc)
            }
            Err(e) => {
                self.toast(format!("DEM cache open failed: {e}"), true);
                None
            }
        }
    }

    fn select_planning_dem(&mut self, dem_name: &str) {
        self.planning.selected_dem_name = Some(dem_name.to_string());
        if let Some(dem) = self.mount_dem_if_ready(dem_name) {
            self.planning.on_dem_changed(&dem, &mut self.tile_cache);
        } else {
            self.toast(format!("Building .f32.npy memmap cache for {dem_name}…"), false);
            self.backend.ensure_dem_cache(dem_name.to_string());
        }
    }

    fn poll_backend(&mut self, ctx: &egui::Context) {
        let mut any = self.tile_cache.poll();
        let events: Vec<BackendEvent> = self.backend.ev_rx.try_iter().collect();
        if !events.is_empty() {
            any = true;
        }

        for ev in events {
            match ev {
                BackendEvent::Ready(port) => {
                    self.backend.connected = true;
                    self.backend.status_text = format!("Bridge :{port}");
                }
                BackendEvent::StartupError(msg) => {
                    self.backend.connected = false;
                    self.backend.status_text = "Bridge Offline".into();
                    self.toast(msg, true);
                }
                BackendEvent::CatalogLoaded { dems, profiles, engines } => {
                    self.dems = dems;
                    self.profiles = profiles;
                    self.engines = engines;

                    if let Some(eng) = &self.engines {
                        let r_ok = eng.engines.get("rust").map_or(false, |e| e.available);
                        let c_ok = eng.engines.get("cpp").map_or(false, |e| e.available);
                        if !r_ok && c_ok {
                            self.planning.config.engine = "cpp".into();
                            self.planning.config.heuristic_weight = 2.0;
                        }
                        self.planning.log_line(
                            format!(
                                "[sys] engines: Rust CFA* ({}) · C++ A* ({})",
                                if r_ok { "ready" } else { "unavailable" },
                                if c_ok { "ready" } else { "unavailable" }
                            ),
                            self.palette.ink_2,
                        );
                    }

                    if self.planning.selected_profile_name.is_none() {
                        if let Some(first) = self.profiles.first() {
                            self.planning.selected_profile_name = Some(first.name.clone());
                        }
                    }
                    if self.planning.selected_dem_name.is_none() && !self.dems.is_empty() {
                        // Prefer smallest ready tile initially for instant load
                        let best = self
                            .dems
                            .iter()
                            .min_by_key(|d| (!d.cache_ready, d.pixel_count()))
                            .map(|d| d.name.clone());
                        if let Some(name) = best {
                            self.select_planning_dem(&name);
                        }
                    }
                }
                BackendEvent::CacheEnsured(res) => match res {
                    Ok(meta) => {
                        let name = meta.name.clone();
                        if let Some(slot) = self.dems.iter_mut().find(|d| d.name == name) {
                            *slot = meta;
                        }
                        if let Some(dem) = self.mount_dem_if_ready(&name) {
                            if self.planning.selected_dem_name.as_deref() == Some(name.as_str()) {
                                self.planning.on_dem_changed(&dem, &mut self.tile_cache);
                            }
                            if self.workspace == Workspace::Report {
                                self.report.sync_mounted_dem(&dem, &mut self.tile_cache);
                            }
                            self.toast(format!("DEM cache ready: {name}"), false);
                        }
                    }
                    Err(e) => self.toast(format!("DEM cache build failed: {e}"), true),
                },
                BackendEvent::PlanFinished { seq, result } => {
                    if seq != self.planning.plan_seq {
                        continue;
                    }
                    match result {
                        Ok(plan_res) => {
                            let dem = self
                                .planning
                                .selected_dem_name
                                .as_deref()
                                .and_then(|n| self.mounted_dems.get(n))
                                .cloned();
                            let prof = self
                                .planning
                                .selected_profile_name
                                .as_deref()
                                .and_then(|n| self.profiles.iter().find(|pr| pr.name == n))
                                .or_else(|| self.profiles.first())
                                .cloned();
                            let alg = plan_res.algorithm.clone();
                            let p = self.palette;
                            self.planning.apply_plan_result(
                                plan_res,
                                dem.as_deref(),
                                prof.as_ref(),
                                &mut self.tile_cache,
                                &p,
                            );
                            self.toast(format!("Route computed ({alg})"), false);
                        }
                        Err(e) => {
                            self.planning.planning_in_flight = false;
                            self.planning.log_line(format!("[error] {e}"), self.palette.danger);
                            self.toast(format!("Pathfinding failed: {e}"), true);
                        }
                    }
                }
                BackendEvent::ProfileSaved(res) => match res {
                    Ok(profiles) => {
                        self.profiles = profiles;
                        self.toast("Missile profile saved", false);
                    }
                    Err(e) => self.toast(format!("Profile save failed: {e}"), true),
                },
                BackendEvent::LiveLog(line) => {
                    if line.starts_with("[plan]")
                        || line.starts_with("[launch]")
                        || line.starts_with("[done]")
                        || line.starts_with("[abort]")
                    {
                        self.toast(line, false);
                    }
                }
                BackendEvent::LiveFrame(frame) => {
                    self.mission.push_live_frame(frame);
                }
                BackendEvent::LiveState { paused, speed } => {
                    if let Some(ps) = paused {
                        self.mission.run_state = if ps { RunState::Paused } else { RunState::Running };
                    }
                    if let Some(sp) = speed {
                        self.mission.view_factor = sp;
                    }
                }
                BackendEvent::LiveResult {
                    result,
                    flightlog,
                    trajectory,
                } => {
                    let outcome = result
                        .outcome
                        .clone()
                        .unwrap_or_else(|| "DONE".into())
                        .to_uppercase();
                    self.mission.run_state = RunState::Done;
                    self.missions = scan_missions(&self.project_root);

                    // Populate Final Report directly with the freshly completed live flight!
                    let md = MissionData {
                        id: flightlog
                            .as_deref()
                            .map(|s| s.trim_end_matches(".csv").to_string())
                            .unwrap_or_else(|| "live_mission".into()),
                        frames: self.mission.frames.clone(),
                        result: Some(result),
                        trajectory: trajectory.or_else(|| {
                            self.mission.armed.as_ref().map(|a| a.trajectory.clone())
                        }),
                        dem_name: self.mission.armed.as_ref().map(|a| a.dem_name.clone()),
                    };
                    let mounted = md
                        .dem_name
                        .as_deref()
                        .and_then(|n| self.mounted_dems.get(n))
                        .cloned();
                    self.report.load_mission_data(
                        md,
                        &self.dems,
                        mounted.as_deref(),
                        &mut self.tile_cache,
                    );
                    self.toast(format!("Simulation complete — {outcome}"), false);
                }
                BackendEvent::LiveError(msg) => {
                    self.mission.run_state = if self.mission.armed.is_some() {
                        RunState::Ready
                    } else {
                        RunState::Empty
                    };
                    self.toast(format!("Simulation error: {msg}"), true);
                }
                BackendEvent::LiveClosed => {
                    if matches!(self.mission.run_state, RunState::Running | RunState::Paused) {
                        self.mission.run_state = RunState::Done;
                    }
                }
            }
        }

        if any || matches!(self.mission.run_state, RunState::Running | RunState::Paused) {
            ctx.request_repaint();
        }
    }

    fn enter_report(&mut self) {
        self.workspace = Workspace::Report;
        if self.report.data.is_none() && !self.initial_report_loaded {
            self.initial_report_loaded = true;
            if let Some(first) = self.missions.first().cloned() {
                if let Ok(md) = load_mission_csv(&self.project_root, &first) {
                    if let Some(dem_name) =
                        self.report.load_mission_data(md, &self.dems, None, &mut self.tile_cache)
                    {
                        if let Some(d) = self.mount_dem_if_ready(&dem_name) {
                            self.report.sync_mounted_dem(&d, &mut self.tile_cache);
                        }
                    }
                }
            }
        }
    }

    fn draw_toasts(&mut self, ctx: &egui::Context) {
        let now = Instant::now();
        self.toasts.retain(|t| now.duration_since(t.created) < Duration::from_secs(4));
        if self.toasts.is_empty() {
            return;
        }
        let screen = ctx.screen_rect();
        egui::Area::new(egui::Id::new("gnc_toasts"))
            .fixed_pos(Pos2::new(screen.center().x, screen.bottom() - 22.0))
            .pivot(egui::Align2::CENTER_BOTTOM)
            .interactable(false)
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                ui.vertical_centered(|ui| {
                    for t in &self.toasts {
                        let border = if t.is_error { self.palette.danger } else { self.palette.border_strong };
                        egui::Frame::new()
                            .fill(self.palette.surface)
                            .stroke(Stroke::new(1.0, border))
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(Margin::symmetric(12, 7))
                            .show(ui, |ui| {
                                ui.label(
                                    egui::RichText::new(&t.text)
                                        .size(12.0)
                                        .color(if t.is_error { self.palette.danger } else { self.palette.ink }),
                                );
                            });
                        ui.add_space(4.0);
                    }
                });
            });
        ctx.request_repaint_after(Duration::from_millis(250));
    }
}

impl eframe::App for GncStudioApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_backend(ctx);

        // Global Top Navigation Bar (minimal, Rerun-style flat chrome)
        egui::TopBottomPanel::top("global_topbar")
            .exact_height(40.0)
            .frame(egui::Frame::new().fill(self.palette.panel).stroke(Stroke::new(1.0, self.palette.border)))
            .show(ctx, |ui| {
                egui::Frame::new().inner_margin(Margin::symmetric(12, 6)).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        // Crisp Apple-minimalist app icon
                        if let Some(tex) = &self.topbar_icon {
                            ui.image((tex.id(), Vec2::splat(22.0)));
                        }

                        ui.label(egui::RichText::new("GNC Studio").size(13.5).strong().color(self.palette.ink));
                        ui.separator();

                        if seg_button(ui, &self.palette, "Planning", self.workspace == Workspace::Planning).clicked() {
                            self.workspace = Workspace::Planning;
                        }
                        if seg_button(ui, &self.palette, "Mission Control", self.workspace == Workspace::Mission).clicked() {
                            self.workspace = Workspace::Mission;
                        }
                        if seg_button(ui, &self.palette, "Final Report", self.workspace == Workspace::Report).clicked() {
                            self.enter_report();
                        }

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            // Theme switch
                            let next_mode = if self.theme_mode == ThemeMode::Dark { ThemeMode::Light } else { ThemeMode::Dark };
                            let lbl = if self.theme_mode == ThemeMode::Dark { "Light" } else { "Dark" };
                            if seg_button(ui, &self.palette, lbl, false).clicked() {
                                self.theme_mode = next_mode;
                                self.palette = apply_theme(ctx, self.theme_mode);
                                self.planning.map.invalidate_dem();
                                self.mission.map.invalidate_dem();
                                self.report.map.invalidate_dem();
                            }

                            ui.separator();
                            let (fg, bg) = if self.backend.connected {
                                (self.palette.ok, self.palette.ok_soft)
                            } else {
                                (self.palette.warn, self.palette.warn_soft)
                            };
                            status_pill(ui, &self.backend.status_text, fg, bg);

                            if !self.backend.connected && seg_button(ui, &self.palette, "Retry", false).clicked() {
                                self.backend.refresh_catalog();
                            }
                        });
                    });
                });
            });

        let p = self.palette;

        match self.workspace {
            Workspace::Planning => {
                let active_dem = self
                    .planning
                    .selected_dem_name
                    .as_deref()
                    .and_then(|n| self.mounted_dems.get(n))
                    .cloned();
                let cmd = self.planning.show(
                    ctx,
                    &p,
                    &self.dems,
                    active_dem.as_ref(),
                    &self.profiles,
                    self.engines.as_ref(),
                    &self.backend,
                    &mut self.tile_cache,
                );
                match cmd {
                    PlanningCommand::None => {}
                    PlanningCommand::SelectDem(name) => self.select_planning_dem(&name),
                    PlanningCommand::EnsureCache(name) => {
                        self.toast(format!("Building memmap cache for {name}…"), false);
                        self.backend.ensure_dem_cache(name);
                    }
                    PlanningCommand::ArmAndLaunch(armed) => {
                        let dem = self.mount_dem_if_ready(&armed.dem_name);
                        self.mission.arm_mission(armed, dem.as_deref(), &mut self.tile_cache);
                        self.workspace = Workspace::Mission;
                        self.toast("Plan armed — ready to launch", false);
                    }
                }
            }
            Workspace::Mission => {
                let dem_name = self
                    .mission
                    .armed
                    .as_ref()
                    .map(|a| a.dem_name.clone())
                    .or_else(|| self.planning.selected_dem_name.clone());
                let active_dem = dem_name.as_deref().and_then(|n| self.mounted_dems.get(n)).cloned();
                let cmd = self.mission.show(
                    ctx,
                    &p,
                    active_dem.as_ref(),
                    &mut self.backend,
                    &mut self.tile_cache,
                );
                match cmd {
                    MissionCommand::None => {}
                    MissionCommand::GoPlanning => self.workspace = Workspace::Planning,
                    MissionCommand::GoReport => self.enter_report(),
                }
            }
            Workspace::Report => {
                let dem_name = self
                    .report
                    .data
                    .as_ref()
                    .and_then(|d| {
                        d.dem_name.clone().or_else(|| {
                            let s0 = d.frames.first()?;
                            self.dems
                                .iter()
                                .find(|dm| dm.bounds.contains(s0.truth.lat, s0.truth.lon))
                                .map(|dm| dm.name.clone())
                        })
                    });
                let active_dem = dem_name.as_deref().and_then(|n| self.mounted_dems.get(n)).cloned();
                let cmd = self.report.show(
                    ctx,
                    &p,
                    &self.project_root,
                    &self.missions,
                    &self.dems,
                    active_dem.as_ref(),
                    &mut self.tile_cache,
                );
                match cmd {
                    ReportCommand::None => {}
                    ReportCommand::RefreshList => {
                        self.missions = scan_missions(&self.project_root);
                    }
                    ReportCommand::EnsureDemForPoint(name) => {
                        if let Some(d) = self.mount_dem_if_ready(&name) {
                            self.report.sync_mounted_dem(&d, &mut self.tile_cache);
                        } else {
                            self.backend.ensure_dem_cache(name);
                        }
                    }
                    ReportCommand::Toast(msg, is_err) => self.toast(msg, is_err),
                }
            }
        }

        self.draw_toasts(ctx);
        let _ = (Color32::TRANSPARENT, FontId::default(), Rect::NOTHING);
    }
}
