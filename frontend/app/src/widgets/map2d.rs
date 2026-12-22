use crate::dem_mmap::DemMmap;
use crate::models::{GeoBounds, TelemetryFrame, fmt_dist, fmt_lat, fmt_lon};
use crate::theme::{Palette, seg_button};
use crate::tile_cache::{
    BasemapProvider, TileCache, TileKey, lat_to_merc_y, lon_to_merc_x, merc_x_to_lon, merc_y_to_lat,
};
use eframe::egui::{
    self, Color32, ColorImage, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, TextureHandle,
    TextureOptions, Vec2,
};
use std::collections::{HashMap, VecDeque};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MapAction {
    None,
    Clicked(f64, f64),
    DraggedStart(f64, f64),
    DraggedTarget(f64, f64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DragPin {
    None,
    Start,
    Target,
}

pub struct Map2DWidget {
    pub id_salt: u64,
    // Web Mercator viewport center [0..1] and zoom level (float, tile world width = 256 * 2^zoom)
    pub center_mx: f64,
    pub center_my: f64,
    pub zoom: f64,
    pub initialized: bool,

    // Layer settings
    pub basemap: BasemapProvider,
    pub show_dem_overlay: bool,
    pub show_dem_bounds: bool,
    pub dem_opacity: f32,
    pub dem_hypsometric: bool,
    pub dem_contours: bool,
    pub show_planned: bool,
    pub show_flown: bool,
    pub show_ekf: bool,
    pub show_markers: bool,
    pub show_pullup: bool,
    pub show_layers_menu: bool,

    // Cached GPU textures
    tile_textures: HashMap<TileKey, TextureHandle>,
    tile_lru: VecDeque<TileKey>,
    dem_tex: Option<(String, GeoBounds, TextureHandle)>,
    drag_pin: DragPin,
}

impl Map2DWidget {
    pub fn new(id_salt: u64) -> Self {
        Self {
            id_salt,
            center_mx: 0.5,
            center_my: 0.4,
            zoom: 5.0,
            initialized: false,
            basemap: BasemapProvider::Satellite,
            show_dem_overlay: true,
            show_dem_bounds: true,
            dem_opacity: 0.35,
            dem_hypsometric: true,
            dem_contours: true,
            show_planned: true,
            show_flown: true,
            show_ekf: true,
            show_markers: true,
            show_pullup: true,
            show_layers_menu: false,
            tile_textures: HashMap::new(),
            tile_lru: VecDeque::new(),
            dem_tex: None,
            drag_pin: DragPin::None,
        }
    }

    pub fn fit_bounds(&mut self, b: &GeoBounds, view_size: Vec2) {
        let w = view_size.x.max(200.0) as f64;
        let h = view_size.y.max(200.0) as f64;
        let mx0 = lon_to_merc_x(b.west);
        let mx1 = lon_to_merc_x(b.east);
        let my0 = lat_to_merc_y(b.north);
        let my1 = lat_to_merc_y(b.south);
        self.center_mx = (mx0 + mx1) * 0.5;
        self.center_my = (my0 + my1) * 0.5;
        let dx = (mx1 - mx0).max(1e-6);
        let dy = (my1 - my0).max(1e-6);
        let z_x = ((w * 0.84) / (256.0 * dx)).log2();
        let z_y = ((h * 0.84) / (256.0 * dy)).log2();
        self.zoom = z_x.min(z_y).clamp(2.0, 15.5);
        self.initialized = true;
    }

    pub fn fit_points(&mut self, pts: &[[f64; 3]], view_size: Vec2) {
        if pts.is_empty() {
            return;
        }
        let mut b = GeoBounds {
            west: 180.0,
            east: -180.0,
            south: 90.0,
            north: -90.0,
        };
        for p in pts {
            b.south = b.south.min(p[0]);
            b.north = b.north.max(p[0]);
            b.west = b.west.min(p[1]);
            b.east = b.east.max(p[1]);
        }
        self.fit_bounds(&b.padded(0.18, 0.04), view_size);
    }

    pub fn invalidate_dem(&mut self) {
        self.dem_tex = None;
    }

    #[inline]
    fn world_px(&self) -> f64 {
        256.0 * 2.0_f64.powf(self.zoom)
    }

    fn project(&self, lat: f64, lon: f64, rect: Rect) -> Pos2 {
        let wp = self.world_px();
        let mx = lon_to_merc_x(lon);
        let my = lat_to_merc_y(lat);
        let x = rect.center().x as f64 + (mx - self.center_mx) * wp;
        let y = rect.center().y as f64 + (my - self.center_my) * wp;
        Pos2::new(x as f32, y as f32)
    }

    fn unproject(&self, pos: Pos2, rect: Rect) -> (f64, f64) {
        let wp = self.world_px();
        let mx = (self.center_mx + (pos.x as f64 - rect.center().x as f64) / wp).clamp(0.0, 1.0);
        let my = (self.center_my + (pos.y as f64 - rect.center().y as f64) / wp).clamp(0.0, 1.0);
        (merc_y_to_lat(my), merc_x_to_lon(mx))
    }

    fn viewport_bounds(&self, rect: Rect) -> GeoBounds {
        let (north, west) = self.unproject(rect.left_top(), rect);
        let (south, east) = self.unproject(rect.right_bottom(), rect);
        GeoBounds { west, south, east, north }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        dem: Option<&DemMmap>,
        tile_cache: &mut TileCache,
        start: Option<[f64; 3]>,
        target: Option<[f64; 3]>,
        pullup: Option<[f64; 3]>,
        blast_radius_m: f64,
        plan: Option<&[[f64; 3]]>,
        frames: &[TelemetryFrame],
        compare_frames: Option<&[TelemetryFrame]>,
        hover_marker: Option<[f64; 3]>,
        allow_edit_pins: bool,
        missile_label: &str,
        info_text: &str,
    ) -> MapAction {
        let rect = ui.available_rect_before_wrap();
        if rect.width() < 20.0 || rect.height() < 20.0 {
            return MapAction::None;
        }

        if !self.initialized {
            if let Some(d) = dem {
                self.fit_bounds(&d.meta.bounds, rect.size());
            }
        }

        let response = ui.allocate_rect(rect, Sense::click_and_drag());
        let mut action = MapAction::None;

        // Check draggable Launch / Target pins first (in Planning mode)
        if allow_edit_pins {
            if response.drag_started_by(egui::PointerButton::Primary) {
                if let Some(pt) = response.interact_pointer_pos() {
                    let hit_start = start
                        .map(|s| self.project(s[0], s[1], rect).distance(pt) < 14.0)
                        .unwrap_or(false);
                    let hit_target = target
                        .map(|t| self.project(t[0], t[1], rect).distance(pt) < 14.0)
                        .unwrap_or(false);
                    if hit_start {
                        self.drag_pin = DragPin::Start;
                    } else if hit_target {
                        self.drag_pin = DragPin::Target;
                    } else {
                        self.drag_pin = DragPin::None;
                    }
                }
            }
            if response.dragged_by(egui::PointerButton::Primary) && self.drag_pin != DragPin::None {
                if let Some(pt) = response.interact_pointer_pos() {
                    let (lat, lon) = self.unproject(pt, rect);
                    let inside = dem.map_or(true, |d| d.meta.bounds.contains(lat, lon));
                    if inside {
                        match self.drag_pin {
                            DragPin::Start => action = MapAction::DraggedStart(lat, lon),
                            DragPin::Target => action = MapAction::DraggedTarget(lat, lon),
                            DragPin::None => {}
                        }
                    }
                }
            }
            if response.drag_stopped() {
                self.drag_pin = DragPin::None;
            }
        }

        // Map pan & zoom-to-cursor
        if response.dragged_by(egui::PointerButton::Primary) && self.drag_pin == DragPin::None {
            let delta = response.drag_delta();
            let wp = self.world_px();
            self.center_mx = (self.center_mx - delta.x as f64 / wp).clamp(0.0, 1.0);
            self.center_my = (self.center_my - delta.y as f64 / wp).clamp(0.0, 1.0);
        }
        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.1 {
                let mouse = ui.input(|i| i.pointer.hover_pos()).unwrap_or(rect.center());
                let (lat_before, lon_before) = self.unproject(mouse, rect);
                self.zoom = (self.zoom + scroll as f64 * 0.0045).clamp(2.0, 16.5);
                // Keep geographic point under cursor stationary during zoom!
                let wp = self.world_px();
                let mx_b = lon_to_merc_x(lon_before);
                let my_b = lat_to_merc_y(lat_before);
                self.center_mx = (mx_b - (mouse.x as f64 - rect.center().x as f64) / wp).clamp(0.0, 1.0);
                self.center_my = (my_b - (mouse.y as f64 - rect.center().y as f64) / wp).clamp(0.0, 1.0);
            }
        }
        if response.clicked() && allow_edit_pins && self.drag_pin == DragPin::None {
            if let Some(pt) = response.interact_pointer_pos() {
                let (lat, lon) = self.unproject(pt, rect);
                action = MapAction::Clicked(lat, lon);
            }
        }

        let painter = ui.painter().with_clip_rect(rect);
        painter.rect_filled(rect, 0.0, if p.dark { Color32::from_rgb(13, 17, 23) } else { Color32::from_rgb(225, 231, 238) });

        // 1. XYZ Basemap Tiles (Satellite / Topo / OpenTopo / Dark)
        if self.basemap != BasemapProvider::None {
            self.draw_basemap_tiles(ui.ctx(), &painter, rect, tile_cache);
        }

        // 2. Local Memory-Mapped DEM Relief + Contours Overlay (adjustable opacity, works 100% offline!)
        if let Some(d) = dem {
            let eff_opacity = if self.basemap == BasemapProvider::None {
                1.0
            } else if self.show_dem_overlay {
                self.dem_opacity
            } else {
                0.0
            };
            if eff_opacity > 0.01 {
                self.draw_dem_overlay(ui.ctx(), &painter, rect, d, eff_opacity, p.dark);
            }

            // Clear squared-out DEM coverage boundary frame (always legible zoomed in or out)
            if self.show_dem_bounds {
                let tl = self.project(d.meta.bounds.north, d.meta.bounds.west, rect);
                let br = self.project(d.meta.bounds.south, d.meta.bounds.east, rect);
                let foot = Rect::from_min_max(tl, br);
                draw_dem_bounds_frame(&painter, rect, foot, &d.meta.name);
            }
        }

        // 3. Marginal lat/lon graticule ticks
        self.draw_graticule(&painter, rect);

        // 4. Planned route (dashed cobalt)
        if self.show_planned {
            if let Some(pts) = plan {
                if pts.len() > 1 {
                    let stride = (pts.len() / 600).max(1);
                    let screen: Vec<Pos2> = pts
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| i % stride == 0 || *i == pts.len() - 1)
                        .map(|(_, pt)| self.project(pt[0], pt[1], rect))
                        .collect();
                    draw_dashed_polyline(&painter, &screen, p.planned, 2.2, 8.0, 5.0);
                }
            }
        }

        // 5. Comparison flight track (Final Report)
        if let Some(cmp) = compare_frames {
            if cmp.len() > 1 {
                let stride = (cmp.len() / 500).max(1);
                let screen: Vec<Pos2> = cmp
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| i % stride == 0 || *i == cmp.len() - 1)
                    .map(|(_, f)| self.project(f.truth.lat, f.truth.lon, rect))
                    .collect();
                painter.add(egui::Shape::line(screen, Stroke::new(2.2, p.compare)));
            }
        }

        // 6. EKF Estimated Track (amber dashed)
        if self.show_ekf && frames.len() > 1 {
            let stride = (frames.len() / 500).max(1);
            let screen: Vec<Pos2> = frames
                .iter()
                .enumerate()
                .filter(|(i, _)| i % stride == 0 || *i == frames.len() - 1)
                .map(|(_, f)| self.project(f.est.lat, f.est.lon, rect))
                .collect();
            draw_dashed_polyline(&painter, &screen, p.ekf, 1.8, 5.0, 4.0);
        }

        // 7. Flown Stage-Colored Trajectory + TERCOM Fix Markers
        if self.show_flown && frames.len() > 1 {
            let stride = (frames.len() / 800).max(1);
            let mut seg: Vec<Pos2> = Vec::new();
            let mut cur_stage = frames[0].stage.as_str();
            for (i, f) in frames.iter().enumerate() {
                if i % stride != 0 && i != frames.len() - 1 && f.stage.as_str() == cur_stage {
                    continue;
                }
                let pt = self.project(f.truth.lat, f.truth.lon, rect);
                seg.push(pt);
                if f.stage.as_str() != cur_stage || i == frames.len() - 1 {
                    if seg.len() > 1 {
                        let col = p.stage_color(cur_stage);
                        painter.add(egui::Shape::line(seg.clone(), Stroke::new(4.4, Color32::from_rgba_unmultiplied(12, 16, 22, 165))));
                        painter.add(egui::Shape::line(seg, Stroke::new(2.6, col)));
                    }
                    seg = vec![pt];
                    cur_stage = f.stage.as_str();
                }
            }
            // Subtle TERCOM fix ticks along path
            for f in frames.iter().step_by((frames.len() / 120).max(1)) {
                if f.flags.tercom {
                    let pt = self.project(f.truth.lat, f.truth.lon, rect);
                    painter.circle_filled(pt, 2.5, p.ok);
                }
            }
        }

        // 8. Target Blast Radius Circle (exact meter scale!)
        if self.show_markers {
            if let Some(t) = target {
                let c = self.project(t[0], t[1], rect);
                let meters_per_px = (40_075_016.686 * t[0].to_radians().cos()) / self.world_px();
                let rad_px = (blast_radius_m / meters_per_px.max(0.01)) as f32;
                if rad_px >= 3.0 && rad_px < 400.0 {
                    painter.circle_filled(c, rad_px, p.target.gamma_multiply(0.16));
                    painter.circle_stroke(c, rad_px, Stroke::new(1.2, p.target.gamma_multiply(0.8)));
                }
            }
        }

        // 9. Terminal Pull-Up Marker
        if self.show_pullup {
            if let Some(pu) = pullup {
                let pt = self.project(pu[0], pu[1], rect);
                painter.circle_stroke(pt, 6.5, Stroke::new(1.8, p.terminal));
                painter.circle_filled(pt, 2.2, p.terminal);
                draw_map_label(&painter, pt + Vec2::new(10.0, -9.0), "Pull-up", p.terminal);
            }
        }

        // 10. Elevation Profile Hover-Sync Marker
        if let Some(hm) = hover_marker {
            let pt = self.project(hm[0], hm[1], rect);
            painter.circle_filled(pt, 5.0, p.warn);
            painter.circle_stroke(pt, 8.0, Stroke::new(1.5, p.warn));
        }

        // 11. Launch & Target Pins
        if self.show_markers {
            if let Some(s) = start {
                let pt = self.project(s[0], s[1], rect);
                draw_pin(&painter, pt, p.launch, "Launch");
            }
            if let Some(t) = target {
                let pt = self.project(t[0], t[1], rect);
                draw_pin(&painter, pt, p.target, "Target");
            }
        }

        // 12. Live / Replay Missile Marker
        if let Some(last) = frames.last() {
            let pt = self.project(last.truth.lat, last.truth.lon, rect);
            let col = p.stage_color(&last.stage);
            let yaw = (last.att.yaw as f32).to_radians();
            draw_missile_marker(&painter, pt, yaw, col, missile_label);
        }

        // 13. Scale Bar + Cursor Coordinates & Instant Elevation (MSL) HUD
        self.draw_scale_bar(&painter, rect);
        if let Some(mouse) = ui.input(|i| i.pointer.hover_pos()) {
            if rect.contains(mouse) {
                let (lat, lon) = self.unproject(mouse, rect);
                let elev_str = dem
                    .and_then(|d| d.elevation_at(lat, lon))
                    .map(|z| format!("  ·  {z:.0} m MSL"))
                    .unwrap_or_default();
                let txt = format!("{}  {}{}", fmt_lat(lat), fmt_lon(lon), elev_str);
                let galley = painter.layout_no_wrap(txt, FontId::monospace(11.0), Color32::from_rgb(230, 236, 244));
                let pos = Pos2::new(rect.right() - galley.size().x - 18.0, rect.bottom() - 28.0);
                draw_hud_pill(&painter, pos, galley);
            }
        }
        if !info_text.is_empty() {
            let galley = painter.layout_no_wrap(info_text.to_string(), FontId::monospace(11.0), Color32::from_rgb(230, 236, 244));
            draw_hud_pill(&painter, Pos2::new(rect.left() + 10.0, rect.top() + 44.0), galley);
        }

        // 14. Clean Top-Right Map Toolbar (Basemap + Layers Popover + Fit)
        self.draw_toolbar(ui, rect, p, dem, plan, frames);

        action
    }

    fn draw_basemap_tiles(
        &mut self,
        ctx: &egui::Context,
        painter: &egui::Painter,
        rect: Rect,
        tile_cache: &mut TileCache,
    ) {
        let z = (self.zoom.round() as i32).clamp(1, self.basemap.max_zoom() as i32) as u8;
        let n = (1u32 << z) as i64;
        let wp = self.world_px();
        let tile_screen_sz = (wp / n as f64) as f32;

        let mx_left = self.center_mx - (rect.width() as f64 * 0.5) / wp;
        let mx_right = self.center_mx + (rect.width() as f64 * 0.5) / wp;
        let my_top = self.center_my - (rect.height() as f64 * 0.5) / wp;
        let my_bot = self.center_my + (rect.height() as f64 * 0.5) / wp;

        let tx0 = (mx_left * n as f64).floor() as i64;
        let tx1 = (mx_right * n as f64).floor() as i64;
        let ty0 = ((my_top * n as f64).floor() as i64).clamp(0, n - 1);
        let ty1 = ((my_bot * n as f64).floor() as i64).clamp(0, n - 1);

        let mut any_missing = false;
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                let wrap_x = tx.rem_euclid(n) as u32;
                let key = TileKey {
                    provider: self.basemap,
                    z,
                    x: wrap_x,
                    y: ty as u32,
                };
                let sx = rect.center().x as f64 + ((tx as f64 / n as f64) - self.center_mx) * wp;
                let sy = rect.center().y as f64 + ((ty as f64 / n as f64) - self.center_my) * wp;
                let dst = Rect::from_min_size(Pos2::new(sx as f32, sy as f32), Vec2::splat(tile_screen_sz + 0.6));

                if !self.tile_textures.contains_key(&key) {
                    if let Some(decoded) = tile_cache.get_or_request(key) {
                        let img = ColorImage::from_rgba_unmultiplied(
                            [decoded.width as usize, decoded.height as usize],
                            &decoded.rgba,
                        );
                        let handle = ctx.load_texture(
                            format!("tile_{}_{}_{}_{}", key.provider.slug(), key.z, key.x, key.y),
                            img,
                            TextureOptions::LINEAR,
                        );
                        self.tile_textures.insert(key, handle);
                        self.tile_lru.push_back(key);
                        while self.tile_lru.len() > 260 {
                            if let Some(old) = self.tile_lru.pop_front() {
                                self.tile_textures.remove(&old);
                            }
                        }
                    } else {
                        any_missing = true;
                    }
                }

                if let Some(tex) = self.tile_textures.get(&key) {
                    painter.image(tex.id(), dst, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
                } else if z > 2 {
                    // Draw parent tile smoothly as fallback while zooming!
                    let pz = z - 1;
                    let px = wrap_x / 2;
                    let py = (ty as u32) / 2;
                    let pkey = TileKey { provider: self.basemap, z: pz, x: px, y: py };
                    if let Some(ptex) = self.tile_textures.get(&pkey) {
                        let u0 = if wrap_x % 2 == 0 { 0.0 } else { 0.5 };
                        let v0 = if (ty as u32) % 2 == 0 { 0.0 } else { 0.5 };
                        painter.image(
                            ptex.id(),
                            dst,
                            Rect::from_min_max(Pos2::new(u0, v0), Pos2::new(u0 + 0.5, v0 + 0.5)),
                            Color32::WHITE,
                        );
                    }
                }
            }
        }
        if any_missing {
            ctx.request_repaint_after(std::time::Duration::from_millis(80));
        }
    }

    fn draw_dem_overlay(
        &mut self,
        ctx: &egui::Context,
        painter: &egui::Painter,
        rect: Rect,
        dem: &DemMmap,
        opacity: f32,
        dark: bool,
    ) {
        let vb = self.viewport_bounds(rect).clamp_to(&dem.meta.bounds);
        if vb.east <= vb.west || vb.north <= vb.south {
            return;
        }
        // Quantize bounds slightly so we only re-rasterize when viewport changes meaningfully
        let q = (self.zoom * 2.0).round() as i32;
        let key = format!(
            "{}:{}:{}:{}:{}:{:.3}:{:.3}:{:.3}:{:.3}",
            dem.meta.name,
            self.dem_hypsometric,
            self.dem_contours,
            dark,
            q,
            vb.west,
            vb.south,
            vb.east,
            vb.north
        );
        let need_rebuild = match &self.dem_tex {
            Some((k, _, _)) => k != &key,
            None => true,
        };
        if need_rebuild {
            let rw = (rect.width() as usize).clamp(180, 560);
            let rh = (rect.height() as usize).clamp(140, 420);
            let rgba = dem.render_2d_relief(&vb, rw, rh, self.dem_hypsometric, self.dem_contours, dark);
            let img = ColorImage::from_rgba_unmultiplied([rw, rh], &rgba);
            let handle = ctx.load_texture(format!("dem_overlay_{}", self.id_salt), img, TextureOptions::LINEAR);
            self.dem_tex = Some((key, vb.clone(), handle));
        }
        if let Some((_, b, tex)) = &self.dem_tex {
            let tl = self.project(b.north, b.west, rect);
            let br = self.project(b.south, b.east, rect);
            let dst = Rect::from_min_max(tl, br);
            let tint = Color32::from_rgba_unmultiplied(255, 255, 255, (opacity.clamp(0.0, 1.0) * 255.0) as u8);
            painter.image(tex.id(), dst, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), tint);
        }
    }

    fn draw_graticule(&self, painter: &egui::Painter, rect: Rect) {
        let vb = self.viewport_bounds(rect);
        let span = (vb.north - vb.south).max(1e-4);
        let step = nice_deg_step(span);
        let tick_stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(210, 224, 240, 110));
        let lbl_col = Color32::from_rgba_unmultiplied(210, 224, 240, 170);

        let mut lat = (vb.south / step).ceil() * step;
        while lat <= vb.north {
            let y = self.project(lat, vb.west, rect).y;
            if y > rect.top() + 44.0 && y < rect.bottom() - 36.0 {
                painter.line_segment([Pos2::new(rect.left(), y), Pos2::new(rect.left() + 7.0, y)], tick_stroke);
                painter.text(
                    Pos2::new(rect.left() + 10.0, y),
                    egui::Align2::LEFT_CENTER,
                    format!("{lat:.2}°"),
                    FontId::monospace(9.5),
                    lbl_col,
                );
            }
            lat += step;
        }
        let mut lon = (vb.west / step).ceil() * step;
        while lon <= vb.east {
            let x = self.project(vb.south, lon, rect).x;
            if x > rect.left() + 64.0 && x < rect.right() - 64.0 {
                painter.line_segment([Pos2::new(x, rect.bottom() - 7.0), Pos2::new(x, rect.bottom())], tick_stroke);
                painter.text(
                    Pos2::new(x, rect.bottom() - 10.0),
                    egui::Align2::CENTER_BOTTOM,
                    format!("{lon:.2}°"),
                    FontId::monospace(9.5),
                    lbl_col,
                );
            }
            lon += step;
        }
    }

    fn draw_scale_bar(&self, painter: &egui::Painter, rect: Rect) {
        let (c_lat, _) = self.unproject(rect.center(), rect);
        let m_per_px = (40_075_016.686 * c_lat.to_radians().cos()) / self.world_px();
        let target_m = m_per_px * 100.0;
        let nice_m = nice_meter_step(target_m);
        let bar_px = (nice_m / m_per_px).clamp(24.0, 160.0) as f32;

        let x0 = rect.left() + 12.0;
        let y0 = rect.bottom() - 18.0;
        let bg = Rect::from_min_max(Pos2::new(x0 - 5.0, y0 - 16.0), Pos2::new(x0 + bar_px + 8.0, y0 + 5.0));
        painter.rect_filled(bg, CornerRadius::same(4), Color32::from_rgba_unmultiplied(14, 18, 25, 200));
        let st = Stroke::new(1.5, Color32::from_rgb(224, 232, 242));
        painter.line_segment([Pos2::new(x0, y0), Pos2::new(x0 + bar_px, y0)], st);
        painter.line_segment([Pos2::new(x0, y0 - 4.0), Pos2::new(x0, y0)], st);
        painter.line_segment([Pos2::new(x0 + bar_px, y0 - 4.0), Pos2::new(x0 + bar_px, y0)], st);
        painter.text(
            Pos2::new(x0 + bar_px * 0.5, y0 - 4.0),
            egui::Align2::CENTER_BOTTOM,
            fmt_dist(nice_m),
            FontId::monospace(10.0),
            Color32::from_rgb(224, 232, 242),
        );
    }

    fn draw_toolbar(
        &mut self,
        ui: &mut egui::Ui,
        rect: Rect,
        p: &Palette,
        dem: Option<&DemMmap>,
        plan: Option<&[[f64; 3]]>,
        frames: &[TelemetryFrame],
    ) {
        let bar_rect = Rect::from_min_max(
            Pos2::new(rect.left() + 10.0, rect.top() + 8.0),
            Pos2::new(rect.right() - 10.0, rect.top() + 40.0),
        );
        ui.scope_builder(egui::UiBuilder::new().max_rect(bar_rect), |ui| {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                egui::Frame::new()
                    .fill(Color32::from_rgba_unmultiplied(16, 20, 27, 222))
                    .stroke(Stroke::new(1.0, Color32::from_rgba_unmultiplied(110, 130, 160, 72)))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(egui::Margin::symmetric(5, 3))
                    .show(ui, |ui| {
                        let hud_p = Palette::for_mode(crate::models::ThemeMode::Dark);
                        ui.spacing_mut().item_spacing.x = 3.0;
                        if seg_button(ui, &hud_p, "Layers", self.show_layers_menu).clicked() {
                            self.show_layers_menu = !self.show_layers_menu;
                        }
                        if seg_button(ui, &hud_p, "Fit", false).clicked() {
                            if !frames.is_empty() {
                                let pts: Vec<[f64; 3]> = frames
                                    .iter()
                                    .step_by((frames.len() / 120).max(1))
                                    .map(|f| [f.truth.lat, f.truth.lon, f.truth.alt])
                                    .collect();
                                self.fit_points(&pts, rect.size());
                            } else if let Some(pl) = plan {
                                if !pl.is_empty() {
                                    self.fit_points(pl, rect.size());
                                }
                            } else if let Some(d) = dem {
                                self.fit_bounds(&d.meta.bounds, rect.size());
                            }
                        }
                        for prov in [
                            BasemapProvider::None,
                            BasemapProvider::Dark,
                            BasemapProvider::Topo,
                            BasemapProvider::Satellite,
                        ] {
                            let lbl = match prov {
                                BasemapProvider::Satellite => "Sat",
                                BasemapProvider::Topo => "Topo",
                                BasemapProvider::Dark => "Dark",
                                BasemapProvider::None => "DEM",
                                BasemapProvider::Terrain => "OTM",
                            };
                            if seg_button(ui, &hud_p, lbl, self.basemap == prov).clicked() {
                                self.basemap = prov;
                            }
                        }
                    });
            });
        });

        if self.show_layers_menu {
            let w = 236.0;
            let pop = Rect::from_min_size(
                Pos2::new((rect.right() - w - 10.0).max(rect.left() + 10.0), rect.top() + 44.0),
                Vec2::new(w, 286.0),
            );
            ui.scope_builder(egui::UiBuilder::new().max_rect(pop), |ui| {
                egui::Frame::new()
                    .fill(p.surface)
                    .stroke(Stroke::new(1.0, p.border_strong))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(egui::Margin::same(10))
                    .show(ui, |ui| {
                        ui.label(egui::RichText::new("Map Layers").size(12.0).strong().color(p.ink));
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Basemap").size(11.5).color(p.ink_muted));
                            egui::ComboBox::from_id_salt(("map_bm_sel", self.id_salt))
                                .selected_text(self.basemap.label())
                                .width(136.0)
                                .show_ui(ui, |ui| {
                                    for bm in [
                                        BasemapProvider::Satellite,
                                        BasemapProvider::Topo,
                                        BasemapProvider::Terrain,
                                        BasemapProvider::Dark,
                                        BasemapProvider::None,
                                    ] {
                                        ui.selectable_value(&mut self.basemap, bm, bm.label());
                                    }
                                });
                        });
                        ui.checkbox(&mut self.show_dem_bounds, "DEM coverage range");
                        ui.checkbox(&mut self.show_dem_overlay, "DEM hillshade overlay");
                        if self.show_dem_overlay && self.basemap != BasemapProvider::None {
                            ui.add(egui::Slider::new(&mut self.dem_opacity, 0.05..=1.0).text("Opacity"));
                        }
                        ui.checkbox(&mut self.dem_hypsometric, "Elevation tint");
                        ui.checkbox(&mut self.dem_contours, "Contour lines");
                        ui.separator();
                        ui.checkbox(&mut self.show_planned, "Planned route");
                        ui.checkbox(&mut self.show_flown, "Flown trajectory");
                        ui.checkbox(&mut self.show_ekf, "EKF estimated track");
                        ui.checkbox(&mut self.show_markers, "Launch / Target / Blast");
                        ui.checkbox(&mut self.show_pullup, "Terminal pull-up");
                    });
            });
        }
    }
}

fn draw_dem_bounds_frame(painter: &egui::Painter, viewport: Rect, foot: Rect, dem_name: &str) {
    // 1. Gently dim outside the DEM box so the valid coverage square pops immediately when zoomed out
    let scrim = Color32::from_rgba_unmultiplied(8, 12, 18, 64);
    let ix0 = foot.left().clamp(viewport.left(), viewport.right());
    let ix1 = foot.right().clamp(viewport.left(), viewport.right());
    let iy0 = foot.top().clamp(viewport.top(), viewport.bottom());
    let iy1 = foot.bottom().clamp(viewport.top(), viewport.bottom());
    if iy0 > viewport.top() {
        painter.rect_filled(Rect::from_min_max(viewport.left_top(), Pos2::new(viewport.right(), iy0)), 0.0, scrim);
    }
    if iy1 < viewport.bottom() {
        painter.rect_filled(Rect::from_min_max(Pos2::new(viewport.left(), iy1), viewport.right_bottom()), 0.0, scrim);
    }
    if ix0 > viewport.left() && iy1 > iy0 {
        painter.rect_filled(Rect::from_min_max(Pos2::new(viewport.left(), iy0), Pos2::new(ix0, iy1)), 0.0, scrim);
    }
    if ix1 < viewport.right() && iy1 > iy0 {
        painter.rect_filled(Rect::from_min_max(Pos2::new(ix1, iy0), Pos2::new(viewport.right(), iy1)), 0.0, scrim);
    }

    if !viewport.intersects(foot.expand(6.0)) {
        return;
    }

    // 2. High-contrast dual-stroke perimeter (dark halo + vivid sky-cyan border)
    let accent = Color32::from_rgb(56, 189, 248);
    let corner_col = Color32::from_rgb(186, 230, 253);
    painter.rect_stroke(foot, 0.0, Stroke::new(4.0, Color32::from_rgba_unmultiplied(8, 12, 18, 200)), egui::StrokeKind::Middle);
    painter.rect_stroke(foot, 0.0, Stroke::new(2.0, accent), egui::StrokeKind::Middle);

    // 3. Crisp tactical L-brackets at all 4 corners when the box is large enough
    if foot.width() >= 28.0 && foot.height() >= 28.0 {
        let arm = 12.0_f32.min(foot.width() * 0.25).min(foot.height() * 0.25);
        let st = Stroke::new(2.6, corner_col);
        let corners = [
            (foot.left_top(), Vec2::new(arm, 0.0), Vec2::new(0.0, arm)),
            (foot.right_top(), Vec2::new(-arm, 0.0), Vec2::new(0.0, arm)),
            (foot.left_bottom(), Vec2::new(arm, 0.0), Vec2::new(0.0, -arm)),
            (foot.right_bottom(), Vec2::new(-arm, 0.0), Vec2::new(0.0, -arm)),
        ];
        for (c, dx, dy) in corners {
            painter.line_segment([c, c + dx], st);
            painter.line_segment([c, c + dy], st);
        }
    }

    // 4. Compact "DEM · <name>" corner tag pill anchored at the NW edge
    let tag = format!("DEM · {dem_name}");
    let galley = painter.layout_no_wrap(tag, FontId::monospace(10.0), Color32::from_rgb(224, 242, 254));
    let sz = galley.size() + Vec2::new(14.0, 5.0);
    let lx = (foot.left() + 6.0).clamp(viewport.left() + 10.0, (viewport.right() - sz.x - 10.0).max(viewport.left() + 10.0));
    let ly = if foot.top() > viewport.top() + 48.0 + sz.y {
        foot.top() - sz.y - 4.0
    } else {
        (foot.top() + 6.0).clamp(viewport.top() + 46.0, (viewport.bottom() - sz.y - 28.0).max(viewport.top() + 46.0))
    };
    let pill = Rect::from_min_size(Pos2::new(lx, ly), sz);
    painter.rect_filled(pill, CornerRadius::same(4), Color32::from_rgba_unmultiplied(10, 16, 26, 224));
    painter.rect_stroke(pill, CornerRadius::same(4), Stroke::new(1.0, accent.gamma_multiply(0.85)), egui::StrokeKind::Inside);
    painter.galley(Pos2::new(pill.left() + 7.0, pill.top() + 2.5), galley, Color32::WHITE);
}

fn draw_dashed_polyline(painter: &egui::Painter, pts: &[Pos2], color: Color32, width: f32, dash: f32, gap: f32) {
    if pts.len() < 2 {
        return;
    }
    let period = dash + gap;
    let mut dist = 0.0f32;
    for w in pts.windows(2) {
        let a = w[0];
        let b = w[1];
        let seg_len = a.distance(b);
        if seg_len < 0.2 {
            continue;
        }
        let dir = (b - a) / seg_len;
        let mut t = 0.0f32;
        while t < seg_len {
            let phase = (dist + t) % period;
            if phase < dash {
                let end = (t + (dash - phase)).min(seg_len);
                painter.line_segment([a + dir * t, a + dir * end], Stroke::new(width, color));
                t = end + gap;
            } else {
                t += period - phase;
            }
        }
        dist += seg_len;
    }
}

fn draw_pin(painter: &egui::Painter, pos: Pos2, color: Color32, label: &str) {
    painter.circle_filled(pos, 6.0, color);
    painter.circle_stroke(pos, 6.0, Stroke::new(2.0, Color32::from_rgb(15, 19, 25)));
    draw_map_label(painter, pos + Vec2::new(10.0, -10.0), label, color);
}

fn draw_missile_marker(painter: &egui::Painter, pos: Pos2, yaw_rad: f32, color: Color32, label: &str) {
    painter.circle_filled(pos, 11.0, Color32::from_rgba_unmultiplied(15, 19, 25, 224));
    painter.circle_stroke(pos, 11.0, Stroke::new(1.2, color.gamma_multiply(0.8)));
    let rot = |x: f32, y: f32| {
        let (s, c) = yaw_rad.sin_cos();
        pos + Vec2::new(x * c - y * s, x * s + y * c)
    };
    let tri = vec![rot(0.0, -7.5), rot(4.8, 5.5), rot(0.0, 2.8), rot(-4.8, 5.5)];
    painter.add(egui::Shape::convex_polygon(tri, color, Stroke::NONE));
    if !label.is_empty() {
        draw_map_label(painter, pos + Vec2::new(15.0, -10.0), label, color);
    }
}

fn draw_map_label(painter: &egui::Painter, pos: Pos2, text: &str, dot: Color32) {
    let galley = painter.layout_no_wrap(text.to_string(), FontId::proportional(11.0), Color32::from_rgb(232, 238, 246));
    let rect = Rect::from_min_size(pos, galley.size() + Vec2::new(18.0, 5.0));
    painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgba_unmultiplied(15, 19, 26, 224));
    painter.rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(110, 130, 160, 82)),
        egui::StrokeKind::Inside,
    );
    painter.circle_filled(Pos2::new(rect.left() + 7.0, rect.center().y), 2.5, dot);
    painter.galley(Pos2::new(rect.left() + 13.0, rect.top() + 2.5), galley, Color32::WHITE);
}

fn draw_hud_pill(painter: &egui::Painter, pos: Pos2, galley: std::sync::Arc<egui::Galley>) {
    let rect = Rect::from_min_size(pos, galley.size() + Vec2::new(12.0, 6.0));
    painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgba_unmultiplied(14, 18, 25, 220));
    painter.rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(110, 130, 160, 72)),
        egui::StrokeKind::Inside,
    );
    painter.galley(Pos2::new(rect.left() + 6.0, rect.top() + 3.0), galley, Color32::WHITE);
}

fn nice_deg_step(span: f64) -> f64 {
    let raw = span / 5.0;
    let pow = 10.0_f64.powf(raw.log10().floor());
    let n = raw / pow;
    (if n >= 5.0 { 5.0 } else if n >= 2.0 { 2.0 } else { 1.0 }) * pow
}

fn nice_meter_step(target: f64) -> f64 {
    let raw = target.max(10.0);
    let pow = 10.0_f64.powf(raw.log10().floor());
    let n = raw / pow;
    (if n >= 5.0 { 5.0 } else if n >= 2.0 { 2.0 } else { 1.0 }) * pow
}
