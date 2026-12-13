use eframe::egui::{self, Color32, CornerRadius, FontId, Margin, Rect, Sense, Stroke, Ui, Vec2};
use crate::models::ThemeMode;

/// Restrained, Rerun-inspired engineering color palette.
/// Zero neon glow, zero side-stripe cards, crisp 1px hairlines, high-contrast ink.
#[derive(Debug, Clone, Copy)]
pub struct Palette {
    pub dark: bool,
    pub bg: Color32,
    pub panel: Color32,
    pub surface: Color32,
    pub surface_hover: Color32,
    pub surface_active: Color32,
    pub sunken: Color32,
    pub border: Color32,
    pub border_strong: Color32,

    pub ink: Color32,
    pub ink_2: Color32,
    pub ink_muted: Color32,

    pub accent: Color32,
    pub accent_soft: Color32,
    pub accent_ink: Color32,

    // Semantic status
    pub ok: Color32,
    pub ok_soft: Color32,
    pub warn: Color32,
    pub warn_soft: Color32,
    pub danger: Color32,
    pub danger_soft: Color32,

    // Mission trajectory & flight stage colors (consistent across 2D, 3D, charts)
    pub planned: Color32,
    pub boost: Color32,
    pub cruise: Color32,
    pub terminal: Color32,
    pub launch: Color32,
    pub target: Color32,
    pub ekf: Color32,
    pub compare: Color32,
}

impl Palette {
    pub fn for_mode(mode: ThemeMode) -> Self {
        match mode {
            ThemeMode::Dark => Self {
                dark: true,
                bg: Color32::from_rgb(15, 18, 23),
                panel: Color32::from_rgb(20, 24, 30),
                surface: Color32::from_rgb(27, 32, 40),
                surface_hover: Color32::from_rgb(35, 41, 51),
                surface_active: Color32::from_rgb(42, 50, 62),
                sunken: Color32::from_rgb(13, 16, 21),
                border: Color32::from_rgb(40, 47, 58),
                border_strong: Color32::from_rgb(58, 68, 84),

                ink: Color32::from_rgb(234, 238, 244),
                ink_2: Color32::from_rgb(176, 186, 200),
                ink_muted: Color32::from_rgb(122, 134, 152),

                accent: Color32::from_rgb(76, 138, 245),
                accent_soft: Color32::from_rgba_unmultiplied(76, 138, 245, 36),
                accent_ink: Color32::WHITE,

                ok: Color32::from_rgb(64, 196, 118),
                ok_soft: Color32::from_rgba_unmultiplied(64, 196, 118, 30),
                warn: Color32::from_rgb(235, 180, 56),
                warn_soft: Color32::from_rgba_unmultiplied(235, 180, 56, 32),
                danger: Color32::from_rgb(230, 92, 82),
                danger_soft: Color32::from_rgba_unmultiplied(230, 92, 82, 34),

                planned: Color32::from_rgb(86, 148, 248),
                boost: Color32::from_rgb(166, 122, 230),
                cruise: Color32::from_rgb(42, 194, 174),
                terminal: Color32::from_rgb(234, 96, 86),
                launch: Color32::from_rgb(64, 196, 118),
                target: Color32::from_rgb(234, 92, 82),
                ekf: Color32::from_rgb(240, 184, 72),
                compare: Color32::from_rgb(218, 126, 224),
            },
            ThemeMode::Light => Self {
                dark: false,
                bg: Color32::from_rgb(242, 244, 247),
                panel: Color32::from_rgb(250, 251, 253),
                surface: Color32::from_rgb(255, 255, 255),
                surface_hover: Color32::from_rgb(239, 242, 247),
                surface_active: Color32::from_rgb(229, 234, 242),
                sunken: Color32::from_rgb(235, 239, 245),
                border: Color32::from_rgb(214, 220, 230),
                border_strong: Color32::from_rgb(180, 190, 206),

                ink: Color32::from_rgb(22, 28, 38),
                ink_2: Color32::from_rgb(68, 78, 94),
                ink_muted: Color32::from_rgb(112, 124, 142),

                accent: Color32::from_rgb(38, 96, 206),
                accent_soft: Color32::from_rgba_unmultiplied(38, 96, 206, 26),
                accent_ink: Color32::WHITE,

                ok: Color32::from_rgb(24, 134, 72),
                ok_soft: Color32::from_rgba_unmultiplied(24, 134, 72, 26),
                warn: Color32::from_rgb(168, 112, 12),
                warn_soft: Color32::from_rgba_unmultiplied(168, 112, 12, 28),
                danger: Color32::from_rgb(200, 48, 40),
                danger_soft: Color32::from_rgba_unmultiplied(200, 48, 40, 26),

                planned: Color32::from_rgb(46, 108, 218),
                boost: Color32::from_rgb(130, 82, 204),
                cruise: Color32::from_rgb(18, 148, 132),
                terminal: Color32::from_rgb(208, 60, 52),
                launch: Color32::from_rgb(28, 148, 82),
                target: Color32::from_rgb(208, 56, 48),
                ekf: Color32::from_rgb(198, 132, 16),
                compare: Color32::from_rgb(174, 72, 184),
            },
        }
    }

    pub fn stage_color(&self, stage: &str) -> Color32 {
        match stage {
            "BOOST" => self.boost,
            "CRUISE" => self.cruise,
            "TERMINAL" | "IMPACT" => self.terminal,
            _ => self.ink_muted,
        }
    }

    pub fn outcome_color(&self, outcome: &str) -> (Color32, Color32) {
        match outcome.to_uppercase().as_str() {
            "HIT" => (self.ok, self.ok_soft),
            "MISS" => (self.warn, self.warn_soft),
            "CFIT" | "ABORTED" => (self.danger, self.danger_soft),
            _ => (self.ink_2, self.surface),
        }
    }
}

pub fn apply_theme(ctx: &egui::Context, mode: ThemeMode) -> Palette {
    let p = Palette::for_mode(mode);
    let mut visuals = if p.dark {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };

    visuals.panel_fill = p.panel;
    visuals.window_fill = p.surface;
    visuals.extreme_bg_color = p.sunken;
    visuals.faint_bg_color = p.bg;
    visuals.override_text_color = Some(p.ink);
    visuals.hyperlink_color = p.accent;
    visuals.warn_fg_color = p.warn;
    visuals.error_fg_color = p.danger;
    visuals.window_stroke = Stroke::new(1.0, p.border);
    visuals.window_corner_radius = CornerRadius::same(6);
    visuals.menu_corner_radius = CornerRadius::same(6);
    visuals.popup_shadow = egui::epaint::Shadow {
        offset: [0, 4],
        blur: 14,
        spread: 0,
        color: Color32::from_black_alpha(if p.dark { 120 } else { 36 }),
    };

    visuals.selection.bg_fill = p.accent_soft;
    visuals.selection.stroke = Stroke::new(1.0, p.accent);

    let r_sm = CornerRadius::same(5);
    visuals.widgets.noninteractive.bg_fill = p.panel;
    visuals.widgets.noninteractive.weak_bg_fill = p.panel;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, p.border);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, p.ink_2);
    visuals.widgets.noninteractive.corner_radius = r_sm;

    visuals.widgets.inactive.bg_fill = p.surface;
    visuals.widgets.inactive.weak_bg_fill = p.surface;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, p.border);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, p.ink);
    visuals.widgets.inactive.corner_radius = r_sm;

    visuals.widgets.hovered.bg_fill = p.surface_hover;
    visuals.widgets.hovered.weak_bg_fill = p.surface_hover;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, p.border_strong);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, p.ink);
    visuals.widgets.hovered.corner_radius = r_sm;
    visuals.widgets.hovered.expansion = 0.0;

    visuals.widgets.active.bg_fill = p.surface_active;
    visuals.widgets.active.weak_bg_fill = p.surface_active;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, p.accent);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, p.ink);
    visuals.widgets.active.corner_radius = r_sm;
    visuals.widgets.active.expansion = 0.0;

    visuals.widgets.open.bg_fill = p.surface_active;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0, p.accent);
    visuals.widgets.open.corner_radius = r_sm;

    let mut style = (*ctx.style()).clone();
    style.visuals = visuals;
    style.spacing.item_spacing = Vec2::new(8.0, 6.0);
    style.spacing.button_padding = Vec2::new(10.0, 5.0);
    style.spacing.window_margin = Margin::same(10);
    style.spacing.interact_size.y = 26.0;
    style.spacing.slider_width = 140.0;
    style.spacing.scroll = egui::style::ScrollStyle::thin();
    style.interaction.resize_grab_radius_side = 5.0;
    style.interaction.resize_grab_radius_corner = 8.0;

    style.text_styles.insert(egui::TextStyle::Heading, FontId::proportional(15.0));
    style.text_styles.insert(egui::TextStyle::Body, FontId::proportional(13.0));
    style.text_styles.insert(egui::TextStyle::Button, FontId::proportional(12.5));
    style.text_styles.insert(egui::TextStyle::Small, FontId::proportional(11.0));
    style.text_styles.insert(egui::TextStyle::Monospace, FontId::monospace(12.0));

    ctx.set_style(style);
    p
}

/// Attempt to load crisp native OS sans & mono fonts (macOS SF / HelveticaNeue, Windows Segoe UI / Consolas),
/// falling back cleanly to egui's bundled fonts.
pub fn install_native_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();

    let sans_candidates: &[&str] = if cfg!(target_os = "macos") {
        &[
            "/Library/Fonts/Inter-Regular.ttf",
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
        ]
    } else if cfg!(target_os = "windows") {
        &[
            "C:\\Windows\\Fonts\\segoeui.ttf",
            "C:\\Windows\\Fonts\\arial.ttf",
        ]
    } else {
        &[
            "/usr/share/fonts/truetype/inter/Inter-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    };

    let mono_candidates: &[&str] = if cfg!(target_os = "macos") {
        &[
            "/Library/Fonts/JetBrainsMono-Regular.ttf",
            "/System/Library/Fonts/SFNSMono.ttf",
            "/System/Library/Fonts/Monaco.ttf",
        ]
    } else if cfg!(target_os = "windows") {
        &[
            "C:\\Windows\\Fonts\\CascadiaMono.ttf",
            "C:\\Windows\\Fonts\\consola.ttf",
        ]
    } else {
        &[
            "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ]
    };

    for path in sans_candidates {
        if let Ok(bytes) = std::fs::read(path) {
            fonts
                .font_data
                .insert("native_sans".to_owned(), egui::FontData::from_owned(bytes).into());
            fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default()
                .insert(0, "native_sans".to_owned());
            break;
        }
    }

    for path in mono_candidates {
        if let Ok(bytes) = std::fs::read(path) {
            fonts
                .font_data
                .insert("native_mono".to_owned(), egui::FontData::from_owned(bytes).into());
            fonts
                .families
                .entry(egui::FontFamily::Monospace)
                .or_default()
                .insert(0, "native_mono".to_owned());
            break;
        }
    }

    ctx.set_fonts(fonts);
}

// --- Clean Reusable UI Micro-Widgets ----------------------------------------

pub fn primary_button(ui: &mut Ui, p: &Palette, label: &str, enabled: bool) -> egui::Response {
    let btn = egui::Button::new(
        egui::RichText::new(label)
            .color(if enabled { p.accent_ink } else { p.ink_muted })
            .size(12.5)
            .strong(),
    )
    .fill(if enabled { p.accent } else { p.surface })
    .stroke(Stroke::new(
        1.0,
        if enabled { p.accent } else { p.border },
    ))
    .corner_radius(CornerRadius::same(5))
    .min_size(Vec2::new(0.0, 28.0));
    ui.add_enabled(enabled, btn)
}

pub fn danger_button(ui: &mut Ui, p: &Palette, label: &str) -> egui::Response {
    let btn = egui::Button::new(
        egui::RichText::new(label)
            .color(p.danger)
            .size(12.5)
            .strong(),
    )
    .fill(p.danger_soft)
    .stroke(Stroke::new(1.0, p.danger.gamma_multiply(0.65)))
    .corner_radius(CornerRadius::same(5))
    .min_size(Vec2::new(0.0, 28.0));
    ui.add(btn)
}

pub fn seg_button(ui: &mut Ui, p: &Palette, label: &str, selected: bool) -> egui::Response {
    let btn = egui::Button::new(
        egui::RichText::new(label)
            .color(if selected { p.ink } else { p.ink_muted })
            .size(12.0),
    )
    .fill(if selected { p.surface_active } else { Color32::TRANSPARENT })
    .stroke(Stroke::new(
        1.0,
        if selected { p.border_strong } else { Color32::TRANSPARENT },
    ))
    .corner_radius(CornerRadius::same(4))
    .min_size(Vec2::new(0.0, 24.0));
    ui.add(btn)
}

pub fn status_pill(ui: &mut Ui, text: &str, fg: Color32, bg: Color32) {
    egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0, fg.gamma_multiply(0.45)))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(8, 2))
        .show(ui, |ui| {
            ui.label(
                egui::RichText::new(text)
                    .font(FontId::monospace(11.0))
                    .color(fg),
            );
        });
}

pub fn section_heading(ui: &mut Ui, p: &Palette, title: &str) {
    ui.add_space(8.0);
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(title)
                .size(11.5)
                .strong()
                .color(p.ink_2),
        );
        let avail = ui.available_rect_before_wrap();
        if avail.width() > 12.0 {
            let y = avail.center().y;
            ui.painter().line_segment(
                [egui::pos2(avail.left() + 4.0, y), egui::pos2(avail.right(), y)],
                Stroke::new(1.0, p.border),
            );
        }
    });
    ui.add_space(3.0);
}

pub fn kv_row(ui: &mut Ui, p: &Palette, key: &str, val: &str, tone: Option<Color32>) {
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(key).size(12.0).color(p.ink_muted));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                egui::RichText::new(val)
                    .font(FontId::monospace(12.0))
                    .color(tone.unwrap_or(p.ink)),
            );
        });
    });
    let r = ui.available_rect_before_wrap();
    ui.painter().line_segment(
        [egui::pos2(r.left(), r.top()), egui::pos2(r.right(), r.top())],
        Stroke::new(1.0, p.border.gamma_multiply(0.55)),
    );
}

pub fn value_bar(
    ui: &mut Ui,
    p: &Palette,
    label: &str,
    value: f64,
    min: f64,
    max: f64,
    digits: usize,
    fill_color: Color32,
) {
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 2.0;
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(label).size(11.5).color(p.ink_muted));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    egui::RichText::new(format!("{value:.digits$}"))
                        .font(FontId::monospace(11.5))
                        .color(p.ink),
                );
            });
        });
        let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 6.0), Sense::hover());
        let painter = ui.painter();
        painter.rect_filled(rect, CornerRadius::same(3), p.sunken);
        painter.rect_stroke(
            rect,
            CornerRadius::same(3),
            Stroke::new(1.0, p.border),
            egui::StrokeKind::Inside,
        );
        let span = (max - min).max(1e-6);
        let frac = ((value - min) / span).clamp(0.0, 1.0) as f32;
        if min < 0.0 && max > 0.0 {
            let zero = ((0.0 - min) / span).clamp(0.0, 1.0) as f32;
            let x0 = rect.left() + rect.width() * frac.min(zero);
            let x1 = rect.left() + rect.width() * frac.max(zero);
            let bar = Rect::from_min_max(egui::pos2(x0, rect.top() + 1.0), egui::pos2(x1.max(x0 + 2.0), rect.bottom() - 1.0));
            painter.rect_filled(bar, CornerRadius::same(2), fill_color);
            let zx = rect.left() + rect.width() * zero;
            painter.line_segment(
                [egui::pos2(zx, rect.top()), egui::pos2(zx, rect.bottom())],
                Stroke::new(1.0, p.ink_muted),
            );
        } else {
            let x1 = rect.left() + (rect.width() * frac).max(if frac > 0.0 { 2.0 } else { 0.0 });
            let bar = Rect::from_min_max(egui::pos2(rect.left() + 1.0, rect.top() + 1.0), egui::pos2(x1, rect.bottom() - 1.0));
            painter.rect_filled(bar, CornerRadius::same(2), fill_color);
        }
    });
}

pub fn stat_box(ui: &mut Ui, p: &Palette, label: &str, value: &str, sub: &str) {
    egui::Frame::new()
        .fill(p.sunken)
        .stroke(Stroke::new(1.0, p.border))
        .corner_radius(CornerRadius::same(5))
        .inner_margin(Margin::symmetric(10, 7))
        .show(ui, |ui| {
            ui.set_min_width(110.0);
            ui.label(egui::RichText::new(label).size(11.0).color(p.ink_muted));
            ui.label(
                egui::RichText::new(value)
                    .font(FontId::monospace(15.0))
                    .strong()
                    .color(p.ink),
            );
            if !sub.is_empty() {
                ui.label(egui::RichText::new(sub).size(10.5).color(p.ink_muted));
            }
        });
}

/// Interactive draggable vertical splitter centered on `x` spanning `[y_top, y_bot]`.
/// Returns `Some(delta_x)` while being dragged, or resets via `double_clicked` return flag.
pub fn vertical_splitter(
    ui: &mut Ui,
    p: &Palette,
    id: impl std::hash::Hash,
    x: f32,
    y_top: f32,
    y_bot: f32,
) -> (Option<f32>, bool) {
    let hit = Rect::from_min_max(
        egui::pos2(x - 4.5, y_top),
        egui::pos2(x + 4.5, y_bot),
    );
    let resp = ui.interact(hit, ui.id().with(id), Sense::click_and_drag());
    let active = resp.hovered() || resp.dragged();
    if active {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }

    let painter = ui.painter();
    if active {
        painter.line_segment(
            [egui::pos2(x, y_top), egui::pos2(x, y_bot)],
            Stroke::new(2.5, p.accent),
        );
        let cy = (y_top + y_bot) * 0.5;
        let pill = Rect::from_center_size(egui::pos2(x, cy), Vec2::new(3.0, 28.0));
        painter.rect_filled(pill, CornerRadius::same(2), p.accent);
    } else {
        painter.line_segment(
            [egui::pos2(x, y_top), egui::pos2(x, y_bot)],
            Stroke::new(1.0, p.border),
        );
    }

    let delta = if resp.dragged() { Some(resp.drag_delta().x) } else { None };
    (delta, resp.double_clicked())
}

/// Interactive draggable horizontal splitter spanning `[x_left, x_right]` centered on `y`.
/// Allocates a slim 7px strip in flow layout when `allocate` is true, or overlays at `y`.
pub fn horizontal_splitter_bar(
    ui: &mut Ui,
    p: &Palette,
    id: impl std::hash::Hash,
) -> (Option<f32>, bool) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 7.0), Sense::hover());
    let resp = ui.interact(rect, ui.id().with(id), Sense::click_and_drag());
    let active = resp.hovered() || resp.dragged();
    if active {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
    }
    let y = rect.center().y;
    let painter = ui.painter();
    if active {
        painter.line_segment(
            [egui::pos2(rect.left(), y), egui::pos2(rect.right(), y)],
            Stroke::new(2.5, p.accent),
        );
        let pill = Rect::from_center_size(egui::pos2(rect.center().x, y), Vec2::new(32.0, 3.0));
        painter.rect_filled(pill, CornerRadius::same(2), p.accent);
    } else {
        painter.line_segment(
            [egui::pos2(rect.left(), y), egui::pos2(rect.right(), y)],
            Stroke::new(1.0, p.border),
        );
    }
    let delta = if resp.dragged() { Some(resp.drag_delta().y) } else { None };
    (delta, resp.double_clicked())
}
