use crate::models::TelemetryFrame;
use crate::theme::Palette;
use eframe::egui::{self, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, Vec2};

pub struct PfdWidget {
    pub alt_agl: bool,
    pub speed_knots: bool,
}

impl Default for PfdWidget {
    fn default() -> Self {
        Self {
            alt_agl: false,
            speed_knots: false,
        }
    }
}

impl PfdWidget {
    pub fn show(&mut self, ui: &mut egui::Ui, p: &Palette, frame: Option<&TelemetryFrame>) {
        let rect = ui.available_rect_before_wrap();
        if rect.width() < 120.0 || rect.height() < 90.0 {
            return;
        }
        let _ = ui.allocate_rect(rect, Sense::hover());

        let bg = Color32::from_rgb(11, 15, 22);
        let grid = Color32::from_rgba_unmultiplied(120, 148, 190, 56);
        let ink = Color32::from_rgb(226, 234, 246);
        let dim = Color32::from_rgb(122, 138, 162);

        let painter = ui.painter().with_clip_rect(rect);
        painter.rect_filled(rect, 0.0, bg);

        let tape_w = (rect.width() * 0.25).clamp(58.0, 78.0);
        let left_r = Rect::from_min_max(rect.left_top(), Pos2::new(rect.left() + tape_w, rect.bottom()));
        let right_r = Rect::from_min_max(Pos2::new(rect.right() - tape_w, rect.top()), rect.right_bottom());
        let center_r = Rect::from_min_max(Pos2::new(left_r.right(), rect.top()), Pos2::new(right_r.left(), rect.bottom()));

        let Some(f) = frame else {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "PFD STANDBY",
                FontId::monospace(11.5),
                dim,
            );
            return;
        };

        // --- Center Artificial Horizon ---
        let cp = ui.painter().with_clip_rect(center_r);
        let cx = center_r.center().x;
        let cy = center_r.center().y;
        let px_per_deg = 3.4_f32;
        let pitch = f.att.pitch as f32;
        let roll = (f.att.roll as f32).to_radians();
        let fpa = f.att.fpa as f32;
        let (sr, cr) = (-roll).sin_cos();
        let rot = |x: f32, y: f32| Pos2::new(cx + x * cr - y * sr, cy + x * sr + y * cr);

        let hy = pitch * px_per_deg;
        let span = center_r.width().hypot(center_r.height()) + hy.abs() + 40.0;

        // Sky polygon above horizon & earth polygon below horizon
        let sky_pts = vec![rot(-span, hy - span * 2.0), rot(span, hy - span * 2.0), rot(span, hy), rot(-span, hy)];
        let gnd_pts = vec![rot(-span, hy), rot(span, hy), rot(span, hy + span * 2.0), rot(-span, hy + span * 2.0)];
        cp.add(egui::Shape::convex_polygon(sky_pts, Color32::from_rgb(26, 48, 82), Stroke::NONE));
        cp.add(egui::Shape::convex_polygon(gnd_pts, Color32::from_rgb(44, 38, 30), Stroke::NONE));
        cp.line_segment([rot(-span, hy), rot(span, hy)], Stroke::new(1.5, ink));

        // Pitch ladder
        for deg in (-80_i32..=80_i32).step_by(10) {
            if deg == 0 {
                continue;
            }
            let y = hy - deg as f32 * px_per_deg;
            if y < -center_r.height() * 0.6 || y > center_r.height() * 0.6 {
                continue;
            }
            let hw = if deg % 20 == 0 { 18.0 } else { 10.0 };
            cp.line_segment([rot(-hw, y), rot(hw, y)], Stroke::new(1.0, dim));
            if deg % 20 == 0 {
                cp.text(rot(-hw - 10.0, y), egui::Align2::CENTER_CENTER, format!("{}", deg.abs()), FontId::monospace(8.5), dim);
                cp.text(rot(hw + 10.0, y), egui::Align2::CENTER_CENTER, format!("{}", deg.abs()), FontId::monospace(8.5), dim);
            }
        }

        // Fixed aircraft boresight reference
        let ref_st = Stroke::new(2.0, p.warn);
        cp.line_segment([Pos2::new(cx - 22.0, cy), Pos2::new(cx - 7.0, cy)], ref_st);
        cp.line_segment([Pos2::new(cx + 7.0, cy), Pos2::new(cx + 22.0, cy)], ref_st);
        cp.line_segment([Pos2::new(cx, cy - 3.0), Pos2::new(cx, cy + 3.0)], ref_st);

        // Flight-path vector (FPV) symbol
        let fy = (cy - fpa * px_per_deg).clamp(center_r.top() + 18.0, center_r.bottom() - 18.0);
        let fpv_st = Stroke::new(1.4, p.ok);
        cp.circle_stroke(Pos2::new(cx, fy), 4.0, fpv_st);
        cp.line_segment([Pos2::new(cx - 9.0, fy), Pos2::new(cx - 4.0, fy)], fpv_st);
        cp.line_segment([Pos2::new(cx + 4.0, fy), Pos2::new(cx + 9.0, fy)], fpv_st);
        cp.line_segment([Pos2::new(cx, fy - 4.0), Pos2::new(cx, fy - 8.5)], fpv_st);

        // Heading box at top & FPA / VSI at bottom
        let hdg_box = Rect::from_center_size(Pos2::new(cx, center_r.top() + 13.0), Vec2::new(72.0, 18.0));
        cp.rect_filled(hdg_box, CornerRadius::same(3), Color32::from_rgba_unmultiplied(11, 15, 22, 220));
        cp.rect_stroke(hdg_box, CornerRadius::same(3), Stroke::new(1.0, grid), egui::StrokeKind::Inside);
        cp.text(hdg_box.center(), egui::Align2::CENTER_CENTER, format!("HDG {:03.0}°", f.att.yaw.rem_euclid(360.0)), FontId::monospace(10.5), ink);

        let fpa_txt = format!("FPA {:+.1}°  VS {:+.0}", f.att.fpa, f.vel.up);
        let fpa_box = Rect::from_center_size(
            Pos2::new(cx, center_r.bottom() - 13.0),
            Vec2::new((center_r.width() - 8.0).clamp(84.0, 128.0), 17.0),
        );
        cp.rect_filled(fpa_box, CornerRadius::same(3), Color32::from_rgba_unmultiplied(11, 15, 22, 224));
        cp.rect_stroke(fpa_box, CornerRadius::same(3), Stroke::new(1.0, grid), egui::StrokeKind::Inside);
        cp.text(fpa_box.center(), egui::Align2::CENTER_CENTER, fpa_txt, FontId::monospace(9.5), ink);

        // --- Left Speed Tape ---
        let spd_val = if self.speed_knots {
            f.vel.ground_speed * 1.94384
        } else {
            f.vel.ground_speed
        };
        draw_tape(
            ui.painter().with_clip_rect(left_r),
            left_r,
            spd_val,
            40.0,
            true,
            if self.speed_knots { "KT" } else { "M/S" },
            p.accent,
            ink,
            dim,
        );

        // --- Right Altitude Tape ---
        let alt_val = if self.alt_agl {
            f.truth.agl.unwrap_or(0.0)
        } else {
            f.truth.alt
        };
        draw_tape(
            ui.painter().with_clip_rect(right_r),
            right_r,
            alt_val,
            if self.alt_agl { 50.0 } else { 200.0 },
            false,
            if self.alt_agl { "AGL" } else { "MSL" },
            p.accent,
            ink,
            dim,
        );

        // Crisp vertical dividers
        painter.line_segment([center_r.left_top(), center_r.left_bottom()], Stroke::new(1.0, grid));
        painter.line_segment([center_r.right_top(), center_r.right_bottom()], Stroke::new(1.0, grid));

        // Interactive mode toggles at bottom corners of tapes
        let spd_btn_r = Rect::from_min_size(Pos2::new(left_r.left() + 6.0, left_r.bottom() - 22.0), Vec2::new(left_r.width() - 12.0, 17.0));
        if ui.interact(spd_btn_r, ui.id().with("pfd_spd_mode"), Sense::click()).clicked() {
            self.speed_knots = !self.speed_knots;
        }
        let alt_btn_r = Rect::from_min_size(Pos2::new(right_r.left() + 6.0, right_r.bottom() - 22.0), Vec2::new(right_r.width() - 12.0, 17.0));
        if ui.interact(alt_btn_r, ui.id().with("pfd_alt_mode"), Sense::click()).clicked() {
            self.alt_agl = !self.alt_agl;
        }
        for (r, txt) in [(spd_btn_r, if self.speed_knots { "kt" } else { "m/s" }), (alt_btn_r, if self.alt_agl { "AGL" } else { "MSL" })] {
            painter.rect_filled(r, CornerRadius::same(3), Color32::from_rgb(22, 28, 38));
            painter.rect_stroke(r, CornerRadius::same(3), Stroke::new(1.0, grid), egui::StrokeKind::Inside);
            painter.text(r.center(), egui::Align2::CENTER_CENTER, txt, FontId::monospace(9.5), ink);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_tape(
    painter: egui::Painter,
    rect: Rect,
    value: f64,
    spacing: f64,
    is_left: bool,
    header: &str,
    accent: Color32,
    ink: Color32,
    dim: Color32,
) {
    let cy = rect.center().y;
    let px_per_unit = 30.0 / spacing;
    let half_range = (rect.height() as f64 * 0.5) / px_per_unit;
    let first = ((value - half_range) / spacing).ceil() * spacing;
    let tick_st = Stroke::new(1.0, Color32::from_rgba_unmultiplied(140, 164, 200, 75));

    let mut v = first;
    while v <= value + half_range {
        let y = cy + ((value - v) * px_per_unit) as f32;
        if y > rect.top() + 18.0 && y < rect.bottom() - 24.0 {
            if is_left {
                painter.line_segment([Pos2::new(rect.right() - 7.0, y), Pos2::new(rect.right(), y)], tick_st);
                painter.text(Pos2::new(rect.right() - 10.0, y), egui::Align2::RIGHT_CENTER, format!("{v:.0}"), FontId::monospace(9.5), dim);
            } else {
                painter.line_segment([Pos2::new(rect.left(), y), Pos2::new(rect.left() + 7.0, y)], tick_st);
                painter.text(Pos2::new(rect.left() + 10.0, y), egui::Align2::LEFT_CENTER, format!("{v:.0}"), FontId::monospace(9.5), dim);
            }
        }
        v += spacing;
    }

    // Header label
    painter.rect_filled(Rect::from_min_max(rect.left_top(), Pos2::new(rect.right(), rect.top() + 17.0)), 0.0, Color32::from_rgb(14, 19, 27));
    painter.text(Pos2::new(rect.center().x, rect.top() + 9.0), egui::Align2::CENTER_CENTER, header, FontId::monospace(9.5), dim);

    // Current value readout bug
    let bug = Rect::from_center_size(Pos2::new(rect.center().x, cy), Vec2::new(rect.width() - 4.0, 22.0));
    painter.rect_filled(bug, CornerRadius::same(3), Color32::from_rgb(17, 24, 36));
    painter.rect_stroke(bug, CornerRadius::same(3), Stroke::new(1.2, accent), egui::StrokeKind::Inside);
    painter.text(bug.center(), egui::Align2::CENTER_CENTER, format!("{value:.0}"), FontId::monospace(12.0), ink);
}
