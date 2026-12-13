use crate::models::TelemetryFrame;
use crate::theme::Palette;
use eframe::egui::{self, Color32, FontId};
use egui_plot::{HLine, Legend, Line, Plot, PlotPoints, VLine};

/// Interactive Planning Route Elevation Profile (ground elevation + cruise AGL band).
/// Returns the hovered `[lat, lon, ground_elev]` along the trajectory so the 2D Map & 3D Preview sync live!
pub fn show_route_elevation_profile(
    ui: &mut egui::Ui,
    p: &Palette,
    profile_pts: &[[f64; 3]], // [dist_km, ground_m, route_m]
    traj: &[[f64; 3]],
    cruise_agl_min: f64,
    cruise_agl_max: f64,
    pullup_dist_km: Option<f64>,
) -> Option<[f64; 3]> {
    if profile_pts.len() < 2 {
        ui.centered_and_justified(|ui| {
            ui.label(
                egui::RichText::new("Compute a route to inspect the terrain elevation profile and cruise clearance band.")
                    .size(12.0)
                    .color(p.ink_muted),
            );
        });
        return None;
    }

    let ground_line: PlotPoints = profile_pts.iter().map(|pt| [pt[0], pt[1]]).collect();
    let agl_min_line: PlotPoints = profile_pts.iter().map(|pt| [pt[0], pt[1] + cruise_agl_min]).collect();
    let agl_max_line: PlotPoints = profile_pts.iter().map(|pt| [pt[0], pt[1] + cruise_agl_max]).collect();
    let min_z = profile_pts.iter().map(|pt| pt[1]).fold(f64::INFINITY, f64::min).min(0.0);

    let mut hovered_km: Option<f64> = None;

    Plot::new("route_elev_profile")
        .allow_drag(false)
        .allow_zoom(false)
        .allow_scroll(false)
        .x_axis_label("Distance (km)")
        .y_axis_label("Elev (m)")
        .legend(Legend::default())
        .show(ui, |plot_ui| {
            plot_ui.line(
                Line::new(ground_line)
                    .name("Terrain MSL")
                    .color(p.ink_2)
                    .fill(min_z as f32)
                    .width(1.6),
            );
            plot_ui.line(
                Line::new(agl_min_line)
                    .name(format!("+{cruise_agl_min:.0} m AGL"))
                    .color(p.cruise)
                    .width(1.3),
            );
            plot_ui.line(
                Line::new(agl_max_line)
                    .name(format!("+{cruise_agl_max:.0} m AGL"))
                    .color(p.planned)
                    .style(egui_plot::LineStyle::Dashed { length: 5.0 })
                    .width(1.2),
            );
            if let Some(pu_km) = pullup_dist_km {
                plot_ui.vline(
                    VLine::new(pu_km)
                        .name("Terminal Pull-up")
                        .color(p.terminal)
                        .style(egui_plot::LineStyle::Dashed { length: 4.0 })
                        .width(1.3),
                );
            }
            if let Some(coord) = plot_ui.pointer_coordinate() {
                if plot_ui.response().hovered() {
                    hovered_km = Some(coord.x);
                    plot_ui.vline(VLine::new(coord.x).color(p.warn).width(1.2));
                }
            }
        });

    let km = hovered_km?;
    let total_km = profile_pts.last()?.first().copied()?.max(1e-6);
    let frac = (km / total_km).clamp(0.0, 1.0);
    let idx = ((frac * (traj.len().saturating_sub(1)) as f64).round() as usize).min(traj.len().saturating_sub(1));
    traj.get(idx).copied()
}

/// 2x2 high-FPS live telemetry deviation charts for Mission Control.
pub fn show_live_deviation_charts(ui: &mut egui::Ui, p: &Palette, frames: &[TelemetryFrame]) {
    let tail = if frames.len() > 600 {
        &frames[frames.len() - 600..]
    } else {
        frames
    };
    let last = tail.last();
    let avail = ui.available_size();
    let cell_w = ((avail.x - 10.0) * 0.5).max(110.0);
    let cell_h = ((avail.y - 10.0) * 0.5).max(62.0);

    egui::Grid::new("mc_dev_charts")
        .num_columns(2)
        .spacing([10.0, 8.0])
        .show(ui, |ui| {
            mini_chart(
                ui,
                p,
                "mc_pos_err",
                "Position error",
                last.map(|f| format!("{:.1} m", f.err.pos_m)),
                tail.iter().map(|f| [f.t, f.err.pos_m]).collect(),
                p.cruise,
                Some(50.0),
                cell_w,
                cell_h,
            );
            mini_chart(
                ui,
                p,
                "mc_alt_err",
                "Altitude error",
                last.map(|f| format!("{:+.1} m", f.err.alt_m)),
                tail.iter().map(|f| [f.t, f.err.alt_m]).collect(),
                p.accent,
                None,
                cell_w,
                cell_h,
            );
            ui.end_row();
            mini_chart(
                ui,
                p,
                "mc_agl",
                "Height AGL",
                last.and_then(|f| f.truth.agl).map(|a| format!("{a:.0} m")),
                tail.iter().map(|f| [f.t, f.truth.agl.unwrap_or(0.0)]).collect(),
                p.ok,
                None,
                cell_w,
                cell_h,
            );
            mini_chart(
                ui,
                p,
                "mc_spd",
                "Ground speed",
                last.map(|f| format!("{:.0} m/s", f.vel.ground_speed)),
                tail.iter().map(|f| [f.t, f.vel.ground_speed]).collect(),
                p.warn,
                None,
                cell_w,
                cell_h,
            );
            ui.end_row();
        });
}

#[allow(clippy::too_many_arguments)]
fn mini_chart(
    ui: &mut egui::Ui,
    p: &Palette,
    id: &str,
    title: &str,
    value_str: Option<String>,
    pts: Vec<[f64; 2]>,
    color: Color32,
    threshold: Option<f64>,
    width: f32,
    height: f32,
) {
    ui.allocate_ui(egui::vec2(width, height), |ui| {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(title).size(11.0).color(p.ink_muted));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    egui::RichText::new(value_str.unwrap_or_else(|| "—".into()))
                        .font(FontId::monospace(11.5))
                        .strong()
                        .color(p.ink),
                );
            });
        });
        let plot_h = (height - 20.0).max(38.0);
        Plot::new(id)
            .height(plot_h)
            .width(width)
            .show_axes([false, true])
            .show_grid([false, true])
            .allow_drag(false)
            .allow_zoom(false)
            .allow_scroll(false)
            .show(ui, |plot_ui| {
                if let Some(th) = threshold {
                    plot_ui.hline(
                        HLine::new(th)
                            .color(p.warn.gamma_multiply(0.7))
                            .style(egui_plot::LineStyle::Dashed { length: 4.0 }),
                    );
                }
                if pts.len() > 1 {
                    plot_ui.line(Line::new(PlotPoints::from(pts)).color(color).width(1.6));
                }
            });
    });
}

/// Synchronized Full-Flight Debrief Charts for Final Report (with optional 2nd comparison flight!).
/// Clicking anywhere on a chart returns `Some(time_s)` to seek the replay scrubber!
pub fn show_debrief_charts(
    ui: &mut egui::Ui,
    p: &Palette,
    frames: &[TelemetryFrame],
    compare: Option<&[TelemetryFrame]>,
    playhead_t: f64,
) -> Option<f64> {
    if frames.len() < 2 {
        return None;
    }
    let stride = (frames.len() / 800).max(1);
    let sample = |f_slice: &[TelemetryFrame], extract: fn(&TelemetryFrame) -> f64| -> PlotPoints {
        f_slice
            .iter()
            .enumerate()
            .filter(|(i, _)| i % stride == 0 || *i == f_slice.len() - 1)
            .map(|(_, f)| [f.t, extract(f)])
            .collect()
    };

    let mut seek_t: Option<f64> = None;
    let w = ((ui.available_width() - 12.0) * 0.5).max(220.0);

    egui::Grid::new("rp_debrief_charts")
        .num_columns(2)
        .spacing([12.0, 12.0])
        .show(ui, |ui| {
            // 1. Altitude MSL vs Terrain Ground
            ui.vertical(|ui| {
                ui.label(egui::RichText::new("Altitude Profile (MSL vs Terrain)").size(11.5).strong().color(p.ink_2));
                let r = Plot::new("rp_alt_plot")
                    .width(w)
                    .height(155.0)
                    .legend(Legend::default())
                    .allow_scroll(false)
                    .show(ui, |plot_ui| {
                        plot_ui.line(
                            Line::new(sample(frames, |f| f.truth.ground_alt.unwrap_or(0.0)))
                                .name("Ground")
                                .color(p.ink_muted)
                                .fill(0.0)
                                .width(1.2),
                        );
                        plot_ui.line(
                            Line::new(sample(frames, |f| f.truth.alt))
                                .name("Altitude MSL")
                                .color(p.cruise)
                                .width(1.8),
                        );
                        if let Some(cmp) = compare {
                            plot_ui.line(
                                Line::new(sample(cmp, |f| f.truth.alt))
                                    .name("Compare MSL")
                                    .color(p.compare)
                                    .width(1.4),
                            );
                        }
                        plot_ui.vline(VLine::new(playhead_t).color(p.accent).width(1.5));
                        if plot_ui.response().clicked() {
                            if let Some(c) = plot_ui.pointer_coordinate() {
                                seek_t = Some(c.x.max(0.0));
                            }
                        }
                    });
                let _ = r;
            });

            // 2. Navigation Position Error
            ui.vertical(|ui| {
                ui.label(egui::RichText::new("Navigation Error (Estimate vs Truth)").size(11.5).strong().color(p.ink_2));
                Plot::new("rp_err_plot")
                    .width(w)
                    .height(155.0)
                    .legend(Legend::default())
                    .allow_scroll(false)
                    .show(ui, |plot_ui| {
                        plot_ui.hline(
                            HLine::new(50.0)
                                .color(p.warn.gamma_multiply(0.65))
                                .style(egui_plot::LineStyle::Dashed { length: 4.0 }),
                        );
                        plot_ui.line(
                            Line::new(sample(frames, |f| f.err.pos_m))
                                .name("Pos error (m)")
                                .color(p.ekf)
                                .width(1.7),
                        );
                        if let Some(cmp) = compare {
                            plot_ui.line(
                                Line::new(sample(cmp, |f| f.err.pos_m))
                                    .name("Compare err (m)")
                                    .color(p.compare)
                                    .width(1.4),
                            );
                        }
                        plot_ui.vline(VLine::new(playhead_t).color(p.accent).width(1.5));
                        if plot_ui.response().clicked() {
                            if let Some(c) = plot_ui.pointer_coordinate() {
                                seek_t = Some(c.x.max(0.0));
                            }
                        }
                    });
            });
            ui.end_row();

            // 3. Height AGL
            ui.vertical(|ui| {
                ui.label(egui::RichText::new("Terrain Clearance (Height AGL)").size(11.5).strong().color(p.ink_2));
                Plot::new("rp_agl_plot")
                    .width(w)
                    .height(145.0)
                    .legend(Legend::default())
                    .allow_scroll(false)
                    .show(ui, |plot_ui| {
                        plot_ui.line(
                            Line::new(sample(frames, |f| f.truth.agl.unwrap_or(0.0)))
                                .name("AGL (m)")
                                .color(p.ok)
                                .width(1.7),
                        );
                        if let Some(cmp) = compare {
                            plot_ui.line(
                                Line::new(sample(cmp, |f| f.truth.agl.unwrap_or(0.0)))
                                    .name("Compare AGL")
                                    .color(p.compare)
                                    .width(1.4),
                            );
                        }
                        plot_ui.vline(VLine::new(playhead_t).color(p.accent).width(1.5));
                        if plot_ui.response().clicked() {
                            if let Some(c) = plot_ui.pointer_coordinate() {
                                seek_t = Some(c.x.max(0.0));
                            }
                        }
                    });
            });

            // 4. Speed & Flight-Path Angle
            ui.vertical(|ui| {
                ui.label(egui::RichText::new("Ground Speed (m/s)").size(11.5).strong().color(p.ink_2));
                Plot::new("rp_spd_plot")
                    .width(w)
                    .height(145.0)
                    .legend(Legend::default())
                    .allow_scroll(false)
                    .show(ui, |plot_ui| {
                        plot_ui.line(
                            Line::new(sample(frames, |f| f.vel.ground_speed))
                                .name("Speed (m/s)")
                                .color(p.planned)
                                .width(1.7),
                        );
                        if let Some(cmp) = compare {
                            plot_ui.line(
                                Line::new(sample(cmp, |f| f.vel.ground_speed))
                                    .name("Compare spd")
                                    .color(p.compare)
                                    .width(1.4),
                            );
                        }
                        plot_ui.vline(VLine::new(playhead_t).color(p.accent).width(1.5));
                        if plot_ui.response().clicked() {
                            if let Some(c) = plot_ui.pointer_coordinate() {
                                seek_t = Some(c.x.max(0.0));
                            }
                        }
                    });
            });
            ui.end_row();
        });

    seek_t
}
