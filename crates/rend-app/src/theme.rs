//! Rend design system for the desktop app: tokens shared with the web
//! console, embedded Inter / JetBrains Mono (OFL), and small components.

use eframe::egui::{
    self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Margin, RichText,
    Stroke, TextStyle, Vec2,
};
use std::sync::Arc;

#[derive(Clone, Copy)]
pub struct Palette {
    pub bg: Color32,
    pub surface: Color32,
    pub raised: Color32,
    pub well: Color32,
    pub line: Color32,
    pub ink: Color32,
    pub ink2: Color32,
    pub muted: Color32,
    pub accent: Color32,
    pub accent2: Color32,
    pub warn: Color32,
    pub bad: Color32,
    pub on_primary: Color32,
    pub dark: bool,
}

pub const DARK: Palette = Palette {
    bg: Color32::from_rgb(10, 12, 15),
    surface: Color32::from_rgb(18, 22, 28),
    raised: Color32::from_rgb(23, 28, 35),
    well: Color32::from_rgb(14, 17, 22),
    line: Color32::from_rgb(42, 49, 60),
    ink: Color32::from_rgb(232, 237, 243),
    ink2: Color32::from_rgb(183, 192, 204),
    muted: Color32::from_rgb(125, 135, 149),
    accent: Color32::from_rgb(143, 227, 199),
    accent2: Color32::from_rgb(122, 167, 255),
    warn: Color32::from_rgb(242, 196, 109),
    bad: Color32::from_rgb(255, 125, 125),
    on_primary: Color32::from_rgb(10, 12, 15),
    dark: true,
};

pub const LIGHT: Palette = Palette {
    bg: Color32::from_rgb(245, 246, 248),
    surface: Color32::from_rgb(255, 255, 255),
    raised: Color32::from_rgb(250, 251, 252),
    well: Color32::from_rgb(238, 240, 243),
    line: Color32::from_rgb(222, 226, 231),
    ink: Color32::from_rgb(13, 17, 23),
    ink2: Color32::from_rgb(57, 67, 80),
    muted: Color32::from_rgb(106, 116, 130),
    accent: Color32::from_rgb(15, 157, 119),
    accent2: Color32::from_rgb(47, 111, 228),
    warn: Color32::from_rgb(183, 121, 31),
    bad: Color32::from_rgb(214, 69, 69),
    on_primary: Color32::from_rgb(255, 255, 255),
    dark: false,
};

pub const HEADING: &str = "inter-semibold";

pub fn install_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    fonts.font_data.insert(
        "inter".into(),
        Arc::new(FontData::from_static(include_bytes!(
            "../assets/fonts/Inter-Regular.ttf"
        ))),
    );
    fonts.font_data.insert(
        HEADING.into(),
        Arc::new(FontData::from_static(include_bytes!(
            "../assets/fonts/Inter-SemiBold.ttf"
        ))),
    );
    fonts.font_data.insert(
        "jetbrains".into(),
        Arc::new(FontData::from_static(include_bytes!(
            "../assets/fonts/JetBrainsMono-Regular.ttf"
        ))),
    );
    // Inter/JetBrains first; egui's bundled fonts stay as glyph fallbacks.
    fonts
        .families
        .entry(FontFamily::Proportional)
        .or_default()
        .insert(0, "inter".into());
    fonts
        .families
        .entry(FontFamily::Monospace)
        .or_default()
        .insert(0, "jetbrains".into());
    let fallback = fonts.families[&FontFamily::Proportional].clone();
    let mut heading = vec![HEADING.to_string()];
    heading.extend(fallback.into_iter().filter(|f| f != "inter"));
    fonts
        .families
        .insert(FontFamily::Name(HEADING.into()), heading);
    ctx.set_fonts(fonts);
}

pub fn heading_font(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(HEADING.into()))
}

pub fn apply(ctx: &egui::Context, p: &Palette) {
    let mut visuals = if p.dark {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };
    visuals.panel_fill = p.bg;
    visuals.window_fill = p.surface;
    visuals.extreme_bg_color = p.well;
    visuals.faint_bg_color = p.raised;
    visuals.code_bg_color = p.well;
    visuals.hyperlink_color = p.accent2;
    visuals.warn_fg_color = p.warn;
    visuals.error_fg_color = p.bad;
    visuals.override_text_color = None;
    visuals.window_corner_radius = CornerRadius::same(16);
    visuals.window_stroke = Stroke::new(1.0, p.line);
    visuals.selection.bg_fill = p.accent2.gamma_multiply(0.35);
    visuals.selection.stroke = Stroke::new(1.0, p.accent2);
    visuals.slider_trailing_fill = true;
    let radius = CornerRadius::same(10);
    let w = &mut visuals.widgets;
    w.noninteractive.bg_fill = p.surface;
    w.noninteractive.weak_bg_fill = p.surface;
    w.noninteractive.bg_stroke = Stroke::new(1.0, p.line);
    w.noninteractive.fg_stroke = Stroke::new(1.0, p.ink2);
    w.noninteractive.corner_radius = radius;
    for (state, fill, stroke, fg) in [
        (
            &mut w.inactive,
            p.raised,
            p.muted.gamma_multiply(0.55),
            p.ink,
        ),
        (
            &mut w.hovered,
            p.raised,
            p.accent.gamma_multiply(0.6),
            p.ink,
        ),
        (&mut w.active, p.well, p.accent, p.ink),
        (&mut w.open, p.raised, p.line, p.ink),
    ] {
        state.bg_fill = fill;
        state.weak_bg_fill = fill;
        state.bg_stroke = Stroke::new(1.0, stroke);
        state.fg_stroke = Stroke::new(1.5, fg);
        state.corner_radius = radius;
        state.expansion = 0.0;
    }
    ctx.set_visuals(visuals);
    ctx.all_styles_mut(|style| {
        style.spacing.item_spacing = Vec2::new(10.0, 10.0);
        style.spacing.button_padding = Vec2::new(14.0, 8.0);
        style.spacing.interact_size.y = 34.0;
        style.spacing.slider_width = 200.0;
        style.text_styles = [
            (TextStyle::Heading, heading_font(26.0)),
            (TextStyle::Body, FontId::proportional(14.5)),
            (TextStyle::Button, FontId::proportional(14.0)),
            (TextStyle::Small, FontId::proportional(12.0)),
            (TextStyle::Monospace, FontId::monospace(12.5)),
        ]
        .into();
    });
}

/// A surface card with a hairline border.
pub fn card<R>(ui: &mut egui::Ui, p: &Palette, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    egui::Frame::new()
        .fill(p.surface)
        .stroke(Stroke::new(1.0, p.line))
        .corner_radius(CornerRadius::same(16))
        .inner_margin(Margin::symmetric(20, 18))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui)
        })
        .inner
}

/// A recessed well inside a card.
pub fn well<R>(ui: &mut egui::Ui, p: &Palette, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    egui::Frame::new()
        .fill(p.well)
        .stroke(Stroke::new(1.0, p.line))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::symmetric(14, 12))
        .show(ui, add)
        .inner
}

pub fn eyebrow(ui: &mut egui::Ui, p: &Palette, text: &str) {
    ui.label(
        RichText::new(text.to_uppercase())
            .size(11.5)
            .color(p.muted)
            .extra_letter_spacing(1.2),
    );
}

pub fn title(ui: &mut egui::Ui, p: &Palette, text: &str, subtitle: &str) {
    ui.label(RichText::new(text).font(heading_font(30.0)).color(p.ink));
    if !subtitle.is_empty() {
        ui.add_space(2.0);
        ui.label(RichText::new(subtitle).size(15.0).color(p.ink2));
    }
    ui.add_space(12.0);
}

pub fn primary(ui: &mut egui::Ui, p: &Palette, text: &str, enabled: bool) -> egui::Response {
    ui.add_enabled(
        enabled,
        egui::Button::new(RichText::new(text).color(p.on_primary).strong())
            .fill(p.ink)
            .stroke(Stroke::NONE)
            .corner_radius(CornerRadius::same(10))
            .min_size(Vec2::new(0.0, 36.0)),
    )
}

pub fn secondary(ui: &mut egui::Ui, text: &str, enabled: bool) -> egui::Response {
    ui.add_enabled(
        enabled,
        egui::Button::new(text).min_size(Vec2::new(0.0, 36.0)),
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    Good,
    Warn,
    Bad,
    Neutral,
}

pub fn chip(ui: &mut egui::Ui, p: &Palette, text: &str, tone: Tone) {
    let color = match tone {
        Tone::Good => p.accent,
        Tone::Warn => p.warn,
        Tone::Bad => p.bad,
        Tone::Neutral => p.muted,
    };
    egui::Frame::new()
        .fill(color.gamma_multiply(0.12))
        .stroke(Stroke::new(1.0, color.gamma_multiply(0.5)))
        .corner_radius(CornerRadius::same(99))
        .inner_margin(Margin::symmetric(10, 3))
        .show(ui, |ui| {
            ui.label(
                RichText::new(text)
                    .size(11.5)
                    .strong()
                    .color(color)
                    .extra_letter_spacing(0.6),
            );
        });
}

/// A big number with a caption, for stat tiles.
pub fn stat(ui: &mut egui::Ui, p: &Palette, value: &str, caption: &str) {
    well(ui, p, |ui| {
        ui.vertical(|ui| {
            ui.set_min_width(130.0);
            ui.label(RichText::new(value).font(heading_font(22.0)).color(p.ink));
            ui.label(RichText::new(caption).size(12.0).color(p.muted));
        });
    });
}

/// Key/value rows with right-aligned monospace values.
pub fn kv(ui: &mut egui::Ui, p: &Palette, rows: &[(&str, String)]) {
    egui::Grid::new(ui.next_auto_id())
        .num_columns(2)
        .spacing([18.0, 7.0])
        .show(ui, |ui| {
            for (k, v) in rows {
                ui.label(RichText::new(*k).size(13.0).color(p.muted));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(RichText::new(v).monospace().color(p.ink2));
                });
                ui.end_row();
            }
        });
}

/// Horizontal bar: `used` of `total`, with an optional peak marker.
pub fn meter(ui: &mut egui::Ui, p: &Palette, used: f32, peak: Option<f32>) {
    let (rect, _) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), 12.0), egui::Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(99), p.well);
    painter.rect_stroke(
        rect,
        CornerRadius::same(99),
        Stroke::new(1.0, p.line),
        egui::StrokeKind::Inside,
    );
    let used = used.clamp(0.0, 1.0);
    if used > 0.0 {
        let mut fill = rect;
        fill.set_width((rect.width() * used).max(rect.height()));
        painter.rect_filled(fill, CornerRadius::same(99), p.accent);
    }
    if let Some(peak) = peak {
        let x = rect.left() + rect.width() * peak.clamp(0.0, 1.0);
        painter.line_segment(
            [
                egui::pos2(x, rect.top() - 3.0),
                egui::pos2(x, rect.bottom() + 3.0),
            ],
            Stroke::new(2.0, p.warn),
        );
    }
}

/// Sparkline of recent values scaled to `max`.
pub fn spark(ui: &mut egui::Ui, p: &Palette, values: &[f64], height: f32) {
    let (rect, _) = ui.allocate_exact_size(
        Vec2::new(ui.available_width(), height),
        egui::Sense::hover(),
    );
    if values.len() < 2 {
        return;
    }
    let max = values.iter().copied().fold(f64::MIN, f64::max).max(1e-9);
    let points: Vec<egui::Pos2> = values
        .iter()
        .enumerate()
        .map(|(i, v)| {
            egui::pos2(
                rect.left() + i as f32 / (values.len() - 1) as f32 * rect.width(),
                rect.bottom() - (*v / max) as f32 * (rect.height() - 4.0) - 2.0,
            )
        })
        .collect();
    ui.painter()
        .add(egui::Shape::line(points, Stroke::new(2.0, p.accent)));
}

/// Plain-language helper text.
pub fn help(ui: &mut egui::Ui, p: &Palette, text: &str) {
    ui.label(RichText::new(text).size(13.0).color(p.muted));
}

pub fn bytes(b: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut v = b as f64;
    let mut i = 0;
    while v >= 1024.0 && i < UNITS.len() - 1 {
        v /= 1024.0;
        i += 1;
    }
    if i == 0 {
        format!("{b} B")
    } else if v < 10.0 {
        format!("{v:.2} {}", UNITS[i])
    } else {
        format!("{v:.1} {}", UNITS[i])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_labels_are_binary_and_readable() {
        assert_eq!(bytes(512), "512 B");
        assert_eq!(bytes(1536), "1.50 KiB");
        assert_eq!(bytes(432_041_824), "412.0 MiB");
    }
}
