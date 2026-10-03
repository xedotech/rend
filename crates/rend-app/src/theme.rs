//! Rend design system for the desktop app: graphite and mint tokens from
//! docs/BRAND.md in dark and light, embedded Inter / JetBrains Mono (OFL),
//! and the components every view shares, including the memory gauge.

use eframe::egui::{
    self, epaint::CubicBezierShape, Align2, Color32, CornerRadius, FontData, FontDefinitions,
    FontFamily, FontId, Margin, Painter, Pos2, Rect, Response, RichText, Sense, Shape, Stroke,
    StrokeKind, TextStyle, Theme, Ui, Vec2,
};
use std::sync::Arc;

#[derive(Clone, Copy)]
pub struct Palette {
    pub bg: Color32,
    pub side: Color32,
    pub surface: Color32,
    pub well: Color32,
    pub line: Color32,
    pub ink: Color32,
    pub ink2: Color32,
    pub muted: Color32,
    pub accent: Color32,
    pub on_accent: Color32,
    pub sel: Color32,
    pub hatch: Color32,
    pub weights: Color32,
    pub kv: Color32,
    pub activations: Color32,
    pub ok: Color32,
    pub warn: Color32,
    pub bad: Color32,
    pub dark: bool,
}

const fn rgb(hex: u32) -> Color32 {
    Color32::from_rgb((hex >> 16) as u8, (hex >> 8) as u8, hex as u8)
}

pub const DARK: Palette = Palette {
    bg: rgb(0x101719),
    side: rgb(0x0B1113),
    surface: rgb(0x162125),
    well: rgb(0x0A1012),
    line: rgb(0x26353A),
    ink: rgb(0xE4EBF2),
    ink2: rgb(0xAEBCC2),
    muted: rgb(0x7A8C92),
    accent: rgb(0x99E1CA),
    on_accent: rgb(0x0B1B16),
    sel: rgb(0x17302A),
    hatch: rgb(0x34454B),
    weights: rgb(0x99E1CA),
    kv: rgb(0x93B2FF),
    activations: rgb(0xCDB5F6),
    ok: rgb(0x99E1CA),
    warn: rgb(0xEFC26A),
    bad: rgb(0xFF8D79),
    dark: true,
};

pub const LIGHT: Palette = Palette {
    bg: rgb(0xF6F8F8),
    side: rgb(0xE9EFEE),
    surface: rgb(0xFFFFFF),
    well: rgb(0xEEF3F2),
    line: rgb(0xD3DCDA),
    ink: rgb(0x0F1A1C),
    ink2: rgb(0x3A4A4E),
    muted: rgb(0x617276),
    accent: rgb(0x0E8B6B),
    on_accent: rgb(0xFFFFFF),
    sel: rgb(0xDCEEE7),
    hatch: rgb(0xBFCAC8),
    weights: rgb(0x1E9C77),
    kv: rgb(0x4B73D5),
    activations: rgb(0x8B65CB),
    ok: rgb(0x0E8B6B),
    warn: rgb(0x9A6609),
    bad: rgb(0xC23F2B),
    dark: false,
};

impl Palette {
    pub fn of(ctx: &egui::Context) -> Self {
        match ctx.theme() {
            Theme::Dark => DARK,
            Theme::Light => LIGHT,
        }
    }
}

const HEADING: &str = "inter-semibold";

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
    // Inter and JetBrains Mono first; egui's bundled fonts stay as glyph fallbacks.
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

pub fn strong(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(HEADING.into()))
}

fn visuals(p: &Palette) -> egui::Visuals {
    let mut v = if p.dark {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };
    v.panel_fill = p.bg;
    v.window_fill = p.surface;
    v.extreme_bg_color = p.well;
    v.faint_bg_color = p.surface;
    v.code_bg_color = p.well;
    v.hyperlink_color = p.accent;
    v.warn_fg_color = p.warn;
    v.error_fg_color = p.bad;
    v.window_corner_radius = CornerRadius::same(12);
    v.window_stroke = Stroke::new(1.0, p.line);
    v.selection.bg_fill = p.accent.gamma_multiply(0.32);
    v.selection.stroke = Stroke::new(2.0, p.accent);
    v.slider_trailing_fill = true;
    let radius = CornerRadius::same(7);
    let w = &mut v.widgets;
    w.noninteractive.bg_fill = p.surface;
    w.noninteractive.weak_bg_fill = p.surface;
    w.noninteractive.bg_stroke = Stroke::new(1.0, p.line);
    w.noninteractive.fg_stroke = Stroke::new(1.0, p.ink2);
    w.noninteractive.corner_radius = radius;
    for (state, fill, stroke) in [
        (&mut w.inactive, p.surface, p.line),
        (&mut w.hovered, p.surface, p.accent),
        (&mut w.active, p.well, p.accent),
        (&mut w.open, p.surface, p.line),
    ] {
        state.bg_fill = fill;
        state.weak_bg_fill = fill;
        state.bg_stroke = Stroke::new(1.0, stroke);
        state.fg_stroke = Stroke::new(1.5, p.ink);
        state.corner_radius = radius;
        state.expansion = 0.0;
    }
    v
}

/// Installs both themes; egui picks one from the theme preference.
pub fn apply(ctx: &egui::Context) {
    ctx.set_visuals_of(Theme::Dark, visuals(&DARK));
    ctx.set_visuals_of(Theme::Light, visuals(&LIGHT));
    ctx.all_styles_mut(|style| {
        style.spacing.item_spacing = Vec2::new(10.0, 10.0);
        style.spacing.button_padding = Vec2::new(13.0, 7.0);
        style.spacing.interact_size.y = 32.0;
        style.spacing.slider_width = 180.0;
        style.text_styles = [
            (TextStyle::Heading, strong(23.0)),
            (TextStyle::Body, FontId::proportional(14.0)),
            (TextStyle::Button, FontId::proportional(13.5)),
            (TextStyle::Small, FontId::proportional(12.0)),
            (TextStyle::Monospace, FontId::monospace(12.5)),
        ]
        .into();
    });
}

/// A surface card with a hairline border. Its contents always flow top-down
/// and left-aligned, even inside justified parents such as `Ui::columns`.
pub fn card<R>(ui: &mut Ui, p: &Palette, add: impl FnOnce(&mut Ui) -> R) -> R {
    egui::Frame::new()
        .fill(p.surface)
        .stroke(Stroke::new(1.0, p.line))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(18, 16))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.with_layout(egui::Layout::top_down(egui::Align::Min), add)
                .inner
        })
        .inner
}

/// A recessed panel inside a card.
pub fn well<R>(ui: &mut Ui, p: &Palette, add: impl FnOnce(&mut Ui) -> R) -> R {
    egui::Frame::new()
        .fill(p.well)
        .stroke(Stroke::new(1.0, p.line))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(12, 10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.with_layout(egui::Layout::top_down(egui::Align::Min), add)
                .inner
        })
        .inner
}

/// A drawn check mark. The embedded fonts have no ✓ glyph.
pub fn check(painter: &Painter, center: Pos2, size: f32, color: Color32) {
    let s = size / 2.0;
    painter.add(Shape::line(
        vec![
            center + Vec2::new(-s * 0.8, 0.0),
            center + Vec2::new(-s * 0.25, s * 0.55),
            center + Vec2::new(s * 0.85, -s * 0.6),
        ],
        Stroke::new((size / 7.0).max(1.6), color),
    ));
}

/// A list row that starts with a check mark (yes) or a dash (no).
pub fn check_row(ui: &mut Ui, p: &Palette, yes: bool, text: &str) {
    ui.horizontal_top(|ui| {
        let (rect, _) = ui.allocate_exact_size(Vec2::new(14.0, 18.0), Sense::hover());
        if yes {
            check(ui.painter(), rect.center(), 12.0, p.ok);
        } else {
            ui.painter().hline(
                (rect.center().x - 4.0)..=(rect.center().x + 4.0),
                rect.center().y,
                Stroke::new(1.6, p.muted),
            );
        }
        ui.add(egui::Label::new(RichText::new(text).size(13.0).color(p.ink2)).wrap());
    });
}

/// Small uppercase label that names a card or group.
pub fn eyebrow(ui: &mut Ui, p: &Palette, text: &str) {
    ui.label(
        RichText::new(text.to_uppercase())
            .font(strong(11.0))
            .color(p.muted)
            .extra_letter_spacing(1.0),
    );
}

pub fn title(ui: &mut Ui, p: &Palette, text: &str, subtitle: &str) {
    ui.label(RichText::new(text).font(strong(23.0)).color(p.ink));
    if !subtitle.is_empty() {
        ui.add_space(-6.0);
        ui.label(RichText::new(subtitle).color(p.ink2));
    }
    ui.add_space(4.0);
}

pub fn help(ui: &mut Ui, p: &Palette, text: &str) {
    ui.label(RichText::new(text).size(12.5).color(p.muted));
}

pub fn primary(ui: &mut Ui, p: &Palette, text: &str, enabled: bool) -> Response {
    ui.add_enabled(
        enabled,
        egui::Button::new(RichText::new(text).color(p.on_accent).font(strong(13.5)))
            .fill(p.accent)
            .stroke(Stroke::NONE)
            .min_size(Vec2::new(0.0, 32.0)),
    )
}

pub fn button(ui: &mut Ui, text: &str, enabled: bool) -> Response {
    ui.add_enabled(
        enabled,
        egui::Button::new(text).min_size(Vec2::new(0.0, 32.0)),
    )
}

pub fn ghost(ui: &mut Ui, p: &Palette, text: &str) -> Response {
    ui.add(
        egui::Button::new(RichText::new(text).color(p.ink2))
            .frame(false)
            .min_size(Vec2::new(0.0, 32.0)),
    )
}

pub fn danger(ui: &mut Ui, p: &Palette, text: &str) -> Response {
    ui.add(
        egui::Button::new(RichText::new(text).color(p.bad))
            .fill(Color32::TRANSPARENT)
            .stroke(Stroke::new(1.0, p.bad))
            .min_size(Vec2::new(0.0, 32.0)),
    )
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tone {
    Good,
    Warn,
    Bad,
    Neutral,
}

impl Tone {
    pub fn color(self, p: &Palette) -> Color32 {
        match self {
            Tone::Good => p.ok,
            Tone::Warn => p.warn,
            Tone::Bad => p.bad,
            Tone::Neutral => p.ink2,
        }
    }
}

/// A status pill. Good, warn and bad chips carry a dot; the word is always
/// the message, so color is never the only signal.
pub fn chip(ui: &mut Ui, p: &Palette, text: &str, tone: Tone) -> Response {
    let color = tone.color(p);
    let border = if tone == Tone::Neutral { p.line } else { color };
    let font = FontId::proportional(11.5);
    let galley = ui.painter().layout_no_wrap(text.to_owned(), font, color);
    let dot = tone != Tone::Neutral;
    let width = galley.size().x + 18.0 + if dot { 12.0 } else { 0.0 };
    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, 22.0), Sense::hover());
    // Painted text is invisible to screen readers unless the widget says it.
    response.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Label, true, text));
    let painter = ui.painter();
    painter.rect_stroke(
        rect,
        CornerRadius::same(11),
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    let mut x = rect.left() + 9.0;
    if dot {
        painter.circle_filled(Pos2::new(x + 3.0, rect.center().y), 3.0, color);
        x += 12.0;
    }
    painter.galley(
        Pos2::new(x, rect.center().y - galley.size().y / 2.0),
        galley,
        color,
    );
    response.on_hover_text(text)
}

/// A segmented control. Returns true when the value changed.
pub fn seg<T: PartialEq + Copy>(
    ui: &mut Ui,
    p: &Palette,
    value: &mut T,
    options: &[(T, &str)],
) -> bool {
    let mut changed = false;
    egui::Frame::new()
        .stroke(Stroke::new(1.0, p.line))
        .corner_radius(CornerRadius::same(7))
        .fill(p.surface)
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            ui.horizontal(|ui| {
                for (option, label) in options {
                    let on = *value == *option;
                    let text = if on {
                        RichText::new(*label).font(strong(12.5)).color(p.ink)
                    } else {
                        RichText::new(*label).size(12.5).color(p.ink2)
                    };
                    let response = ui.add(
                        egui::Button::new(text)
                            .fill(if on { p.sel } else { Color32::TRANSPARENT })
                            .stroke(Stroke::NONE)
                            .corner_radius(CornerRadius::same(6))
                            .min_size(Vec2::new(0.0, 28.0)),
                    );
                    if response.clicked() && !on {
                        *value = *option;
                        changed = true;
                    }
                }
            });
        });
    changed
}

/// An on/off switch. Disabled switches are drawn faded and ignore clicks.
pub fn toggle(ui: &mut Ui, p: &Palette, on: &mut bool, enabled: bool, label: &str) -> Response {
    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (rect, mut response) = ui.allocate_exact_size(Vec2::new(34.0, 20.0), sense);
    if enabled && response.clicked() {
        *on = !*on;
        response.mark_changed();
    }
    let value = *on;
    response.widget_info(|| {
        egui::WidgetInfo::selected(egui::WidgetType::Checkbox, enabled, value, label)
    });
    let fade = if enabled { 1.0 } else { 0.45 };
    let track = if value { p.accent } else { p.line };
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(10), track.gamma_multiply(fade));
    let x = if value {
        rect.right() - 10.0
    } else {
        rect.left() + 10.0
    };
    painter.circle_filled(
        Pos2::new(x, rect.center().y),
        7.0,
        p.surface.gamma_multiply(fade),
    );
    if response.has_focus() {
        painter.rect_stroke(
            rect.expand(2.0),
            CornerRadius::same(12),
            Stroke::new(2.0, p.accent),
            StrokeKind::Outside,
        );
    }
    response
}

/// Label/value rows with right-aligned monospace values. Long values are
/// truncated to the row, with the full text on hover.
pub fn kv(ui: &mut Ui, p: &Palette, rows: &[(&str, String)]) {
    ui.scope(|ui| {
        ui.spacing_mut().item_spacing.y = 7.0;
        for (key, value) in rows {
            ui.horizontal(|ui| {
                ui.label(RichText::new(*key).size(12.5).color(p.muted));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.add(
                        egui::Label::new(RichText::new(value).monospace().size(12.0).color(p.ink))
                            .truncate(),
                    );
                });
            });
        }
    });
}

/// Draws a keyboard hint, such as "Ctrl 1", in `rect`.
fn kbd_at(painter: &Painter, p: &Palette, rect: Rect, galley: Arc<egui::Galley>) {
    painter.rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0, p.line),
        StrokeKind::Inside,
    );
    painter.galley(
        Pos2::new(
            rect.center().x - galley.size().x / 2.0,
            rect.center().y - galley.size().y / 2.0,
        ),
        galley,
        p.muted,
    );
}

pub fn shortcut(key: &str) -> String {
    if cfg!(target_os = "macos") {
        format!("⌘{key}")
    } else {
        format!("Ctrl {key}")
    }
}

/// One sidebar entry: label, plain-language hint and its shortcut.
pub fn nav_item(
    ui: &mut Ui,
    p: &Palette,
    label: &str,
    hint: &str,
    key: &str,
    selected: bool,
) -> Response {
    let (rect, response) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), 44.0), Sense::click());
    response.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, label));
    let painter = ui.painter();
    if selected {
        painter.rect_filled(rect, CornerRadius::same(8), p.sel);
    } else if response.hovered() {
        painter.rect_filled(rect, CornerRadius::same(8), p.surface);
    }
    if response.has_focus() {
        painter.rect_stroke(
            rect,
            CornerRadius::same(8),
            Stroke::new(2.0, p.accent),
            StrokeKind::Inside,
        );
    }
    let label_font = if selected {
        strong(13.5)
    } else {
        FontId::proportional(13.5)
    };
    painter.text(
        rect.left_top() + Vec2::new(10.0, 6.0),
        Align2::LEFT_TOP,
        label,
        label_font,
        p.ink,
    );
    painter.text(
        rect.left_top() + Vec2::new(10.0, 24.0),
        Align2::LEFT_TOP,
        hint,
        FontId::proportional(11.5),
        p.muted,
    );
    let galley = painter.layout_no_wrap(key.to_owned(), FontId::monospace(10.5), p.muted);
    let size = Vec2::new(galley.size().x + 10.0, 18.0);
    let key_rect = Rect::from_min_size(
        Pos2::new(rect.right() - size.x - 8.0, rect.center().y - size.y / 2.0),
        size,
    );
    kbd_at(painter, p, key_rect, galley);
    response.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// The Rend mark from assets/rend.svg: an open R on a graphite tile.
pub fn logo(ui: &mut Ui, size: f32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
    let painter = ui.painter();
    let s = size / 256.0;
    painter.rect_filled(rect, CornerRadius::same((56.0 * s) as u8), DARK.bg);
    let at = |x: f32, y: f32| rect.min + Vec2::new(x * s, y * s);
    let stroke = Stroke::new((20.0 * s).max(1.5), DARK.accent);
    painter.add(Shape::line(
        vec![at(55.0, 186.0), at(55.0, 70.0), at(129.0, 70.0)],
        stroke,
    ));
    painter.add(CubicBezierShape::from_points_stroke(
        [
            at(129.0, 70.0),
            at(179.0, 70.0),
            at(204.0, 90.0),
            at(204.0, 127.0),
        ],
        false,
        Color32::TRANSPARENT,
        stroke,
    ));
    painter.add(CubicBezierShape::from_points_stroke(
        [
            at(204.0, 127.0),
            at(204.0, 156.0),
            at(187.0, 174.0),
            at(156.0, 181.0),
        ],
        false,
        Color32::TRANSPARENT,
        stroke,
    ));
    painter.line_segment([at(156.0, 181.0), at(204.0, 186.0)], stroke);
}

pub fn bytes(b: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = b as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{b} B")
    } else if value < 10.0 && (value * 10.0).round() % 10.0 != 0.0 {
        format!("{value:.1} {}", UNITS[unit])
    } else {
        format!("{value:.0} {}", UNITS[unit])
    }
}

fn hatch(painter: &Painter, rect: Rect, color: Color32) {
    let clipped = painter.with_clip_rect(rect);
    let stroke = Stroke::new(1.2, color);
    let mut x = rect.left() - rect.height();
    while x < rect.right() {
        clipped.line_segment(
            [
                Pos2::new(x, rect.bottom()),
                Pos2::new(x + rect.height(), rect.top()),
            ],
            stroke,
        );
        x += 6.0;
    }
}

/// What the memory gauge draws. Bytes are on one plane; the limit line sits
/// at 80% of the track so an answer that breaks it runs into the hatched zone.
pub struct Gauge {
    pub limit: u64,
    pub peak: u64,
    pub now: Option<u64>,
    pub over: bool,
    pub labels: bool,
}

pub fn gauge(ui: &mut Ui, p: &Palette, g: &Gauge) {
    let top = if g.labels { 24.0 } else { 10.0 };
    let width = ui.available_width();
    let (rect, response) =
        ui.allocate_exact_size(Vec2::new(width, top + 16.0 + 20.0), Sense::hover());
    let track = Rect::from_min_size(
        Pos2::new(rect.left(), rect.top() + top),
        Vec2::new(width, 16.0),
    );
    let painter = ui.painter();
    let limit_x = track.left() + track.width() * 0.8;
    let x_of = |value: u64| {
        let share = value as f32 / g.limit.max(1) as f32;
        track.left() + track.width() * 0.8 * share.min(1.25)
    };
    let radius = CornerRadius::same(3);
    painter.rect_filled(track, radius, p.well);
    hatch(
        painter,
        Rect::from_min_max(
            Pos2::new(limit_x, track.top() + 1.0),
            track.max - Vec2::splat(1.0),
        ),
        p.hatch,
    );
    let fill = if g.over { p.bad } else { p.accent };
    let peak_x = if g.over { track.right() } else { x_of(g.peak) };
    if peak_x > track.left() {
        let peak_rect = Rect::from_min_max(track.min, Pos2::new(peak_x, track.bottom()));
        match g.now {
            Some(now) if !g.over => {
                painter.rect_filled(peak_rect, radius, fill.gamma_multiply(0.35));
                painter.rect_filled(
                    Rect::from_min_max(track.min, Pos2::new(x_of(now), track.bottom())),
                    radius,
                    fill,
                );
            }
            _ => {
                painter.rect_filled(peak_rect, radius, fill);
            }
        }
    }
    painter.rect_stroke(track, radius, Stroke::new(1.0, p.line), StrokeKind::Inside);
    painter.vline(
        limit_x,
        (track.top() - 7.0)..=(track.bottom() + 7.0),
        Stroke::new(2.0, p.ink),
    );
    if g.labels {
        let font = FontId::monospace(10.5);
        let limit_text = format!("LIMIT {}", bytes(g.limit));
        let limit_galley = painter.layout_no_wrap(limit_text, font.clone(), p.ink);
        let limit_left = limit_x - 6.0 - limit_galley.size().x;
        painter.galley(
            Pos2::new(limit_left, track.top() - 9.0 - limit_galley.size().y),
            limit_galley,
            p.ink,
        );
        if !g.over && g.peak > 0 {
            painter.add(Shape::convex_polygon(
                vec![
                    Pos2::new(peak_x - 4.0, track.top() - 6.0),
                    Pos2::new(peak_x + 4.0, track.top() - 6.0),
                    Pos2::new(peak_x, track.top() - 1.0),
                ],
                p.ink2,
                Stroke::NONE,
            ));
            let peak_galley =
                painter.layout_no_wrap(format!("PEAK {}", bytes(g.peak)), font, p.ink2);
            let half = peak_galley.size().x / 2.0;
            // Keep the peak label clear of the limit label and inside the track.
            let x = (peak_x - half)
                .max(track.left())
                .min(limit_left - 10.0 - 2.0 * half);
            if x >= track.left() {
                painter.galley(
                    Pos2::new(x, track.top() - 9.0 - peak_galley.size().y),
                    peak_galley,
                    p.ink2,
                );
            }
        }
    }
    let tick_font = FontId::monospace(10.5);
    let limit_mib = g.limit as f64 / 1_048_576.0;
    for i in 0..=4 {
        let x = track.left() + track.width() * 0.8 * (i as f32 / 4.0);
        let value = limit_mib * i as f64 / 4.0;
        let text = if i == 4 {
            bytes(g.limit)
        } else if value.fract() == 0.0 {
            format!("{value:.0}")
        } else {
            format!("{value:.1}")
        };
        let anchor = if i == 0 {
            Align2::LEFT_TOP
        } else {
            Align2::CENTER_TOP
        };
        painter.text(
            Pos2::new(x, track.bottom() + 5.0),
            anchor,
            text,
            tick_font.clone(),
            p.muted,
        );
    }
    let summary = if g.over {
        format!("Over the {} limit", bytes(g.limit))
    } else {
        format!("Peak {} of a {} limit", bytes(g.peak), bytes(g.limit))
    };
    response.widget_info(|| {
        egui::WidgetInfo::labeled(egui::WidgetType::ProgressIndicator, true, &summary)
    });
    response.on_hover_text(summary);
}

/// One slice of a memory breakdown.
pub struct Part {
    pub label: &'static str,
    pub color: Color32,
    pub bytes: u64,
    pub hatched: bool,
}

pub fn split(ui: &mut Ui, p: &Palette, parts: &[Part]) {
    let width = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 10.0), Sense::hover());
    let total: u64 = parts.iter().map(|part| part.bytes).sum();
    if total == 0 {
        ui.painter()
            .rect_filled(rect, CornerRadius::same(2), p.well);
        return;
    }
    let shown: Vec<&Part> = parts.iter().filter(|part| part.bytes > 0).collect();
    let gaps = 2.0 * (shown.len().saturating_sub(1)) as f32;
    let mut x = rect.left();
    for part in shown {
        let w = ((rect.width() - gaps) * part.bytes as f32 / total as f32).max(2.0);
        let slice = Rect::from_min_size(Pos2::new(x, rect.top()), Vec2::new(w, rect.height()));
        if part.hatched {
            hatch(ui.painter(), slice, part.color);
            ui.painter().rect_stroke(
                slice,
                CornerRadius::same(2),
                Stroke::new(1.0, part.color),
                StrokeKind::Inside,
            );
        } else {
            ui.painter()
                .rect_filled(slice, CornerRadius::same(2), part.color);
        }
        x += w + 2.0;
    }
}

pub fn legend(ui: &mut Ui, p: &Palette, parts: &[Part], columns: usize) {
    egui::Grid::new(ui.next_auto_id())
        .num_columns(columns * 2)
        .spacing([10.0, 6.0])
        .show(ui, |ui| {
            for (i, part) in parts.iter().enumerate() {
                ui.horizontal(|ui| {
                    let (swatch, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                    if part.hatched {
                        hatch(ui.painter(), swatch, part.color);
                        ui.painter().rect_stroke(
                            swatch,
                            CornerRadius::same(2),
                            Stroke::new(1.0, part.color),
                            StrokeKind::Inside,
                        );
                    } else {
                        ui.painter()
                            .rect_filled(swatch, CornerRadius::same(2), part.color);
                    }
                    ui.label(RichText::new(part.label).size(12.5).color(p.ink2));
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        RichText::new(bytes(part.bytes))
                            .monospace()
                            .size(12.0)
                            .color(p.ink),
                    );
                });
                if (i + 1) % columns == 0 {
                    ui.end_row();
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_labels_are_binary_and_short() {
        assert_eq!(bytes(512), "512 B");
        assert_eq!(bytes(1536), "1.5 KiB");
        assert_eq!(bytes(7_654_321), "7.3 MiB");
        assert_eq!(bytes(16 * 1024 * 1024), "16 MiB");
        assert_eq!(bytes(8 * 1024 * 1024), "8 MiB");
        assert_eq!(bytes(432_041_824), "412 MiB");
    }
}
