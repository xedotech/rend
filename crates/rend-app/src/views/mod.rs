//! One file per screen. Each adds a `*_view` method to `RendApp`.

mod chat;
mod genperf;
mod models;
mod proof;
mod settings;
mod start;

use crate::theme::Palette;
use eframe::egui::{self, Ui};

/// Lays out a flexible left column and a fixed-width right column.
pub(crate) fn two_columns(
    ui: &mut Ui,
    right_width: f32,
    left: impl FnOnce(&mut Ui),
    right: impl FnOnce(&mut Ui),
) {
    let gap = 14.0;
    let left_width = (ui.available_width() - right_width - gap).max(240.0);
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = gap;
        ui.vertical(|ui| {
            ui.set_width(left_width);
            left(ui);
        });
        ui.vertical(|ui| {
            ui.set_width(right_width);
            right(ui);
        });
    });
}

/// A centered card for screens that can't do anything yet.
pub(crate) fn empty_state<R>(
    ui: &mut Ui,
    p: &Palette,
    title: &str,
    body: &str,
    actions: impl FnOnce(&mut Ui) -> R,
) -> R {
    crate::theme::card(ui, p, |ui| {
        ui.label(
            egui::RichText::new(title)
                .font(crate::theme::strong(16.0))
                .color(p.ink),
        );
        ui.label(egui::RichText::new(body).color(p.ink2));
        ui.add_space(4.0);
        ui.horizontal_wrapped(actions).inner
    })
}
