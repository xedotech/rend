//! Start here: a four-step setup that remembers where you stopped and only
//! marks a step done when it really is.

use super::two_columns;
use crate::store::{EngineChoice, View};
use crate::theme::{self, Palette};
use crate::{library, RendApp};
use eframe::egui::{self, Align2, FontId, RichText, Sense, Stroke, Ui, Vec2};

#[derive(Clone, Copy, PartialEq)]
enum State {
    Done,
    Now,
    Later,
}

enum Action {
    Go(View),
    AskFirst,
}

const FIRST_QUESTION: &str = "In one sentence, what does a memory limit do?";

fn dot(ui: &mut Ui, p: &Palette, number: usize, state: State) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(26.0), Sense::hover());
    let painter = ui.painter();
    let center = rect.center();
    let color = match state {
        State::Done => {
            painter.circle_filled(center, 13.0, p.accent);
            theme::check(painter, center, 12.0, p.on_accent);
            return;
        }
        State::Now => {
            painter.circle_stroke(center, 12.0, Stroke::new(1.5, p.accent));
            p.accent
        }
        State::Later => {
            painter.circle_stroke(center, 12.0, Stroke::new(1.5, p.line));
            p.muted
        }
    };
    painter.text(
        center,
        Align2::CENTER_CENTER,
        number.to_string(),
        FontId::monospace(12.0),
        color,
    );
}

impl RendApp {
    pub(crate) fn start_view(&mut self, ui: &mut Ui, p: &Palette) {
        let steps = self.steps();
        let done = steps.iter().filter(|d| **d).count();
        let current = steps.iter().position(|d| !d);
        let mut action = None;
        egui::ScrollArea::vertical()
            .auto_shrink(false)
            .show(ui, |ui| {
                self.notice_bar(ui, p);
                theme::eyebrow(
                    ui,
                    p,
                    &if done == 4 {
                        "Setup complete".to_owned()
                    } else {
                        format!("Setup · {done} of 4 done")
                    },
                );
                theme::title(
                    ui,
                    p,
                    if done == 4 {
                        "You're set up"
                    } else {
                        "Get your first local answer"
                    },
                    "Rend runs a language model on this computer and shows how much memory it really used. After setup, nothing goes online.",
                );
                two_columns(
                    ui,
                    300.0,
                    |ui| {
                        theme::card(ui, p, |ui| {
                            for (i, is_done) in steps.into_iter().enumerate() {
                                let state = if is_done {
                                    State::Done
                                } else if Some(i) == current {
                                    State::Now
                                } else {
                                    State::Later
                                };
                                if i > 0 {
                                    ui.separator();
                                }
                                if let Some(chosen) = self.step_row(ui, p, i, state) {
                                    action = Some(chosen);
                                }
                            }
                        });
                    },
                    |ui| {
                        theme::card(ui, p, |ui| {
                            theme::eyebrow(ui, p, "This computer");
                            theme::kv(
                                ui,
                                p,
                                &[
                                    ("Memory", self.machine.ram_text()),
                                    ("System", self.machine.os.clone()),
                                    ("Processor", format!("{} cores", self.machine.cores)),
                                    (
                                        "Memory limits",
                                        if self.machine.enforces_limits {
                                            "Enforced by Windows".into()
                                        } else {
                                            "Counted by Rend only".into()
                                        },
                                    ),
                                    ("Graphics memory", "No test yet".into()),
                                ],
                            );
                        });
                        ui.add_space(4.0);
                        theme::card(ui, p, |ui| {
                            theme::eyebrow(ui, p, "Rend today");
                            for (yes, text) in [
                                (true, "Runs a small model inside a memory limit you choose"),
                                (true, "Shows the memory an answer really used"),
                                (false, "Doesn't make your PC or other apps faster"),
                                (false, "Doesn't manage graphics-card memory yet"),
                            ] {
                                theme::check_row(ui, p, yes, text);
                            }
                        });
                    },
                );
            });
        match action {
            Some(Action::Go(view)) => self.go(view),
            Some(Action::AskFirst) => {
                if self.prompt.trim().is_empty() {
                    self.prompt = FIRST_QUESTION.into();
                }
                self.go(View::Chat);
            }
            None => {}
        }
    }

    fn step_row(&self, ui: &mut Ui, p: &Palette, index: usize, state: State) -> Option<Action> {
        let kind = self.selected_kind();
        let (title, detail, open, view): (&str, String, &str, Action) = match index {
            0 => (
                "Get a model",
                match kind {
                    Some(kind) if kind.is_model() => format!(
                        "{} · {} · {}",
                        self.model_name(),
                        theme::bytes(self.selected_bytes()),
                        kind.describe()
                    ),
                    _ => "A model is the file Chat uses. Get the small verified one (412 MiB) or use a file you already have.".into(),
                },
                "Open Models",
                Action::Go(View::Models),
            ),
            1 => (
                "Choose how to run it",
                match self.saved.engine {
                    EngineChoice::Rend if kind.is_some_and(|k| k.is_model() && !k.runs_in_rend()) => {
                        "This model needs the external engine. Rend's own engine runs Qwen2 models only.".into()
                    }
                    EngineChoice::Rend => "Rend engine, built in. Slow, about 5 seconds per word, but it stays inside a memory limit you set.".into(),
                    EngineChoice::External => match library::external_engine(&self.saved.external_engine) {
                        Some(path) => format!(
                            "External engine: {}. Faster, but its memory isn't managed by Rend.",
                            path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
                        ),
                        None => "Set up the external engine in Settings, or switch to Rend's built-in engine.".into(),
                    },
                },
                "Open Settings",
                Action::Go(View::Settings),
            ),
            2 => (
                "Ask a first question",
                format!("Try “{FIRST_QUESTION}” The answer streams in as it's written."),
                "Open Chat",
                Action::AskFirst,
            ),
            _ => (
                "See what was measured",
                "Proof runs a short answer inside a strict memory limit and shows what fit under it.".into(),
                "Open Proof",
                Action::Go(View::Proof),
            ),
        };
        let mut chosen = None;
        ui.horizontal_top(|ui| {
            dot(ui, p, index + 1, state);
            let width = ui.available_width() - 90.0;
            ui.vertical(|ui| {
                ui.set_width(width.max(160.0));
                let title_text = RichText::new(title).font(theme::strong(14.5));
                ui.label(if state == State::Later {
                    title_text.color(p.ink2)
                } else {
                    title_text.color(p.ink)
                });
                ui.label(RichText::new(detail).color(p.ink2));
                if state == State::Now {
                    ui.add_space(2.0);
                    if theme::primary(ui, p, open, true).clicked() {
                        chosen = Some(view);
                    }
                }
            });
            if state == State::Done {
                let label = if index < 2 { "Change" } else { "Open" };
                if theme::ghost(ui, p, label).clicked() {
                    chosen = Some(match index {
                        0 => Action::Go(View::Models),
                        1 => Action::Go(View::Settings),
                        2 => Action::Go(View::Chat),
                        _ => Action::Go(View::Proof),
                    });
                }
            }
        });
        chosen
    }
}
