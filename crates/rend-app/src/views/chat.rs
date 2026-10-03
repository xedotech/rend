//! Chat: saved chats, the conversation, and the memory the current answer
//! holds. Replies always name the engine that wrote them.

use crate::store::{EngineChoice, Role, Turn, View, MAX_SESSIONS};
use crate::system;
use crate::theme::{self, Gauge, Palette, Part, Tone};
use crate::RendApp;
use eframe::egui::{
    self, Align, CornerRadius, Key, Label, Layout, Margin, Modifiers, RichText, Sense, Stroke, Ui,
};
use std::path::Path;

const SUGGESTIONS: [&str; 3] = [
    "In one sentence, what does a memory limit do?",
    "Name three planets in our solar system.",
    "Write a haiku about a small computer.",
];

const LIMITS_MIB: [u32; 5] = [8, 16, 32, 64, 128];
const RENAME_ID: &str = "chat_rename_text";
const COMPOSER_ID: &str = "chat_composer_text";

impl RendApp {
    pub(crate) fn chat_side_panels(&mut self, ui: &mut Ui, p: &Palette) {
        egui::Panel::left("chat_sessions")
            .exact_size(196.0)
            .resizable(false)
            .frame(egui::Frame::new().fill(p.bg).inner_margin(Margin {
                left: 12,
                right: 12,
                top: 18,
                bottom: 14,
            }))
            .show(ui, |ui| self.sessions_panel(ui, p));
        egui::Panel::right("chat_answer")
            .exact_size(256.0)
            .resizable(false)
            .frame(
                egui::Frame::new()
                    .fill(p.bg)
                    .inner_margin(Margin::symmetric(18, 18)),
            )
            .show(ui, |ui| self.answer_panel(ui, p));
    }

    fn sessions_panel(&mut self, ui: &mut Ui, p: &Palette) {
        let mut new_chat = false;
        ui.horizontal(|ui| {
            theme::eyebrow(ui, p, "Chats");
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                new_chat = theme::button(ui, "New", self.chat.is_none())
                    .on_hover_text(format!("New chat ({})", theme::shortcut("N")))
                    .clicked();
            });
        });
        ui.add_space(4.0);
        let now = system::now();
        let running = self.chat.as_ref().map(|run| run.session);
        let (mut select, mut delete, mut rename) = (None, None, None);
        let mut commit_rename = false;
        let mut cancel_rename = false;
        egui::ScrollArea::vertical()
            .max_height((ui.available_height() - 48.0).max(80.0))
            .auto_shrink([false, true])
            .show(ui, |ui| {
                for i in (0..self.saved.sessions.len()).rev() {
                    let active = i == self.saved.active;
                    if let Some((index, text)) = &mut self.renaming {
                        if *index == i {
                            let edit = ui.add(
                                egui::TextEdit::singleline(text)
                                    .id(egui::Id::new(RENAME_ID))
                                    .desired_width(f32::INFINITY)
                                    .hint_text("Chat name"),
                            );
                            if edit.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                                commit_rename = true;
                            }
                            ui.horizontal(|ui| {
                                commit_rename |= theme::button(ui, "Save", true).clicked();
                                cancel_rename |= theme::ghost(ui, p, "Cancel").clicked();
                            });
                            continue;
                        }
                    }
                    let session = &self.saved.sessions[i];
                    let frame = egui::Frame::new()
                        .fill(if active {
                            p.sel
                        } else {
                            egui::Color32::TRANSPARENT
                        })
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::symmetric(10, 6))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                let title = RichText::new(session.display_title()).color(p.ink);
                                let title = if active {
                                    title.font(theme::strong(13.5))
                                } else {
                                    title.size(13.5)
                                };
                                // Leave room for the menu button so the row never
                                // grows past the panel.
                                ui.allocate_ui_with_layout(
                                    egui::vec2((ui.available_width() - 44.0).max(40.0), 18.0),
                                    Layout::left_to_right(Align::Center),
                                    |ui| ui.add(Label::new(title).truncate()),
                                );
                                ui.menu_button("···", |ui| {
                                    if ui.button("Rename").clicked() {
                                        rename = Some(i);
                                        ui.close();
                                    }
                                    let can_delete = running != Some(i);
                                    if ui
                                        .add_enabled(can_delete, egui::Button::new("Delete"))
                                        .on_disabled_hover_text("Stop the answer first.")
                                        .clicked()
                                    {
                                        delete = Some(i);
                                        ui.close();
                                    }
                                });
                            });
                            ui.label(
                                RichText::new(system::ago(session.updated, now))
                                    .size(11.5)
                                    .color(p.muted),
                            );
                        });
                    if frame.response.interact(Sense::click()).clicked() {
                        select = Some(i);
                    }
                }
            });
        ui.with_layout(Layout::bottom_up(Align::LEFT), |ui| {
            theme::help(
                ui,
                p,
                &format!(
                    "{} of {MAX_SESSIONS} chats saved on this PC. The oldest is removed after {MAX_SESSIONS}.",
                    self.saved.sessions.len()
                ),
            );
        });
        if commit_rename {
            if let Some((index, text)) = self.renaming.take() {
                if let Some(session) = self.saved.sessions.get_mut(index) {
                    let text = text.trim();
                    if !text.is_empty() {
                        session.title = text.chars().take(60).collect();
                    }
                }
            }
        }
        if cancel_rename {
            self.renaming = None;
        }
        if let Some(i) = rename {
            let title = self.saved.sessions[i].title.clone();
            self.renaming = Some((i, title));
            ui.memory_mut(|m| m.request_focus(egui::Id::new(RENAME_ID)));
        }
        if let Some(i) = select {
            if self.chat.is_none() || running == Some(i) {
                self.saved.active = i;
                self.last_answer = None;
            } else {
                self.say(
                    "Stop the current answer before switching chats.",
                    Tone::Warn,
                );
            }
        }
        if let Some(i) = delete {
            self.saved.delete_session(i);
            if let Some(run) = &mut self.chat {
                if run.session > i {
                    run.session -= 1;
                }
            }
        }
        if new_chat {
            self.new_chat();
        }
    }

    fn answer_panel(&mut self, ui: &mut Ui, p: &Palette) {
        theme::eyebrow(ui, p, "This answer");
        if self.saved.engine == EngineChoice::External && self.chat.is_none() {
            theme::chip(ui, p, "Memory not managed by Rend", Tone::Neutral);
            theme::help(
                ui,
                p,
                "The external engine runs as a separate program. Rend doesn't manage or measure its memory, so there's nothing to show here.",
            );
            return;
        }
        if self.saved.engine == EngineChoice::Rend {
            let busy = self.busy();
            ui.horizontal(|ui| {
                ui.label(RichText::new("Memory limit").color(p.ink2));
                ui.add_enabled_ui(!busy, |ui| {
                    egui::ComboBox::from_id_salt("chat_limit")
                        .selected_text(format!("{} MiB", self.saved.chat_limit_mib))
                        .width(84.0)
                        .show_ui(ui, |ui| {
                            for mib in LIMITS_MIB {
                                ui.selectable_value(
                                    &mut self.saved.chat_limit_mib,
                                    mib,
                                    format!("{mib} MiB"),
                                );
                            }
                        })
                        .response
                        .on_hover_text("The most memory Rend's engine may hold for one answer.");
                });
            });
            theme::help(ui, p, "Counted by Rend's engine for each answer.");
            ui.add_space(4.0);
        }
        let stats = self
            .chat
            .as_ref()
            .and_then(|run| run.stats())
            .or(self.last_answer);
        let Some(stats) = stats else {
            if self.chat.is_some() {
                theme::help(
                    ui,
                    p,
                    "The external engine's memory isn't managed or measured by Rend.",
                );
            } else {
                theme::help(
                    ui,
                    p,
                    "Ask a question to see how much memory the answer holds. The Rend engine counts every part it keeps.",
                );
            }
            return;
        };
        theme::gauge(
            ui,
            p,
            &Gauge {
                limit: stats.limit,
                peak: stats.peak,
                now: stats.running.then_some(stats.now),
                over: false,
                labels: true,
            },
        );
        let mut rows = Vec::new();
        if stats.running {
            rows.push(("Holding now", theme::bytes(stats.now)));
        }
        rows.push(("Peak", theme::bytes(stats.peak)));
        rows.push(("Limit", theme::bytes(stats.limit)));
        rows.push(("Tokens written", stats.tokens.to_string()));
        rows.push((
            "Time",
            crate::chat_run::duration(std::time::Duration::from_secs_f64(stats.seconds)),
        ));
        theme::kv(ui, p, &rows);
        ui.separator();
        theme::eyebrow(ui, p, "At the peak");
        theme::legend(
            ui,
            p,
            &[
                Part {
                    label: "Model parts",
                    color: p.weights,
                    bytes: stats.weights,
                    hatched: false,
                },
                Part {
                    label: "Working memory",
                    color: p.activations,
                    bytes: stats.activations,
                    hatched: false,
                },
                Part {
                    label: "Conversation",
                    color: p.kv,
                    bytes: stats.kv,
                    hatched: false,
                },
            ],
            1,
        );
        ui.add_space(4.0);
        theme::help(
            ui,
            p,
            "Counts the memory Rend's engine holds inside the app. Proof measures the whole process with the operating system.",
        );
    }

    pub(crate) fn chat_view(&mut self, ui: &mut Ui, p: &Palette) {
        egui::Panel::top("chat_bar")
            .frame(
                egui::Frame::new()
                    .fill(p.bg)
                    .inner_margin(Margin::symmetric(18, 10)),
            )
            .show(ui, |ui| self.chat_bar(ui, p));
        egui::Panel::bottom("chat_composer")
            .frame(egui::Frame::new().fill(p.bg).inner_margin(Margin {
                left: 18,
                right: 18,
                top: 12,
                bottom: 14,
            }))
            .show(ui, |ui| self.composer(ui, p));
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(p.bg)
                    .inner_margin(Margin::symmetric(22, 14)),
            )
            .show(ui, |ui| {
                self.notice_bar(ui, p);
                self.messages(ui, p);
            });
    }

    fn chat_bar(&mut self, ui: &mut Ui, p: &Palette) {
        let busy = self.busy();
        let mut choose_model = false;
        ui.horizontal_wrapped(|ui| {
            ui.add_enabled_ui(!busy, |ui| {
                theme::seg(
                    ui,
                    p,
                    &mut self.saved.engine,
                    &[
                        (EngineChoice::Rend, "Rend engine"),
                        (EngineChoice::External, "External engine"),
                    ],
                );
            });
            match self.selected_kind() {
                Some(kind) if kind.is_model() => {
                    let mut name = self.model_name();
                    if name.chars().count() > 34 {
                        name = name.chars().take(33).collect::<String>() + "…";
                    }
                    theme::chip(
                        ui,
                        p,
                        &format!("{name} · {}", theme::bytes(self.selected_bytes())),
                        Tone::Neutral,
                    );
                }
                _ => choose_model = theme::button(ui, "Choose a model", true).clicked(),
            }
        });
        if choose_model {
            self.go(View::Models);
        }
    }

    fn messages(&mut self, ui: &mut Ui, p: &Palette) {
        let has_model = Path::new(&self.saved.model).is_file();
        let streaming_here = self
            .chat
            .as_ref()
            .is_some_and(|run| run.session == self.saved.active);
        let turns_empty = self
            .saved
            .sessions
            .get(self.saved.active)
            .is_none_or(|s| s.turns.is_empty());
        if !has_model && turns_empty {
            let (mut get, mut pick) = (false, false);
            super::empty_state(
                ui,
                p,
                "Choose a model to start chatting",
                "Chat needs a model file on this PC. Get the small verified one, or use a file you already have.",
                |ui| {
                    get = theme::primary(ui, p, "Get a model", true).clicked();
                    pick = theme::button(ui, "Choose a file…", true).clicked();
                },
            );
            if get {
                self.go(View::Models);
            }
            if pick {
                self.pick_model_file();
            }
            return;
        }
        if turns_empty && !streaming_here {
            let mut chosen = None;
            ui.add_space(24.0);
            ui.vertical_centered(|ui| {
                ui.label(RichText::new("Ask anything").font(theme::strong(20.0)).color(p.ink));
                ui.label(
                    RichText::new(match self.saved.engine {
                        EngineChoice::Rend => "The Rend engine answers each question on its own and reads it one word-piece at a time, a few seconds each. Expect a minute or more per answer. It's a small model, so check facts and arithmetic.",
                        EngineChoice::External => "Answers come from the external engine on this PC. Nothing is sent online.",
                    })
                    .color(p.ink2),
                );
                ui.add_space(8.0);
                for suggestion in SUGGESTIONS {
                    if theme::button(ui, suggestion, true).clicked() {
                        chosen = Some(suggestion);
                    }
                }
            });
            if let Some(text) = chosen {
                self.prompt = text.into();
                // Enable Send right away and let Enter send the suggestion.
                ui.memory_mut(|m| m.request_focus(egui::Id::new(COMPOSER_ID)));
                ui.ctx().request_repaint();
            }
            return;
        }
        egui::ScrollArea::vertical()
            .auto_shrink(false)
            .stick_to_bottom(true)
            .show(ui, |ui| {
                let width = ui.available_width();
                if let Some(session) = self.saved.sessions.get(self.saved.active) {
                    for turn in &session.turns {
                        turn_view(ui, p, turn, width);
                    }
                }
                if let Some(run) = self
                    .chat
                    .as_ref()
                    .filter(|r| r.session == self.saved.active)
                {
                    ui.vertical(|ui| {
                        ui.horizontal(|ui| {
                            reply_chip(ui, p, run.role);
                            let status = if run.tokens > 0 {
                                format!("writing · {} tokens so far", run.tokens)
                            } else if run.prompt_read.1 > 0 {
                                format!(
                                    "Reading your question · {} of {}",
                                    run.prompt_read.0, run.prompt_read.1
                                )
                            } else {
                                "Starting the engine…".to_owned()
                            };
                            ui.label(RichText::new(status).size(12.0).color(p.muted));
                        });
                        if !run.text.is_empty() {
                            ui.add(Label::new(RichText::new(&run.text).color(p.ink)).wrap());
                        }
                    });
                }
            });
    }

    fn composer(&mut self, ui: &mut Ui, p: &Palette) {
        let id = egui::Id::new(COMPOSER_ID);
        let focused = ui.memory(|m| m.has_focus(id));
        let mut send = focused && ui.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Enter));
        let busy = self.busy();
        let mut stop = false;
        egui::Frame::new()
            .fill(p.surface)
            .stroke(Stroke::new(1.0, if focused { p.accent } else { p.line }))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::symmetric(12, 8))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let width = ui.available_width() - 90.0;
                    ui.add(
                        egui::TextEdit::multiline(&mut self.prompt)
                            .id(id)
                            .frame(egui::Frame::NONE)
                            .desired_rows(2)
                            .desired_width(width)
                            .hint_text("Ask the local model…"),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Max), |ui| {
                        if busy {
                            stop = theme::danger(ui, p, "Stop  Esc").clicked();
                        } else {
                            send |= theme::primary(ui, p, "Send", !self.prompt.trim().is_empty())
                                .clicked();
                        }
                    });
                });
            });
        let mut hint = format!(
            "Enter to send · Shift+Enter for a new line · Answers up to {} tokens (change in Settings)",
            self.saved.answer_tokens
        );
        if self.saved.engine == EngineChoice::Rend {
            hint.push_str(" · a few seconds per token");
        }
        ui.label(RichText::new(hint).size(12.0).color(p.muted));
        if stop {
            self.stop_chat();
        }
        if send && !busy {
            self.send();
        }
    }
}

fn reply_chip(ui: &mut Ui, p: &Palette, role: Role) {
    let tone = if role == Role::RendEngine {
        Tone::Good
    } else {
        Tone::Neutral
    };
    theme::chip(ui, p, role.label(), tone);
}

fn turn_view(ui: &mut Ui, p: &Palette, turn: &Turn, width: f32) {
    if turn.role == Role::User {
        ui.with_layout(Layout::right_to_left(Align::Min), |ui| {
            egui::Frame::new()
                .fill(p.well)
                .stroke(Stroke::new(1.0, p.line))
                .corner_radius(CornerRadius {
                    nw: 10,
                    ne: 10,
                    sw: 10,
                    se: 2,
                })
                .inner_margin(Margin::symmetric(13, 9))
                .show(ui, |ui| {
                    ui.set_max_width(width * 0.7);
                    // Read left to right inside a right-aligned bubble.
                    ui.with_layout(Layout::top_down(Align::Min), |ui| {
                        ui.add(Label::new(RichText::new(&turn.text).color(p.ink)).wrap());
                    });
                });
        });
    } else {
        ui.vertical(|ui| {
            ui.set_max_width(width * 0.92);
            reply_chip(ui, p, turn.role);
            if !turn.text.is_empty() {
                ui.add(
                    Label::new(RichText::new(&turn.text).color(p.ink))
                        .wrap()
                        .selectable(true),
                );
            }
            if !turn.meta.is_empty() {
                let meta = if turn.failed {
                    RichText::new(&turn.meta).size(12.5).color(p.bad)
                } else {
                    RichText::new(&turn.meta)
                        .monospace()
                        .size(11.5)
                        .color(p.muted)
                };
                ui.add(Label::new(meta).wrap());
            }
        });
    }
    ui.add_space(12.0);
}
