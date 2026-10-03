//! Models: the files on this PC, what each can run on, and the verified
//! curated download.

use super::two_columns;
use crate::library::{self, ModelKind};
use crate::theme::{self, Palette, Tone};
use crate::{model_download, RendApp};
use eframe::egui::{self, Label, RichText, Ui};
use std::path::{Path, PathBuf};

enum Action {
    Use(PathBuf),
    AskDelete(PathBuf),
    Delete(PathBuf),
    KeepFile,
    Pick,
    ShowFolder,
    Download,
    CancelDownload,
}

impl RendApp {
    pub(crate) fn models_view(&mut self, ui: &mut Ui, p: &Palette) {
        let dir = PathBuf::from(&self.saved.models_dir);
        if self.library_scanned.as_deref() != Some(dir.as_path()) {
            self.rescan();
        }
        let mut action = None;
        egui::ScrollArea::vertical()
            .auto_shrink(false)
            .show(ui, |ui| {
                self.notice_bar(ui, p);
                theme::title(
                    ui,
                    p,
                    "Models",
                    "A model is the file Chat uses. Downloads are checked against the publisher's fingerprint before Rend uses them.",
                );
                ui.horizontal(|ui| {
                    if theme::primary(
                        ui,
                        p,
                        &format!("Choose a file on this PC…  {}", theme::shortcut("O")),
                        true,
                    )
                    .clicked()
                    {
                        action = Some(Action::Pick);
                    }
                    if theme::button(ui, "Show folder", true).clicked() {
                        action = Some(Action::ShowFolder);
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.model_filter)
                                .hint_text("Filter models")
                                .desired_width(220.0),
                        );
                    });
                });
                let outside = !self.saved.model.is_empty()
                    && Path::new(&self.saved.model).parent() != Some(dir.as_path());
                if outside && Path::new(&self.saved.model).is_file() {
                    theme::well(ui, p, |ui| {
                        ui.label(
                            RichText::new(format!(
                                "Using {} from {}",
                                self.model_name(),
                                Path::new(&self.saved.model)
                                    .parent()
                                    .map(|d| d.display().to_string())
                                    .unwrap_or_default()
                            ))
                            .color(p.ink2),
                        );
                    });
                }
                theme::card(ui, p, |ui| {
                    ui.horizontal(|ui| {
                        theme::eyebrow(ui, p, "On this PC");
                        ui.label(
                            RichText::new(&self.saved.models_dir)
                                .monospace()
                                .size(11.5)
                                .color(p.muted),
                        );
                    });
                    let filter = self.model_filter.to_lowercase();
                    let shown: Vec<_> = self
                        .library
                        .iter()
                        .filter(|m| filter.is_empty() || m.name.to_lowercase().contains(&filter))
                        .collect();
                    if shown.is_empty() {
                        theme::help(
                            ui,
                            p,
                            if self.library.is_empty() {
                                "No model files in this folder yet. Get the verified one below, or choose a file you already have."
                            } else {
                                "No model names match the filter."
                            },
                        );
                        return;
                    }
                    let running = self.chat.as_ref().map(|_| self.saved.model.clone());
                    egui::Grid::new("models_table")
                        .num_columns(4)
                        .spacing([18.0, 10.0])
                        .min_col_width(80.0)
                        .striped(false)
                        .show(ui, |ui| {
                            for heading in ["Model", "Size", "Runs with", ""] {
                                theme::eyebrow(ui, p, heading);
                            }
                            ui.end_row();
                            for entry in shown {
                                let in_use = entry.path.display().to_string() == self.saved.model;
                                ui.vertical(|ui| {
                                    ui.set_max_width(330.0);
                                    ui.add(
                                        Label::new(
                                            RichText::new(&entry.name)
                                                .font(theme::strong(13.5))
                                                .color(p.ink),
                                        )
                                        .truncate(),
                                    );
                                    ui.add(
                                        Label::new(
                                            RichText::new(entry.kind.describe())
                                                .size(12.0)
                                                .color(p.muted),
                                        )
                                        .truncate(),
                                    );
                                });
                                ui.label(
                                    RichText::new(theme::bytes(entry.bytes))
                                        .monospace()
                                        .size(12.0)
                                        .color(p.ink),
                                );
                                ui.horizontal(|ui| match &entry.kind {
                                    kind if kind.runs_in_rend() => {
                                        theme::chip(ui, p, "Rend engine", Tone::Good);
                                        theme::chip(ui, p, "External", Tone::Neutral);
                                    }
                                    ModelKind::Model { .. } => {
                                        theme::chip(ui, p, "External engine only", Tone::Neutral);
                                    }
                                    ModelKind::Invalid(_) => {
                                        theme::chip(ui, p, "Can't run", Tone::Bad);
                                    }
                                });
                                ui.horizontal(|ui| {
                                    if in_use {
                                        theme::chip(ui, p, "In use", Tone::Good);
                                    } else if entry.kind.is_model()
                                        && theme::button(ui, "Use", running.is_none()).clicked()
                                    {
                                        action = Some(Action::Use(entry.path.clone()));
                                    }
                                    let deletable = running.as_deref()
                                        != Some(entry.path.display().to_string().as_str());
                                    if deletable && theme::danger(ui, p, "Delete…").clicked() {
                                        action = Some(Action::AskDelete(entry.path.clone()));
                                    }
                                });
                                ui.end_row();
                            }
                        });
                    if let Some(path) = &self.delete_confirm {
                        let name = path
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_default();
                        let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
                        egui::Frame::new()
                            .fill(p.well)
                            .stroke(egui::Stroke::new(1.0, p.bad))
                            .corner_radius(egui::CornerRadius::same(8))
                            .inner_margin(egui::Margin::symmetric(12, 10))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(
                                        RichText::new(format!(
                                            "Delete {name}? This frees {} and can't be undone.",
                                            theme::bytes(size)
                                        ))
                                        .color(p.ink),
                                    );
                                    if theme::danger(ui, p, "Delete file").clicked() {
                                        action = Some(Action::Delete(path.clone()));
                                    }
                                    if theme::button(ui, "Keep it", true).clicked() {
                                        action = Some(Action::KeepFile);
                                    }
                                });
                            });
                    }
                });
                self.curated_card(ui, p, &dir, &mut action);
            });
        if let Some(action) = action {
            self.apply_models_action(action);
        }
    }

    fn curated_card(&self, ui: &mut Ui, p: &Palette, dir: &Path, action: &mut Option<Action>) {
        let curated = dir.join(model_download::NAME);
        let downloaded = std::fs::metadata(&curated)
            .map(|m| m.len() == model_download::SIZE)
            .unwrap_or(false);
        let in_use = curated.display().to_string() == self.saved.model;
        theme::card(ui, p, |ui| {
            two_columns(
                ui,
                290.0,
                |ui| {
                    theme::eyebrow(ui, p, "Get a model");
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new("Qwen2.5 0.5B Instruct · Q3_K_M")
                                .font(theme::strong(14.5))
                                .color(p.ink),
                        );
                        if self.download.is_some() {
                            theme::chip(ui, p, "Downloading", Tone::Neutral);
                        } else if downloaded {
                            theme::chip(ui, p, "Downloaded · verified", Tone::Good);
                        }
                    });
                    ui.label(
                        RichText::new(format!(
                            "From {} · revision {} · {} · SHA-256 {}…{}",
                            model_download::SOURCE,
                            &model_download::REVISION[..12],
                            theme::bytes(model_download::SIZE),
                            &model_download::SHA256[..8],
                            &model_download::SHA256[model_download::SHA256.len() - 6..],
                        ))
                        .size(12.0)
                        .color(p.ink2),
                    );
                    theme::help(
                        ui,
                        p,
                        "Runs in the Rend engine and the external engine. More curated models will appear here.",
                    );
                    if let Some(done) = self.download_progress() {
                        let share = done as f32 / model_download::SIZE as f32;
                        ui.add(
                            egui::ProgressBar::new(share)
                                .fill(p.accent)
                                .desired_height(8.0),
                        );
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(format!(
                                    "{} of {} · checked when complete",
                                    theme::bytes(done),
                                    theme::bytes(model_download::SIZE)
                                ))
                                .size(12.0)
                                .color(p.ink2),
                            );
                            if theme::button(ui, "Cancel download", true).clicked() {
                                *action = Some(Action::CancelDownload);
                            }
                        });
                    } else if downloaded {
                        if in_use {
                            theme::chip(ui, p, "In use", Tone::Good);
                        } else if theme::button(ui, "Use this model", self.chat.is_none()).clicked()
                        {
                            *action = Some(Action::Use(curated.clone()));
                        }
                    } else if theme::primary(
                        ui,
                        p,
                        &format!("Download {}", theme::bytes(model_download::SIZE)),
                        true,
                    )
                    .clicked()
                    {
                        *action = Some(Action::Download);
                    }
                },
                |ui| {
                    theme::well(ui, p, |ui| {
                        theme::eyebrow(ui, p, "Memory, measured on one Windows PC");
                        theme::kv(
                            ui,
                            p,
                            &[
                                ("External engine", "585 MiB peak".into()),
                                ("Rend engine", "fit a 12 MiB limit".into()),
                            ],
                        );
                        theme::help(
                            ui,
                            p,
                            "Measured 24–25 Sep 2026. The Rend engine is far slower: a few seconds per token.",
                        );
                    });
                },
            );
        });
    }

    fn apply_models_action(&mut self, action: Action) {
        match action {
            Action::Use(path) => self.use_model(&path),
            Action::AskDelete(path) => self.delete_confirm = Some(path),
            Action::KeepFile => self.delete_confirm = None,
            Action::Delete(path) => {
                self.delete_confirm = None;
                match std::fs::remove_file(&path) {
                    Ok(()) => {
                        if path.display().to_string() == self.saved.model {
                            self.saved.model.clear();
                        }
                        self.say(
                            format!(
                                "Deleted {}.",
                                path.file_name()
                                    .map(|n| n.to_string_lossy().into_owned())
                                    .unwrap_or_default()
                            ),
                            Tone::Good,
                        );
                    }
                    Err(error) => self.say(format!("Couldn't delete the file: {error}"), Tone::Bad),
                }
                self.rescan();
            }
            Action::Pick => self.pick_model_file(),
            Action::ShowFolder => {
                let dir = PathBuf::from(&self.saved.models_dir);
                let result = std::fs::create_dir_all(&dir)
                    .and_then(|()| library::open_in_file_manager(&dir));
                if let Err(error) = result {
                    self.say(format!("Couldn't open the folder: {error}"), Tone::Bad);
                }
            }
            Action::Download => self.start_download(),
            Action::CancelDownload => self.cancel_download(),
        }
    }
}
