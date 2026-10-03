//! Settings: six groups, each saying what it affects. Changes save as they
//! are made. Nothing here needs a terminal.

use crate::store::{ThemeChoice, View};
use crate::system;
use crate::theme::{self, Palette, Tone};
use crate::{library, RendApp};
use eframe::egui::{self, RichText, Ui};
use rend_core::{license, paths};
use std::path::{Path, PathBuf};

const SILENT_BOOST: bool = cfg!(target_os = "linux");

enum Action {
    Theme,
    Zoom(f32),
    PickEngine,
    AutoEngine,
    #[cfg(windows)]
    InstallEngine,
    #[cfg(windows)]
    CancelEngine,
    ApplyBoost,
    PickWatch,
    ImportLicense,
    PickModels,
    PickReports,
    ShowModels,
    RestartGuide,
}

fn license_path() -> PathBuf {
    std::env::var_os("REND_LICENSE_FILE")
        .map(PathBuf::from)
        .unwrap_or_else(|| paths::config_dir().join("entitlement.license"))
}

fn path_row(ui: &mut Ui, p: &Palette, label: &str, value: &str) -> bool {
    let mut clicked = false;
    ui.horizontal(|ui| {
        ui.add_sized(
            [70.0, 20.0],
            egui::Label::new(RichText::new(label).color(p.ink2)),
        );
        ui.add_sized(
            [ui.available_width() - 90.0, 20.0],
            egui::Label::new(RichText::new(value).monospace().size(11.5).color(p.ink)).truncate(),
        );
        clicked = theme::button(ui, "Choose…", true).clicked();
    });
    clicked
}

impl RendApp {
    pub(crate) fn settings_view(&mut self, ui: &mut Ui, p: &Palette) {
        let mut action = None;
        egui::ScrollArea::vertical()
            .auto_shrink(false)
            .show(ui, |ui| {
                self.notice_bar(ui, p);
                theme::title(ui, p, "Settings", "Changes are saved as you make them.");
                ui.columns(2, |columns| {
                    let (left, right) = columns.split_at_mut(1);
                    let (left, right) = (&mut left[0], &mut right[0]);
                    left.spacing_mut().item_spacing.y = 12.0;
                    right.spacing_mut().item_spacing.y = 12.0;

                    theme::card(left, p, |ui| {
                        theme::eyebrow(ui, p, "Appearance");
                        ui.horizontal(|ui| {
                            ui.add_sized([96.0, 20.0], egui::Label::new(RichText::new("Theme").color(p.ink2)));
                            if theme::seg(
                                ui,
                                p,
                                &mut self.saved.theme,
                                &[
                                    (ThemeChoice::System, "System"),
                                    (ThemeChoice::Dark, "Dark"),
                                    (ThemeChoice::Light, "Light"),
                                ],
                            ) {
                                action = Some(Action::Theme);
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.add_sized([96.0, 20.0], egui::Label::new(RichText::new("Text size").color(p.ink2)));
                            let mut zoom = (self.zoom * 100.0).round() / 100.0;
                            if theme::seg(
                                ui,
                                p,
                                &mut zoom,
                                &[(1.0, "100%"), (1.15, "115%"), (1.3, "130%")],
                            ) {
                                action = Some(Action::Zoom(zoom));
                            }
                        });
                        theme::help(
                            ui,
                            p,
                            &format!(
                                "{} and {} also change the text size.",
                                theme::shortcut("+"),
                                theme::shortcut("−")
                            ),
                        );
                    });

                    theme::card(left, p, |ui| {
                        theme::eyebrow(ui, p, "Engines");
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Rend engine").font(theme::strong(13.5)).color(p.ink));
                            theme::chip(ui, p, "Built in", Tone::Good);
                            theme::chip(ui, p, "Experimental", Tone::Neutral);
                        });
                        theme::help(
                            ui,
                            p,
                            "Runs Qwen2 models inside a memory limit. Slow: a few seconds per token.",
                        );
                        ui.separator();
                        let engine = library::external_engine(&self.saved.external_engine);
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("External engine").font(theme::strong(13.5)).color(p.ink));
                            match &engine {
                                Some(path) => theme::chip(
                                    ui,
                                    p,
                                    &format!(
                                        "Ready · {}",
                                        path.file_name()
                                            .map(|n| n.to_string_lossy().into_owned())
                                            .unwrap_or_default()
                                    ),
                                    Tone::Good,
                                ),
                                None => theme::chip(ui, p, "Not set up", Tone::Neutral),
                            };
                        });
                        theme::help(ui, p, "llama.cpp. Faster, but its memory isn't managed by Rend.");
                        #[cfg(windows)]
                        {
                            if self.engine_setup.is_some() {
                                let done = std::fs::metadata(crate::engine_download::partial_path())
                                    .map(|m| m.len())
                                    .unwrap_or(0);
                                ui.add(
                                    egui::ProgressBar::new(
                                        done as f32 / crate::engine_download::SIZE as f32,
                                    )
                                    .fill(p.accent)
                                    .desired_height(8.0),
                                );
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(format!(
                                            "{} of {} · checked before install",
                                            theme::bytes(done),
                                            theme::bytes(crate::engine_download::SIZE)
                                        ))
                                        .size(12.0)
                                        .color(p.ink2),
                                    );
                                    if theme::button(ui, "Cancel", true).clicked() {
                                        action = Some(Action::CancelEngine);
                                    }
                                });
                            } else {
                                let installed = crate::engine_download::is_installed();
                                let label = if installed {
                                    "Check again"
                                } else {
                                    "Get llama.cpp (19 MB, verified)"
                                };
                                if theme::button(ui, label, true).clicked() {
                                    action = Some(Action::InstallEngine);
                                }
                                theme::help(
                                    ui,
                                    p,
                                    &format!(
                                        "From ggml-org/llama.cpp release {}, checked against SHA-256 {}…",
                                        crate::engine_download::RELEASE,
                                        &crate::engine_download::SHA256[..12]
                                    ),
                                );
                            }
                        }
                        ui.horizontal(|ui| {
                            if theme::button(ui, "Choose engine file…", true).clicked() {
                                action = Some(Action::PickEngine);
                            }
                            if !self.saved.external_engine.is_empty()
                                && theme::ghost(ui, p, "Use automatic detection").clicked()
                            {
                                action = Some(Action::AutoEngine);
                            }
                        });
                    });

                    theme::card(left, p, |ui| {
                        theme::eyebrow(ui, p, "License");
                        let imported = license_path().exists();
                        ui.horizontal(|ui| {
                            if imported {
                                ui.label(RichText::new("License file imported").font(theme::strong(13.5)).color(p.ink));
                                theme::chip(ui, p, "Unverified", Tone::Warn);
                            } else {
                                ui.label(RichText::new("No license imported").font(theme::strong(13.5)).color(p.ink));
                            }
                        });
                        theme::help(
                            ui,
                            p,
                            "License files aren't signature-checked yet, so importing one doesn't unlock anything.",
                        );
                        if theme::button(ui, "Import license file…", true).clicked() {
                            action = Some(Action::ImportLicense);
                        }
                    });

                    theme::card(right, p, |ui| {
                        theme::eyebrow(ui, p, "Chat");
                        ui.horizontal(|ui| {
                            ui.add_sized([110.0, 20.0], egui::Label::new(RichText::new("Answer length").color(p.ink2)));
                            theme::seg(
                                ui,
                                p,
                                &mut self.saved.answer_tokens,
                                &[(128, "128"), (256, "256"), (512, "512 tokens")],
                            );
                        });
                        ui.horizontal(|ui| {
                            ui.add_sized([110.0, 20.0], egui::Label::new(RichText::new("Creativity").color(p.ink2)));
                            ui.add(
                                egui::Slider::new(&mut self.saved.temperature, 0.0..=1.5)
                                    .step_by(0.1)
                                    .fixed_decimals(1),
                            );
                        });
                        theme::help(
                            ui,
                            p,
                            "Creativity affects the external engine only. The Rend engine always picks the most likely word.",
                        );
                        ui.horizontal(|ui| {
                            ui.add_sized([110.0, 20.0], egui::Label::new(RichText::new("External memory").color(p.ink2)));
                            theme::seg(
                                ui,
                                p,
                                &mut self.saved.less_memory,
                                &[(true, "Use less memory"), (false, "Balanced")],
                            );
                        });
                        theme::help(
                            ui,
                            p,
                            "Use less memory gives the external engine a shorter context (the laptop-8g profile). Balanced doubles it.",
                        );
                    });

                    theme::card(right, p, |ui| {
                        theme::eyebrow(ui, p, "Silent Boost");
                        ui.horizontal(|ui| {
                            theme::toggle(ui, p, &mut self.boost_enabled, SILENT_BOOST, "Silent Boost");
                            ui.label(
                                RichText::new(if self.boost_enabled { "On" } else { "Off" })
                                    .font(theme::strong(13.5))
                                    .color(p.ink),
                            );
                            if !SILENT_BOOST {
                                theme::chip(
                                    ui,
                                    p,
                                    &format!("Not available on {} yet", self.machine.os),
                                    Tone::Warn,
                                );
                            } else if theme::button(ui, "Apply", true).clicked() {
                                action = Some(Action::ApplyBoost);
                            }
                        });
                        theme::help(
                            ui,
                            p,
                            "On Linux, Silent Boost asks the system to read files that open apps are using. It's off until you turn it on, and you can stop it at any time.",
                        );
                        if SILENT_BOOST
                            && path_row(
                                ui,
                                p,
                                "Watch",
                                if self.saved.watch_dir.is_empty() {
                                    "No folder chosen"
                                } else {
                                    &self.saved.watch_dir
                                },
                            )
                        {
                            action = Some(Action::PickWatch);
                        }
                    });

                    theme::card(right, p, |ui| {
                        theme::eyebrow(ui, p, "Folders and setup");
                        if path_row(ui, p, "Models", &self.saved.models_dir) {
                            action = Some(Action::PickModels);
                        }
                        if path_row(ui, p, "Reports", &self.saved.reports_dir) {
                            action = Some(Action::PickReports);
                        }
                        ui.horizontal(|ui| {
                            if theme::button(ui, "Show models folder", true).clicked() {
                                action = Some(Action::ShowModels);
                            }
                            if theme::ghost(ui, p, "Restart setup guide").clicked() {
                                action = Some(Action::RestartGuide);
                            }
                        });
                    });
                });
            });
        if let Some(action) = action {
            self.apply_settings_action(ui.ctx(), action);
        }
    }

    fn apply_settings_action(&mut self, ctx: &egui::Context, action: Action) {
        match action {
            Action::Theme => self.apply_theme(ctx),
            Action::Zoom(zoom) => {
                ctx.set_zoom_factor(zoom);
                self.zoom = zoom;
            }
            Action::PickEngine => {
                let mut dialog = rfd::FileDialog::new().set_title("Choose the llama.cpp engine");
                if cfg!(windows) {
                    dialog = dialog.add_filter("Programs", &["exe"]);
                }
                if let Some(path) = dialog.pick_file() {
                    self.saved.external_engine = path.display().to_string();
                    self.say(
                        format!("Chat will use {} as the external engine.", path.display()),
                        Tone::Good,
                    );
                }
            }
            Action::AutoEngine => self.saved.external_engine.clear(),
            #[cfg(windows)]
            Action::InstallEngine => self.install_engine(),
            #[cfg(windows)]
            Action::CancelEngine => {
                if let Some(setup) = &self.engine_setup {
                    setup
                        .cancel
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
            Action::ApplyBoost => self.apply_boost(),
            Action::PickWatch => {
                if let Some(dir) = rfd::FileDialog::new()
                    .set_title("Choose a folder for Silent Boost to watch")
                    .pick_folder()
                {
                    self.saved.watch_dir = dir.display().to_string();
                }
            }
            Action::ImportLicense => {
                if let Some(file) = rfd::FileDialog::new()
                    .set_title("Import a license file")
                    .pick_file()
                {
                    match license::import_unverified(&file, &license_path()) {
                        Ok(()) => self.say(
                            "Imported. It isn't signature-checked yet, so it doesn't unlock anything.",
                            Tone::Warn,
                        ),
                        Err(error) => self.say(format!("Couldn't import it: {error}"), Tone::Bad),
                    }
                }
            }
            Action::PickModels => {
                if let Some(dir) = rfd::FileDialog::new()
                    .set_title("Choose the models folder")
                    .pick_folder()
                {
                    self.saved.models_dir = dir.display().to_string();
                    self.rescan();
                }
            }
            Action::PickReports => {
                if let Some(dir) = rfd::FileDialog::new()
                    .set_title("Choose where Proof reports are saved")
                    .pick_folder()
                {
                    self.saved.reports_dir = dir.display().to_string();
                }
            }
            Action::ShowModels => {
                let dir = PathBuf::from(&self.saved.models_dir);
                let result = std::fs::create_dir_all(&dir)
                    .and_then(|()| library::open_in_file_manager(&dir));
                if let Err(error) = result {
                    self.say(format!("Couldn't open the folder: {error}"), Tone::Bad);
                }
            }
            Action::RestartGuide => {
                self.saved.first_answer_done = false;
                self.saved.proof_done = false;
                self.go(View::Start);
            }
        }
    }

    fn apply_boost(&mut self) {
        let Some(cli) = system::cli_path() else {
            self.say(
                "Rend's command-line tool isn't next to the app, so Silent Boost can't start.",
                Tone::Bad,
            );
            return;
        };
        let mut command = std::process::Command::new(cli);
        command.args([
            "silent-boost",
            if self.boost_enabled { "start" } else { "stop" },
        ]);
        if self.boost_enabled && Path::new(&self.saved.watch_dir).is_dir() {
            command.args(["--watch-dir", &self.saved.watch_dir]);
        }
        system::hide_console(&mut command);
        match command.output() {
            Ok(output) if output.status.success() => self.say(
                if self.boost_enabled {
                    "Silent Boost is on. Measure your own task before relying on it."
                } else {
                    "Silent Boost is off."
                },
                Tone::Good,
            ),
            Ok(output) => self.say(
                format!(
                    "Silent Boost didn't change: {}",
                    String::from_utf8_lossy(&output.stderr).trim()
                ),
                Tone::Bad,
            ),
            Err(error) => self.say(format!("Silent Boost didn't change: {error}"), Tone::Bad),
        }
    }
}
