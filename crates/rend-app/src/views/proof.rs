//! Proof: a live answer inside a memory limit, shown as the limit and the
//! measured peak. The capacity ratio is secondary and always explained.

use super::two_columns;
use crate::library::ModelKind;
use crate::proof_run::{self, PROMPT};
use crate::store::{Outcome, ProofRecord, View};
use crate::system;
use crate::theme::{self, Gauge, Palette, Part, Tone};
use crate::RendApp;
use eframe::egui::{self, CornerRadius, RichText, Sense, Ui, Vec2};
use rend_core::proof::Status;
use std::path::PathBuf;

enum Action {
    Run,
    Stop,
    Retry(u32),
    Copied,
    Save(Box<ProofRecord>),
    GoModels,
    FileCheck,
    GraphicsCheck,
    PickExperts,
    ExpertCheck,
}

const LIMITS: [(u32, &str); 4] = [(8, "8"), (16, "16"), (32, "32"), (64, "64 MiB")];

impl RendApp {
    pub(crate) fn proof_view(&mut self, ui: &mut Ui, p: &Palette) {
        let mut action = None;
        let compatible = self.selected_kind().is_some_and(ModelKind::runs_in_rend);
        let running = self.proof_job.is_some();
        egui::ScrollArea::vertical()
            .auto_shrink(false)
            .show(ui, |ui| {
                self.notice_bar(ui, p);
                theme::title(
                    ui,
                    p,
                    "Proof",
                    if self.machine.enforces_limits {
                        "Rend answers a short prompt inside a memory limit in a separate process. Windows enforces the limit and measures the whole process."
                    } else {
                        "Rend answers a short prompt inside a memory limit in a separate process. This system can't enforce the limit yet, so results show Rend's own count."
                    },
                );
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Memory limit").color(p.ink2));
                    ui.add_enabled_ui(!running, |ui| {
                        theme::seg(ui, p, &mut self.saved.proof_limit_mib, &LIMITS);
                    });
                    if let Some(job) = &self.proof_job {
                        ui.spinner();
                        ui.label(RichText::new(&job.stage).color(p.ink2));
                        if theme::danger(ui, p, "Stop test").clicked() {
                            action = Some(Action::Stop);
                        }
                    } else if theme::primary(ui, p, "Run test · about a minute", compatible)
                        .on_disabled_hover_text("Choose a Qwen2 model in Models first.")
                        .clicked()
                    {
                        action = Some(Action::Run);
                    }
                });
                ui.add_space(4.0);
                if !compatible && self.saved.history.is_empty() {
                    let model_chosen = self.selected_kind().is_some_and(ModelKind::is_model);
                    super::empty_state(
                        ui,
                        p,
                        if model_chosen {
                            "Proof needs a Qwen2 model"
                        } else {
                            "Choose a model first"
                        },
                        "Proof runs Rend's own engine, which works with Qwen2 models such as the verified Qwen2.5 0.5B download.",
                        |ui| {
                            if theme::primary(ui, p, "Open Models", true).clicked() {
                                action = Some(Action::GoModels);
                            }
                        },
                    );
                } else if let Some(record) = self.saved.history.last() {
                    let same_limit = self
                        .saved
                        .history
                        .iter()
                        .filter(|r| r.limit_mib == record.limit_mib)
                        .count();
                    let (mut left, mut right) = (None, None);
                    two_columns(
                        ui,
                        300.0,
                        |ui| result_card(ui, p, record, &mut left),
                        |ui| measured_card(ui, p, record, same_limit, &mut right),
                    );
                    action = left.or(right).or(action.take());
                } else {
                    theme::card(ui, p, |ui| {
                        ui.label(
                            RichText::new("No test yet")
                                .font(theme::strong(16.0))
                                .color(p.ink),
                        );
                        ui.label(
                            RichText::new(format!(
                                "Proof completes the prompt “{PROMPT}” with Rend's engine inside the limit you choose, in a separate process, then shows the peak memory and where it went."
                            ))
                            .color(p.ink2),
                        );
                    });
                }
                ui.add_space(4.0);
                let history_width = (ui.available_width() * 0.56).max(300.0);
                two_columns(
                    ui,
                    history_width,
                    |ui| {
                        theme::card(ui, p, |ui| {
                            ui.horizontal(|ui| {
                                theme::eyebrow(ui, p, "Graphics memory");
                                theme::chip(ui, p, "No test on this PC", Tone::Neutral);
                            });
                            theme::help(
                                ui,
                                p,
                                "Rend doesn't manage graphics-card memory yet, so it reports nothing instead of guessing.",
                            );
                        });
                    },
                    |ui| {
                        theme::card(ui, p, |ui| {
                            theme::eyebrow(ui, p, "Recent runs · peak against each limit");
                            if self.saved.history.is_empty() {
                                theme::help(ui, p, "Runs appear here, including the ones that didn't fit.");
                            } else {
                                history(ui, p, &self.saved.history);
                            }
                        });
                    },
                );
                ui.add_space(4.0);
                egui::CollapsingHeader::new(
                    RichText::new("Advanced: file check and structural tests").color(p.ink2),
                )
                .id_salt("proof_advanced")
                .show(ui, |ui| {
                    theme::help(
                        ui,
                        p,
                        "These checks read files through a small buffer. They test Rend's bookkeeping, not whether a model runs or how fast it is.",
                    );
                    ui.horizontal_wrapped(|ui| {
                        if theme::button(ui, "Run file check on the chosen model", true).clicked() {
                            action = Some(Action::FileCheck);
                        }
                        if theme::button(ui, "Run graphics memory check", true).clicked() {
                            action = Some(Action::GraphicsCheck);
                        }
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Expert files").color(p.ink2));
                        ui.add(
                            egui::TextEdit::singleline(&mut self.expert_dir)
                                .hint_text("Folder of expert files")
                                .desired_width(260.0),
                        );
                        if theme::button(ui, "Choose…", true).clicked() {
                            action = Some(Action::PickExperts);
                        }
                        theme::seg(
                            ui,
                            p,
                            &mut self.moe_dense,
                            &[(false, "MoE Default"), (true, "MoE Dense")],
                        );
                        if theme::button(ui, "Run expert check", !self.expert_dir.is_empty())
                            .clicked()
                        {
                            action = Some(Action::ExpertCheck);
                        }
                    });
                    theme::help(
                        ui,
                        p,
                        "Default keeps up to 2 expert files in memory, Dense up to 3, under the same budget. No model runs.",
                    );
                    if let Some(result) = &self.structural {
                        theme::well(ui, p, |ui| {
                            let label = match result.status {
                                Status::Unsupported => "Not available",
                                Status::Red => "Incomplete",
                                _ => "File check only",
                            };
                            theme::chip(ui, p, label, Tone::Neutral);
                            ui.label(RichText::new(result.markdown()).size(12.5).color(p.ink2));
                        });
                    }
                });
            });
        if let Some(action) = action {
            self.apply_proof_action(action);
        }
    }

    fn apply_proof_action(&mut self, action: Action) {
        match action {
            Action::Run => self.run_live_proof(),
            Action::Stop => {
                if let Some(job) = &self.proof_job {
                    job.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
            Action::Retry(limit) => {
                self.saved.proof_limit_mib = limit;
                self.run_live_proof();
            }
            Action::Copied => self.say("Copied the summary.", Tone::Good),
            Action::Save(record) => self.save_report(&record),
            Action::GoModels => self.go(View::Models),
            Action::FileCheck => self.run_structural(false),
            Action::GraphicsCheck => self.run_structural(true),
            Action::PickExperts => {
                if let Some(dir) = rfd::FileDialog::new()
                    .set_title("Choose a folder of expert files")
                    .pick_folder()
                {
                    self.expert_dir = dir.display().to_string();
                }
            }
            Action::ExpertCheck => {
                let mode = if self.moe_dense {
                    rend_core::proof::ExpertMode::Dense
                } else {
                    rend_core::proof::ExpertMode::Default
                };
                match rend_core::proof::experts(
                    std::path::Path::new(&self.expert_dir),
                    1024 * 1024,
                    mode,
                ) {
                    Ok(result) => {
                        self.say(
                            format!(
                                "Read {} expert files; at most {} were held at once. No model ran.",
                                result.loaded, result.hot_peak
                            ),
                            Tone::Neutral,
                        );
                        self.structural = Some(result.capacity);
                    }
                    Err(error) => self.say(format!("The expert check failed: {error}"), Tone::Bad),
                }
            }
        }
    }

    fn save_report(&mut self, record: &ProofRecord) {
        let mut dialog = rfd::FileDialog::new()
            .set_title("Save Proof report")
            .add_filter("JSON report", &["json"])
            .set_file_name(format!("rend-proof-{}.json", record.when));
        let reports = PathBuf::from(&self.saved.reports_dir);
        if reports.is_dir() {
            dialog = dialog.set_directory(&reports);
        } else if let Some(documents) = system::documents_dir().filter(|d| d.is_dir()) {
            dialog = dialog.set_directory(documents);
        }
        let Some(path) = dialog.save_file() else {
            return;
        };
        let result = path
            .parent()
            .map_or(Ok(()), std::fs::create_dir_all)
            .and_then(|()| std::fs::write(&path, proof_run::report_json(record)));
        match result {
            Ok(()) => self.say(
                format!("Saved the report to {}.", path.display()),
                Tone::Good,
            ),
            Err(error) => self.say(format!("Couldn't save the report: {error}"), Tone::Bad),
        }
    }
}

fn parts(p: &Palette, record: &ProofRecord) -> Vec<Part> {
    let mut parts = vec![
        Part {
            label: "Model parts",
            color: p.weights,
            bytes: record.weights,
            hatched: false,
        },
        Part {
            label: "Working memory",
            color: p.activations,
            bytes: record.activations,
            hatched: false,
        },
        Part {
            label: "Conversation",
            color: p.kv,
            bytes: record.kv,
            hatched: false,
        },
    ];
    if record.enforced {
        parts.push(Part {
            label: "Not tracked by Rend",
            color: p.hatch,
            bytes: record.untracked(),
            hatched: true,
        });
    }
    parts
}

fn result_card(ui: &mut Ui, p: &Palette, record: &ProofRecord, action: &mut Option<Action>) {
    let limit = u64::from(record.limit_mib) * 1024 * 1024;
    let now = system::now();
    theme::card(ui, p, |ui| {
        ui.horizontal(|ui| {
            match (record.outcome, record.enforced) {
                (Outcome::Fit, true) => {
                    theme::chip(ui, p, "Fit inside the limit", Tone::Good);
                    theme::chip(ui, p, "Live test · enforced by Windows", Tone::Neutral);
                }
                (Outcome::Fit, false) => {
                    theme::chip(ui, p, "Tracked by Rend only", Tone::Warn);
                    theme::chip(ui, p, "Live test", Tone::Neutral);
                }
                (Outcome::DidNotFit, _) => {
                    theme::chip(ui, p, "Didn't fit", Tone::Bad);
                }
                (Outcome::Failed, _) => {
                    theme::chip(ui, p, "Test failed", Tone::Bad);
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new(system::ago(record.when, now))
                        .size(12.0)
                        .color(p.muted),
                );
            });
        });
        let (verdict, detail) = match (record.outcome, record.enforced) {
            (Outcome::Fit, true) => (
                format!("The answer fit inside a {} MiB limit.", record.limit_mib),
                format!(
                    "Rend read the {} model from disk in pieces. The whole process used at most {} at once.",
                    theme::bytes(record.model_bytes),
                    theme::bytes(record.peak().unwrap_or(0))
                ),
            ),
            (Outcome::Fit, false) => (
                format!(
                    "The answer stayed inside Rend's {} MiB count.",
                    record.limit_mib
                ),
                "This system can't enforce the limit yet, so the whole app may have used more. This isn't a full proof.".into(),
            ),
            (Outcome::DidNotFit, true) => (
                format!("The answer needed more than {} MiB.", record.limit_mib),
                "Windows stopped the test process at the limit. Nothing else on your PC was affected.".into(),
            ),
            (Outcome::DidNotFit, false) => (
                format!("The answer needed more than {} MiB.", record.limit_mib),
                "Rend's engine refused to go over its count and stopped.".into(),
            ),
            (Outcome::Failed, _) => ("The test couldn't run.".into(), record.detail.clone()),
        };
        ui.label(
            RichText::new(verdict)
                .font(theme::strong(20.0))
                .color(p.ink),
        );
        ui.label(RichText::new(detail).color(p.ink2));
        if record.outcome == Outcome::Failed {
            return;
        }
        theme::gauge(
            ui,
            p,
            &Gauge {
                limit,
                peak: record.peak().unwrap_or(limit),
                now: None,
                over: record.outcome == Outcome::DidNotFit,
                labels: true,
            },
        );
        if record.outcome == Outcome::DidNotFit {
            let next = (record.limit_mib * 2).min(128);
            if theme::primary(ui, p, &format!("Run again at {next} MiB"), true).clicked() {
                *action = Some(Action::Retry(next));
            }
            return;
        }
        let parts = parts(p, record);
        theme::eyebrow(
            ui,
            p,
            &format!(
                "Where the {} went",
                theme::bytes(record.peak().unwrap_or(0))
            ),
        );
        theme::split(ui, p, &parts);
        theme::legend(ui, p, &parts, 2);
        if let Some(peak) = record.peak().filter(|peak| *peak > 0) {
            theme::well(ui, p, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "{:.0}× capacity ratio",
                            record.model_bytes as f64 / peak as f64
                        ))
                        .monospace()
                        .size(14.0)
                        .color(p.ink),
                    );
                    ui.label(
                        RichText::new(format!(
                            "The {} model file divided by the {} peak. It doesn't mean faster answers or more RAM.",
                            theme::bytes(record.model_bytes),
                            theme::bytes(peak)
                        ))
                        .size(12.5)
                        .color(p.ink2),
                    );
                });
            });
        }
        if !record.answer.is_empty() {
            theme::help(
                ui,
                p,
                &format!("Prompt “{PROMPT}” · answer “{}”", record.answer.trim()),
            );
        }
    });
}

fn measured_card(
    ui: &mut Ui,
    p: &Palette,
    record: &ProofRecord,
    same_limit: usize,
    action: &mut Option<Action>,
) {
    theme::card(ui, p, |ui| {
        theme::eyebrow(ui, p, "How it was measured");
        let mut name = record.model_name.clone();
        if name.chars().count() > 24 {
            name = name.chars().take(23).collect::<String>() + "…";
        }
        let fingerprint = if record.model_sha256.len() > 10 {
            format!(
                "sha256 {}…{}",
                &record.model_sha256[..6],
                &record.model_sha256[record.model_sha256.len() - 4..]
            )
        } else {
            "–".into()
        };
        theme::kv(
            ui,
            p,
            &[
                (
                    "Test",
                    if record.tokens == 0 {
                        "Stopped before the first token".into()
                    } else {
                        format!("Live answer, {} tokens", record.tokens)
                    },
                ),
                (
                    "Limit",
                    if record.enforced {
                        format!("{} MiB, Job Object", record.limit_mib)
                    } else {
                        format!("{} MiB, Rend's count", record.limit_mib)
                    },
                ),
                (
                    "Peak, whole process",
                    record
                        .process_peak
                        .map(theme::bytes)
                        .unwrap_or_else(|| "Not measured here".into()),
                ),
                (
                    "Peak, Rend's count",
                    record
                        .owner_peak
                        .map(theme::bytes)
                        .unwrap_or_else(|| "–".into()),
                ),
                (
                    "Answer time",
                    if record.seconds > 0.0 {
                        format!("{:.0} s", record.seconds)
                    } else {
                        "–".into()
                    },
                ),
                ("Model", name),
                ("Fingerprint", fingerprint),
                ("This PC", record.machine.clone()),
                ("Runs at this limit", same_limit.to_string()),
            ],
        );
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if theme::button(ui, "Copy summary", true).clicked() {
                ui.ctx().copy_text(proof_run::summary(record));
                *action = Some(Action::Copied);
            }
            if theme::button(ui, "Save report…", true).clicked() {
                *action = Some(Action::Save(Box::new(record.clone())));
            }
        });
    });
}

fn history(ui: &mut Ui, p: &Palette, records: &[ProofRecord]) {
    let now = system::now();
    egui::Grid::new("proof_history")
        .num_columns(5)
        .spacing([12.0, 6.0])
        .show(ui, |ui| {
            for record in records.iter().rev().take(6) {
                ui.label(
                    RichText::new(format!("{} MiB", record.limit_mib))
                        .monospace()
                        .size(12.0)
                        .color(p.ink),
                );
                let (word, color) = match record.outcome {
                    Outcome::Fit if record.enforced => ("Fit", p.ok),
                    Outcome::Fit => ("Fit (Rend's count)", p.warn),
                    Outcome::DidNotFit => ("Didn't fit", p.bad),
                    Outcome::Failed => ("Failed", p.bad),
                };
                ui.label(RichText::new(word).size(12.0).color(color));
                let (rect, _) = ui.allocate_exact_size(Vec2::new(110.0, 6.0), Sense::hover());
                ui.painter()
                    .rect_filled(rect, CornerRadius::same(3), p.well);
                let share = match (record.outcome, record.peak()) {
                    (Outcome::DidNotFit, _) => 1.0,
                    (_, Some(peak)) => {
                        (peak as f32 / (u64::from(record.limit_mib) * 1_048_576) as f32).min(1.0)
                    }
                    _ => 0.0,
                };
                let mut fill = rect;
                fill.set_width(rect.width() * share);
                let fill_color = if record.outcome == Outcome::DidNotFit {
                    p.bad
                } else {
                    p.accent
                };
                ui.painter()
                    .rect_filled(fill, CornerRadius::same(3), fill_color);
                ui.label(
                    RichText::new(match (record.outcome, record.peak()) {
                        (Outcome::DidNotFit, _) => "over".to_owned(),
                        (_, Some(peak)) => theme::bytes(peak),
                        _ => "–".to_owned(),
                    })
                    .monospace()
                    .size(12.0)
                    .color(p.ink),
                );
                ui.label(
                    RichText::new(system::ago(record.when, now))
                        .size(12.0)
                        .color(p.muted),
                );
                ui.end_row();
            }
        });
}
