//! GenPerf: open an app with its file through Rend. Reading the file ahead
//! of time is Linux-only today; elsewhere the app still opens normally.

use crate::theme::{self, Palette, Tone};
use crate::RendApp;
use eframe::egui::{self, RichText, Ui};
use rend_core::genperf;
use std::path::{Path, PathBuf};
use std::process::Command;

const READ_AHEAD: bool = cfg!(target_os = "linux");

enum Action {
    PickProgram,
    PickFile,
    Launch,
}

/// The command line shown before launch, quoted the way a user would type it.
pub(crate) fn command_preview(program: &str, file: &str) -> String {
    let name = Path::new(program)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| program.to_owned());
    if file.trim().is_empty() {
        name
    } else {
        format!("{name} \"{}\"", file.trim())
    }
}

impl RendApp {
    pub(crate) fn genperf_view(&mut self, ui: &mut Ui, p: &Palette) {
        let mut action = None;
        egui::ScrollArea::vertical()
            .auto_shrink(false)
            .show(ui, |ui| {
                self.notice_bar(ui, p);
                theme::title(
                    ui,
                    p,
                    "GenPerf",
                    "Open an app and its file through Rend. On Linux, Rend can ask the system to read the file ahead of time. That helps only when the app is waiting on the disk.",
                );
                theme::card(ui, p, |ui| {
                    egui::Grid::new("genperf_form")
                        .num_columns(2)
                        .spacing([16.0, 12.0])
                        .show(ui, |ui| {
                            ui.label(RichText::new("App to open").color(p.ink2));
                            ui.horizontal(|ui| {
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.saved.genperf_program)
                                        .hint_text("The program to start")
                                        .desired_width(420.0),
                                );
                                if theme::button(ui, "Choose…", true).clicked() {
                                    action = Some(Action::PickProgram);
                                }
                            });
                            ui.end_row();
                            ui.label(RichText::new("File to open").color(p.ink2));
                            ui.horizontal(|ui| {
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.saved.genperf_file)
                                        .hint_text("Optional: the project, photo or video it opens")
                                        .desired_width(420.0),
                                );
                                if theme::button(ui, "Choose…", true).clicked() {
                                    action = Some(Action::PickFile);
                                }
                            });
                            ui.end_row();
                            ui.label(RichText::new("Read ahead").color(p.ink2));
                            ui.horizontal(|ui| {
                                let mut on = self.saved.genperf_prefetch && READ_AHEAD;
                                theme::toggle(ui, p, &mut on, READ_AHEAD, "Read the file ahead of time");
                                if READ_AHEAD {
                                    self.saved.genperf_prefetch = on;
                                    ui.label(
                                        RichText::new(if on { "On" } else { "Off" }).color(p.ink),
                                    );
                                } else {
                                    theme::chip(
                                        ui,
                                        p,
                                        &format!("Not available on {} yet", self.machine.os),
                                        Tone::Warn,
                                    );
                                    theme::help(ui, p, "The app still opens with your file.");
                                }
                            });
                            ui.end_row();
                            ui.label(RichText::new("Will run").color(p.ink2));
                            ui.label(
                                RichText::new(command_preview(
                                    &self.saved.genperf_program,
                                    &self.saved.genperf_file,
                                ))
                                .monospace()
                                .size(12.0)
                                .color(p.ink),
                            );
                            ui.end_row();
                        });
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        if theme::primary(
                            ui,
                            p,
                            "Launch",
                            !self.saved.genperf_program.trim().is_empty(),
                        )
                        .clicked()
                        {
                            action = Some(Action::Launch);
                        }
                        if let Some((text, tone)) = &self.genperf_status {
                            ui.label(RichText::new(text).color(tone.color(p)));
                        }
                    });
                });
                theme::card(ui, p, |ui| {
                    theme::eyebrow(ui, p, "What has been measured so far");
                    egui::Grid::new("genperf_results")
                        .num_columns(3)
                        .spacing([24.0, 8.0])
                        .show(ui, |ui| {
                            for heading in ["Test", "Off vs on", "Result"] {
                                theme::eyebrow(ui, p, heading);
                            }
                            ui.end_row();
                            for (test, ratio, result) in [
                                ("Video encode on the CPU (ffmpeg), Linux test machine", "0.993×", "No gain"),
                                ("Reading one large file, Linux test machine", "1.013×", "No reliable gain"),
                                ("Your apps and files", "–", "Not measured"),
                            ] {
                                ui.label(RichText::new(test).color(p.ink));
                                ui.label(RichText::new(ratio).monospace().color(p.ink));
                                theme::chip(ui, p, result, Tone::Neutral);
                                ui.end_row();
                            }
                        });
                    theme::help(
                        ui,
                        p,
                        "Measure your own task before relying on this. A gain counts only when it's larger than run-to-run variation.",
                    );
                });
            });
        match action {
            Some(Action::PickProgram) => {
                let mut dialog = rfd::FileDialog::new().set_title("Choose the app to open");
                if cfg!(windows) {
                    dialog = dialog.add_filter("Programs", &["exe"]);
                }
                if let Some(path) = dialog.pick_file() {
                    self.saved.genperf_program = path.display().to_string();
                }
            }
            Some(Action::PickFile) => {
                if let Some(path) = rfd::FileDialog::new()
                    .set_title("Choose the file it opens")
                    .pick_file()
                {
                    self.saved.genperf_file = path.display().to_string();
                }
            }
            Some(Action::Launch) => self.launch_workload(),
            None => {}
        }
    }

    fn launch_workload(&mut self) {
        let program = PathBuf::from(self.saved.genperf_program.trim());
        if !program.is_file() {
            self.genperf_status = Some((
                "Choose the app to open first; that path isn't a file.".into(),
                Tone::Bad,
            ));
            return;
        }
        let file = self.saved.genperf_file.trim().to_owned();
        let mut read_ahead = String::from("The file wasn't read ahead.");
        if READ_AHEAD && self.saved.genperf_prefetch && !file.is_empty() {
            read_ahead = match genperf::advise(Path::new(&file)) {
                Ok(()) => "Asked Linux to read the file ahead.".into(),
                Err(error) => format!("Reading ahead failed ({error}); the app opened anyway."),
            };
        }
        let mut command = Command::new(&program);
        if !file.is_empty() {
            command.arg(&file);
        }
        self.genperf_status = Some(match command.spawn() {
            Ok(_) => (
                format!(
                    "Launched {}. {read_ahead}",
                    command_preview(&self.saved.genperf_program, &file)
                ),
                Tone::Good,
            ),
            Err(error) => (format!("Couldn't open the app: {error}"), Tone::Bad),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_chosen_file_is_part_of_the_command() {
        // Built with the platform's own separator so the test runs everywhere.
        let program = Path::new("Apps").join("darktable.exe");
        assert_eq!(
            command_preview(&program.display().to_string(), " IMG 0412.ARW "),
            r#"darktable.exe "IMG 0412.ARW""#
        );
        let gimp = Path::new("bin").join("gimp");
        assert_eq!(command_preview(&gimp.display().to_string(), "  "), "gimp");
    }
}
