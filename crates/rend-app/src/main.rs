// Release builds are GUI-only on Windows: no console window behind the app.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod chat_run;
#[cfg(windows)]
mod engine_download;
mod library;
mod model_download;
mod proof_run;
mod store;
mod system;
mod theme;
mod views;

use chat_run::{AnswerStats, ChatEvent, ChatRun};
use eframe::egui;
use egui::{Align, Key, Layout, Margin, Modifiers, RichText};
use library::{ModelEntry, ModelKind};
use proof_run::{ProofEvent, ProofJob};
use rend_core::proof;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use store::{EngineChoice, Outcome, Saved, ThemeChoice, Turn, View};
use system::Machine;
use theme::{Palette, Tone};

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        // 1080 × 600 points fits a 1680 × 1050 screen at 150% scaling with
        // the taskbar; eframe remembers the size the user picks after that.
        viewport: egui::ViewportBuilder::default()
            .with_title("Rend")
            .with_icon(egui::IconData {
                rgba: include_bytes!("../assets/rend-64.rgba").to_vec(),
                width: 64,
                height: 64,
            })
            .with_inner_size([1080.0, 600.0])
            .with_min_inner_size([1000.0, 560.0]),
        // On first launch, open in the middle of the screen so the bottom
        // edge stays clear of the taskbar.
        centered: true,
        // Like REND_DATA_DIR and REND_MODELS_DIR: keeps a test or portable
        // profile's saved state out of the user's normal one.
        persistence_path: std::env::var_os("REND_STATE_FILE").map(PathBuf::from),
        ..Default::default()
    };
    eframe::run_native(
        "Rend",
        options,
        Box::new(|cc| Ok(Box::new(RendApp::new(cc)))),
    )
}

pub(crate) struct Download {
    rx: Receiver<Result<PathBuf, String>>,
    cancel: Arc<AtomicBool>,
    dir: PathBuf,
}

#[cfg(windows)]
pub(crate) struct EngineSetup {
    rx: Receiver<Result<PathBuf, String>>,
    cancel: Arc<AtomicBool>,
}

/// The model chosen in `saved.model`, inspected once per change.
pub(crate) struct Selected {
    path: String,
    kind: ModelKind,
    bytes: u64,
}

pub(crate) struct RendApp {
    pub(crate) saved: Saved,
    pub(crate) machine: Machine,
    pub(crate) prompt: String,
    pub(crate) notice: Option<(String, Tone)>,
    pub(crate) chat: Option<ChatRun>,
    pub(crate) last_answer: Option<AnswerStats>,
    pub(crate) library: Vec<ModelEntry>,
    pub(crate) library_scanned: Option<PathBuf>,
    pub(crate) selected: Option<Selected>,
    pub(crate) model_filter: String,
    pub(crate) delete_confirm: Option<PathBuf>,
    pub(crate) download: Option<Download>,
    #[cfg(windows)]
    pub(crate) engine_setup: Option<EngineSetup>,
    pub(crate) proof_job: Option<ProofJob>,
    pub(crate) structural: Option<proof::Proof>,
    pub(crate) expert_dir: String,
    pub(crate) moe_dense: bool,
    pub(crate) genperf_status: Option<(String, Tone)>,
    pub(crate) boost_enabled: bool,
    pub(crate) renaming: Option<(usize, String)>,
    pub(crate) zoom: f32,
}

impl Default for RendApp {
    fn default() -> Self {
        Self {
            saved: Saved::default(),
            machine: Machine::detect(),
            prompt: String::new(),
            notice: None,
            chat: None,
            last_answer: None,
            library: Vec::new(),
            library_scanned: None,
            selected: None,
            model_filter: String::new(),
            delete_confirm: None,
            download: None,
            #[cfg(windows)]
            engine_setup: None,
            proof_job: None,
            structural: None,
            expert_dir: String::new(),
            moe_dense: false,
            genperf_status: None,
            boost_enabled: false,
            renaming: None,
            zoom: 1.0,
        }
    }
}

impl RendApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        theme::install_fonts(&cc.egui_ctx);
        theme::apply(&cc.egui_ctx);
        let saved: Saved = cc
            .storage
            .and_then(|storage| eframe::get_value(storage, eframe::APP_KEY))
            .unwrap_or_default();
        let app = Self {
            zoom: saved.text_scale,
            saved,
            ..Default::default()
        };
        app.apply_theme(&cc.egui_ctx);
        cc.egui_ctx.set_zoom_factor(app.zoom.clamp(0.75, 2.0));
        app
    }

    pub(crate) fn apply_theme(&self, ctx: &egui::Context) {
        ctx.set_theme(match self.saved.theme {
            ThemeChoice::System => egui::ThemePreference::System,
            ThemeChoice::Dark => egui::ThemePreference::Dark,
            ThemeChoice::Light => egui::ThemePreference::Light,
        });
    }

    pub(crate) fn say(&mut self, text: impl Into<String>, tone: Tone) {
        self.notice = Some((text.into(), tone));
    }

    pub(crate) fn go(&mut self, view: View) {
        self.saved.view = view;
        self.delete_confirm = None;
        if view == View::Models {
            self.rescan();
        }
    }

    pub(crate) fn rescan(&mut self) {
        let dir = PathBuf::from(&self.saved.models_dir);
        self.library = library::scan(&dir);
        self.library_scanned = Some(dir);
    }

    /// Re-inspects the chosen model when its path changes.
    fn refresh_selected(&mut self) {
        if self
            .selected
            .as_ref()
            .is_some_and(|s| s.path == self.saved.model)
        {
            return;
        }
        let path = Path::new(&self.saved.model);
        self.selected = Some(Selected {
            path: self.saved.model.clone(),
            kind: if path.is_file() {
                library::inspect(path)
            } else {
                ModelKind::Invalid("No model chosen yet.".into())
            },
            bytes: std::fs::metadata(path).map(|m| m.len()).unwrap_or(0),
        });
    }

    pub(crate) fn selected_kind(&self) -> Option<&ModelKind> {
        self.selected
            .as_ref()
            .filter(|s| s.path == self.saved.model && !s.path.is_empty())
            .map(|s| &s.kind)
    }

    pub(crate) fn selected_bytes(&self) -> u64 {
        self.selected.as_ref().map(|s| s.bytes).unwrap_or(0)
    }

    pub(crate) fn model_name(&self) -> String {
        Path::new(&self.saved.model)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    }

    pub(crate) fn use_model(&mut self, path: &Path) {
        self.saved.model = path.display().to_string();
        self.refresh_selected();
        let kind = self.selected_kind().cloned();
        match kind {
            Some(kind) if kind.is_model() => {
                if !kind.runs_in_rend() && self.saved.engine == EngineChoice::Rend {
                    self.say(
                        format!(
                            "Using {}. It's a {} model, so Chat needs the external engine for it.",
                            self.model_name(),
                            kind.describe()
                        ),
                        Tone::Warn,
                    );
                } else {
                    self.say(format!("Using {}.", self.model_name()), Tone::Good);
                }
            }
            Some(ModelKind::Invalid(reason)) => self.say(reason, Tone::Bad),
            _ => {}
        }
    }

    /// Opens the native file picker for a model file (Ctrl+O).
    pub(crate) fn pick_model_file(&mut self) {
        let mut dialog = rfd::FileDialog::new()
            .set_title("Choose a model file")
            .add_filter("Model files (GGUF)", &["gguf"]);
        if Path::new(&self.saved.models_dir).is_dir() {
            dialog = dialog.set_directory(&self.saved.models_dir);
        }
        if let Some(path) = dialog.pick_file() {
            self.use_model(&path);
            self.rescan();
        }
    }

    /// The four setup steps: model, engine, first answer, Proof.
    pub(crate) fn steps(&self) -> [bool; 4] {
        let kind = self.selected_kind();
        let model = kind.is_some_and(ModelKind::is_model);
        let engine = match self.saved.engine {
            EngineChoice::Rend => kind.is_some_and(ModelKind::runs_in_rend),
            EngineChoice::External => {
                model && library::external_engine(&self.saved.external_engine).is_some()
            }
        };
        [
            model,
            engine,
            self.saved.first_answer_done,
            self.saved.proof_done,
        ]
    }

    pub(crate) fn steps_done(&self) -> usize {
        self.steps().iter().filter(|done| **done).count()
    }

    pub(crate) fn busy(&self) -> bool {
        self.chat.is_some()
    }

    pub(crate) fn new_chat(&mut self) {
        if self.chat.is_some() {
            self.say(
                "Stop the current answer before starting a new chat.",
                Tone::Warn,
            );
            return;
        }
        self.saved.new_session(system::now());
        self.last_answer = None;
        self.go(View::Chat);
    }

    pub(crate) fn stop_chat(&mut self) {
        if let Some(run) = &self.chat {
            run.request_stop();
        }
    }

    /// Sends the composer text to the chosen engine.
    pub(crate) fn send(&mut self) {
        if self.chat.is_some() {
            return;
        }
        let input = self.prompt.trim().to_owned();
        if input.is_empty() {
            return;
        }
        let model = self.saved.model.clone();
        if !Path::new(&model).is_file() {
            self.say(
                "Choose a model first. Chat needs a model file on this PC.",
                Tone::Warn,
            );
            return;
        }
        if let Err(error) = rend_core::models::check_gguf_header(Path::new(&model)) {
            self.say(
                format!("This file isn't a model Rend can read: {error}"),
                Tone::Bad,
            );
            return;
        }
        let now = system::now();
        self.saved.active_session(now);
        let index = self.saved.active;
        let started = match self.saved.engine {
            EngineChoice::Rend => {
                // Only the current question: the Rend engine reads prompts at
                // about five seconds per token, so history would take minutes.
                let prompt =
                    format!("<|im_start|>user\n{input}<|im_end|>\n<|im_start|>assistant\n");
                chat_run::start_rend(
                    PathBuf::from(&model),
                    prompt,
                    self.saved.answer_tokens as usize,
                    u64::from(self.saved.chat_limit_mib) * 1024 * 1024,
                    index,
                )
            }
            EngineChoice::External => {
                let Some(engine) = library::external_engine(&self.saved.external_engine) else {
                    self.say(
                        "No external engine is set up. Get or choose one in Settings, or switch to the Rend engine.",
                        Tone::Warn,
                    );
                    return;
                };
                let (context, batch, keep) = if self.saved.less_memory {
                    (512, 32, 4)
                } else {
                    (1024, 64, 8)
                };
                let session = &self.saved.sessions[index];
                let mut prompt = String::new();
                let earlier: Vec<&Turn> = session
                    .turns
                    .iter()
                    .filter(|t| !t.failed)
                    .rev()
                    .take(keep)
                    .collect();
                for turn in earlier.into_iter().rev() {
                    let who = if turn.role == store::Role::User {
                        "User"
                    } else {
                        "Assistant"
                    };
                    prompt.push_str(&format!("{who}: {}\n", turn.text));
                }
                if prompt.is_empty() {
                    prompt = input.clone();
                } else {
                    prompt.push_str(&format!("User: {input}\nAssistant:"));
                }
                chat_run::start_external(chat_run::ExternalRequest {
                    engine,
                    model,
                    prompt,
                    max_tokens: self.saved.answer_tokens,
                    temperature: self.saved.temperature,
                    context,
                    batch,
                    session: index,
                })
            }
        };
        match started {
            Ok(run) => {
                let session = self.saved.active_session(now);
                if session.title.is_empty() {
                    session.title = store::session_title(&input);
                }
                session.updated = now;
                session.turns.push(Turn {
                    role: store::Role::User,
                    text: input,
                    meta: String::new(),
                    failed: false,
                });
                self.prompt.clear();
                self.last_answer = None;
                self.chat = Some(run);
            }
            Err(error) => self.say(error, Tone::Bad),
        }
    }

    pub(crate) fn start_download(&mut self) {
        if self.download.is_some() {
            return;
        }
        let dir = PathBuf::from(&self.saved.models_dir);
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        {
            let dir = dir.clone();
            let cancel = cancel.clone();
            thread::spawn(move || {
                let _ = tx.send(model_download::download(&dir, &cancel));
            });
        }
        self.download = Some(Download { rx, cancel, dir });
    }

    pub(crate) fn cancel_download(&mut self) {
        if let Some(download) = &self.download {
            download.cancel.store(true, Ordering::Relaxed);
        }
    }

    pub(crate) fn download_progress(&self) -> Option<u64> {
        let download = self.download.as_ref()?;
        Some(
            std::fs::metadata(model_download::partial_path(&download.dir))
                .map(|m| m.len())
                .unwrap_or(0),
        )
    }

    #[cfg(windows)]
    pub(crate) fn install_engine(&mut self) {
        if self.engine_setup.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        {
            let cancel = cancel.clone();
            thread::spawn(move || {
                let _ = tx.send(engine_download::download(&cancel));
            });
        }
        self.engine_setup = Some(EngineSetup { rx, cancel });
    }

    pub(crate) fn run_live_proof(&mut self) {
        if self.proof_job.is_some() {
            return;
        }
        if !self.selected_kind().is_some_and(ModelKind::runs_in_rend) {
            self.say(
                "Proof runs Rend's own engine, which needs a Qwen2 model. Choose one in Models.",
                Tone::Warn,
            );
            return;
        }
        self.proof_job = Some(proof_run::start(
            PathBuf::from(&self.saved.model),
            self.saved.proof_limit_mib,
            self.machine.summary(),
        ));
    }

    /// The structural checks kept under Proof → Advanced.
    pub(crate) fn run_structural(&mut self, vram: bool) {
        if vram {
            self.structural = Some(proof::vram_skip());
            return;
        }
        match proof::dram_file(Path::new(&self.saved.model), 1024 * 1024) {
            Ok(result) => self.structural = Some(result),
            Err(error) => self.say(
                format!("The file check needs a model file: {error}"),
                Tone::Warn,
            ),
        }
    }

    fn poll(&mut self) {
        let now = system::now();
        if let Some(run) = &mut self.chat {
            let mut finished = None;
            while let Ok(event) = run.rx.try_recv() {
                match event {
                    ChatEvent::Prompt(read, total) => run.prompt_read = (read, total),
                    ChatEvent::Token => run.tokens += 1,
                    ChatEvent::Text(text) => run.text.push_str(&text),
                    ChatEvent::Finished(meta) => finished = Some((meta, false)),
                    ChatEvent::Failed(message) => finished = Some((message, true)),
                }
            }
            if let Some((message, failed)) = finished {
                if let Some(run) = self.chat.take() {
                    self.last_answer = run.stats().map(|mut stats| {
                        stats.running = false;
                        stats
                    });
                    let text = run.text.trim_end();
                    let text = text.strip_suffix("[end of text]").unwrap_or(text);
                    if !failed {
                        self.saved.first_answer_done = true;
                    }
                    if let Some(session) = self.saved.sessions.get_mut(run.session) {
                        session.updated = now;
                        session.turns.push(Turn {
                            role: run.role,
                            text: text.trim().to_owned(),
                            meta: message,
                            failed,
                        });
                    }
                }
            }
        }
        if let Some(download) = &self.download {
            if let Ok(result) = download.rx.try_recv() {
                self.download = None;
                match result {
                    Ok(path) => {
                        self.use_model(&path);
                        self.say(
                            "Model downloaded and its fingerprint matched the publisher's. Rend will use it.",
                            Tone::Good,
                        );
                    }
                    Err(error) => self.say(error, Tone::Bad),
                }
                self.rescan();
            }
        }
        #[cfg(windows)]
        if let Some(setup) = &self.engine_setup {
            if let Ok(result) = setup.rx.try_recv() {
                self.engine_setup = None;
                match result {
                    Ok(_) => self.say("The external engine is installed and verified.", Tone::Good),
                    Err(error) => self.say(error, Tone::Bad),
                }
            }
        }
        if let Some(job) = &mut self.proof_job {
            let mut done = None;
            while let Ok(event) = job.rx.try_recv() {
                match event {
                    ProofEvent::Stage(stage) => job.stage = stage,
                    ProofEvent::Done(record) => done = Some(record),
                }
            }
            if let Some(record) = done {
                self.proof_job = None;
                if record.outcome != Outcome::Failed {
                    self.saved.proof_done = true;
                }
                self.saved.record_proof(*record);
            }
        }
    }

    fn shortcuts(&mut self, ctx: &egui::Context) {
        let keys = [
            Key::Num1,
            Key::Num2,
            Key::Num3,
            Key::Num4,
            Key::Num5,
            Key::Num6,
        ];
        let mut go = None;
        let (mut new_chat, mut open, mut escape) = (false, false, false);
        let stoppable = self.chat.is_some() || self.delete_confirm.is_some();
        ctx.input_mut(|input| {
            for (key, view) in keys.into_iter().zip(View::ALL) {
                if input.consume_key(Modifiers::COMMAND, key) {
                    go = Some(view);
                }
            }
            new_chat = input.consume_key(Modifiers::COMMAND, Key::N);
            open = input.consume_key(Modifiers::COMMAND, Key::O);
            escape = stoppable && input.consume_key(Modifiers::NONE, Key::Escape);
        });
        if let Some(view) = go {
            self.go(view);
        }
        if new_chat {
            self.new_chat();
        }
        if open {
            self.pick_model_file();
        }
        // Escape cancels a pending delete first, otherwise it stops the answer.
        if escape && self.delete_confirm.take().is_none() {
            self.stop_chat();
        }
    }

    fn sidebar(&mut self, ui: &mut egui::Ui, p: &Palette) {
        ui.horizontal(|ui| {
            ui.add_space(6.0);
            theme::logo(ui, 24.0);
            ui.label(
                RichText::new("REND")
                    .font(theme::strong(12.5))
                    .extra_letter_spacing(2.4)
                    .color(p.ink),
            );
        });
        ui.add_space(14.0);
        let done = self.steps_done();
        for (i, view) in View::ALL.into_iter().enumerate() {
            let hint = match view {
                View::Start if done == 4 => "Setup complete".to_owned(),
                View::Start => format!("Setup · {done} of 4 done"),
                _ => view.hint().to_owned(),
            };
            let key = theme::shortcut(&(i + 1).to_string());
            if theme::nav_item(ui, p, view.label(), &hint, &key, self.saved.view == view).clicked()
            {
                self.go(view);
            }
            ui.add_space(2.0);
        }
        ui.with_layout(Layout::bottom_up(Align::LEFT), |ui| {
            ui.label(
                RichText::new(&self.machine.os)
                    .monospace()
                    .size(10.5)
                    .color(p.muted),
            );
            ui.label(
                RichText::new(format!("Rend {} preview", env!("CARGO_PKG_VERSION")))
                    .monospace()
                    .size(10.5)
                    .color(p.muted),
            );
            let (rect, _) = ui.allocate_exact_size(
                egui::vec2(ui.available_width() - 8.0, 4.0),
                egui::Sense::hover(),
            );
            ui.painter()
                .rect_filled(rect, egui::CornerRadius::same(2), p.line);
            let mut filled = rect;
            filled.set_width(rect.width() * done as f32 / 4.0);
            ui.painter()
                .rect_filled(filled, egui::CornerRadius::same(2), p.accent);
            ui.label(
                RichText::new(if done == 4 {
                    "Setup complete".to_owned()
                } else {
                    format!("Setup {done} of 4")
                })
                .size(12.0)
                .color(p.ink2),
            );
        });
    }

    fn notice_bar(&mut self, ui: &mut egui::Ui, p: &Palette) {
        let Some((text, tone)) = self.notice.clone() else {
            return;
        };
        let mut dismiss = false;
        egui::Frame::new()
            .fill(p.well)
            .stroke(egui::Stroke::new(1.0, tone.color(p)))
            .corner_radius(egui::CornerRadius::same(8))
            .inner_margin(Margin::symmetric(12, 8))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                // The message wraps in the width left of Dismiss, so it never
                // runs under the button, and the bar is only as tall as its text.
                ui.horizontal(|ui| {
                    let width = (ui.available_width() - 84.0).max(120.0);
                    ui.allocate_ui_with_layout(
                        egui::vec2(width, 0.0),
                        Layout::top_down(Align::Min),
                        |ui| {
                            ui.set_width(width);
                            ui.add(egui::Label::new(RichText::new(&text).color(p.ink)).wrap());
                        },
                    );
                    dismiss = theme::ghost(ui, p, "Dismiss").clicked();
                });
            });
        if dismiss {
            self.notice = None;
        }
        ui.add_space(6.0);
    }
}

impl eframe::App for RendApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll();
        self.refresh_selected();
        self.shortcuts(&ctx);
        self.zoom = ctx.zoom_factor();
        if self.chat.is_some() || self.download.is_some() || self.proof_job.is_some() {
            ctx.request_repaint_after(Duration::from_millis(120));
        }
        #[cfg(windows)]
        if self.engine_setup.is_some() {
            ctx.request_repaint_after(Duration::from_millis(250));
        }
        let p = Palette::of(&ctx);
        egui::Panel::left("nav")
            .exact_size(232.0)
            .resizable(false)
            .frame(egui::Frame::new().fill(p.side).inner_margin(Margin {
                left: 12,
                right: 12,
                top: 18,
                bottom: 14,
            }))
            .show(ui, |ui| self.sidebar(ui, &p));
        if self.saved.view == View::Chat {
            self.chat_side_panels(ui, &p);
        }
        let margin = if self.saved.view == View::Chat {
            Margin::ZERO
        } else {
            Margin::symmetric(30, 24)
        };
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(p.bg).inner_margin(margin))
            .show(ui, |ui| match self.saved.view {
                View::Start => self.start_view(ui, &p),
                View::Chat => self.chat_view(ui, &p),
                View::Models => self.models_view(ui, &p),
                View::Proof => self.proof_view(ui, &p),
                View::GenPerf => self.genperf_view(ui, &p),
                View::Settings => self.settings_view(ui, &p),
            });
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        self.saved.text_scale = self.zoom;
        eframe::set_value(storage, eframe::APP_KEY, &self.saved);
    }

    fn auto_save_interval(&self) -> Duration {
        Duration::from_secs(5)
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.stop_chat();
        if let Some(job) = &self.proof_job {
            job.cancel.store(true, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render(app: &mut RendApp, view: View) -> egui::FullOutput {
        let ctx = egui::Context::default();
        theme::install_fonts(&ctx);
        theme::apply(&ctx);
        app.saved.view = view;
        let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
            let p = Palette::of(ui.ctx());
            if view == View::Chat {
                app.chat_side_panels(ui, &p);
            }
            match view {
                View::Start => app.start_view(ui, &p),
                View::Chat => app.chat_view(ui, &p),
                View::Models => app.models_view(ui, &p),
                View::Proof => app.proof_view(ui, &p),
                View::GenPerf => app.genperf_view(ui, &p),
                View::Settings => app.settings_view(ui, &p),
            }
        });
        // This headless test has no GPU renderer to consume texture uploads.
        output.textures_delta.clear();
        output
    }

    fn empty_app() -> RendApp {
        let mut app = RendApp::default();
        app.saved.models_dir = std::env::temp_dir()
            .join(format!("rend-absent-models-{}", std::process::id()))
            .display()
            .to_string();
        app
    }

    #[test]
    fn missing_model_does_not_start_a_worker() {
        let mut app = empty_app();
        app.prompt = "Hello".into();
        app.send();
        assert!(app.chat.is_none());
        assert!(app
            .notice
            .as_ref()
            .is_some_and(|(text, _)| text.contains("Choose a model first")));
        assert!(app.saved.sessions.iter().all(|s| s.turns.is_empty()));
    }

    #[test]
    fn six_views_render_empty_states_without_starting_work() {
        let mut app = empty_app();
        for view in View::ALL {
            let output = render(&mut app, view);
            assert!(!output.shapes.is_empty(), "{view:?} drew nothing");
            assert!(app.chat.is_none());
            assert!(app.download.is_none());
            assert!(app.proof_job.is_none());
            assert!(!app.boost_enabled);
        }
        assert_eq!(app.steps_done(), 0);
    }

    #[test]
    fn graphics_memory_check_is_never_green() {
        let mut app = empty_app();
        app.run_structural(true);
        let result = app.structural.as_ref().unwrap();
        assert_eq!(result.status, proof::Status::Unsupported);
        assert_eq!(result.cm, None);
        assert!(app.saved.history.is_empty());
    }

    #[test]
    fn live_proof_needs_a_rend_compatible_model() {
        let mut app = empty_app();
        app.run_live_proof();
        assert!(app.proof_job.is_none());
        assert!(app.notice.is_some());
    }

    #[test]
    fn external_engine_choice_without_an_engine_explains_itself() {
        let dir = std::env::temp_dir().join(format!("rend-ext-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("tiny.gguf");
        let mut header = [0_u8; 24];
        header[..4].copy_from_slice(b"GGUF");
        header[4..8].copy_from_slice(&3_u32.to_le_bytes());
        std::fs::write(&model, header).unwrap();
        let mut app = empty_app();
        app.saved.model = model.display().to_string();
        app.saved.engine = EngineChoice::External;
        app.saved.external_engine = dir.join("missing.exe").display().to_string();
        app.prompt = "Hello".into();
        if library::external_engine(&app.saved.external_engine).is_none() {
            app.send();
            assert!(app.chat.is_none());
            assert!(app
                .notice
                .as_ref()
                .is_some_and(|(text, _)| text.contains("No external engine")));
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    #[cfg(windows)]
    #[ignore = "requires REND_TEST_MODEL and the pinned installed Windows engine"]
    fn external_engine_streams_a_labeled_answer() {
        let mut app = empty_app();
        app.saved.model = std::env::var("REND_TEST_MODEL").unwrap();
        app.saved.engine = EngineChoice::External;
        app.saved.temperature = 0.0;
        app.prompt = "Say exactly READY.".into();
        app.send();
        assert!(app.chat.is_some(), "{:?}", app.notice);
        for _ in 0..400 {
            app.poll();
            if app.chat.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(app.chat.is_none(), "engine did not finish in 20 seconds");
        let reply = app.saved.sessions[app.saved.active].turns.last().unwrap();
        assert_eq!(reply.role, store::Role::External);
        assert!(
            reply.text.to_lowercase().contains("ready"),
            "{}",
            reply.text
        );
        assert!(!reply.text.contains("[end of text]"));
        assert!(app.saved.first_answer_done);
    }

    #[test]
    #[cfg(windows)]
    #[ignore = "requires REND_TEST_MODEL and the pinned installed Windows engine"]
    fn external_engine_stops_and_cleans_up() {
        let mut app = empty_app();
        app.saved.model = std::env::var("REND_TEST_MODEL").unwrap();
        app.saved.engine = EngineChoice::External;
        app.prompt = "List a hundred facts in detail.".into();
        app.send();
        assert!(app.chat.is_some(), "{:?}", app.notice);
        app.stop_chat();
        for _ in 0..200 {
            app.poll();
            if app.chat.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(
            app.chat.is_none(),
            "stopped engine did not exit in 10 seconds"
        );
        let reply = app.saved.sessions[app.saved.active].turns.last().unwrap();
        assert!(reply.failed && reply.meta.contains("stopped"));
    }
}
