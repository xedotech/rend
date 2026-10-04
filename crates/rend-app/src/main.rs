#[cfg(windows)]
mod engine_download;
mod model_download;

use eframe::egui;
use rend_core::budget::{BudgetTracker, MemoryPlane};
use rend_core::{
    genperf, gguf_bpe::GgufBpe, license, models, paths, proof, quant_window, qwen_window,
};
use std::collections::VecDeque;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const INK: egui::Color32 = egui::Color32::from_rgb(228, 235, 242);
const ACCENT: egui::Color32 = egui::Color32::from_rgb(153, 225, 202);

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1120.0, 760.0])
            .with_min_inner_size([780.0, 580.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Rend",
        options,
        Box::new(|cc| {
            cc.egui_ctx.set_visuals(egui::Visuals::dark());
            Ok(Box::new(RendApp::default()))
        }),
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Chat,
    Models,
    Proof,
    GenPerf,
    Settings,
}
impl Mode {
    fn all() -> [Self; 5] {
        [
            Self::Chat,
            Self::Models,
            Self::Proof,
            Self::GenPerf,
            Self::Settings,
        ]
    }
    fn label(self) -> &'static str {
        match self {
            Self::Chat => "Local AI / Chat",
            Self::Models => "Models",
            Self::Proof => "Proof",
            Self::GenPerf => "GenPerf",
            Self::Settings => "Settings",
        }
    }
}
struct Session {
    turns: Vec<(String, String)>,
}
struct RendApp {
    mode: Mode,
    first_run: bool,
    onboarding_step: u8,
    model: String,
    model_dir: String,
    filter: String,
    prompt: String,
    profile: usize,
    temperature: f32,
    rend_engine: bool,
    sessions: VecDeque<Session>,
    chat_rx: Option<Receiver<String>>,
    chat_child: Option<Arc<Mutex<Child>>>,
    chat_stop: Option<Arc<AtomicBool>>,
    download_rx: Option<Receiver<Result<PathBuf, String>>>,
    download_cancel: Option<Arc<AtomicBool>>,
    download_dir: Option<PathBuf>,
    #[cfg(windows)]
    engine_rx: Option<Receiver<Result<PathBuf, String>>>,
    #[cfg(windows)]
    engine_cancel: Option<Arc<AtomicBool>>,
    generation: String,
    busy: bool,
    notice: String,
    delete_confirm: bool,
    proof: Option<proof::Proof>,
    proof_history: VecDeque<f64>,
    budget_gib: f64,
    moe_dense: bool,
    expert_dir: String,
    workload: String,
    prefetch_file: String,
    prefetch_dir: String,
    prefetch: bool,
    watch_dir: String,
    boost_enabled: bool,
    license_file: String,
}
impl Default for RendApp {
    fn default() -> Self {
        Self {
            mode: Mode::Chat,
            first_run: !paths::config_dir().join("onboarded").exists(),
            onboarding_step: 0,
            model: String::new(),
            model_dir: paths::models_dir().display().to_string(),
            filter: String::new(),
            prompt: String::new(),
            profile: 0,
            temperature: 0.7,
            rend_engine: false,
            sessions: VecDeque::from([Session { turns: vec![] }]),
            chat_rx: None,
            chat_child: None,
            chat_stop: None,
            download_rx: None,
            download_cancel: None,
            download_dir: None,
            #[cfg(windows)]
            engine_rx: None,
            #[cfg(windows)]
            engine_cancel: None,
            generation: String::new(),
            busy: false,
            notice: String::new(),
            delete_confirm: false,
            proof: None,
            proof_history: VecDeque::new(),
            budget_gib: 0.0625,
            moe_dense: false,
            expert_dir: String::new(),
            workload: String::new(),
            prefetch_file: String::new(),
            prefetch_dir: String::new(),
            prefetch: true,
            watch_dir: String::new(),
            boost_enabled: false,
            license_file: String::new(),
        }
    }
}
impl RendApp {
    fn poll(&mut self) {
        let mut chat_finished = false;
        if let Some(rx) = &self.chat_rx {
            while let Ok(part) = rx.try_recv() {
                if part == "\0END" {
                    self.busy = false;
                    chat_finished = true;
                    let response = std::mem::take(&mut self.generation);
                    let response = response.trim_end();
                    let response = response.strip_suffix("[end of text]").unwrap_or(response);
                    if let Some(session) = self.sessions.back_mut() {
                        session
                            .turns
                            .push(("Rend engine".into(), response.trim_end().to_owned()));
                    }
                } else {
                    self.generation.push_str(&part);
                }
            }
        }
        if chat_finished {
            self.chat_rx = None;
            self.chat_child = None;
            self.chat_stop = None;
        }
        if let Some(rx) = &self.download_rx {
            if let Ok(result) = rx.try_recv() {
                match result {
                    Ok(path) => {
                        self.model = path.display().to_string();
                        self.notice =
                            "Model downloaded. Select Chat to run the local engine.".into();
                    }
                    Err(error) => self.notice = error,
                }
                self.download_rx = None;
                self.download_cancel = None;
                self.download_dir = None;
            }
        }
        #[cfg(windows)]
        if let Some(rx) = &self.engine_rx {
            if let Ok(result) = rx.try_recv() {
                self.notice = match result {
                    Ok(path) => {
                        format!("Local engine ready at {}. Return to Chat.", path.display())
                    }
                    Err(error) => error,
                };
                self.engine_rx = None;
                self.engine_cancel = None;
            }
        }
    }
    fn start_chat(&mut self) {
        if self.busy || !Path::new(&self.model).is_file() {
            self.notice = "Select a downloaded .gguf model first.".into();
            return;
        }
        if let Err(error) = models::check_gguf_header(Path::new(&self.model)) {
            self.notice = format!("Invalid GGUF header: {error}");
            return;
        }
        let engine = std::env::var("REND_LLAMA_CLI")
            .map(PathBuf::from)
            .ok()
            .or_else(|| {
                #[cfg(windows)]
                {
                    let installed = engine_download::installed_exe();
                    engine_download::is_installed().then_some(installed)
                }
                #[cfg(not(windows))]
                {
                    None
                }
            })
            .or_else(|| {
                #[cfg(windows)]
                {
                    std::env::current_exe().ok()?.parent().and_then(|p| {
                        [
                            p.join("sidecar/llama-completion.exe"),
                            p.join("sidecar/llama-cli.exe"),
                        ]
                        .into_iter()
                        .find(|candidate| candidate.is_file())
                    })
                }
                #[cfg(not(windows))]
                {
                    None
                }
            });
        let input = self.prompt.trim().to_owned();
        if input.is_empty() {
            return;
        }
        let engine = engine.filter(|p| p.is_file());
        if self.rend_engine || engine.is_none() {
            if !self.rend_engine {
                self.notice =
                    "No local engine installed; using Rend's built-in experimental engine.".into();
            }
            return self.start_chat_rend();
        }
        let engine = engine.unwrap();
        if let Some(s) = self.sessions.back_mut() {
            s.turns.push(("You".into(), input));
        }
        self.prompt.clear();
        self.busy = true;
        self.generation.clear();
        let model = self.model.clone();
        let prompt = self
            .sessions
            .back()
            .map(|s| {
                s.turns
                    .iter()
                    .rev()
                    .take(8)
                    .rev()
                    .map(|(role, text)| format!("{role}: {text}\n"))
                    .collect::<String>()
            })
            .unwrap_or_default();
        let ctx = if self.profile == 0 { "512" } else { "1024" };
        let batch = if self.profile == 0 { "32" } else { "64" };
        let temp = self.temperature.to_string();
        let (tx, rx) = mpsc::channel();
        let mut child = match Command::new(engine)
            .args([
                "-m",
                &model,
                "-p",
                &prompt,
                "-c",
                ctx,
                "-b",
                batch,
                "--temp",
                &temp,
                "-n",
                "128",
                "--single-turn",
                "--no-display-prompt",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(child) => child,
            Err(error) => {
                self.busy = false;
                self.notice = format!("Engine launch failed: {error}");
                return;
            }
        };
        let Some(mut output) = child.stdout.take() else {
            let _ = child.kill();
            self.busy = false;
            self.notice = "Engine produced no output stream.".into();
            return;
        };
        let child = Arc::new(Mutex::new(child));
        let stop = Arc::new(AtomicBool::new(false));
        self.chat_rx = Some(rx);
        self.chat_child = Some(child.clone());
        self.chat_stop = Some(stop.clone());
        thread::spawn(move || {
            let mut chunk = [0_u8; 256];
            loop {
                match output.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        if tx
                            .send(String::from_utf8_lossy(&chunk[..n]).to_string())
                            .is_err()
                        {
                            break;
                        }
                    }
                    Err(error) => {
                        let _ = tx.send(format!("\nEngine read error: {error}"));
                        break;
                    }
                }
            }
            let status = child
                .lock()
                .map_err(|e| e.to_string())
                .and_then(|mut process| process.wait().map_err(|e| e.to_string()));
            if stop.load(Ordering::Relaxed) {
                let _ = tx.send("\nAnswer stopped.".into());
            } else {
                match status {
                    Ok(status) if !status.success() => {
                        let _ = tx.send(format!("\nEngine exited {status}; generation failed."));
                    }
                    Err(error) => {
                        let _ = tx.send(format!("\nEngine error: {error}"));
                    }
                    _ => {}
                }
            }
            let _ = tx.send("\0END".into());
        });
    }
    /// In-process experimental Rend decode: no engine download or child
    /// process. Streams greedy tokens through the shared chat channel.
    fn start_chat_rend(&mut self) {
        let input = self.prompt.trim().to_owned();
        if let Some(s) = self.sessions.back_mut() {
            s.turns.push(("You".into(), input));
        }
        self.prompt.clear();
        self.busy = true;
        self.generation.clear();
        // ChatML context from the last turns, matching the model's template.
        let prompt = self
            .sessions
            .back()
            .map(|s| {
                s.turns
                    .iter()
                    .rev()
                    .take(8)
                    .rev()
                    .map(|(role, text)| {
                        let role = if role == "You" { "user" } else { "assistant" };
                        format!("<|im_start|>{role}\n{text}<|im_end|>\n")
                    })
                    .collect::<String>()
            })
            .unwrap_or_default()
            + "<|im_start|>assistant\n";
        let model = PathBuf::from(self.model.clone());
        let (tx, rx) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        self.chat_rx = Some(rx);
        self.chat_stop = Some(stop.clone());
        thread::spawn(move || {
            if let Err(error) = rend_decode(&model, &prompt, 128, &stop, &tx) {
                let _ = tx.send(if stop.load(Ordering::Relaxed) {
                    "\nAnswer stopped.".to_string()
                } else {
                    format!("\nRend engine error: {error}")
                });
            }
            let _ = tx.send("\0END".into());
        });
    }
    fn stop_chat(&mut self) {
        if !self.busy {
            return;
        }
        if let Some(stop) = &self.chat_stop {
            stop.store(true, Ordering::Relaxed);
        }
        if let Some(child) = &self.chat_child {
            if let Ok(mut process) = child.lock() {
                let _ = process.kill();
            }
        }
        self.notice = "Stopping the local answer…".into();
    }
    fn download(&mut self) {
        let dir = PathBuf::from(&self.model_dir);
        self.notice =
            "Downloading Qwen 0.5B Q3; Rend will verify the publisher's file hash.".into();
        let (tx, rx) = mpsc::channel();
        self.download_rx = Some(rx);
        let cancel = Arc::new(AtomicBool::new(false));
        self.download_cancel = Some(cancel.clone());
        self.download_dir = Some(dir.clone());
        thread::spawn(move || {
            let result = model_download::download(&dir, &cancel);
            let _ = tx.send(result);
        });
    }
    #[cfg(windows)]
    fn install_engine(&mut self) {
        if self.engine_rx.is_some() {
            return;
        }
        self.notice = "Getting the pinned local CPU engine; verifying it before setup.".into();
        let (tx, rx) = mpsc::channel();
        self.engine_rx = Some(rx);
        let cancel = Arc::new(AtomicBool::new(false));
        self.engine_cancel = Some(cancel.clone());
        thread::spawn(move || {
            let result = engine_download::download(&cancel);
            let _ = tx.send(result);
        });
    }
    fn run_proof(&mut self, vram: bool) {
        if vram {
            self.proof = Some(proof::vram_skip());
            return;
        }
        let budget = (self.budget_gib * 1_073_741_824.0) as u64;
        match proof::dram_file(Path::new(&self.model), budget) {
            Ok(p) => {
                if let Some(cm) = p.cm {
                    self.proof_history.push_back(cm);
                    if self.proof_history.len() > 24 {
                        self.proof_history.pop_front();
                    }
                }
                self.proof = Some(p);
            }
            Err(e) => self.notice = format!("Proof needs a local model/file: {e}"),
        }
    }
    fn nav(&mut self, ui: &mut egui::Ui) {
        ui.vertical(|ui| {
            ui.heading(egui::RichText::new("REND").size(30.0).color(ACCENT));
            ui.label("SEMANTIC CAPACITY");
            ui.add_space(28.0);
            for mode in Mode::all() {
                if ui
                    .selectable_label(self.mode == mode, mode.label())
                    .clicked()
                {
                    self.mode = mode;
                }
                ui.add_space(8.0);
            }
            ui.add_space(28.0);
            ui.small("START: Models → Chat → Proof");
            ui.add_space(12.0);
            ui.small("KEEP THE PC. SCALE THE SOFTWARE.");
        });
    }
    fn chat(&mut self, ui: &mut egui::Ui) {
        ui.heading("Local AI");
        ui.label("Ask a question using a model stored on this PC. This preview uses an installed local engine; a capacity benefit has not been measured.");
        if !Path::new(&self.model).is_file() {
            ui.label("Start by getting a model or choosing one already on your computer.");
            if ui.button("Choose a model").clicked() {
                self.mode = Mode::Models;
            }
        }
        ui.horizontal(|ui| {
            ui.label("Model");
            ui.text_edit_singleline(&mut self.model);
        });
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.profile, 0, "Laptop 8G");
            ui.selectable_value(&mut self.profile, 1, "Double-capacity profile");
            if ui.button("New session").clicked() {
                self.sessions.push_back(Session { turns: vec![] });
                if self.sessions.len() > 8 {
                    self.sessions.pop_front();
                }
            }
        });
        ui.small("Laptop 8G uses a shorter context and smaller batch. These presets do not yet prove higher capacity.");
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.rend_engine, "Rend engine (experimental)");
            if self.rend_engine {
                ui.small(
                    "Rend's own decoder · no engine download · very low memory · seconds per token",
                );
            }
        });
        egui::ScrollArea::vertical()
            .max_height(420.0)
            .show(ui, |ui| {
                if let Some(session) = self.sessions.back() {
                    for (role, message) in &session.turns {
                        ui.label(egui::RichText::new(role).color(ACCENT));
                        ui.label(message);
                        ui.separator();
                    }
                }
                if self.busy {
                    ui.label(egui::RichText::new("Streaming").color(ACCENT));
                    ui.label(&self.generation);
                }
            });
        ui.horizontal(|ui| {
            ui.add_sized(
                [
                    ui.available_width() - if self.busy { 170.0 } else { 90.0 },
                    32.0,
                ],
                egui::TextEdit::singleline(&mut self.prompt).hint_text("Ask the local model…"),
            );
            if ui
                .add_enabled(!self.busy, egui::Button::new("Send"))
                .clicked()
            {
                self.start_chat();
            }
            if self.busy && ui.button("Stop").clicked() {
                self.stop_chat();
            }
        });
    }
    fn models(&mut self, ui: &mut egui::Ui) {
        ui.heading("Models");
        ui.label("Step 1 · Choose a local model. This is the file used to answer your questions. Downloads need internet only during setup.");
        ui.label("Nothing multi-GB is bundled; you can also use a GGUF file you already have.");
        ui.horizontal(|ui| {
            ui.label("Folder");
            ui.text_edit_singleline(&mut self.model_dir);
            if ui.button("Open folder").clicked() {
                let command = if cfg!(windows) {
                    "explorer"
                } else if cfg!(target_os = "macos") {
                    "open"
                } else {
                    "xdg-open"
                };
                match Command::new(command).arg(&self.model_dir).spawn() {
                    Ok(_) => {}
                    Err(e) => self.notice = e.to_string(),
                }
            }
            ui.label("Filter");
            ui.text_edit_singleline(&mut self.filter);
        });
        if ui
            .add_enabled(
                self.download_rx.is_none(),
                egui::Button::new("Get Qwen 0.5B Q3 · publisher GGUF"),
            )
            .clicked()
        {
            self.download();
        }
        ui.small(format!(
            "Publisher: {} · {:.0} MB · revision {} · SHA-256 verified before use",
            model_download::SOURCE,
            model_download::SIZE as f64 / 1_000_000.0,
            &model_download::REVISION[..12]
        ));
        if let Some(directory) = &self.download_dir {
            let downloaded = fs::metadata(model_download::partial_path(directory))
                .map(|metadata| metadata.len())
                .unwrap_or(0);
            ui.label(format!(
                "Downloaded {:.1} / {:.1} MB; verifying when complete.",
                downloaded as f64 / 1_000_000.0,
                model_download::SIZE as f64 / 1_000_000.0
            ));
            if ui.button("Cancel download").clicked() {
                if let Some(cancel) = &self.download_cancel {
                    cancel.store(true, Ordering::Relaxed);
                    self.notice = "Cancelling download and cleaning up the partial file…".into();
                }
            }
        }
        ui.separator();
        if let Ok(entries) = fs::read_dir(&self.model_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                let name = entry.file_name().to_string_lossy().into_owned();
                if !name.to_lowercase().ends_with(".gguf")
                    || !name.to_lowercase().contains(&self.filter.to_lowercase())
                {
                    continue;
                }
                ui.horizontal(|ui| {
                    ui.label(&name);
                    if ui.button("Use").clicked() {
                        self.model = path.display().to_string();
                        self.mode = Mode::Chat;
                    }
                    if ui.button("Delete…").clicked() {
                        self.model = path.display().to_string();
                        self.delete_confirm = true;
                    }
                });
            }
        }
        if self.delete_confirm {
            ui.horizontal(|ui| {
                ui.label(format!("Delete {}?", self.model));
                if ui.button("Confirm delete").clicked() {
                    match fs::remove_file(&self.model) {
                        Ok(_) => self.notice = "Deleted local model.".into(),
                        Err(e) => self.notice = e.to_string(),
                    };
                    self.delete_confirm = false;
                }
                if ui.button("Cancel").clicked() {
                    self.delete_confirm = false;
                }
            });
        }
    }
    fn proof(&mut self, ui: &mut egui::Ui) {
        ui.heading("Proof");
        ui.label("Step 3 · See what Rend actually measured. Computer memory (DRAM) and graphics memory (VRAM) are separate.");
        ui.label("The current check reads a file through a limited buffer. It cannot yet tell you whether a large model runs faster or fits comfortably.");
        ui.add(
            egui::Slider::new(&mut self.budget_gib, 0.001..=4.0)
                .text("Rend-owned window ceiling · GiB"),
        );
        ui.horizontal(|ui| {
            if ui.button("Run DRAM proof").clicked() {
                self.run_proof(false);
            }
            if ui.button("Run VRAM proof").clicked() {
                self.run_proof(true);
            }
        });
        ui.horizontal(|ui| {
            ui.radio_value(&mut self.moe_dense, false, "MoE Default");
            ui.radio_value(&mut self.moe_dense, true, "MoE Dense");
        });
        ui.horizontal(|ui| {
            ui.label("Expert files");
            ui.text_edit_singleline(&mut self.expert_dir);
            if ui.button("Run structural expert proof").clicked() {
                let budget = (self.budget_gib * 1_073_741_824.0) as u64;
                let mode = if self.moe_dense {
                    proof::ExpertMode::Dense
                } else {
                    proof::ExpertMode::Default
                };
                match proof::experts(Path::new(&self.expert_dir), budget, mode) {
                    Ok(result) => {
                        self.notice = format!(
                            "Loaded {} files, max hot {}. No live MoE decode.",
                            result.loaded, result.hot_peak
                        );
                        self.proof = Some(result.capacity);
                    }
                    Err(e) => self.notice = e.to_string(),
                }
            }
        });
        ui.small("Default holds up to 2 experts; Dense up to 3, subject to the same budget. This is a structural scan, not measured model admissions.");
        if let Some(p) = &self.proof {
            ui.add_space(16.0);
            if p.method == "file-window structural scan" {
                ui.label("File-window check only: the number below compares file bytes read with Rend's own buffer peak. It is not a speed gain or an increase in your PC's RAM.");
            }
            ui.label(
                egui::RichText::new(format!(
                    "{} · {}",
                    if p.plane == rend_core::budget::MemoryPlane::Dram {
                        "DRAM"
                    } else {
                        "VRAM"
                    },
                    p.status.as_str()
                ))
                .size(26.0)
                .color(ACCENT),
            );
            ui.label(
                egui::RichText::new(
                    p.cm.map(|v| format!("{v:.2}× CM"))
                        .unwrap_or("CM unavailable".into()),
                )
                .size(42.0)
                .color(INK),
            );
            ui.label(p.markdown());
            ui.horizontal(|ui| {
                if ui.button("Copy summary").clicked() {
                    ui.ctx().copy_text(p.markdown());
                }
                if ui.button("Export JSON").clicked() {
                    match fs::write("rend-proof.json", p.json()) {
                        Ok(_) => self.notice = "Saved rend-proof.json".into(),
                        Err(e) => self.notice = e.to_string(),
                    }
                }
            });
        }
        if self.proof_history.len() > 1 {
            ui.label("CM history · file-window method");
            let (rect, _) = ui.allocate_exact_size(egui::vec2(280.0, 60.0), egui::Sense::hover());
            let max = self.proof_history.iter().copied().fold(2.0_f64, f64::max);
            for i in 1..self.proof_history.len() {
                let pt = |index: usize| {
                    egui::pos2(
                        rect.left()
                            + index as f32 / (self.proof_history.len() - 1) as f32 * rect.width(),
                        rect.bottom() - (self.proof_history[index] / max) as f32 * rect.height(),
                    )
                };
                ui.painter()
                    .line_segment([pt(i - 1), pt(i)], egui::Stroke::new(2.0, ACCENT));
            }
        }
    }
    fn genperf(&mut self, ui: &mut egui::Ui) {
        ui.heading("GenPerf");
        ui.label("Launch a CAD, photo, video, or 3D program through Rend. Rend reads the project into the file cache first. The timed result is that read, not viewport frame rate.");
        ui.horizontal(|ui| {
            ui.label("Program path");
            ui.text_edit_singleline(&mut self.workload);
        });
        ui.horizontal(|ui| {
            ui.label("Project folder");
            ui.text_edit_singleline(&mut self.prefetch_dir);
        });
        ui.horizontal(|ui| {
            ui.label("Or one input file");
            ui.text_edit_singleline(&mut self.prefetch_file);
        });
        ui.checkbox(
            &mut self.prefetch,
            "Prefetch before launch (on for CAD / Photo / Video / 3D)",
        );
        if ui.button("Launch").clicked() {
            let prepared = if !self.prefetch {
                Ok(0)
            } else if !self.prefetch_dir.is_empty() {
                genperf::prefetch_dir(Path::new(&self.prefetch_dir), 4096)
                    .map_err(|e| e.to_string())
            } else if !self.prefetch_file.is_empty() {
                genperf::prefetch(Path::new(&self.prefetch_file))
                    .map(|()| 1)
                    .map_err(|e| e.to_string())
            } else {
                Err("Choose a project folder or an input file to prefetch.".into())
            };
            match prepared {
                Err(error) => self.notice = format!("Prefetch failed; not launched. {error}"),
                Ok(count) => match Command::new(&self.workload).spawn() {
                    Ok(_) => {
                        self.notice = format!(
                            "Launched after prefetching {count} files. Compare with prefetch off. This does not measure viewport FPS. CPU ffmpeg encode remains NO GAIN (0.993×) on the build VM."
                        );
                    }
                    Err(e) => self.notice = e.to_string(),
                },
            }
        }
        ui.separator();
        ui.label("CPU ffmpeg encode: 1.017× NO GAIN on this build VM (60 random 512×512 frames, libx264 medium; trials overlap). A file-cache gain is not a viewport or render gain.");
    }
    fn settings(&mut self, ui: &mut egui::Ui) {
        ui.heading("Settings");
        ui.label("Step 2 · Set up the local model engine, then return to Chat. The engine runs the model on your PC.");
        ui.add(egui::Slider::new(&mut self.temperature, 0.0..=1.5).text("Temperature"));
        #[cfg(windows)]
        {
            let ready = engine_download::is_installed();
            ui.label(if ready {
                "Local CPU engine installed for preview chat. It does not provide Rend memory acceleration."
            } else {
                "Get the local CPU engine to try chat on this PC. This downloads about 19 MB once."
            });
            if ui
                .add_enabled(
                    self.engine_rx.is_none(),
                    egui::Button::new(if ready {
                        "Check local engine"
                    } else {
                        "Get local engine"
                    }),
                )
                .clicked()
            {
                self.install_engine();
            }
            ui.small(format!(
                "Publisher: ggml-org/llama.cpp · release {} · archive SHA-256 {}",
                engine_download::RELEASE,
                engine_download::SHA256
            ));
            if self.engine_rx.is_some() {
                let bytes = fs::metadata(engine_download::partial_path())
                    .map(|metadata| metadata.len())
                    .unwrap_or(0);
                ui.label(format!(
                    "Downloaded {:.1} / {:.1} MB; verifying and installing when complete.",
                    bytes as f64 / 1_000_000.0,
                    engine_download::SIZE as f64 / 1_000_000.0
                ));
                if ui.button("Cancel engine setup").clicked() {
                    if let Some(cancel) = &self.engine_cancel {
                        cancel.store(true, Ordering::Relaxed);
                        self.notice = "Cancelling engine setup…".into();
                    }
                }
            }
        }
        ui.label("Advanced: set REND_LLAMA_CLI to a compatible local engine. Windows can also use sidecar/.");
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.boost_enabled, "Silent OS Boost (default OFF)");
            if ui.button("Apply").clicked() {
                let name = if cfg!(windows) {
                    "rend-cli.exe"
                } else if cfg!(target_os = "macos") {
                    "rend-cli"
                } else {
                    "rend"
                };
                let sibling = std::env::current_exe()
                    .ok()
                    .and_then(|exe| exe.parent().map(|parent| parent.join(name)));
                let mut cmd = Command::new(
                    sibling
                        .filter(|path| path.is_file())
                        .unwrap_or_else(|| name.into()),
                );
                cmd.args([
                    "silent-boost",
                    if self.boost_enabled { "start" } else { "stop" },
                ]);
                if self.boost_enabled && !self.watch_dir.is_empty() {
                    cmd.args(["--watch-dir", &self.watch_dir]);
                }
                match cmd.status() {
                    Ok(s) if s.success() => {
                        self.notice =
                            "Boost request sent. Verify status and benchmark on this machine."
                                .into()
                    }
                    Ok(s) => self.notice = format!("Boost command failed: {s}"),
                    Err(e) => self.notice = e.to_string(),
                }
            }
        });
        ui.horizontal(|ui| {
            ui.label("Watch folder");
            ui.text_edit_singleline(&mut self.watch_dir);
        });
        ui.separator();
        ui.horizontal(|ui| {
            ui.label("License file");
            ui.text_edit_singleline(&mut self.license_file);
            if ui.button("Import").clicked() {
                match license::import_unverified(
                    Path::new(&self.license_file),
                    &paths::config_dir().join("entitlement.license"),
                ) {
                    Ok(_) => {
                        self.notice =
                            "Imported, but issuer signature unverified; not a paid entitlement."
                                .into()
                    }
                    Err(e) => self.notice = e.to_string(),
                }
            }
        });
        ui.label(license::status(
            &paths::config_dir().join("entitlement.license"),
        ));
    }
}
impl eframe::App for RendApp {
    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.stop_chat();
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll();
        ui.ctx().request_repaint_after(Duration::from_millis(100));
        egui::Frame::central_panel(ui.style()).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.set_min_width(210.0);
                    self.nav(ui);
                });
                ui.separator();
                ui.vertical(|ui| {
                    ui.set_max_width(860.0);
                    match self.mode {
                        Mode::Chat => self.chat(ui),
                        Mode::Models => self.models(ui),
                        Mode::Proof => self.proof(ui),
                        Mode::GenPerf => self.genperf(ui),
                        Mode::Settings => self.settings(ui),
                    }
                    if !self.notice.is_empty() {
                        ui.add_space(12.0);
                        ui.colored_label(ACCENT, &self.notice);
                    }
                });
            });
        });
        if self.first_run {
            egui::Window::new("Set up Rend")
                .collapsible(false)
                .resizable(false)
                .show(ui.ctx(), |ui| {
                    ui.label(format!("Step {} of 4", self.onboarding_step + 1));
                    match self.onboarding_step {
                        0 => {
                            ui.heading("Keep the PC. Scale the software.");
                            ui.label("Rend aims to help demanding local tasks work within a memory limit. This preview has not demonstrated faster AI or extra physical RAM.");
                            ui.label("We'll choose a model, point Rend to a local engine, then try Chat and read Proof together.");
                        }
                        1 => {
                            ui.heading("Choose a model");
                            ui.label("A model is the file used for local chat. Get the small sample online or use a GGUF file already on your PC.");
                            if ui.button("Open Models").clicked() {
                                self.mode = Mode::Models;
                            }
                        }
                        2 => {
                            ui.heading("Connect the local engine");
                            ui.label("The engine runs the model on your computer. Open Settings to get the pinned local CPU engine on Windows, or provide a compatible engine yourself.");
                            if ui.button("Open Settings").clicked() {
                                self.mode = Mode::Settings;
                            }
                        }
                        _ => {
                            ui.heading("Try Chat, then read Proof");
                            ui.label("Chat streams a response from the local engine. Proof currently checks file-window arithmetic only; its ratio does not mean your computer is faster.");
                            if ui.button("Open Chat").clicked() {
                                self.mode = Mode::Chat;
                            }
                        }
                    }
                    ui.horizontal(|ui| {
                        if self.onboarding_step > 0 && ui.button("Back").clicked() {
                            self.onboarding_step -= 1;
                        }
                        if self.onboarding_step < 3 {
                            if ui.button("Next").clicked() {
                                self.onboarding_step += 1;
                            }
                        } else if ui.button("Close guide").clicked() {
                            let directory = paths::config_dir();
                            match fs::create_dir_all(&directory)
                                .and_then(|_| fs::write(directory.join("onboarded"), b"1"))
                            {
                                Ok(()) => self.first_run = false,
                                Err(error) => {
                                    self.notice = format!("Could not save guide state: {error}")
                                }
                            }
                        }
                    });
                });
        }
    }
}

/// Experimental Rend-owned greedy decode for the chat view. Streams decoded
/// text over `tx` and honours `cancel`. Scalar row-window kernels are slow
/// (seconds per token); the point is the bounded footprint, not speed.
fn rend_decode(
    model_path: &Path,
    prompt: &str,
    max_tokens: usize,
    cancel: &AtomicBool,
    tx: &mpsc::Sender<String>,
) -> Result<(), String> {
    let tracker =
        BudgetTracker::new(MemoryPlane::Dram, 64 * 1024 * 1024).map_err(|e| format!("{e:?}"))?;
    let mut model = quant_window::WindowModel::open(model_path)?;
    model.set_reference_activation_rounding(true);
    let tokenizer = GgufBpe::load(model.index(), model_path)?;
    let prompt_ids = tokenizer.encode(prompt)?;
    let ids: Vec<usize> = prompt_ids.iter().map(|id| *id as usize).collect();
    let eos = qwen_window::QwenConfig::from_index(model.index())
        .ok()
        .and_then(|c| c.eos_token_id);
    let start = Instant::now();
    let mut pending = Vec::new();
    let result =
        qwen_window::generate_greedy_with(&mut model, &ids, max_tokens, &tracker, cancel, |id| {
            if Some(id) == eos {
                return Ok(());
            }
            let id = u32::try_from(id).map_err(|_| "generated token ID too large")?;
            if tokenizer.is_padding(id) {
                return Err(format!("model selected padded token ID {id}"));
            }
            if let Some(chunk) = tokenizer.push_token(&mut pending, id)? {
                let _ = tx.send(chunk);
            }
            Ok(())
        })?;
    if !pending.is_empty() {
        let _ = tx.send(String::from_utf8_lossy(&pending).into_owned());
    }
    let seconds = start.elapsed().as_secs_f64();
    let _ = tx.send(format!(
        "\n\n· Rend engine: {} tokens in {:.1}s ({:.2} tok/s), owner peak {} bytes",
        result.token_ids.len(),
        seconds,
        result.token_ids.len() as f64 / seconds,
        tracker.peak()
    ));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_model_does_not_start_a_worker() {
        let mut app = RendApp::default();
        app.start_chat();
        assert!(!app.busy);
        assert!(app.chat_rx.is_none());
        assert!(app.notice.contains("Select a downloaded"));
    }

    #[test]
    #[cfg(windows)]
    #[ignore = "requires REND_TEST_MODEL and the pinned installed Windows engine"]
    fn local_engine_streams_a_real_model_answer() {
        let mut app = RendApp {
            model: std::env::var("REND_TEST_MODEL").unwrap(),
            prompt: "Say exactly READY.".into(),
            temperature: 0.0,
            ..Default::default()
        };
        app.start_chat();
        assert!(app.busy, "{}", app.notice);
        for _ in 0..200 {
            app.poll();
            if !app.busy {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(!app.busy, "engine did not finish in 10 seconds");
        let answer = &app.sessions.back().unwrap().turns.last().unwrap().1;
        assert!(answer.contains("Ready"), "unexpected answer: {answer}");
        assert!(!answer.contains("[end of text]"));
    }

    #[test]
    #[cfg(windows)]
    #[ignore = "requires REND_TEST_MODEL and the pinned installed Windows engine"]
    fn local_engine_stops_and_cleans_up() {
        let mut app = RendApp {
            model: std::env::var("REND_TEST_MODEL").unwrap(),
            prompt: "List a hundred facts in detail.".into(),
            ..Default::default()
        };
        app.start_chat();
        assert!(app.busy, "{}", app.notice);
        app.stop_chat();
        for _ in 0..200 {
            app.poll();
            if !app.busy {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(!app.busy, "stopped engine did not exit in 10 seconds");
        assert!(app
            .sessions
            .back()
            .unwrap()
            .turns
            .last()
            .unwrap()
            .1
            .contains("stopped"));
    }

    #[test]
    fn unavailable_graphics_proof_is_not_green() {
        let mut app = RendApp::default();
        app.run_proof(true);
        let result = app.proof.as_ref().unwrap();
        assert_eq!(result.status, proof::Status::Unsupported);
        assert_eq!(result.cm, None);
        assert!(app.proof_history.is_empty());
    }

    #[test]
    fn five_views_render_empty_and_unsupported_states_without_starting_work() {
        let ctx = egui::Context::default();
        let mut app = RendApp {
            model_dir: std::env::temp_dir()
                .join(format!("rend-absent-models-{}", std::process::id()))
                .display()
                .to_string(),
            ..Default::default()
        };
        for mode in Mode::all() {
            app.mode = mode;
            let mut output = ctx.run_ui(egui::RawInput::default(), |ui| match mode {
                Mode::Chat => app.chat(ui),
                Mode::Models => app.models(ui),
                Mode::Proof => app.proof(ui),
                Mode::GenPerf => app.genperf(ui),
                Mode::Settings => app.settings(ui),
            });
            // This headless test has no GPU renderer to consume texture uploads.
            output.textures_delta.clear();
            assert!(!output.shapes.is_empty());
            assert!(!app.busy);
            assert!(app.download_rx.is_none());
            assert!(!app.boost_enabled);
        }
        app.run_proof(true);
        let mut output = ctx.run_ui(egui::RawInput::default(), |ui| app.proof(ui));
        output.textures_delta.clear();
        assert!(!output.shapes.is_empty());
        assert_eq!(
            app.proof.as_ref().unwrap().status,
            proof::Status::Unsupported
        );
    }
}
