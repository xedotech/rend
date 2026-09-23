use eframe::egui;
use rend_core::{genperf, license, models, paths, proof};
use std::collections::VecDeque;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::Duration;

const INK: egui::Color32 = egui::Color32::from_rgb(228, 235, 242);
const ACCENT: egui::Color32 = egui::Color32::from_rgb(153, 225, 202);
const QWEN_Q3: &str = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q3_k_m.gguf";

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
    sessions: VecDeque<Session>,
    chat_rx: Option<Receiver<String>>,
    download_rx: Option<Receiver<Result<PathBuf, String>>>,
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
            sessions: VecDeque::from([Session { turns: vec![] }]),
            chat_rx: None,
            download_rx: None,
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
            prefetch: true,
            watch_dir: String::new(),
            boost_enabled: false,
            license_file: String::new(),
        }
    }
}
impl RendApp {
    fn poll(&mut self) {
        if let Some(rx) = &self.chat_rx {
            while let Ok(part) = rx.try_recv() {
                if part == "\0END" {
                    self.busy = false;
                    if let Some(session) = self.sessions.back_mut() {
                        session
                            .turns
                            .push(("Rend engine".into(), std::mem::take(&mut self.generation)));
                    }
                } else {
                    self.generation.push_str(&part);
                }
            }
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
                    std::env::current_exe()
                        .ok()?
                        .parent()
                        .map(|p| p.join("sidecar/llama-cli.exe"))
                }
                #[cfg(not(windows))]
                {
                    None
                }
            });
        let Some(engine) = engine.filter(|p| p.is_file()) else {
            self.notice =
                "Install llama-cli and set REND_LLAMA_CLI (or install the Windows sidecar).".into();
            return;
        };
        let input = self.prompt.trim().to_owned();
        if input.is_empty() {
            return;
        }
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
        self.chat_rx = Some(rx);
        thread::spawn(move || {
            let result = Command::new(engine)
                .args([
                    "-m", &model, "-p", &prompt, "-c", ctx, "-b", batch, "--temp", &temp,
                ])
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn();
            match result {
                Ok(mut child) => {
                    if let Some(mut output) = child.stdout.take() {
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
                    }
                    match child.wait() {
                        Ok(status) if !status.success() => {
                            let _ =
                                tx.send(format!("\nEngine exited {status}; generation failed."));
                        }
                        Err(error) => {
                            let _ = tx.send(format!("\nEngine error: {error}"));
                        }
                        _ => {}
                    }
                }
                Err(error) => {
                    let _ = tx.send(format!("Engine launch failed: {error}"));
                }
            }
            let _ = tx.send("\0END".into());
        });
    }
    fn download(&mut self) {
        let dir = PathBuf::from(&self.model_dir);
        let target = dir.join("qwen2.5-0.5b-instruct-q3_k_m.gguf");
        self.notice = "Downloading Qwen 0.5B Q3 from its publisher; model is not bundled.".into();
        let (tx, rx) = mpsc::channel();
        self.download_rx = Some(rx);
        thread::spawn(move || {
            let result = (|| {
                fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
                let partial = target.with_extension("gguf.part");
                let status = Command::new("curl")
                    .args([
                        "--location",
                        "--fail",
                        "--silent",
                        "--show-error",
                        "--output",
                    ])
                    .arg(&partial)
                    .arg(QWEN_Q3)
                    .status()
                    .map_err(|e| e.to_string())?;
                if !status.success() {
                    let _ = fs::remove_file(&partial);
                    return Err(format!("download failed: {status}"));
                }
                if let Err(error) = models::check_gguf_header(&partial) {
                    let _ = fs::remove_file(&partial);
                    return Err(format!("download has an invalid GGUF header: {error}"));
                }
                fs::rename(partial, &target).map_err(|e| e.to_string())?;
                Ok(target)
            })();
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
                [ui.available_width() - 90.0, 32.0],
                egui::TextEdit::singleline(&mut self.prompt).hint_text("Ask the local model…"),
            );
            if ui
                .add_enabled(!self.busy, egui::Button::new("Send"))
                .clicked()
            {
                self.start_chat();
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
        ui.label("Optional · Start a file-heavy app through Rend. It can ask the operating system to prepare a file for reading; results depend on your PC and task.");
        ui.horizontal(|ui| {
            ui.label("Program path");
            ui.text_edit_singleline(&mut self.workload);
        });
        ui.horizontal(|ui| {
            ui.label("Input file");
            ui.text_edit_singleline(&mut self.prefetch_file);
        });
        ui.checkbox(
            &mut self.prefetch,
            "Prefetch input (CAD / Photo / Video / 3D default ON)",
        );
        if ui.button("Launch").clicked() {
            let prefetched =
                !self.prefetch || genperf::advise(Path::new(&self.prefetch_file)).is_ok();
            if !prefetched {
                self.notice = "Prefetch failed or unsupported; workload was not launched.".into();
            } else {
                match Command::new(&self.workload).spawn() {
                    Ok(_) => {
                        self.notice =
                            "Workload launched; measure against an independent baseline.".into()
                    }
                    Err(e) => self.notice = e.to_string(),
                }
            }
        }
        ui.separator();
        ui.label("CPU ffmpeg encode: 0.993× NO GAIN on the build VM (60 random 512×512 frames, libx264 medium). Measure your own workload before claiming a benefit.");
    }
    fn settings(&mut self, ui: &mut egui::Ui) {
        ui.heading("Settings");
        ui.label("Step 2 · Set up the local model engine, then return to Chat. The engine runs the model on your PC.");
        ui.add(egui::Slider::new(&mut self.temperature, 0.0..=1.5).text("Temperature"));
        ui.label(
            "Engine: set REND_LLAMA_CLI to a local llama-cli; Windows can place it in sidecar/.",
        );
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.boost_enabled, "Silent OS Boost (default OFF)");
            if ui.button("Apply").clicked() {
                let name = if cfg!(windows) {
                    "rend-cli.exe"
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
                            ui.label("The engine runs the model on your computer. This preview requires a compatible llama-cli; Settings explains how to provide it.");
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
