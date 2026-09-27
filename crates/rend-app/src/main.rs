mod capped;
#[cfg(windows)]
mod engine_download;
mod model_download;
mod theme;

use eframe::egui::{self, RichText, Vec2};
use rend_core::budget::{BudgetTracker, MemoryPlane};
use rend_core::{
    ceiling, genperf, gguf_bpe::GgufBpe, gguf_index, license, models, paths, proof, quant_window,
    qwen_window, sysmem,
};
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use theme::{Palette, Tone};

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Rend")
            .with_inner_size([1240.0, 820.0])
            .with_min_inner_size([900.0, 620.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Rend",
        options,
        Box::new(|cc| {
            theme::install_fonts(&cc.egui_ctx);
            let app = RendApp::default();
            theme::apply(&cc.egui_ctx, &app.palette());
            Ok(Box::new(app))
        }),
    )
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Home,
    Chat,
    Models,
    Proof,
    Scale,
    GenPerf,
    Settings,
}
impl Mode {
    fn all() -> [Self; 7] {
        [
            Self::Home,
            Self::Chat,
            Self::Models,
            Self::Proof,
            Self::Scale,
            Self::GenPerf,
            Self::Settings,
        ]
    }
    fn label(self) -> &'static str {
        match self {
            Self::Home => "Start here",
            Self::Chat => "Chat",
            Self::Models => "Models",
            Self::Proof => "Proof",
            Self::Scale => "Scale out",
            Self::GenPerf => "GenPerf",
            Self::Settings => "Settings",
        }
    }
    fn hint(self) -> &'static str {
        match self {
            Self::Home => "Your guided setup",
            Self::Chat => "Ask the local model",
            Self::Models => "Get or choose a model",
            Self::Proof => "What was really used",
            Self::Scale => "Nodes, racks, fleets",
            Self::GenPerf => "Launch file-heavy apps",
            Self::Settings => "Engine, boost, license",
        }
    }
}

#[derive(Clone)]
struct Turn {
    user: bool,
    text: String,
    meta: Option<String>,
}
struct Session {
    turns: Vec<Turn>,
}

/// Guided-journey progress, persisted so a returning user resumes.
#[derive(Default, Clone, Copy)]
struct Journey {
    model: bool,
    chat: bool,
    proof: bool,
}
impl Journey {
    fn path() -> PathBuf {
        paths::config_dir().join("journey")
    }
    fn load() -> Self {
        let s = fs::read_to_string(Self::path()).unwrap_or_default();
        Self {
            model: s.contains("model"),
            chat: s.contains("chat"),
            proof: s.contains("proof"),
        }
    }
    fn save(&self) {
        let mut s = String::new();
        for (flag, name) in [
            (self.model, "model"),
            (self.chat, "chat"),
            (self.proof, "proof"),
        ] {
            if flag {
                s.push_str(name);
                s.push('\n');
            }
        }
        let _ = fs::create_dir_all(paths::config_dir());
        let _ = fs::write(Self::path(), s);
    }
    fn done(&self) -> usize {
        [self.model, self.chat, self.proof]
            .iter()
            .filter(|b| **b)
            .count()
    }
}

/// Facts about this machine, gathered once.
struct Machine {
    ram: Option<u64>,
    tier: Option<sysmem::Tier>,
    cpus: usize,
    mechanism: ceiling::Mechanism,
}
impl Machine {
    fn detect() -> Self {
        let ram = sysmem::host_total_bytes();
        Self {
            ram,
            tier: ram.map(sysmem::Tier::from_bytes),
            cpus: thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1),
            mechanism: ceiling::available(),
        }
    }
    fn limit_sentence(&self) -> &'static str {
        match self.mechanism {
            ceiling::Mechanism::CgroupV1 | ceiling::Mechanism::CgroupV2 => {
                "This computer can enforce a hard memory limit, counting everything the job touches (including file cache)."
            }
            ceiling::Mechanism::WindowsJobCommit => {
                "Windows can enforce a hard limit on the memory a job commits."
            }
            ceiling::Mechanism::RlimitData => {
                "This computer can enforce a limit on the job's own memory (not the file cache)."
            }
            ceiling::Mechanism::Unenforced => {
                "This operating system can't enforce a hard memory limit for a program, so Rend measures instead and says so."
            }
        }
    }
}

#[derive(Clone)]
struct LiveProof {
    status: proof::Status,
    cm: Option<f64>,
    cap_mib: u64,
    outcome: capped::Outcome,
    model_bytes: u64,
    output: String,
    seconds: f64,
    finished_unix: u64,
}

enum ProofRun {
    Idle,
    Running {
        job: capped::Job,
        cap_mib: u64,
        started: Instant,
        text: String,
    },
}

struct NodeProcess {
    child: Child,
    port: u16,
    status: Arc<Mutex<Option<Value>>>,
    alive: Arc<AtomicBool>,
}

struct RendApp {
    mode: Mode,
    dark: bool,
    journey: Journey,
    machine: Machine,
    cli: Option<PathBuf>,
    // Chat
    model: String,
    model_dir: String,
    filter: String,
    prompt: String,
    profile: usize,
    temperature: f32,
    use_external: bool,
    enforce_chat: bool,
    chat_cap_mib: u64,
    sessions: VecDeque<Session>,
    current: usize,
    chat_rx: Option<Receiver<String>>,
    chat_child: Option<Arc<Mutex<Child>>>,
    chat_stop: Option<Arc<AtomicBool>>,
    chat_job: Option<capped::Job>,
    chat_started: Option<Instant>,
    generation: String,
    busy: bool,
    // Models
    download_rx: Option<Receiver<Result<PathBuf, String>>>,
    download_cancel: Option<Arc<AtomicBool>>,
    download_dir: Option<PathBuf>,
    compat: HashMap<PathBuf, Result<String, String>>,
    delete_confirm: Option<PathBuf>,
    #[cfg(windows)]
    engine_rx: Option<Receiver<Result<PathBuf, String>>>,
    #[cfg(windows)]
    engine_cancel: Option<Arc<AtomicBool>>,
    // Proof
    proof: Option<proof::Proof>,
    proof_history: VecDeque<f64>,
    live: Option<LiveProof>,
    live_history: VecDeque<f64>,
    proof_run: ProofRun,
    proof_cap_mib: u64,
    budget_gib: f64,
    moe_dense: bool,
    expert_dir: String,
    // Scale
    node: Option<NodeProcess>,
    node_port: u16,
    node_cap_mib: u64,
    node_jobs: usize,
    node_lan: bool,
    node_token: String,
    node_join: String,
    fleet_url: String,
    fleet_status: Arc<Mutex<Option<Result<Value, String>>>>,
    // GenPerf / Settings
    workload: String,
    prefetch_file: String,
    prefetch: bool,
    watch_dir: String,
    boost_enabled: bool,
    license_file: String,
    notice: String,
    notice_tone: Tone,
}

impl Default for RendApp {
    fn default() -> Self {
        let journey = Journey::load();
        Self {
            mode: if journey.done() == 3 {
                Mode::Chat
            } else {
                Mode::Home
            },
            dark: fs::read_to_string(paths::config_dir().join("appearance"))
                .map(|s| s.trim() != "light")
                .unwrap_or(true),
            journey,
            machine: Machine::detect(),
            cli: capped::cli_path(),
            model: fs::read_to_string(paths::config_dir().join("model"))
                .map(|s| s.trim().to_string())
                .ok()
                .filter(|m| Path::new(m).is_file())
                .unwrap_or_default(),
            model_dir: paths::models_dir().display().to_string(),
            filter: String::new(),
            prompt: String::new(),
            profile: 0,
            temperature: 0.7,
            use_external: false,
            enforce_chat: true,
            chat_cap_mib: 64,
            sessions: VecDeque::from([Session { turns: vec![] }]),
            current: 0,
            chat_rx: None,
            chat_child: None,
            chat_stop: None,
            chat_job: None,
            chat_started: None,
            generation: String::new(),
            busy: false,
            download_rx: None,
            download_cancel: None,
            download_dir: None,
            compat: HashMap::new(),
            delete_confirm: None,
            #[cfg(windows)]
            engine_rx: None,
            #[cfg(windows)]
            engine_cancel: None,
            proof: None,
            proof_history: VecDeque::new(),
            live: None,
            live_history: VecDeque::new(),
            proof_run: ProofRun::Idle,
            proof_cap_mib: 32,
            budget_gib: 0.0625,
            moe_dense: false,
            expert_dir: String::new(),
            node: None,
            node_port: 8710,
            node_cap_mib: 256,
            node_jobs: 1,
            node_lan: false,
            node_token: String::new(),
            node_join: String::new(),
            fleet_url: "http://127.0.0.1:8700".into(),
            fleet_status: Arc::new(Mutex::new(None)),
            workload: String::new(),
            prefetch_file: String::new(),
            prefetch: true,
            watch_dir: String::new(),
            boost_enabled: false,
            license_file: String::new(),
            notice: String::new(),
            notice_tone: Tone::Neutral,
        }
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn file_name(path: &str) -> String {
    Path::new(path)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_string())
}

fn open_path(target: &str) -> std::io::Result<()> {
    let command = if cfg!(windows) {
        "explorer"
    } else if cfg!(target_os = "macos") {
        "open"
    } else {
        "xdg-open"
    };
    Command::new(command).arg(target).spawn().map(|_| ())
}

impl RendApp {
    fn palette(&self) -> Palette {
        if self.dark {
            theme::DARK
        } else {
            theme::LIGHT
        }
    }

    fn say(&mut self, tone: Tone, text: impl Into<String>) {
        self.notice = text.into();
        self.notice_tone = tone;
    }

    fn session(&mut self) -> &mut Session {
        let i = self.current.min(self.sessions.len() - 1);
        &mut self.sessions[i]
    }

    fn model_ok(&self) -> bool {
        Path::new(&self.model).is_file()
    }

    fn select_model(&mut self, path: PathBuf) {
        self.model = path.display().to_string();
        let _ = fs::create_dir_all(paths::config_dir());
        let _ = fs::write(paths::config_dir().join("model"), &self.model);
        if !self.journey.model {
            self.journey.model = true;
            self.journey.save();
        }
    }

    /// Qwen2 GGUF models run in Rend's own engine; others need an external one.
    fn compatibility(&mut self, path: &Path) -> Result<String, String> {
        self.compat
            .entry(path.to_path_buf())
            .or_insert_with(|| gguf_index::read_index(path).map(|index| index.architecture.clone()))
            .clone()
    }

    fn poll(&mut self) {
        // In-process or external-engine chat.
        let mut chat_finished = false;
        if let Some(rx) = &self.chat_rx {
            while let Ok(part) = rx.try_recv() {
                if part == "\0END" {
                    chat_finished = true;
                } else {
                    self.generation.push_str(&part);
                }
            }
        }
        if chat_finished {
            let (text, meta) = match self.generation.split_once("\n\n· ") {
                Some((t, m)) => (t.to_string(), Some(m.to_string())),
                None => (self.generation.clone(), None),
            };
            let text = text.trim_end();
            let text = text
                .strip_suffix("[end of text]")
                .unwrap_or(text)
                .trim_end();
            self.finish_turn(text.to_string(), meta);
            self.chat_rx = None;
            self.chat_child = None;
            self.chat_stop = None;
        }
        // Capped child chat.
        let mut done = None;
        if let Some(job) = &self.chat_job {
            while let Ok(event) = job.rx.try_recv() {
                match event {
                    capped::Event::Text(t) => self.generation.push_str(&t),
                    capped::Event::Done(o) => done = Some(o),
                }
            }
        }
        if let Some(outcome) = done {
            self.chat_job = None;
            let secs = self
                .chat_started
                .map(|t| t.elapsed().as_secs_f64())
                .unwrap_or(0.0);
            let meta = if outcome.success {
                // "25 tokens in 19.0s (1.32 tok/s), KV …" → first clause only.
                let speed = outcome
                    .stats
                    .as_deref()
                    .and_then(|s| s.split(", KV").next())
                    .unwrap_or("")
                    .replace(" in ", " · ")
                    .replace(" (", " · ")
                    .replace(')', "");
                Some(match &outcome.ceiling {
                    Some(c) => format!(
                        "{speed} · memory peak {} of a {} limit, enforced by the OS",
                        outcome
                            .peak_charged()
                            .map(theme::bytes)
                            .unwrap_or_else(|| "n/a".into()),
                        theme::bytes(c["limit_bytes"].as_u64().unwrap_or(0)),
                    ),
                    None => speed,
                })
            } else if outcome.limit_hit() {
                Some(format!(
                    "Stopped by the {} MiB memory limit after {secs:.1}s. Raise the limit in the toolbar and try again.",
                    self.chat_cap_mib
                ))
            } else {
                Some(format!(
                    "Not completed: {}",
                    outcome.error.unwrap_or_else(|| "stopped".into())
                ))
            };
            let text = self.generation.trim().to_string();
            self.finish_turn(text, meta);
        }
        // Model download.
        if let Some(rx) = &self.download_rx {
            if let Ok(result) = rx.try_recv() {
                match result {
                    Ok(path) => {
                        self.select_model(path);
                        self.say(
                            Tone::Good,
                            "Model downloaded and verified. You're ready to chat.",
                        );
                    }
                    Err(error) => self.say(Tone::Bad, error),
                }
                self.download_rx = None;
                self.download_cancel = None;
                self.download_dir = None;
            }
        }
        #[cfg(windows)]
        if let Some(rx) = &self.engine_rx {
            if let Ok(result) = rx.try_recv() {
                match result {
                    Ok(path) => self.say(
                        Tone::Good,
                        format!("External engine ready at {}.", path.display()),
                    ),
                    Err(error) => self.say(Tone::Bad, error),
                }
                self.engine_rx = None;
                self.engine_cancel = None;
            }
        }
        self.poll_proof();
        if let Some(node) = &mut self.node {
            if let Ok(Some(status)) = node.child.try_wait() {
                node.alive.store(false, Ordering::Relaxed);
                self.node = None;
                self.say(
                    Tone::Bad,
                    format!("The node stopped ({status}). Check the model and memory limit."),
                );
            }
        }
    }

    fn finish_turn(&mut self, text: String, meta: Option<String>) {
        self.busy = false;
        self.generation.clear();
        let answered = !text.is_empty();
        self.session().turns.push(Turn {
            user: false,
            text,
            meta,
        });
        if answered && !self.journey.chat {
            self.journey.chat = true;
            self.journey.save();
        }
    }

    /// ChatML context from the last turns, matching Qwen's template.
    fn chatml(&mut self) -> String {
        self.session()
            .turns
            .iter()
            .rev()
            .take(8)
            .rev()
            .map(|t| {
                let role = if t.user { "user" } else { "assistant" };
                format!("<|im_start|>{role}\n{}<|im_end|>\n", t.text)
            })
            .collect::<String>()
            + "<|im_start|>assistant\n"
    }

    fn start_chat(&mut self) {
        if self.busy || !self.model_ok() {
            self.say(Tone::Warn, "Select a downloaded .gguf model first.");
            return;
        }
        if let Err(error) = models::check_gguf_header(Path::new(&self.model)) {
            self.say(
                Tone::Bad,
                format!("That file isn't a valid GGUF model: {error}"),
            );
            return;
        }
        let input = self.prompt.trim().to_owned();
        if input.is_empty() {
            return;
        }
        let external = external_engine().filter(|p| p.is_file());
        if self.use_external {
            if let Some(engine) = external {
                return self.start_chat_external(engine, input);
            }
            self.use_external = false;
            self.say(
                Tone::Warn,
                "No external engine is installed; using Rend's built-in engine.",
            );
        }
        self.session().turns.push(Turn {
            user: true,
            text: input,
            meta: None,
        });
        self.prompt.clear();
        self.busy = true;
        self.generation.clear();
        self.chat_started = Some(Instant::now());
        let prompt = self.chatml();
        let model = PathBuf::from(&self.model);
        if let (true, Some(cli)) = (self.enforce_chat, self.cli.clone()) {
            match capped::spawn(&cli, Some(self.chat_cap_mib), &model, &prompt, 128) {
                Ok(job) => {
                    self.chat_job = Some(job);
                    return;
                }
                Err(e) => self.say(
                    Tone::Warn,
                    format!("Couldn't start the capped worker ({e}); running in-process."),
                ),
            }
        }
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

    fn start_chat_external(&mut self, engine: PathBuf, input: String) {
        self.session().turns.push(Turn {
            user: true,
            text: input,
            meta: None,
        });
        self.prompt.clear();
        self.busy = true;
        self.generation.clear();
        let prompt = self
            .session()
            .turns
            .iter()
            .rev()
            .take(8)
            .rev()
            .map(|t| format!("{}: {}\n", if t.user { "You" } else { "Rend" }, t.text))
            .collect::<String>();
        let ctx = if self.profile == 0 { "512" } else { "1024" };
        let batch = if self.profile == 0 { "32" } else { "64" };
        let temp = self.temperature.to_string();
        let (tx, rx) = mpsc::channel();
        let mut child = match Command::new(engine)
            .args([
                "-m",
                &self.model,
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
                self.say(Tone::Bad, format!("Engine launch failed: {error}"));
                return;
            }
        };
        let Some(mut output) = child.stdout.take() else {
            let _ = child.kill();
            self.busy = false;
            self.say(Tone::Bad, "Engine produced no output stream.");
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
        if let Some(job) = &self.chat_job {
            job.stop();
        }
        self.say(Tone::Neutral, "Stopping the answer…");
    }

    fn download(&mut self) {
        let dir = PathBuf::from(&self.model_dir);
        self.say(
            Tone::Neutral,
            "Downloading Qwen 0.5B; Rend verifies the publisher's file hash before use.",
        );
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
        self.say(
            Tone::Neutral,
            "Getting the pinned external CPU engine; verifying it before setup.",
        );
        let (tx, rx) = mpsc::channel();
        self.engine_rx = Some(rx);
        let cancel = Arc::new(AtomicBool::new(false));
        self.engine_cancel = Some(cancel.clone());
        thread::spawn(move || {
            let result = engine_download::download(&cancel);
            let _ = tx.send(result);
        });
    }

    /// Structural checks: DRAM file window, or VRAM (unsupported).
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
            Err(e) => self.say(
                Tone::Warn,
                format!("The file check needs a local model: {e}"),
            ),
        }
    }

    fn start_live_proof(&mut self) {
        if !matches!(self.proof_run, ProofRun::Idle) {
            return;
        }
        if !self.model_ok() {
            self.say(
                Tone::Warn,
                "Choose a model first; Proof measures a real answer.",
            );
            return;
        }
        let Some(cli) = self.cli.clone() else {
            self.say(
                Tone::Bad,
                "The Rend command-line tool isn't next to the app, so a limit can't be applied. Reinstall Rend.",
            );
            return;
        };
        let prompt = "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n";
        match capped::spawn(
            &cli,
            Some(self.proof_cap_mib),
            Path::new(&self.model),
            prompt,
            8,
        ) {
            Ok(job) => {
                self.proof_run = ProofRun::Running {
                    job,
                    cap_mib: self.proof_cap_mib,
                    started: Instant::now(),
                    text: String::new(),
                }
            }
            Err(e) => self.say(Tone::Bad, format!("Couldn't start the proof run: {e}")),
        }
    }

    fn poll_proof(&mut self) {
        let mut finished = None;
        if let ProofRun::Running {
            job,
            cap_mib,
            started,
            text,
        } = &mut self.proof_run
        {
            while let Ok(event) = job.rx.try_recv() {
                match event {
                    capped::Event::Text(t) => text.push_str(&t),
                    capped::Event::Done(o) => {
                        finished =
                            Some((o, *cap_mib, started.elapsed().as_secs_f64(), text.clone()))
                    }
                }
            }
        }
        let Some((outcome, cap_mib, seconds, output)) = finished else {
            return;
        };
        self.proof_run = ProofRun::Idle;
        let model_bytes = fs::metadata(&self.model).map(|m| m.len()).unwrap_or(0);
        let peak = if outcome.enforced() {
            outcome.peak_charged()
        } else {
            outcome.peak_rss()
        };
        let cm = peak
            .filter(|p| *p > 0 && outcome.success)
            .map(|p| model_bytes as f64 / p as f64);
        let status = match (outcome.success, outcome.enforced(), cm) {
            (true, true, Some(v)) if v >= 2.0 => proof::Status::Green,
            (true, _, _) => proof::Status::Yellow,
            _ => proof::Status::Red,
        };
        if let Some(v) = cm {
            self.live_history.push_back(v);
            if self.live_history.len() > 24 {
                self.live_history.pop_front();
            }
        }
        if outcome.success && !self.journey.proof {
            self.journey.proof = true;
            self.journey.save();
        }
        self.live = Some(LiveProof {
            status,
            cm,
            cap_mib,
            outcome,
            model_bytes,
            output: output.trim().to_string(),
            seconds,
            finished_unix: unix_now(),
        });
    }

    fn live_json(&self, l: &LiveProof) -> Value {
        json!({
            "plane": "dram",
            "method": "live decode under kernel ceiling",
            "status": l.status.as_str(),
            "cm": l.cm,
            "model": file_name(&self.model),
            "model_bytes": l.model_bytes,
            "cap_mib": l.cap_mib,
            "ceiling": l.outcome.ceiling,
            "decoder_stats": l.outcome.stats,
            "output": l.output,
            "seconds": l.seconds,
            "finished_unix": l.finished_unix,
            "host": {"os": std::env::consts::OS, "arch": std::env::consts::ARCH, "ram_bytes": self.machine.ram, "cpus": self.machine.cpus},
            "caveats": "One run, greedy decoding, 8 tokens. CM = model bytes / kernel-charged peak (Linux cgroups charge page cache on first touch, so pages cached earlier by other processes are not counted; Windows counts commit). A cold-cache run is the strict case. Not FLOPS or speed.",
        })
    }

    fn start_node(&mut self) {
        if self.node.is_some() {
            return;
        }
        let Some(cli) = self.cli.clone() else {
            self.say(
                Tone::Bad,
                "The Rend command-line tool isn't next to the app.",
            );
            return;
        };
        if !self.model_ok() {
            self.say(Tone::Warn, "Choose a model before starting a node.");
            return;
        }
        if self.node_lan && self.node_token.trim().len() < 12 {
            self.say(
                Tone::Warn,
                "Sharing on your network needs an access token of at least 12 characters.",
            );
            return;
        }
        let bind = if self.node_lan {
            "0.0.0.0"
        } else {
            "127.0.0.1"
        };
        let mut command = Command::new(&cli);
        command
            .args(["serve", "--model", &self.model])
            .args(["--bind", &format!("{bind}:{}", self.node_port)])
            .args(["--cap-mib", &self.node_cap_mib.to_string()])
            .args(["--max-jobs", &self.node_jobs.to_string()]);
        if !self.machine.mechanism.enforced() {
            command.arg("--allow-unenforced");
        }
        if self.node_lan {
            command.args(["--token", self.node_token.trim()]);
        }
        if !self.node_join.trim().is_empty() {
            command.args(["--join", self.node_join.trim()]).args([
                "--advertise",
                &format!("http://127.0.0.1:{}", self.node_port),
            ]);
        }
        command
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x0800_0000);
        }
        ceiling::die_with_parent(&mut command);
        match command.spawn() {
            Ok(child) => {
                let status = Arc::new(Mutex::new(None));
                let alive = Arc::new(AtomicBool::new(true));
                let (s, a, port) = (Arc::clone(&status), Arc::clone(&alive), self.node_port);
                let token = self.node_lan.then(|| self.node_token.trim().to_string());
                thread::spawn(move || {
                    let endpoint = rend_serve::http::Endpoint {
                        host: "127.0.0.1".into(),
                        port,
                    };
                    while a.load(Ordering::Relaxed) {
                        let value = rend_serve::http::fetch(
                            &endpoint,
                            "GET",
                            "/v1/status",
                            token.as_deref(),
                            b"",
                            Duration::from_secs(2),
                        )
                        .ok()
                        .and_then(|(_, b)| serde_json::from_slice::<Value>(&b).ok());
                        if let Ok(mut slot) = s.lock() {
                            *slot = value;
                        }
                        thread::sleep(Duration::from_millis(1500));
                    }
                });
                self.node = Some(NodeProcess {
                    child,
                    port: self.node_port,
                    status,
                    alive,
                });
                self.say(
                    Tone::Good,
                    "Starting the node. It calibrates on the model for a few seconds.",
                );
            }
            Err(e) => self.say(Tone::Bad, format!("Couldn't start the node: {e}")),
        }
    }

    fn stop_node(&mut self) {
        if let Some(mut node) = self.node.take() {
            node.alive.store(false, Ordering::Relaxed);
            let _ = node.child.kill();
            let _ = node.child.wait();
            self.say(Tone::Neutral, "Node stopped.");
        }
    }

    fn connect_fleet(&mut self) {
        let url = self.fleet_url.trim().to_string();
        let slot = Arc::clone(&self.fleet_status);
        if let Ok(mut s) = slot.lock() {
            *s = None;
        }
        thread::spawn(move || {
            let result = rend_serve::http::Endpoint::parse(&url).and_then(|e| {
                rend_serve::http::fetch(&e, "GET", "/v1/status", None, b"", Duration::from_secs(3))
                    .map_err(|e| e.to_string())
                    .and_then(|(code, body)| {
                        if code == 401 {
                            return Err(
                                "This fleet needs an access token. Open its console to sign in."
                                    .into(),
                            );
                        }
                        serde_json::from_slice::<Value>(&body).map_err(|e| e.to_string())
                    })
            });
            if let Ok(mut s) = slot.lock() {
                *s = Some(result);
            }
        });
    }

    // ───────────────────────────── Views ─────────────────────────────

    fn nav(&mut self, ui: &mut egui::Ui) {
        let p = self.palette();
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            let (rect, _) = ui.allocate_exact_size(Vec2::splat(30.0), egui::Sense::hover());
            ui.painter()
                .rect_filled(rect, egui::CornerRadius::same(9), p.raised);
            ui.painter().rect_stroke(
                rect,
                egui::CornerRadius::same(9),
                egui::Stroke::new(1.0, p.line),
                egui::StrokeKind::Inside,
            );
            ui.painter().text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "R",
                theme::heading_font(17.0),
                p.accent,
            );
            ui.label(
                RichText::new("REND")
                    .font(theme::heading_font(15.0))
                    .color(p.ink)
                    .extra_letter_spacing(2.5),
            );
        });
        ui.add_space(22.0);
        for (i, mode) in Mode::all().into_iter().enumerate() {
            let active = self.mode == mode;
            let fill = if active {
                p.raised
            } else {
                egui::Color32::TRANSPARENT
            };
            let response = egui::Frame::new()
                .fill(fill)
                .stroke(if active {
                    egui::Stroke::new(1.0, p.line)
                } else {
                    egui::Stroke::NONE
                })
                .corner_radius(egui::CornerRadius::same(10))
                .inner_margin(egui::Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        let dot = if active { p.accent } else { p.line };
                        let (r, _) = ui.allocate_exact_size(Vec2::splat(8.0), egui::Sense::hover());
                        ui.painter().circle_filled(r.center(), 3.5, dot);
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 1.0;
                            ui.label(RichText::new(mode.label()).color(if active {
                                p.ink
                            } else {
                                p.ink2
                            }));
                            ui.label(RichText::new(mode.hint()).size(11.5).color(p.muted));
                        });
                    });
                })
                .response
                .interact(egui::Sense::click());
            let response = response.on_hover_text(format!("Ctrl+{}", i + 1));
            if response.clicked() {
                self.mode = mode;
            }
            ui.add_space(2.0);
        }
        ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
            ui.add_space(8.0);
            ui.label(
                RichText::new(format!("v{} · preview", env!("CARGO_PKG_VERSION")))
                    .size(11.0)
                    .color(p.muted),
            );
            let done = self.journey.done();
            if done < 3 {
                theme::meter(ui, &p, done as f32 / 3.0, None);
                ui.label(
                    RichText::new(format!("Setup {done} of 3 done"))
                        .size(12.0)
                        .color(p.ink2),
                );
            }
        });
    }

    fn home(&mut self, ui: &mut egui::Ui) {
        let p = self.palette();
        theme::title(
            ui,
            &p,
            "Keep the machine. Scale the software.",
            "Rend runs AI on this computer under a hard memory limit, then shows you exactly what it used.",
        );
        ui.columns(2, |cols| {
            theme::card(&mut cols[0], &p, |ui| {
                theme::eyebrow(ui, &p, "Three steps");
                ui.add_space(6.0);
                let steps = [
                    (
                        self.journey.model,
                        "Get a model",
                        "The file that answers your questions. A small verified one downloads in about a minute.",
                        Mode::Models,
                        "Open Models",
                    ),
                    (
                        self.journey.chat,
                        "Ask a question",
                        "Rend's own engine answers on this computer — no account, no cloud.",
                        Mode::Chat,
                        "Open Chat",
                    ),
                    (
                        self.journey.proof,
                        "See the proof",
                        "Run a short answer under a strict memory limit and read what it really used.",
                        Mode::Proof,
                        "Open Proof",
                    ),
                ];
                let next = steps.iter().position(|s| !s.0);
                for (i, (done, name, text, mode, cta)) in steps.into_iter().enumerate() {
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        let (r, _) = ui.allocate_exact_size(Vec2::splat(26.0), egui::Sense::hover());
                        let (fill, fg) = if done {
                            (p.accent, p.on_primary)
                        } else if Some(i) == next {
                            (p.ink, p.on_primary)
                        } else {
                            (p.well, p.muted)
                        };
                        ui.painter().circle_filled(r.center(), 13.0, fill);
                        if done {
                            let c = r.center();
                            ui.painter().add(egui::Shape::line(
                                vec![
                                    c + Vec2::new(-5.0, 0.5),
                                    c + Vec2::new(-1.5, 4.0),
                                    c + Vec2::new(5.5, -3.5),
                                ],
                                egui::Stroke::new(2.2, fg),
                            ));
                        } else {
                            ui.painter().text(
                                r.center(),
                                egui::Align2::CENTER_CENTER,
                                (i + 1).to_string(),
                                theme::heading_font(13.0),
                                fg,
                            );
                        }
                        ui.vertical(|ui| {
                            ui.label(RichText::new(name).font(theme::heading_font(16.0)).color(p.ink));
                            ui.label(RichText::new(text).size(13.0).color(p.ink2));
                            if Some(i) == next {
                                ui.add_space(4.0);
                                if theme::primary(ui, &p, cta, true).clicked() {
                                    self.mode = mode;
                                }
                            }
                        });
                    });
                    ui.add_space(6.0);
                }
                if next.is_none() {
                    ui.horizontal(|ui| theme::chip(ui, &p, "ALL SET", Tone::Good));
                    theme::help(ui, &p, "You can run bigger jobs, share this computer as a node, or connect to a fleet from Scale out.");
                }
            });
            theme::card(&mut cols[1], &p, |ui| {
                theme::eyebrow(ui, &p, "This computer");
                ui.add_space(4.0);
                let tier = self.machine.tier.map(|t| t.as_str()).unwrap_or("unknown");
                theme::kv(
                    ui,
                    &p,
                    &[
                        ("System", format!("{} · {}", std::env::consts::OS, std::env::consts::ARCH)),
                        ("Memory", self.machine.ram.map(theme::bytes).unwrap_or_else(|| "unknown".into())),
                        ("CPU threads", self.machine.cpus.to_string()),
                        ("Class", tier.to_string()),
                        ("Hard limit", self.machine.mechanism.as_str().to_string()),
                    ],
                );
                ui.add_space(6.0);
                theme::help(ui, &p, self.machine.limit_sentence());
                theme::help(ui, &p, "Rend works from 8 GB laptops to rack servers; the class only sets sensible defaults.");
            });
        });
        ui.add_space(12.0);
        theme::card(ui, &p, |ui| {
            theme::eyebrow(ui, &p, "Straight answers");
            ui.add_space(4.0);
            for (yes, text) in [
                (true, "Runs a real model inside a memory limit the operating system enforces, and reports the measured peak."),
                (true, "On a Linux test machine it answered identically to a popular engine under a 16 MiB limit, where that engine needed 256 MiB."),
                (false, "It doesn't add RAM or make your computer faster in general. Its own engine is currently slower when memory is plentiful."),
                (false, "Graphics-card memory isn't supported yet, and results depend on your computer — Proof shows yours."),
            ] {
ui.horizontal_top(|ui| {
                    ui.add_sized(
                        [86.0, 24.0],
                        |ui: &mut egui::Ui| {
                            ui.horizontal(|ui| {
                                theme::chip(
                                    ui,
                                    &p,
                                    if yes { "DOES" } else { "DOESN'T" },
                                    if yes { Tone::Good } else { Tone::Neutral },
                                )
                            })
                            .response
                        },
                    );
                    ui.add(egui::Label::new(RichText::new(text).color(p.ink2)).wrap());
                });
            }
        });
    }

    fn chat(&mut self, ui: &mut egui::Ui) {
        let p = self.palette();
        theme::title(
            ui,
            &p,
            "Chat",
            "Answers come from the model on this computer. Nothing is sent anywhere.",
        );
        if !self.model_ok() {
            theme::card(ui, &p, |ui| {
                theme::eyebrow(ui, &p, "No model yet");
                ui.label(
                    RichText::new("Choose a model to start chatting.")
                        .font(theme::heading_font(18.0))
                        .color(p.ink),
                );
                theme::help(ui, &p, "A model is the file that answers. Get the small verified one, or use a GGUF file you already have.");
                ui.add_space(6.0);
                if theme::primary(ui, &p, "Get a model", true).clicked() {
                    self.mode = Mode::Models;
                }
            });
            return;
        }
        // Toolbar.
        theme::card(ui, &p, |ui| {
            ui.horizontal_wrapped(|ui| {
                theme::chip(ui, &p, &file_name(&self.model), Tone::Neutral);
                ui.separator();
                let external = external_engine().is_some();
                ui.selectable_value(&mut self.use_external, false, "Rend engine")
                    .on_hover_text("Rend's own decoder: runs in a small, enforceable memory footprint. Slower per token.");
                if external {
                    ui.selectable_value(&mut self.use_external, true, "External engine")
                        .on_hover_text("An installed llama.cpp engine: faster, but Rend can't control its memory.");
                }
                ui.separator();
                if !self.use_external {
                    let can_cap = self.cli.is_some();
                    ui.add_enabled(can_cap, egui::Checkbox::new(&mut self.enforce_chat, "Hard memory limit"))
                        .on_hover_text(self.machine.limit_sentence());
                    if self.enforce_chat && can_cap {
                        ui.add(egui::DragValue::new(&mut self.chat_cap_mib).range(8..=65_536).suffix(" MiB").speed(4));
                    }
                } else {
                    ui.add(egui::Slider::new(&mut self.temperature, 0.0..=1.5).text("Temperature"));
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if theme::secondary(ui, "New chat", !self.busy).clicked() {
                        self.sessions.push_back(Session { turns: vec![] });
                        if self.sessions.len() > 8 {
                            self.sessions.pop_front();
                        }
                        self.current = self.sessions.len() - 1;
                    }
                    if self.sessions.len() > 1 {
                        let mut current = self.current;
                        egui::ComboBox::from_id_salt("session")
                            .selected_text(format!("Chat {}", current + 1))
                            .show_ui(ui, |ui| {
                                for i in 0..self.sessions.len() {
                                    ui.selectable_value(&mut current, i, format!("Chat {}", i + 1));
                                }
                            });
                        if !self.busy {
                            self.current = current;
                        }
                    }
                });
            });
        });
        ui.add_space(10.0);
        let composer_h = 120.0;
        let log_h = (ui.available_height() - composer_h).max(160.0);
        theme::card(ui, &p, |ui| {
            egui::ScrollArea::vertical()
                .max_height(log_h - 40.0)
                .min_scrolled_height(log_h - 40.0)
                .stick_to_bottom(true)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    let turns = self.sessions[self.current.min(self.sessions.len() - 1)]
                        .turns
                        .clone();
                    if turns.is_empty() && !self.busy {
                        ui.add_space(24.0);
                        ui.vertical_centered(|ui| {
                            ui.label(
                                RichText::new("Ask anything")
                                    .font(theme::heading_font(22.0))
                                    .color(p.ink),
                            );
                            theme::help(ui, &p, "Try one of these, or type your own below.");
                            ui.add_space(8.0);
                            for s in [
                                "In one sentence, what does a memory limit do?",
                                "Write a haiku about a small computer.",
                                "What is 17 times 23?",
                            ] {
                                if theme::secondary(ui, s, true).clicked() {
                                    self.prompt = s.to_string();
                                    self.start_chat();
                                }
                            }
                        });
                    }
                    for turn in &turns {
                        bubble(ui, &p, turn.user, &turn.text, turn.meta.as_deref());
                    }
                    if self.busy {
                        let secs = self
                            .chat_started
                            .map(|t| t.elapsed().as_secs())
                            .unwrap_or(0);
                        let meta = if self.generation.is_empty() {
                            format!("Thinking… {secs}s · the first word takes the longest")
                        } else {
                            format!("Streaming… {secs}s")
                        };
                        bubble(ui, &p, false, &self.generation, Some(&meta));
                    }
                });
        });
        ui.add_space(10.0);
        let mut send = false;
        ui.horizontal(|ui| {
            let edit = egui::TextEdit::multiline(&mut self.prompt)
                .hint_text("Ask the local model…  (Enter to send, Shift+Enter for a new line)")
                .desired_rows(2)
                .desired_width(ui.available_width() - 110.0)
                .margin(egui::Margin::symmetric(12, 10))
                .return_key(egui::KeyboardShortcut::new(
                    egui::Modifiers::SHIFT,
                    egui::Key::Enter,
                ));
            let response = ui.add(edit);
            if response.has_focus()
                && ui.input(|i| i.key_pressed(egui::Key::Enter) && !i.modifiers.shift)
            {
                send = true;
            }
            ui.vertical(|ui| {
                if self.busy {
                    if theme::secondary(ui, "Stop", true).clicked() {
                        self.stop_chat();
                    }
                } else if theme::primary(ui, &p, "Send", !self.prompt.trim().is_empty()).clicked() {
                    send = true;
                }
            });
        });
        if send && !self.busy {
            self.start_chat();
        }
    }

    fn models(&mut self, ui: &mut egui::Ui) {
        let p = self.palette();
        theme::title(
            ui,
            &p,
            "Models",
            "Pick the file that answers your questions. Nothing large is bundled; you download only what you use.",
        );
        theme::card(ui, &p, |ui| {
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    theme::eyebrow(ui, &p, "Recommended to start");
                    ui.label(
                        RichText::new("Qwen 2.5 · 0.5B Instruct")
                            .font(theme::heading_font(18.0))
                            .color(p.ink),
                    );
                    ui.label(
                        RichText::new(format!(
                            "{} · {} · revision {} · SHA-256 checked before use",
                            model_download::SOURCE,
                            theme::bytes(model_download::SIZE),
                            &model_download::REVISION[..10]
                        ))
                        .size(12.5)
                        .color(p.muted),
                    );
                    ui.horizontal(|ui| {
                        theme::chip(ui, &p, "RUNS IN REND ENGINE", Tone::Good);
                        theme::chip(ui, &p, "SMALL · FAST TO GET", Tone::Neutral);
                    });
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if self.download_rx.is_some() {
                        if theme::secondary(ui, "Cancel", true).clicked() {
                            if let Some(cancel) = &self.download_cancel {
                                cancel.store(true, Ordering::Relaxed);
                                self.say(
                                    Tone::Neutral,
                                    "Cancelling and removing the partial file…",
                                );
                            }
                        }
                    } else if theme::primary(ui, &p, "Get model", true).clicked() {
                        self.download();
                    }
                });
            });
            if let Some(directory) = &self.download_dir {
                let downloaded = fs::metadata(model_download::partial_path(directory))
                    .map(|m| m.len())
                    .unwrap_or(0);
                let frac = downloaded as f32 / model_download::SIZE as f32;
                ui.add_space(6.0);
                ui.add(
                    egui::ProgressBar::new(frac)
                        .text(format!(
                            "{} of {} · verifying when complete",
                            theme::bytes(downloaded),
                            theme::bytes(model_download::SIZE)
                        ))
                        .fill(p.accent)
                        .corner_radius(egui::CornerRadius::same(99)),
                );
            }
        });
        ui.add_space(12.0);
        theme::card(ui, &p, |ui| {
            ui.horizontal(|ui| {
                theme::eyebrow(ui, &p, "On this computer");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if theme::secondary(ui, "Open folder", true).clicked() {
                        let _ = fs::create_dir_all(&self.model_dir);
                        if let Err(e) = open_path(&self.model_dir) {
                            self.say(Tone::Bad, e.to_string());
                        }
                    }
                    ui.add(
                        egui::TextEdit::singleline(&mut self.filter)
                            .hint_text("Filter")
                            .desired_width(160.0),
                    );
                });
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Folder").color(p.muted));
                ui.add(
                    egui::TextEdit::singleline(&mut self.model_dir)
                        .desired_width(ui.available_width()),
                );
            });
            ui.add_space(6.0);
            let mut entries: Vec<(PathBuf, u64)> = fs::read_dir(&self.model_dir)
                .map(|rd| {
                    rd.flatten()
                        .map(|e| e.path())
                        .filter(|p| {
                            p.extension()
                                .is_some_and(|x| x.eq_ignore_ascii_case("gguf"))
                        })
                        .filter(|p| {
                            p.file_name()
                                .map(|n| {
                                    n.to_string_lossy()
                                        .to_lowercase()
                                        .contains(&self.filter.to_lowercase())
                                })
                                .unwrap_or(false)
                        })
                        .map(|p| {
                            let len = fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                            (p, len)
                        })
                        .collect()
                })
                .unwrap_or_default();
            entries.sort();
            if entries.is_empty() {
                theme::well(ui, &p, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new("No models here yet").color(p.ink));
                    theme::help(
                        ui,
                        &p,
                        "Get the recommended model above, or put a .gguf file in this folder.",
                    );
                });
            }
            for (path, len) in entries {
                let compat = self.compatibility(&path);
                let selected = Path::new(&self.model) == path;
                theme::well(ui, &p, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            ui.label(
                                RichText::new(
                                    path.file_name().unwrap_or_default().to_string_lossy(),
                                )
                                .color(p.ink),
                            );
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(theme::bytes(len)).size(12.0).color(p.muted),
                                );
                                match &compat {
                                    Ok(arch) if arch == "qwen2" => {
                                        theme::chip(ui, &p, "REND ENGINE", Tone::Good)
                                    }
                                    Ok(arch) => theme::chip(
                                        ui,
                                        &p,
                                        &format!("{} · EXTERNAL ENGINE ONLY", arch.to_uppercase()),
                                        Tone::Warn,
                                    ),
                                    Err(_) => theme::chip(ui, &p, "UNREADABLE", Tone::Bad),
                                }
                            });
                        });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if self.delete_confirm.as_deref() == Some(path.as_path()) {
                                if ui
                                    .button(RichText::new("Delete for good").color(p.bad))
                                    .clicked()
                                {
                                    match fs::remove_file(&path) {
                                        Ok(()) => {
                                            if selected {
                                                self.model.clear();
                                            }
                                            self.say(Tone::Neutral, "Model deleted.");
                                        }
                                        Err(e) => self.say(Tone::Bad, e.to_string()),
                                    }
                                    self.delete_confirm = None;
                                }
                                if ui.button("Keep").clicked() {
                                    self.delete_confirm = None;
                                }
                            } else {
                                if ui.button("Delete…").clicked() {
                                    self.delete_confirm = Some(path.clone());
                                }
                                if selected {
                                    theme::chip(ui, &p, "IN USE", Tone::Good);
                                } else if theme::primary(ui, &p, "Use", true).clicked() {
                                    self.select_model(path.clone());
                                    self.say(
                                        Tone::Good,
                                        "Model selected. Head to Chat when you're ready.",
                                    );
                                }
                            }
                        });
                    });
                });
            }
        });
    }

    fn proof(&mut self, ui: &mut egui::Ui) {
        let p = self.palette();
        theme::title(
            ui,
            &p,
            "Proof",
            "Rend answers a short question inside a strict memory limit, then shows what the operating system measured.",
        );
        ui.columns(2, |cols| {
            theme::card(&mut cols[0], &p, |ui| {
                theme::eyebrow(ui, &p, "Live proof · computer memory (DRAM)");
                ui.add_space(4.0);
                match (&self.proof_run, &self.live) {
                    (ProofRun::Running { cap_mib, started, text, .. }, _) => {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label(RichText::new(format!("Answering under a {cap_mib} MiB limit… {}s", started.elapsed().as_secs())).color(p.ink));
                        });
                        if !text.is_empty() {
                            theme::help(ui, &p, &format!("So far: “{}”", text.trim()));
                        }
                    }
                    (ProofRun::Idle, Some(l)) => {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(l.cm.map(|v| format!("{v:.1}×")).unwrap_or_else(|| "—".into()))
                                    .font(theme::heading_font(56.0))
                                    .color(p.ink),
                            );
                            ui.vertical(|ui| {
                                ui.add_space(14.0);
                                ui.label(RichText::new("capacity multiple").size(12.0).color(p.muted));
                                let tone = match l.status {
                                    proof::Status::Green => Tone::Good,
                                    proof::Status::Yellow => Tone::Warn,
                                    _ => Tone::Bad,
                                };
                                theme::chip(ui, &p, l.status.as_str(), tone);
                            });
                        });
                        let peak = if l.outcome.enforced() { l.outcome.peak_charged() } else { l.outcome.peak_rss() };
                        let sentence = if l.outcome.success && l.outcome.enforced() {
                            format!(
                                "Rend used a {} model while the operating system held it to {} — its measured peak was {}.",
                                theme::bytes(l.model_bytes),
                                theme::bytes(l.cap_mib << 20),
                                peak.map(theme::bytes).unwrap_or_else(|| "n/a".into())
                            )
                        } else if l.outcome.success {
                            "The answer completed, but this system couldn't enforce the limit, so this is a measurement only (YELLOW).".to_string()
                        } else if l.outcome.limit_hit() {
                            format!("The {} MiB limit was too tight for this model, so the operating system stopped it. That's the limit working — raise it and try again.", l.cap_mib)
                        } else {
                            format!("The run didn't complete: {}", l.outcome.error.clone().unwrap_or_else(|| "unknown error".into()))
                        };
                        ui.label(RichText::new(sentence).color(p.ink2));
                        if !l.output.is_empty() {
                            theme::help(ui, &p, &format!("Answer: “{}”", l.output));
                        }
                    }
                    (ProofRun::Idle, None) => {
                        ui.label(RichText::new("No proof yet").font(theme::heading_font(22.0)).color(p.ink));
                        theme::help(ui, &p, "Proof only shows numbers from real work. Run one below — it takes about ten seconds.");
                    }
                }
                ui.add_space(8.0);
                ui.spacing_mut().slider_width = (ui.available_width() - 200.0).clamp(80.0, 320.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Memory limit").color(p.ink2));
                    ui.add(egui::Slider::new(&mut self.proof_cap_mib, 8..=2048).logarithmic(true).suffix(" MiB"));
                });
                let idle = matches!(self.proof_run, ProofRun::Idle);
                ui.horizontal(|ui| {
                    if theme::primary(ui, &p, "Run live proof", idle && self.model_ok()).clicked() {
                        self.start_live_proof();
                    }
                    if !idle && theme::secondary(ui, "Stop", true).clicked() {
                        if let ProofRun::Running { job, .. } = &self.proof_run {
                            job.stop();
                        }
                    }
                });
                if !self.model_ok() {
                    theme::help(ui, &p, "Choose a model in Models first.");
                }
                if self.live_history.len() > 1 {
                    ui.add_space(6.0);
                    theme::eyebrow(ui, &p, "History");
                    let values: Vec<f64> = self.live_history.iter().copied().collect();
                    theme::spark(ui, &p, &values, 40.0);
                }
            });
            theme::card(&mut cols[1], &p, |ui| {
                theme::eyebrow(ui, &p, "How it was measured");
                ui.add_space(4.0);
                if let Some(l) = self.live.clone() {
                    let c = l.outcome.ceiling.clone().unwrap_or(Value::Null);
                    theme::kv(
                        ui,
                        &p,
                        &[
                            ("Limit mechanism", c["mechanism"].as_str().unwrap_or("none").to_string()),
                            ("Limit", theme::bytes(l.cap_mib << 20)),
                            ("Kernel peak", l.outcome.peak_charged().map(theme::bytes).unwrap_or_else(|| "n/a".into())),
                            ("Process peak", l.outcome.peak_rss().map(theme::bytes).unwrap_or_else(|| "n/a".into())),
                            ("Model size", theme::bytes(l.model_bytes)),
                            ("Time", format!("{:.1} s", l.seconds)),
                        ],
                    );
                    ui.add_space(4.0);
                    theme::help(ui, &p, c["limits"].as_str().unwrap_or("No kernel limit was applied."));
                    theme::help(ui, &p, "Pages already cached by earlier runs may be charged elsewhere; a first run after a restart is the strict case.");
                    if let Some(stats) = &l.outcome.stats {
                        theme::help(ui, &p, &format!("Decoder: {stats}"));
                    }
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        if theme::secondary(ui, "Copy summary", true).clicked() {
                            let text = format!(
                                "Rend live proof {}: CM {} — {} model under a {} MiB limit ({}), peak {}, {:.1}s.",
                                l.status.as_str(),
                                l.cm.map(|v| format!("{v:.2}x")).unwrap_or("n/a".into()),
                                theme::bytes(l.model_bytes),
                                l.cap_mib,
                                c["mechanism"].as_str().unwrap_or("none"),
                                l.outcome.peak_charged().map(theme::bytes).unwrap_or("n/a".into()),
                                l.seconds
                            );
                            ui.ctx().copy_text(text);
                            self.say(Tone::Good, "Summary copied.");
                        }
                        if theme::secondary(ui, "Save JSON", true).clicked() {
                            let dir = paths::data_dir().join("proofs");
                            let file = dir.join(format!("proof-{}.json", l.finished_unix));
                            match fs::create_dir_all(&dir).and_then(|_| {
                                fs::write(&file, serde_json::to_string_pretty(&self.live_json(&l)).unwrap_or_default())
                            }) {
                                Ok(()) => self.say(Tone::Good, format!("Saved {}", file.display())),
                                Err(e) => self.say(Tone::Bad, e.to_string()),
                            }
                        }
                    });
                } else {
                    theme::help(ui, &p, "Rend starts the answer as a separate program inside a limit set by the operating system. On Linux the limit also counts file cache the answer reads fresh.");
                    theme::help(ui, &p, "Model pages another program already cached can be charged to that program instead, so the strictest test is the first run after a restart.");
                    theme::help(ui, &p, "Capacity multiple = the model's size ÷ the most memory the answer ever held. Bigger means more work fit into less memory. It's not a speed score.");
                    ui.add_space(4.0);
                    theme::help(ui, &p, self.machine.limit_sentence());
                }
            });
        });
        ui.add_space(12.0);
        theme::card(ui, &p, |ui| {
            ui.horizontal(|ui| {
                theme::eyebrow(ui, &p, "Graphics memory (VRAM)");
                theme::chip(ui, &p, "NOT SUPPORTED YET", Tone::Neutral);
            });
            theme::help(ui, &p, "Rend doesn't manage graphics-card memory yet, so it reports nothing rather than guessing.");
        });
        ui.add_space(12.0);
        egui::CollapsingHeader::new(RichText::new("Advanced · structural checks").color(p.ink2))
            .default_open(false)
            .show(ui, |ui| {
                theme::help(ui, &p, "These read files through a small buffer. They check arithmetic, not whether a model runs.");
                ui.add(egui::Slider::new(&mut self.budget_gib, 0.001..=4.0).text("Buffer ceiling · GiB"));
                ui.horizontal(|ui| {
                    if theme::secondary(ui, "File-window check", self.model_ok()).clicked() {
                        self.run_proof(false);
                    }
                    if theme::secondary(ui, "VRAM check", true).clicked() {
                        self.run_proof(true);
                    }
                });
                ui.horizontal(|ui| {
                    ui.radio_value(&mut self.moe_dense, false, "MoE Default");
                    ui.radio_value(&mut self.moe_dense, true, "MoE Dense");
                    ui.add(egui::TextEdit::singleline(&mut self.expert_dir).hint_text("Expert files folder"));
                    if theme::secondary(ui, "Expert scan", !self.expert_dir.is_empty()).clicked() {
                        let budget = (self.budget_gib * 1_073_741_824.0) as u64;
                        let mode = if self.moe_dense { proof::ExpertMode::Dense } else { proof::ExpertMode::Default };
                        match proof::experts(Path::new(&self.expert_dir), budget, mode) {
                            Ok(result) => {
                                self.say(Tone::Neutral, format!("Loaded {} files, max hot {}. No live MoE decode.", result.loaded, result.hot_peak));
                                self.proof = Some(result.capacity);
                            }
                            Err(e) => self.say(Tone::Bad, e.to_string()),
                        }
                    }
                });
                if let Some(pr) = &self.proof {
                    theme::well(ui, &p, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(RichText::new(pr.markdown()).monospace().size(12.0).color(p.ink2));
                    });
                }
                if self.proof_history.len() > 1 {
                    let values: Vec<f64> = self.proof_history.iter().copied().collect();
                    theme::spark(ui, &p, &values, 32.0);
                }
            });
    }

    fn scale(&mut self, ui: &mut egui::Ui) {
        let p = self.palette();
        theme::title(
            ui,
            &p,
            "Scale out",
            "Share this computer as a node, or watch a fleet of them. Most people don't need this — it's for workstations, racks and data centers.",
        );
        ui.columns(2, |cols| {
            theme::card(&mut cols[0], &p, |ui| {
                theme::eyebrow(ui, &p, "This computer as a node");
                ui.add_space(4.0);
                theme::help(ui, &p, "A node accepts chat requests (OpenAI-compatible) and runs each one only if it fits under a hard memory limit. Extra requests wait or are politely refused — never squeezed in.");
                ui.add_space(6.0);
                let running = self.node.is_some();
                ui.spacing_mut().slider_width = (ui.available_width() - 220.0).clamp(80.0, 320.0);
                ui.add_enabled_ui(!running, |ui| {
                    egui::Grid::new("node-form").num_columns(2).spacing([14.0, 8.0]).show(ui, |ui| {
                        ui.label("Memory limit");
                        ui.add(egui::Slider::new(&mut self.node_cap_mib, 32..=262_144).logarithmic(true).suffix(" MiB"));
                        ui.end_row();
                        ui.label("Jobs at once");
                        ui.add(egui::Slider::new(&mut self.node_jobs, 1..=64));
                        ui.end_row();
                        ui.label("Port");
                        ui.add(egui::DragValue::new(&mut self.node_port).range(1024..=65_535));
                        ui.end_row();
                        ui.label("Join a fleet");
                        ui.add(egui::TextEdit::singleline(&mut self.node_join).hint_text("http://fleet-host:8700 (optional)"));
                        ui.end_row();
                    });
                    ui.checkbox(&mut self.node_lan, "Allow other computers on my network");
                    if self.node_lan {
                        ui.add(egui::TextEdit::singleline(&mut self.node_token).password(true).hint_text("Access token (12+ characters)"));
                    }
                });
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if running {
                        if theme::secondary(ui, "Stop node", true).clicked() {
                            self.stop_node();
                        }
                        let port = self.node.as_ref().map(|n| n.port).unwrap_or(self.node_port);
                        if theme::primary(ui, &p, "Open console", true).clicked() {
                            if let Err(e) = open_path(&format!("http://127.0.0.1:{port}/")) {
                                self.say(Tone::Bad, e.to_string());
                            }
                        }
                    } else if theme::primary(ui, &p, "Start node", self.model_ok() && self.cli.is_some()).clicked() {
                        self.start_node();
                    }
                });
                if !self.model_ok() {
                    theme::help(ui, &p, "Choose a model first.");
                }
                if let Some(node) = &self.node {
                    ui.add_space(8.0);
                    let status = node.status.lock().ok().and_then(|s| s.clone());
                    match status {
                        None => {
                            ui.horizontal(|ui| {
                                ui.spinner();
                                theme::help(ui, &p, "Starting and calibrating…");
                            });
                        }
                        Some(s) => {
                            let c = &s["ceiling"];
                            let limit = c["limit_bytes"].as_u64().unwrap_or(1).max(1);
                            let reserved = c["reserved_bytes"].as_u64().unwrap_or(0);
                            ui.horizontal(|ui| {
                                theme::chip(ui, &p, "RUNNING", Tone::Good);
                                let pr = &s["proof"];
                                let tone = match pr["status"].as_str() {
                                    Some("GREEN") => Tone::Good,
                                    Some("YELLOW") => Tone::Warn,
                                    _ => Tone::Neutral,
                                };
                                let label = pr["cm"].as_f64().map(|v| format!("{v:.1}× {}", pr["status"].as_str().unwrap_or(""))).unwrap_or_else(|| "PROOF AFTER FIRST JOB".into());
                                theme::chip(ui, &p, &label, tone);
                            });
                            theme::meter(ui, &p, reserved as f32 / limit as f32, c["reserved_peak_bytes"].as_u64().map(|v| v as f32 / limit as f32));
                            theme::kv(ui, &p, &[
                                ("Admission ceiling", theme::bytes(limit)),
                                ("Kernel limit", c["kernel"]["limit_bytes"].as_u64().map(theme::bytes).unwrap_or_else(|| "not enforced".into())),
                                ("Jobs", format!("{} running · {} waiting", s["jobs"]["active"], s["jobs"]["queued"])),
                                ("Completed", s["totals"]["completed"].to_string()),
                                ("Endpoint", format!("http://127.0.0.1:{}/v1/chat/completions", node.port)),
                            ]);
                        }
                    }
                }
            });
            theme::card(&mut cols[1], &p, |ui| {
                theme::eyebrow(ui, &p, "Watch a fleet");
                ui.add_space(4.0);
                theme::help(ui, &p, "A fleet sends each request to whichever node has room. Start one with `rend fleet` on any machine.");
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut self.fleet_url).desired_width(ui.available_width() - 100.0));
                    if theme::primary(ui, &p, "Connect", true).clicked() {
                        self.connect_fleet();
                    }
                });
                let status = self.fleet_status.lock().ok().and_then(|s| s.clone());
                match status {
                    None => theme::help(ui, &p, "Not connected."),
                    Some(Err(e)) => {
                        theme::chip(ui, &p, "CAN'T REACH FLEET", Tone::Bad);
                        theme::help(ui, &p, &e);
                    }
                    Some(Ok(s)) if s["role"] == "fleet" => {
                        ui.horizontal(|ui| {
                            theme::stat(ui, &p, &format!("{} / {}", s["nodes_up"], s["nodes_total"]), "nodes healthy");
                            theme::stat(ui, &p, &theme::bytes(s["totals"]["limit_bytes"].as_u64().unwrap_or(0)), "total ceiling");
                        });
                        for n in s["nodes"].as_array().into_iter().flatten() {
                            ui.horizontal(|ui| {
                                theme::chip(ui, &p, if n["healthy"].as_bool() == Some(true) { "UP" } else { "DOWN" },
                                    if n["healthy"].as_bool() == Some(true) { Tone::Good } else { Tone::Bad });
                                ui.label(RichText::new(n["name"].as_str().unwrap_or("?")).color(p.ink));
                                ui.label(RichText::new(format!("{} · routed {}", theme::bytes(n["status"]["ceiling"]["limit_bytes"].as_u64().unwrap_or(0)), n["routed"])).size(12.0).color(p.muted));
                            });
                        }
                        let open = ui
                            .horizontal(|ui| theme::secondary(ui, "Open fleet console", true).clicked())
                            .inner;
                        if open {
                            if let Err(e) = open_path(&self.fleet_url) {
                                self.say(Tone::Bad, e.to_string());
                            }
                        }
                    }
                    Some(Ok(_)) => theme::help(ui, &p, "That address is a single node, not a fleet. Its console is still available in a browser."),
                }
            });
        });
    }

    fn genperf(&mut self, ui: &mut egui::Ui) {
        let p = self.palette();
        theme::title(
            ui,
            &p,
            "GenPerf",
            "Optional. Start a file-heavy app through Rend so it can ask the system to prepare the file first.",
        );
        theme::card(ui, &p, |ui| {
            egui::Grid::new("genperf")
                .num_columns(2)
                .spacing([14.0, 8.0])
                .show(ui, |ui| {
                    ui.label("Program");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.workload)
                            .hint_text("/path/to/app")
                            .desired_width(420.0),
                    );
                    ui.end_row();
                    ui.label("Input file");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.prefetch_file)
                            .hint_text("/path/to/project")
                            .desired_width(420.0),
                    );
                    ui.end_row();
                });
            ui.checkbox(
                &mut self.prefetch,
                "Prepare the input file first (recommended for CAD, photo, video, 3D)",
            );
            if theme::primary(ui, &p, "Launch", !self.workload.trim().is_empty()).clicked() {
                let prefetched =
                    !self.prefetch || genperf::advise(Path::new(&self.prefetch_file)).is_ok();
                if !prefetched {
                    self.say(
                        Tone::Bad,
                        "Couldn't prepare that file, so the app wasn't launched.",
                    );
                } else {
                    match Command::new(&self.workload).spawn() {
                        Ok(_) => self.say(Tone::Good, "Launched. Compare against a normal launch to see if it helps on your computer."),
                        Err(e) => self.say(Tone::Bad, e.to_string()),
                    }
                }
            }
        });
        ui.add_space(12.0);
        theme::card(ui, &p, |ui| {
            theme::eyebrow(ui, &p, "Measured so far");
            theme::help(ui, &p, "On our Linux test machine, file preparation gave no reliable gain (1.013×), and a CPU video encode gained nothing (0.993×). It may help on slow disks with cold files — measure your own task before relying on it.");
        });
    }

    fn settings(&mut self, ui: &mut egui::Ui) {
        let p = self.palette();
        theme::title(ui, &p, "Settings", "");
        theme::card(ui, &p, |ui| {
            theme::eyebrow(ui, &p, "Appearance");
            ui.horizontal(|ui| {
                let before = self.dark;
                ui.selectable_value(&mut self.dark, true, "Dark");
                ui.selectable_value(&mut self.dark, false, "Light");
                if before != self.dark {
                    theme::apply(ui.ctx(), &self.palette());
                    let _ = fs::create_dir_all(paths::config_dir());
                    let _ = fs::write(
                        paths::config_dir().join("appearance"),
                        if self.dark { "dark" } else { "light" },
                    );
                }
            });
        });
        ui.add_space(12.0);
        theme::card(ui, &p, |ui| {
            theme::eyebrow(ui, &p, "Engines");
            theme::help(ui, &p, "Rend's own engine is built in: no download, small enforceable footprint, slower per token. It currently runs Qwen2-family GGUF models, greedy only.");
            theme::help(ui, &p, match &self.cli {
                Some(_) => "The command-line tool is present, so chat and Proof can run under a hard memory limit.",
                None => "The command-line tool wasn't found next to the app, so hard limits are unavailable. Reinstall Rend to fix this.",
            });
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label("External engine profile");
                ui.selectable_value(&mut self.profile, 0, "Small context");
                ui.selectable_value(&mut self.profile, 1, "Larger context");
            });
            #[cfg(windows)]
            {
                let ready = engine_download::is_installed();
                theme::help(
                    ui,
                    &p,
                    if ready {
                        "External llama.cpp CPU engine installed. It's faster, but Rend can't control its memory."
                    } else {
                        "Optional: get the pinned external llama.cpp CPU engine (about 19 MB, verified)."
                    },
                );
                if theme::secondary(
                    ui,
                    if ready {
                        "Check external engine"
                    } else {
                        "Get external engine"
                    },
                    self.engine_rx.is_none(),
                )
                .clicked()
                {
                    self.install_engine();
                }
                if self.engine_rx.is_some() {
                    let bytes = fs::metadata(engine_download::partial_path())
                        .map(|m| m.len())
                        .unwrap_or(0);
                    ui.add(
                        egui::ProgressBar::new(bytes as f32 / engine_download::SIZE as f32)
                            .fill(p.accent),
                    );
                    if theme::secondary(ui, "Cancel", true).clicked() {
                        if let Some(cancel) = &self.engine_cancel {
                            cancel.store(true, Ordering::Relaxed);
                        }
                    }
                }
            }
            theme::help(
                ui,
                &p,
                "Advanced: set REND_LLAMA_CLI to use your own compatible engine.",
            );
        });
        ui.add_space(12.0);
        theme::card(ui, &p, |ui| {
            theme::eyebrow(ui, &p, "Silent OS Boost · off by default");
            theme::help(ui, &p, "Gives the system advance notice about files you're likely to open. Linux only for now; no reliable gain was measured on our test machine.");
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.boost_enabled, "Enable");
                ui.add(
                    egui::TextEdit::singleline(&mut self.watch_dir)
                        .hint_text("Folder to watch (optional)"),
                );
                if theme::secondary(ui, "Apply", true).clicked() {
                    let Some(cli) = self.cli.clone() else {
                        self.say(
                            Tone::Bad,
                            "The command-line tool wasn't found next to the app.",
                        );
                        return;
                    };
                    let mut cmd = Command::new(cli);
                    cmd.args([
                        "silent-boost",
                        if self.boost_enabled { "start" } else { "stop" },
                    ]);
                    if self.boost_enabled && !self.watch_dir.is_empty() {
                        cmd.args(["--watch-dir", &self.watch_dir]);
                    }
                    match cmd.status() {
                        Ok(s) if s.success() => self.say(
                            Tone::Good,
                            "Done. Measure your own task to see whether it helps.",
                        ),
                        Ok(s) => self.say(Tone::Bad, format!("Boost command failed: {s}")),
                        Err(e) => self.say(Tone::Bad, e.to_string()),
                    }
                }
            });
        });
        ui.add_space(12.0);
        theme::card(ui, &p, |ui| {
            theme::eyebrow(ui, &p, "License");
            ui.horizontal(|ui| {
                ui.add(egui::TextEdit::singleline(&mut self.license_file).hint_text("License file"));
                if theme::secondary(ui, "Import", !self.license_file.is_empty()).clicked() {
                    match license::import_unverified(Path::new(&self.license_file), &paths::config_dir().join("entitlement.license")) {
                        Ok(_) => self.say(Tone::Warn, "Imported, but the issuer's signature isn't verified yet, so it grants nothing."),
                        Err(e) => self.say(Tone::Bad, e.to_string()),
                    }
                }
            });
            theme::help(
                ui,
                &p,
                license::status(&paths::config_dir().join("entitlement.license")),
            );
        });
        ui.add_space(12.0);
        theme::card(ui, &p, |ui| {
            theme::eyebrow(ui, &p, "Where things live");
            theme::kv(
                ui,
                &p,
                &[
                    ("Models", paths::models_dir().display().to_string()),
                    ("Data", paths::data_dir().display().to_string()),
                    ("Settings", paths::config_dir().display().to_string()),
                ],
            );
            ui.add_space(4.0);
            if theme::secondary(ui, "Show the guided setup again", true).clicked() {
                self.journey = Journey::default();
                self.journey.save();
                self.mode = Mode::Home;
            }
        });
    }

    fn notice_bar(&mut self, ui: &mut egui::Ui) {
        if self.notice.is_empty() {
            return;
        }
        let p = self.palette();
        let color = match self.notice_tone {
            Tone::Good => p.accent,
            Tone::Warn => p.warn,
            Tone::Bad => p.bad,
            Tone::Neutral => p.ink2,
        };
        egui::Frame::new()
            .fill(color.gamma_multiply(0.10))
            .stroke(egui::Stroke::new(1.0, color.gamma_multiply(0.45)))
            .corner_radius(egui::CornerRadius::same(12))
            .inner_margin(egui::Margin::symmetric(14, 10))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(RichText::new(&self.notice).color(p.ink));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Dismiss").clicked() {
                            self.notice.clear();
                        }
                    });
                });
            });
    }

    fn view(&mut self, ui: &mut egui::Ui) {
        match self.mode {
            Mode::Home => self.home(ui),
            Mode::Chat => self.chat(ui),
            Mode::Models => self.models(ui),
            Mode::Proof => self.proof(ui),
            Mode::Scale => self.scale(ui),
            Mode::GenPerf => self.genperf(ui),
            Mode::Settings => self.settings(ui),
        }
    }

    fn shortcuts(&mut self, ctx: &egui::Context) {
        let keys = [
            egui::Key::Num1,
            egui::Key::Num2,
            egui::Key::Num3,
            egui::Key::Num4,
            egui::Key::Num5,
            egui::Key::Num6,
            egui::Key::Num7,
        ];
        ctx.input(|i| {
            if i.modifiers.command {
                for (key, mode) in keys.iter().zip(Mode::all()) {
                    if i.key_pressed(*key) {
                        self.mode = mode;
                    }
                }
            }
        });
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.stop_chat();
        }
    }
}

/// One chat message: user on the right in a tinted well, Rend on the left.
fn bubble(ui: &mut egui::Ui, p: &Palette, user: bool, text: &str, meta: Option<&str>) {
    let layout = if user {
        egui::Layout::right_to_left(egui::Align::Min)
    } else {
        egui::Layout::left_to_right(egui::Align::Min)
    };
    ui.with_layout(layout, |ui| {
        let max = (ui.available_width() * 0.78).max(240.0);
        egui::Frame::new()
            .fill(if user {
                p.accent2.gamma_multiply(0.14)
            } else {
                p.well
            })
            .stroke(egui::Stroke::new(
                1.0,
                if user {
                    p.accent2.gamma_multiply(0.35)
                } else {
                    p.line
                },
            ))
            .corner_radius(egui::CornerRadius::same(14))
            .inner_margin(egui::Margin::symmetric(14, 10))
            .show(ui, |ui| {
                ui.set_max_width(max);
                ui.vertical(|ui| {
                    ui.label(
                        RichText::new(if user { "YOU" } else { "REND" })
                            .size(10.5)
                            .extra_letter_spacing(1.0)
                            .color(if user { p.accent2 } else { p.accent }),
                    );
                    ui.label(
                        RichText::new(if text.is_empty() { "…" } else { text })
                            .size(15.0)
                            .color(p.ink),
                    );
                    if let Some(meta) = meta {
                        ui.label(RichText::new(meta).monospace().size(11.0).color(p.muted));
                    }
                });
            });
    });
    ui.add_space(8.0);
}

impl eframe::App for RendApp {
    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.stop_chat();
        self.stop_node();
        if let ProofRun::Running { job, .. } = &self.proof_run {
            job.stop();
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll();
        let busy =
            self.busy || !matches!(self.proof_run, ProofRun::Idle) || self.download_rx.is_some();
        ui.ctx()
            .request_repaint_after(Duration::from_millis(if busy { 60 } else { 400 }));
        self.shortcuts(ui.ctx());
        let p = self.palette();
        egui::Panel::left("nav")
            .exact_size(236.0)
            .resizable(false)
            .show_separator_line(false)
            .frame(
                egui::Frame::new()
                    .fill(p.surface)
                    .inner_margin(egui::Margin::symmetric(14, 16))
                    .stroke(egui::Stroke::new(1.0, p.line)),
            )
            .show(ui, |ui| self.nav(ui));
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(p.bg)
                    .inner_margin(egui::Margin::symmetric(32, 26)),
            )
            .show(ui, |ui| {
                ui.set_max_width(ui.available_width().min(1100.0));
                self.notice_bar(ui);
                if !self.notice.is_empty() {
                    ui.add_space(10.0);
                }
                if self.mode == Mode::Chat {
                    self.view(ui);
                } else {
                    egui::ScrollArea::vertical()
                        .auto_shrink([false, false])
                        .show(ui, |ui| self.view(ui));
                }
            });
    }
}

/// Locates an optional external llama.cpp-compatible engine: the
/// `REND_LLAMA_CLI` override, then (Windows) the verified install or sidecar.
fn external_engine() -> Option<PathBuf> {
    if let Ok(path) = std::env::var("REND_LLAMA_CLI") {
        return Some(PathBuf::from(path));
    }
    #[cfg(windows)]
    {
        if engine_download::is_installed() {
            return Some(engine_download::installed_exe());
        }
        let parent = std::env::current_exe().ok()?.parent()?.to_path_buf();
        [
            parent.join("sidecar/llama-completion.exe"),
            parent.join("sidecar/llama-cli.exe"),
        ]
        .into_iter()
        .find(|candidate| candidate.is_file())
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// In-process Rend greedy decode, used when the CLI isn't available for a
/// capped child. Streams decoded text over `tx` and honours `cancel`.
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
        "\n\n· {} tokens in {:.1}s ({:.2} tok/s) · reservations peak {} · in-process, no kernel limit",
        result.token_ids.len(),
        seconds,
        result.token_ids.len() as f64 / seconds,
        theme::bytes(tracker.peak())
    ));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn isolated() -> RendApp {
        RendApp {
            model_dir: std::env::temp_dir()
                .join(format!("rend-absent-models-{}", std::process::id()))
                .display()
                .to_string(),
            ..Default::default()
        }
    }

    #[test]
    fn missing_model_does_not_start_a_worker() {
        let mut app = isolated();
        app.prompt = "hi".into();
        app.start_chat();
        assert!(!app.busy);
        assert!(app.chat_rx.is_none() && app.chat_job.is_none());
        assert!(app.notice.contains("Select a downloaded"));
    }

    #[test]
    fn unavailable_graphics_proof_is_not_green() {
        let mut app = isolated();
        app.run_proof(true);
        let result = app.proof.as_ref().unwrap();
        assert_eq!(result.status, proof::Status::Unsupported);
        assert_eq!(result.cm, None);
        assert!(app.proof_history.is_empty());
    }

    #[test]
    fn live_proof_without_a_model_asks_for_one() {
        let mut app = isolated();
        app.start_live_proof();
        assert!(matches!(app.proof_run, ProofRun::Idle));
        assert!(app.notice.contains("Choose a model"));
    }

    #[test]
    fn node_without_a_model_is_not_started() {
        let mut app = isolated();
        app.cli = Some(PathBuf::from("/nonexistent/rend"));
        app.start_node();
        assert!(app.node.is_none());
    }

    #[test]
    fn every_view_renders_empty_states_in_both_themes_without_starting_work() {
        let ctx = egui::Context::default();
        theme::install_fonts(&ctx);
        for dark in [true, false] {
            let mut app = RendApp { dark, ..isolated() };
            theme::apply(&ctx, &app.palette());
            for mode in Mode::all() {
                app.mode = mode;
                let mut output = ctx.run_ui(egui::RawInput::default(), |ui| app.view(ui));
                output.textures_delta.clear();
                assert!(!output.shapes.is_empty(), "{mode:?} rendered nothing");
                assert!(!app.busy);
                assert!(app.download_rx.is_none());
                assert!(app.node.is_none());
                assert!(!app.boost_enabled);
            }
        }
    }

    #[test]
    fn failed_capped_proof_is_red_and_explains_the_limit() {
        let mut app = isolated();
        let (tx, rx) = mpsc::channel();
        let outcome = capped::parse(
            "{\"mechanism\":\"linux-cgroup-v1\",\"enforced\":true,\"limit_hit\":true}\nrend: workload did not complete under the memory ceiling (signal 9)\n",
            false,
        );
        tx.send(capped::Event::Done(outcome)).unwrap();
        let child = Command::new(if cfg!(windows) { "cmd" } else { "true" })
            .args(if cfg!(windows) {
                vec!["/C", "exit"]
            } else {
                vec![]
            })
            .spawn()
            .unwrap();
        app.proof_run = ProofRun::Running {
            job: capped::Job::for_test(rx, child),
            cap_mib: 4,
            started: Instant::now(),
            text: String::new(),
        };
        app.poll_proof();
        let live = app.live.unwrap();
        assert_eq!(live.status, proof::Status::Red);
        assert!(live.outcome.limit_hit());
        assert!(!app.journey.proof);
    }
}
