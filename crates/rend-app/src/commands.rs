//! The commands the interface calls, and the background threads that stream
//! chat, Proof and download progress back to it as events.

use crate::app::{license_path, AppState, ChatHandle, Memory, Snapshot};
use crate::chat_run::{self, ChatEvent, ChatRun};
use crate::proof_run::{self, ProofEvent};
use crate::store::{self, EngineChoice, Outcome, Role, ThemeChoice, Turn};
use crate::{library, model_download, system};
use rend_core::budget::Material;
use rend_core::{genperf, license, models, proof};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::RecvTimeoutError;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager, State};

type Reply<T> = Result<T, String>;

fn changed(app: &AppHandle) {
    let _ = app.emit("state", ());
}

#[tauri::command]
pub fn snapshot(state: State<'_, AppState>) -> Snapshot {
    state.lock().snapshot()
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub struct SettingsPatch {
    theme: Option<ThemeChoice>,
    engine: Option<EngineChoice>,
    answer_tokens: Option<u32>,
    temperature: Option<f32>,
    less_memory: Option<bool>,
    chat_ctx: Option<u32>,
    engine_limit_mib: Option<u32>,
    chat_limit_mib: Option<u32>,
    proof_limit_mib: Option<u32>,
    panel_open: Option<bool>,
    models_dir: Option<String>,
    reports_dir: Option<String>,
    watch_dir: Option<String>,
    external_engine: Option<String>,
    genperf_program: Option<String>,
    genperf_file: Option<String>,
    genperf_prefetch: Option<bool>,
    genperf_priority: Option<bool>,
}

#[tauri::command]
pub fn update_settings(state: State<'_, AppState>, patch: SettingsPatch) -> Reply<Snapshot> {
    let mut inner = state.lock();
    if inner.chat.is_some() && patch.engine.is_some_and(|e| e != inner.saved.engine) {
        return Err("Stop the current answer before switching engines.".into());
    }
    let s = &mut inner.saved;
    if let Some(v) = patch.theme {
        s.theme = v;
    }
    if let Some(v) = patch.engine {
        s.engine = v;
        s.engine_user_set = true;
    }
    if let Some(v) = patch.answer_tokens {
        s.answer_tokens = v.clamp(16, 512);
    }
    if let Some(v) = patch.temperature {
        s.temperature = v.clamp(0.0, 1.5);
    }
    if let Some(v) = patch.less_memory {
        s.less_memory = v;
    }
    if let Some(v) = patch.chat_ctx {
        // 0 is the documented "pick the profile default at send time".
        s.chat_ctx = if v == 0 { 0 } else { v.clamp(256, 32_768) };
    }
    if let Some(v) = patch.engine_limit_mib {
        // 0 switches the job back to measure-only; caps top out at 128 GiB.
        s.engine_limit_mib = v.min(131_072);
    }
    if let Some(v) = patch.chat_limit_mib {
        s.chat_limit_mib = v.clamp(4, 4096);
    }
    if let Some(v) = patch.proof_limit_mib {
        s.proof_limit_mib = v.clamp(4, 4096);
    }
    if let Some(v) = patch.panel_open {
        s.panel_open = v;
    }
    if let Some(v) = patch.models_dir {
        s.models_dir = v;
    }
    if let Some(v) = patch.reports_dir {
        s.reports_dir = v;
    }
    if let Some(v) = patch.watch_dir {
        s.watch_dir = v;
    }
    if let Some(v) = patch.external_engine {
        s.external_engine = v;
    }
    if let Some(v) = patch.genperf_program {
        s.genperf_program = v;
    }
    if let Some(v) = patch.genperf_file {
        s.genperf_file = v;
    }
    if let Some(v) = patch.genperf_prefetch {
        s.genperf_prefetch = v;
    }
    if let Some(v) = patch.genperf_priority {
        s.genperf_priority = v;
    }
    state.persist(&inner);
    if patch.engine == Some(EngineChoice::Rend) {
        chat_run::preload(&inner.saved.model);
    }
    Ok(inner.snapshot())
}

// ---------- chats ----------

#[tauri::command]
pub fn new_chat(state: State<'_, AppState>) -> Reply<Snapshot> {
    let mut inner = state.lock();
    if inner.chat.is_some() {
        return Err("Stop the current answer before starting a new chat.".into());
    }
    inner.saved.new_session(system::now());
    state.persist(&inner);
    Ok(inner.snapshot())
}

#[tauri::command]
pub fn select_chat(state: State<'_, AppState>, id: u64) -> Reply<Snapshot> {
    let mut inner = state.lock();
    let index = inner
        .saved
        .index_of(id)
        .ok_or("That chat no longer exists.")?;
    inner.saved.active = index;
    state.persist(&inner);
    Ok(inner.snapshot())
}

#[tauri::command]
pub fn rename_chat(state: State<'_, AppState>, id: u64, title: String) -> Reply<Snapshot> {
    let mut inner = state.lock();
    let index = inner
        .saved
        .index_of(id)
        .ok_or("That chat no longer exists.")?;
    let title = title.trim();
    if !title.is_empty() {
        inner.saved.sessions[index].title = title.chars().take(80).collect();
    }
    state.persist(&inner);
    Ok(inner.snapshot())
}

#[tauri::command]
pub fn delete_chat(state: State<'_, AppState>, id: u64) -> Reply<Snapshot> {
    let mut inner = state.lock();
    if inner.chat.as_ref().is_some_and(|c| c.session_id == id) {
        return Err("Stop the answer before deleting this chat.".into());
    }
    let index = inner
        .saved
        .index_of(id)
        .ok_or("That chat no longer exists.")?;
    inner.saved.delete_session(index);
    state.persist(&inner);
    Ok(inner.snapshot())
}

#[derive(Serialize, Clone)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ChatPush {
    Prompt {
        session: u64,
        read: usize,
        total: usize,
    },
    Text {
        session: u64,
        text: String,
        tokens: usize,
    },
    Memory {
        session: u64,
        memory: Memory,
    },
    Done {
        session: u64,
    },
}

#[tauri::command]
pub fn send(app: AppHandle, state: State<'_, AppState>, text: String) -> Reply<Snapshot> {
    let mut inner = state.lock();
    if inner.chat.is_some() {
        return Err("An answer is already being written.".into());
    }
    let input = text.trim().to_owned();
    if input.is_empty() {
        return Err("Type a question first.".into());
    }
    let model = inner.saved.model.clone();
    if model.is_empty() {
        return Err("Choose a model first. Chat needs a model file on this PC.".into());
    }
    if !Path::new(&model).is_file() {
        return Err("That file is gone. Choose a model again in Models.".into());
    }
    if let Err(error) = models::check_gguf_header(Path::new(&model)) {
        return Err(if error.kind() == std::io::ErrorKind::NotFound {
            "That file is gone. Choose a model again in Models.".into()
        } else {
            format!("This file isn't a model Rend can read: {error}")
        });
    }
    let now = system::now();
    inner.saved.active_session(now);
    let index = inner.saved.active;
    let session_id = inner.saved.sessions[index].id;
    // Qwen3 and Qwen3.5 reason in a <think> block before answering unless
    // the answer starts with an empty one, which is their template's
    // "thinking off". At a second or more per token on a PC like this, that
    // reasoning costs minutes and can use up the whole answer length, so
    // chat answers directly.
    let skip_thinking = matches!(
        library::inspect(Path::new(&model)),
        library::ModelKind::Model { ref architecture, .. }
            if matches!(architecture.as_str(), "qwen3" | "qwen3moe" | "qwen35" | "qwen35moe")
    );
    let answer_start = if skip_thinking {
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    } else {
        "<|im_start|>assistant\n"
    };
    let run = match inner.saved.engine {
        EngineChoice::Rend => {
            // Only the current question: the Rend engine reads prompts at a few
            // seconds per token, so earlier turns would take minutes.
            let prompt = format!("<|im_start|>user\n{input}<|im_end|>\n{answer_start}");
            chat_run::start_rend(
                PathBuf::from(&model),
                prompt,
                inner.saved.answer_tokens as usize,
                u64::from(inner.saved.chat_limit_mib) * 1024 * 1024,
            )?
        }
        EngineChoice::External => {
            let engine = library::external_engine(&inner.saved.external_engine).ok_or(
                "No external engine is set up. Install one in Settings, or switch to the Rend engine.",
            )?;
            // A chosen window overrides the profile default (2,048 under
            // `less_memory`, 4,096 otherwise); batch and keep stay tied to
            // the profile.
            let context = match inner.saved.chat_ctx {
                0 if inner.saved.less_memory => 2048,
                0 => 4096,
                chosen => chosen,
            };
            let (batch, keep) = if inner.saved.less_memory {
                (32, 4)
            } else {
                (64, 8)
            };
            let earlier: Vec<&Turn> = inner.saved.sessions[index]
                .turns
                .iter()
                .filter(|t| !t.failed)
                .rev()
                .take(keep)
                .collect();
            let mut prompt = String::new();
            if skip_thinking {
                // Qwen3 needs its own chat format for the "thinking off" switch.
                for turn in earlier.into_iter().rev() {
                    let who = if turn.role == Role::User {
                        "user"
                    } else {
                        "assistant"
                    };
                    prompt.push_str(&format!("<|im_start|>{who}\n{}<|im_end|>\n", turn.text));
                }
                prompt.push_str(&format!(
                    "<|im_start|>user\n{input}<|im_end|>\n{answer_start}"
                ));
            } else {
                for turn in earlier.into_iter().rev() {
                    let who = if turn.role == Role::User {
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
            }
            chat_run::start_external(chat_run::ExternalRequest {
                engine,
                model,
                prompt,
                max_tokens: inner.saved.answer_tokens,
                temperature: inner.saved.temperature,
                context,
                batch,
                engine_limit_mib: inner.saved.engine_limit_mib,
            })?
        }
    };
    let session = &mut inner.saved.sessions[index];
    if session.title.is_empty() {
        session.title = store::session_title(&input);
    }
    session.updated = now;
    session.turns.push(Turn {
        role: Role::User,
        text: input,
        meta: String::new(),
        failed: false,
    });
    inner.chat = Some(ChatHandle {
        session_id,
        stop: run.stop.clone(),
        child: run.child.clone(),
    });
    inner.memory = None;
    state.persist(&inner);
    let snapshot = inner.snapshot();
    drop(inner);
    forward_chat(app, run, session_id);
    Ok(snapshot)
}

fn memory_of(run: &ChatRun, tokens: usize, running: bool) -> Option<Memory> {
    let tracker = run.tracker.as_ref()?;
    Some(Memory {
        now: tracker.current(),
        peak: tracker.peak(),
        limit: tracker.limit_bytes(),
        weights: tracker.peak_by_material(Material::Weights),
        kv: tracker.peak_by_material(Material::Kv),
        activations: tracker.peak_by_material(Material::Activations),
        tokens,
        seconds: run.started.elapsed().as_secs_f64(),
        running,
    })
}

/// Streams one answer to the interface and saves it when it ends.
fn forward_chat(app: AppHandle, run: ChatRun, session: u64) {
    thread::spawn(move || {
        let mut text = String::new();
        let mut tokens = 0;
        // checked_sub: on an Instant less than a second old the plain
        // subtraction would panic and kill this thread mid-answer.
        let mut last_memory = Instant::now()
            .checked_sub(Duration::from_secs(1))
            .unwrap_or_else(Instant::now);
        let (message, failed) = loop {
            let event = run.rx.recv_timeout(Duration::from_millis(200));
            match event {
                Ok(ChatEvent::Prompt(read, total)) => {
                    let _ = app.emit(
                        "chat",
                        ChatPush::Prompt {
                            session,
                            read,
                            total,
                        },
                    );
                }
                Ok(ChatEvent::Token) => {
                    // Only the Rend engine's Token is a real token; llama.cpp
                    // emits it per read chunk, so its count would be fiction.
                    // The external engine's true count arrives in the perf
                    // line at the end. The event itself still drives the
                    // streaming indicator.
                    if run.tracker.is_some() {
                        tokens += 1;
                    }
                }
                Ok(ChatEvent::Text(chunk)) => {
                    text.push_str(&chunk);
                    let _ = app.emit(
                        "chat",
                        ChatPush::Text {
                            session,
                            text: chunk,
                            tokens,
                        },
                    );
                }
                Ok(ChatEvent::Finished(meta)) => break (meta, false),
                Ok(ChatEvent::Failed(message)) => break (message, true),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    break ("The engine stopped unexpectedly.".to_string(), true)
                }
            }
            if last_memory.elapsed() >= Duration::from_millis(250) {
                last_memory = Instant::now();
                if let Some(memory) = memory_of(&run, tokens, true) {
                    let _ = app.emit("chat", ChatPush::Memory { session, memory });
                }
            }
        };
        let state = app.state::<AppState>();
        {
            let mut inner = state.lock();
            if let Some(memory) = memory_of(&run, tokens, false) {
                inner.memory = Some((session, memory));
            }
            let text = text.trim_end();
            let text = text.strip_suffix("[end of text]").unwrap_or(text).trim();
            if !failed {
                inner.saved.first_answer_done = true;
            }
            if let Some(index) = inner.saved.index_of(session) {
                let chat = &mut inner.saved.sessions[index];
                chat.updated = system::now();
                chat.turns.push(Turn {
                    role: run.role,
                    text: text.to_owned(),
                    meta: message,
                    failed,
                });
            }
            inner.chat = None;
            state.persist(&inner);
        }
        let _ = app.emit("chat", ChatPush::Done { session });
        changed(&app);
    });
}

#[tauri::command]
pub fn stop(state: State<'_, AppState>) {
    let inner = state.lock();
    if let Some(chat) = &inner.chat {
        chat.stop.store(true, Ordering::Relaxed);
        if let Some(child) = &chat.child {
            if let Ok(mut process) = child.lock() {
                let _ = process.kill();
            }
        }
    }
}

// ---------- models ----------

#[derive(Serialize)]
pub struct ModelRow {
    path: String,
    name: String,
    bytes: u64,
    describe: String,
    is_model: bool,
    runs_in_rend: bool,
}

#[derive(Serialize)]
pub struct Library {
    dir: String,
    files: Vec<ModelRow>,
    curated: Curated,
}

#[derive(Serialize)]
pub struct Curated {
    name: &'static str,
    file: &'static str,
    source: &'static str,
    revision: &'static str,
    bytes: u64,
    sha256: &'static str,
    path: String,
    downloaded: bool,
}

/// Inspecting each .gguf reads file headers, so the scan runs off the UI
/// thread like `diagnose` does.
#[tauri::command]
pub async fn library(state: State<'_, AppState>) -> Reply<Library> {
    let dir = state.lock().saved.models_dir.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let files = library::scan(Path::new(&dir))
            .into_iter()
            .map(|entry| ModelRow {
                path: entry.path.display().to_string(),
                describe: entry.kind.describe(),
                is_model: entry.kind.is_model(),
                runs_in_rend: entry.kind.runs_in_rend(),
                name: entry.name,
                bytes: entry.bytes,
            })
            .collect();
        let curated = Path::new(&dir).join(model_download::NAME);
        Library {
            curated: Curated {
                name: "Qwen2.5 0.5B Instruct",
                file: model_download::NAME,
                source: model_download::SOURCE,
                revision: model_download::REVISION,
                bytes: model_download::SIZE,
                sha256: model_download::SHA256,
                downloaded: std::fs::metadata(&curated)
                    .is_ok_and(|m| m.len() == model_download::SIZE),
                path: curated.display().to_string(),
            },
            dir,
            files,
        }
    })
    .await
    .map_err(|e| format!("The library scan didn't finish: {e}"))
}

#[tauri::command]
pub fn use_model(state: State<'_, AppState>, path: String) -> Reply<Snapshot> {
    let mut inner = state.lock();
    if inner.chat.is_some() {
        return Err("Stop the current answer before switching models.".into());
    }
    if !Path::new(&path).is_file() {
        return Err("That file no longer exists.".into());
    }
    inner.saved.model = path;
    state.persist(&inner);
    if inner.saved.engine == EngineChoice::Rend {
        chat_run::preload(&inner.saved.model);
    }
    Ok(inner.snapshot())
}

#[tauri::command]
pub fn delete_model(state: State<'_, AppState>, path: String) -> Reply<Snapshot> {
    let mut inner = state.lock();
    if inner.chat.is_some() && inner.saved.model == path {
        return Err("Stop the answer before deleting the model it uses.".into());
    }
    if inner.proof_cancel.is_some() && inner.saved.model == path {
        return Err("Stop the running test before deleting the model it uses.".into());
    }
    std::fs::remove_file(&path).map_err(|e| format!("Couldn't delete the file: {e}"))?;
    if inner.saved.model == path {
        inner.saved.model.clear();
    }
    state.persist(&inner);
    Ok(inner.snapshot())
}

#[derive(Serialize, Clone)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Progress {
    Progress { bytes: u64, total: u64 },
    Done { ok: bool, message: String },
}

/// Reports a partial download's size until `done` is set.
fn watch_progress(
    app: AppHandle,
    event: &'static str,
    partial: PathBuf,
    total: u64,
    done: Arc<AtomicBool>,
) {
    thread::spawn(move || {
        while !done.load(Ordering::Relaxed) {
            let bytes = std::fs::metadata(&partial).map(|m| m.len()).unwrap_or(0);
            let _ = app.emit(event, Progress::Progress { bytes, total });
            thread::sleep(Duration::from_millis(300));
        }
    });
}

#[tauri::command]
pub fn download_model(app: AppHandle, state: State<'_, AppState>) -> Reply<Snapshot> {
    let mut inner = state.lock();
    if inner.download_cancel.is_some() {
        return Err("A download is already running.".into());
    }
    let dir = PathBuf::from(&inner.saved.models_dir);
    let cancel = Arc::new(AtomicBool::new(false));
    inner.download_cancel = Some(cancel.clone());
    let snapshot = inner.snapshot();
    drop(inner);
    let done = Arc::new(AtomicBool::new(false));
    watch_progress(
        app.clone(),
        "download",
        model_download::partial_path(&dir),
        model_download::SIZE,
        done.clone(),
    );
    thread::spawn(move || {
        let result = model_download::download(&dir, &cancel);
        done.store(true, Ordering::Relaxed);
        let state = app.state::<AppState>();
        let message = {
            let mut inner = state.lock();
            inner.download_cancel = None;
            let message = match &result {
                Ok(path) => {
                    if inner.chat.is_none() {
                        inner.saved.model = path.display().to_string();
                        if inner.saved.engine == EngineChoice::Rend {
                            chat_run::preload(&inner.saved.model);
                        }
                    }
                    "Downloaded and verified against the publisher's fingerprint.".to_string()
                }
                Err(error) => error.clone(),
            };
            state.persist(&inner);
            message
        };
        let _ = app.emit(
            "download",
            Progress::Done {
                ok: result.is_ok(),
                message,
            },
        );
        changed(&app);
    });
    Ok(snapshot)
}

#[tauri::command]
pub fn cancel_download(state: State<'_, AppState>) {
    if let Some(cancel) = &state.lock().download_cancel {
        cancel.store(true, Ordering::Relaxed);
    }
}

// ---------- engines ----------

#[tauri::command]
pub fn install_engine(app: AppHandle, state: State<'_, AppState>) -> Reply<Snapshot> {
    #[cfg(windows)]
    {
        let mut inner = state.lock();
        if inner.engine_cancel.is_some() {
            return Err("The engine is already being installed.".into());
        }
        let cancel = Arc::new(AtomicBool::new(false));
        inner.engine_cancel = Some(cancel.clone());
        let snapshot = inner.snapshot();
        drop(inner);
        let done = Arc::new(AtomicBool::new(false));
        watch_progress(
            app.clone(),
            "engine",
            crate::engine_download::partial_path(),
            crate::engine_download::SIZE,
            done.clone(),
        );
        thread::spawn(move || {
            let result = crate::engine_download::download(&cancel);
            done.store(true, Ordering::Relaxed);
            let state = app.state::<AppState>();
            {
                let mut inner = state.lock();
                inner.engine_cancel = None;
                // A fresh install defaults to the Rend engine so first-run
                // chat works offline. Once a real llama.cpp lands, chat
                // should use it — it's ~25× faster here — unless the user
                // already chose Rend's engine deliberately.
                if result.is_ok()
                    && inner.saved.engine == EngineChoice::Rend
                    && !inner.saved.engine_user_set
                {
                    inner.saved.engine = EngineChoice::External;
                    state.persist(&inner);
                }
            }
            let _ = app.emit(
                "engine",
                Progress::Done {
                    ok: result.is_ok(),
                    message: match result {
                        Ok(_) => "llama.cpp is installed and verified.".into(),
                        Err(error) => error,
                    },
                },
            );
            changed(&app);
        });
        Ok(snapshot)
    }
    #[cfg(not(windows))]
    {
        let _ = (app, state);
        Err("Rend can download the engine on Windows only. Choose a llama.cpp file instead.".into())
    }
}

#[tauri::command]
pub fn cancel_engine(state: State<'_, AppState>) {
    if let Some(cancel) = &state.lock().engine_cancel {
        cancel.store(true, Ordering::Relaxed);
    }
}

// ---------- proof ----------

#[derive(Serialize, Clone)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ProofPush {
    Stage { text: String },
    Done,
}

#[tauri::command]
pub fn run_proof(app: AppHandle, state: State<'_, AppState>) -> Reply<Snapshot> {
    let mut inner = state.lock();
    if inner.proof_cancel.is_some() {
        return Err("A test is already running.".into());
    }
    if !inner.model().is_some_and(|m| m.runs_in_rend) {
        return Err(
            "Proof runs Rend's own engine, which needs a Qwen2 model. Choose one in Models.".into(),
        );
    }
    let external = library::external_engine(&inner.saved.external_engine);
    let job = proof_run::start(
        PathBuf::from(&inner.saved.model),
        inner.saved.proof_limit_mib,
        inner.machine.summary(),
        external,
    );
    inner.proof_cancel = Some(job.cancel.clone());
    let snapshot = inner.snapshot();
    drop(inner);
    thread::spawn(move || {
        for event in job.rx.iter() {
            match event {
                ProofEvent::Stage(text) => {
                    let _ = app.emit("proof", ProofPush::Stage { text });
                }
                ProofEvent::Done(record) => {
                    let state = app.state::<AppState>();
                    let mut inner = state.lock();
                    inner.proof_cancel = None;
                    if record.outcome != Outcome::Failed {
                        inner.saved.proof_done = true;
                    }
                    inner.saved.record_proof(*record);
                    state.persist(&inner);
                    break;
                }
            }
        }
        let state = app.state::<AppState>();
        state.lock().proof_cancel = None;
        let _ = app.emit("proof", ProofPush::Done);
        changed(&app);
    });
    Ok(snapshot)
}

#[tauri::command]
pub fn stop_proof(state: State<'_, AppState>) {
    if let Some(cancel) = &state.lock().proof_cancel {
        cancel.store(true, Ordering::Relaxed);
    }
}

#[tauri::command]
pub fn proof_summary(state: State<'_, AppState>, index: usize) -> Reply<String> {
    let inner = state.lock();
    let record = inner
        .saved
        .history
        .get(index)
        .ok_or("That run no longer exists.")?;
    Ok(proof_run::summary(record))
}

#[tauri::command]
pub fn save_report(state: State<'_, AppState>, index: usize, path: String) -> Reply<String> {
    let inner = state.lock();
    let record = inner
        .saved
        .history
        .get(index)
        .ok_or("That run no longer exists.")?;
    let path = PathBuf::from(path);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    std::fs::write(&path, proof_run::report_json(record))
        .map_err(|e| format!("Couldn't save the report: {e}"))?;
    Ok(format!("Saved to {}", path.display()))
}

// ---------- this pc ----------

/// The read-only This PC scan. Runs off the UI thread; the report is parsed
/// into typed JSON for the interface and kept as strings for Save report.
#[tauri::command]
pub async fn diagnose(state: State<'_, AppState>, app: AppHandle) -> Reply<serde_json::Value> {
    let report = tauri::async_runtime::spawn_blocking(rend_core::diagnose::scan)
        .await
        .map_err(|e| format!("The scan didn't finish: {e}"))?;
    let json = report.to_json();
    let text = report.to_text();
    let value: serde_json::Value = serde_json::from_str(&json)
        .map_err(|e| format!("The scan produced unreadable data: {e}"))?;
    state.lock().diagnosis = Some((json, text));
    changed(&app);
    Ok(value)
}

/// Writes the last scan, pretty-printed, where the person picked.
#[tauri::command]
pub fn save_diagnosis(state: State<'_, AppState>, path: String) -> Reply<String> {
    let inner = state.lock();
    let (json, _text) = inner.diagnosis.clone().ok_or("Scan this PC first.")?;
    let parsed: serde_json::Value = serde_json::from_str(&json).map_err(|e| e.to_string())?;
    let pretty = serde_json::to_string_pretty(&parsed).map_err(|e| e.to_string())?;
    let path = PathBuf::from(path);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    std::fs::write(&path, pretty).map_err(|e| format!("Couldn't save the report: {e}"))?;
    Ok(format!("Saved to {}", path.display()))
}

/// The structural checks under Proof → Advanced. They read a file through a
/// small buffer; they are not model tests. The file read runs off the UI
/// thread like `diagnose` does, and not during a live Proof.
#[tauri::command]
pub async fn structural_check(state: State<'_, AppState>, kind: String) -> Reply<String> {
    let model = {
        let inner = state.lock();
        if inner.proof_cancel.is_some() && kind != "graphics" {
            return Err("Stop the running test first.".into());
        }
        inner.saved.model.clone()
    };
    tauri::async_runtime::spawn_blocking(move || {
        let result = match kind.as_str() {
            "graphics" => proof::vram_skip(),
            _ => proof::dram_file(Path::new(&model), 1024 * 1024)
                .map_err(|e| format!("The file check needs a model file: {e}"))?,
        };
        Ok(result.markdown())
    })
    .await
    .map_err(|e| format!("The check didn't finish: {e}"))?
}

// ---------- launch, boost, license, folders ----------

/// Opens the chosen app with its file. The read-ahead runs on a second
/// thread so it overlaps the app's own startup instead of delaying it, and
/// the whole launch runs off the UI thread because a large file can take
/// seconds to pull into the cache. The reply says exactly what happened —
/// a measured read rate on Windows, a hint on Linux, a failure as a failure.
#[tauri::command]
pub async fn launch_app(state: State<'_, AppState>) -> Reply<String> {
    let (program, file, prefetch, priority) = {
        let inner = state.lock();
        (
            PathBuf::from(inner.saved.genperf_program.trim()),
            inner.saved.genperf_file.trim().to_owned(),
            inner.saved.genperf_prefetch,
            inner.saved.genperf_priority,
        )
    };
    if !program.is_file() {
        return Err("Choose the app to open first.".into());
    }
    tauri::async_runtime::spawn_blocking(move || {
        launch_blocking(&program, &file, prefetch, priority)
    })
    .await
    .map_err(|e| format!("The launch didn't finish: {e}"))?
}

fn launch_blocking(program: &Path, file: &str, prefetch: bool, priority: bool) -> Reply<String> {
    // The warm-up thread starts before the spawn so its reading overlaps the
    // app's own startup; it is joined before replying so the message reports
    // a measured read, never a promised one.
    let advise_supported = cfg!(any(target_os = "linux", windows));
    let warming = if prefetch && !file.is_empty() && advise_supported {
        let path = PathBuf::from(file);
        Some(thread::spawn(move || genperf::advise(&path)))
    } else {
        None
    };
    let mut command = Command::new(program);
    if !file.is_empty() {
        command.arg(file);
    }
    let child = command
        .spawn()
        .map_err(|e| format!("Couldn't open the app: {e}"))?;
    let priority_note = if priority {
        #[cfg(windows)]
        {
            Some(match genperf::raise_priority(&child) {
                Ok(()) => "Higher priority set.".to_string(),
                Err(error) => {
                    format!("Higher priority failed ({error}); the app still opened.")
                }
            })
        }
        #[cfg(not(windows))]
        {
            Some("Higher priority is Windows only.".to_string())
        }
    } else {
        None
    };
    // Closing the handle does not stop the app; it runs on its own.
    drop(child);
    let mut note = String::new();
    match warming {
        Some(warming) => match warming.join() {
            Ok(Ok(done)) if done.read_through => {
                let mib = done.bytes as f64 / 1_048_576.0;
                note = format!(
                    " Read {mib:.0} MiB ahead at {:.0} MiB/s.",
                    mib / done.seconds.max(1e-9)
                );
            }
            Ok(Ok(_)) => " Asked the system to read the file ahead.".clone_into(&mut note),
            Ok(Err(error)) => {
                note = format!(" Reading ahead failed ({error}); the app opened anyway.")
            }
            Err(_) => " Reading ahead didn't finish; the app opened anyway.".clone_into(&mut note),
        },
        None if prefetch && !file.is_empty() => {
            " Read ahead isn't available on this system.".clone_into(&mut note)
        }
        None if !file.is_empty() => " The file wasn't read ahead.".clone_into(&mut note),
        None => {}
    }
    if let Some(priority) = priority_note {
        note.push(' ');
        note.push_str(&priority);
    }
    let name = program
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    Ok(format!("Opened {name}.{note}"))
}

#[tauri::command]
pub fn apply_boost(state: State<'_, AppState>, on: bool) -> Reply<String> {
    let watch = state.lock().saved.watch_dir.clone();
    let cli = system::cli_path().ok_or("Rend's command-line tool isn't next to the app.")?;
    let mut command = Command::new(cli);
    command.args(["silent-boost", if on { "start" } else { "stop" }]);
    if on && cfg!(target_os = "linux") && Path::new(&watch).is_dir() {
        command.args(["--watch-dir", &watch]);
    }
    system::hide_console(&mut command);
    let output = command.output().map_err(|e| e.to_string())?;
    if output.status.success() {
        // Report what the CLI actually printed (it states the mechanism and
        // what changed) rather than asserting a state we cannot see.
        let out = String::from_utf8_lossy(&output.stdout).trim().to_owned();
        Ok(if out.is_empty() {
            if on {
                "Silent Boost start requested.".into()
            } else {
                "Silent Boost stop requested.".into()
            }
        } else {
            out
        })
    } else {
        Err(String::from_utf8_lossy(&output.stderr).trim().to_owned())
    }
}

#[tauri::command]
pub fn import_license(state: State<'_, AppState>, path: String) -> Reply<Snapshot> {
    license::import_unverified(Path::new(&path), &license_path())
        .map_err(|e| format!("Couldn't import it: {e}"))?;
    Ok(state.lock().snapshot())
}

/// Opens a real folder, creating it first so a button always lands
/// somewhere that exists.
#[tauri::command]
pub fn open_folder(path: String) -> Reply<()> {
    let path = PathBuf::from(path);
    std::fs::create_dir_all(&path).map_err(|e| e.to_string())?;
    library::open_in_file_manager(&path).map_err(|e| e.to_string())
}

/// Selects an existing file or folder in the file manager. Creates
/// nothing; a path that isn't there is reported, not opened.
#[tauri::command]
// Each platform block returns early; on Windows the block is last, which
// would make `return` look unneeded — it is needed where more code follows.
#[allow(clippy::needless_return)]
pub fn show_in_folder(path: String) -> Reply<()> {
    let path = PathBuf::from(path);
    if !path.exists() {
        return Err("That file no longer exists.".into());
    }
    #[cfg(windows)]
    {
        let mut command = Command::new("explorer");
        command.arg(format!("/select,{}", path.display()));
        system::hide_console(&mut command);
        return command.spawn().map(|_| ()).map_err(|e| e.to_string());
    }
    #[cfg(target_os = "macos")]
    {
        return Command::new("open")
            .arg("-R")
            .arg(&path)
            .spawn()
            .map(|_| ())
            .map_err(|e| e.to_string());
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        library::open_in_file_manager(path.parent().unwrap_or(path.as_path()))
            .map_err(|e| e.to_string())
    }
}

#[tauri::command]
pub fn reset_setup(state: State<'_, AppState>) -> Snapshot {
    let mut inner = state.lock();
    inner.saved.first_answer_done = false;
    inner.saved.proof_done = false;
    state.persist(&inner);
    inner.snapshot()
}

#[cfg(test)]
mod tests {
    /// `launch_blocking` must report only what it really did: a measured
    /// read-ahead and the priority call actually applied to the child.
    /// `whoami <arg>` errors out and exits at once, so no test app is left
    /// running.
    #[cfg(windows)]
    #[test]
    fn launch_reports_what_it_did() {
        use std::path::PathBuf;
        let program = PathBuf::from(r"C:\Windows\System32\whoami.exe");
        let file = std::env::temp_dir().join(format!("rend-launch-{}.bin", std::process::id()));
        std::fs::write(&file, vec![3u8; 2 * 1024 * 1024]).unwrap();
        let message = super::launch_blocking(&program, file.to_str().unwrap(), true, true).unwrap();
        std::fs::remove_file(&file).unwrap();
        assert!(message.starts_with("Opened whoami.exe."), "{message}");
        assert!(message.contains("MiB ahead at"), "{message}");
        assert!(message.contains("Higher priority set."), "{message}");
    }

    /// The scan report must parse as JSON on every platform.
    #[test]
    fn diagnosis_json_parses_everywhere() {
        let report = rend_core::diagnose::scan();
        let value: serde_json::Value = serde_json::from_str(&report.to_json()).unwrap();
        assert_eq!(value["schema"], 1);
        assert!(value["findings"].is_array());
    }
}
