//! Runs one chat answer in the background, with either Rend's own engine
//! (inside the app, counted by a budget tracker) or an external llama.cpp
//! executable (a separate process whose memory Rend does not manage).

use crate::store::Role;
use crate::system;
use crate::theme::bytes;
use rend_core::budget::{BudgetTracker, Material, MemoryPlane};
use rend_core::{gguf_bpe::GgufBpe, quant_window, qwen_window};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

pub enum ChatEvent {
    /// Prompt tokens read so far, out of the total.
    Prompt(usize, usize),
    Text(String),
    Token,
    Finished(String),
    Failed(String),
}

pub struct ChatRun {
    pub rx: Receiver<ChatEvent>,
    pub child: Option<Arc<Mutex<Child>>>,
    pub stop: Arc<AtomicBool>,
    pub tracker: Option<Arc<BudgetTracker>>,
    pub role: Role,
    pub session: usize,
    pub text: String,
    pub tokens: usize,
    pub prompt_read: (usize, usize),
    pub started: Instant,
}

/// What the last Rend-engine answer held, for the chat's memory panel.
#[derive(Clone, Copy, Default)]
pub struct AnswerStats {
    pub limit: u64,
    pub peak: u64,
    pub now: u64,
    pub weights: u64,
    pub kv: u64,
    pub activations: u64,
    pub tokens: usize,
    pub seconds: f64,
    pub running: bool,
}

impl ChatRun {
    pub fn request_stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(child) = &self.child {
            if let Ok(mut process) = child.lock() {
                let _ = process.kill();
            }
        }
    }

    pub fn stats(&self) -> Option<AnswerStats> {
        let tracker = self.tracker.as_ref()?;
        Some(AnswerStats {
            limit: tracker.limit_bytes(),
            peak: tracker.peak(),
            now: tracker.current(),
            weights: tracker.peak_by_material(Material::Weights),
            kv: tracker.peak_by_material(Material::Kv),
            activations: tracker.peak_by_material(Material::Activations),
            tokens: self.tokens,
            seconds: self.started.elapsed().as_secs_f64(),
            running: true,
        })
    }
}

pub fn duration(elapsed: Duration) -> String {
    let seconds = elapsed.as_secs();
    if seconds < 60 {
        format!("{:.1} s", elapsed.as_secs_f64())
    } else {
        format!("{} min {} s", seconds / 60, seconds % 60)
    }
}

/// Starts Rend's own engine on `prompt` (already in the model's chat format).
pub fn start_rend(
    model: PathBuf,
    prompt: String,
    max_tokens: usize,
    limit_bytes: u64,
    session: usize,
) -> Result<ChatRun, String> {
    let tracker = Arc::new(
        BudgetTracker::new(MemoryPlane::Dram, limit_bytes)
            .map_err(|_| "The chat memory limit must be above zero.".to_string())?,
    );
    let (tx, rx) = mpsc::channel();
    let stop = Arc::new(AtomicBool::new(false));
    {
        let tracker = tracker.clone();
        let stop = stop.clone();
        thread::spawn(move || {
            let started = Instant::now();
            let event = match rend_decode(&model, &prompt, max_tokens, &tracker, &stop, &tx) {
                Ok(tokens) => ChatEvent::Finished(format!(
                    "{tokens} tokens · {} · held at most {}",
                    duration(started.elapsed()),
                    bytes(tracker.peak())
                )),
                Err(_) if stop.load(Ordering::Relaxed) => {
                    ChatEvent::Failed("Answer stopped.".into())
                }
                Err(error) => ChatEvent::Failed(explain_rend_error(&error, limit_bytes)),
            };
            let _ = tx.send(event);
        });
    }
    Ok(ChatRun {
        rx,
        child: None,
        stop,
        tracker: Some(tracker),
        role: Role::RendEngine,
        session,
        text: String::new(),
        tokens: 0,
        prompt_read: (0, 0),
        started: Instant::now(),
    })
}

pub fn explain_rend_error(error: &str, limit_bytes: u64) -> String {
    if error.contains("Exceeded") {
        format!(
            "This answer needed more than the {} chat limit, so Rend stopped it. Raise the limit in the chat bar and ask again.",
            bytes(limit_bytes)
        )
    } else {
        format!("The Rend engine stopped: {error}")
    }
}

fn rend_decode(
    model_path: &Path,
    prompt: &str,
    max_tokens: usize,
    tracker: &BudgetTracker,
    cancel: &AtomicBool,
    tx: &Sender<ChatEvent>,
) -> Result<usize, String> {
    let mut model = quant_window::WindowModel::open(model_path)?;
    let architecture = model.index().architecture.clone();
    if architecture != "qwen2" {
        return Err(format!(
            "it runs Qwen2 models only, and this model is {architecture}. Switch to the external engine for it"
        ));
    }
    model.set_reference_activation_rounding(true);
    let tokenizer = GgufBpe::load(model.index(), model_path)?;
    let ids: Vec<usize> = tokenizer
        .encode(prompt)?
        .into_iter()
        .map(|id| id as usize)
        .collect();
    let eos = qwen_window::QwenConfig::from_index(model.index())
        .ok()
        .and_then(|c| c.eos_token_id);
    let total = ids.len();
    let _ = tx.send(ChatEvent::Prompt(0, total));
    let mut pending = Vec::new();
    let result = qwen_window::generate_greedy_observed(
        &mut model,
        &ids,
        max_tokens,
        tracker,
        cancel,
        |read| {
            let _ = tx.send(ChatEvent::Prompt(read, total));
        },
        |id| {
            if Some(id) == eos {
                return Ok(());
            }
            let id = u32::try_from(id).map_err(|_| "generated token ID too large")?;
            if tokenizer.is_padding(id) {
                return Err(format!("model selected padded token ID {id}"));
            }
            let _ = tx.send(ChatEvent::Token);
            if let Some(chunk) = tokenizer.push_token(&mut pending, id)? {
                let _ = tx.send(ChatEvent::Text(chunk));
            }
            Ok(())
        },
    )?;
    if !pending.is_empty() {
        let _ = tx.send(ChatEvent::Text(
            String::from_utf8_lossy(&pending).into_owned(),
        ));
    }
    // Count what was written, not the end-of-text marker.
    Ok(result
        .token_ids
        .iter()
        .filter(|id| Some(**id) != eos)
        .count())
}

pub struct ExternalRequest {
    pub engine: PathBuf,
    pub model: String,
    pub prompt: String,
    pub max_tokens: u32,
    pub temperature: f32,
    pub context: u32,
    pub batch: u32,
    pub session: usize,
}

/// Starts the external llama.cpp engine as a separate process.
pub fn start_external(request: ExternalRequest) -> Result<ChatRun, String> {
    let mut command = Command::new(&request.engine);
    command
        .args([
            "-m",
            &request.model,
            "-p",
            &request.prompt,
            "-c",
            &request.context.to_string(),
            "-b",
            &request.batch.to_string(),
            "-n",
            &request.max_tokens.to_string(),
            "--temp",
            &request.temperature.to_string(),
            "--single-turn",
            "--no-display-prompt",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    system::hide_console(&mut command);
    let mut child = command
        .spawn()
        .map_err(|e| format!("The external engine couldn't start: {e}"))?;
    let mut output = child
        .stdout
        .take()
        .ok_or("The external engine produced no output stream.")?;
    let log = Arc::new(Mutex::new(String::new()));
    if let Some(mut errors) = child.stderr.take() {
        let log = log.clone();
        thread::spawn(move || {
            let mut chunk = [0_u8; 1024];
            while let Ok(n) = errors.read(&mut chunk) {
                if n == 0 {
                    break;
                }
                if let Ok(mut text) = log.lock() {
                    text.push_str(&String::from_utf8_lossy(&chunk[..n]));
                    if text.len() > 16 * 1024 {
                        let cut = text.len() - 8 * 1024;
                        let cut = (cut..text.len())
                            .find(|i| text.is_char_boundary(*i))
                            .unwrap_or(cut);
                        text.drain(..cut);
                    }
                }
            }
        });
    }
    let child = Arc::new(Mutex::new(child));
    let stop = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel();
    {
        let child = child.clone();
        let stop = stop.clone();
        thread::spawn(move || {
            let started = Instant::now();
            let mut chunk = [0_u8; 256];
            loop {
                match output.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        let _ = tx.send(ChatEvent::Token);
                        if tx
                            .send(ChatEvent::Text(String::from_utf8_lossy(&chunk[..n]).into()))
                            .is_err()
                        {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
            let status = child
                .lock()
                .map_err(|e| e.to_string())
                .and_then(|mut process| process.wait().map_err(|e| e.to_string()));
            // Let the log reader drain the last lines before reporting.
            thread::sleep(Duration::from_millis(50));
            let event = if stop.load(Ordering::Relaxed) {
                ChatEvent::Failed("Answer stopped.".into())
            } else {
                match status {
                    Ok(status) if status.success() => ChatEvent::Finished(format!(
                        "{} · memory not managed by Rend",
                        duration(started.elapsed())
                    )),
                    Ok(status) => ChatEvent::Failed(format!(
                        "The external engine stopped with an error ({status}): {}",
                        last_error_line(&log.lock().map(|t| t.clone()).unwrap_or_default())
                    )),
                    Err(error) => ChatEvent::Failed(format!("The external engine failed: {error}")),
                }
            };
            let _ = tx.send(event);
        });
    }
    Ok(ChatRun {
        rx,
        child: Some(child),
        stop,
        tracker: None,
        role: Role::External,
        session: request.session,
        text: String::new(),
        tokens: 0,
        prompt_read: (0, 0),
        started: Instant::now(),
    })
}

/// The most useful line of an engine log: the last one that mentions an
/// error or failure, otherwise the last non-empty line.
pub fn last_error_line(log: &str) -> String {
    let lines: Vec<&str> = log
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    lines
        .iter()
        .rev()
        .find(|line| {
            let lower = line.to_lowercase();
            lower.contains("error") || lower.contains("failed") || lower.contains("unknown")
        })
        .or(lines.last())
        .map(|line| line.to_string())
        .unwrap_or_else(|| "no details were printed".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_logs_surface_the_failing_line() {
        let log = "load: reading\nllama_model_load: error loading model: unknown model architecture: 'gemma3'\nmain: exiting\n";
        assert!(last_error_line(log).contains("unknown model architecture"));
        assert_eq!(last_error_line("\n\n"), "no details were printed");
        assert_eq!(last_error_line("one\ntwo"), "two");
    }

    #[test]
    fn budget_errors_become_plain_advice() {
        let text = explain_rend_error("Exceeded { requested: 9, available: 1 }", 16 << 20);
        assert!(text.contains("16 MiB"));
        assert!(text.contains("Raise the limit"));
    }

    #[test]
    fn missing_external_engine_reports_a_reason() {
        let error = start_external(ExternalRequest {
            engine: PathBuf::from("definitely-not-an-engine-binary"),
            model: "m.gguf".into(),
            prompt: "hi".into(),
            max_tokens: 4,
            temperature: 0.0,
            context: 512,
            batch: 32,
            session: 0,
        })
        .err()
        .unwrap();
        assert!(error.contains("couldn't start"));
    }
}
