//! Runs one chat answer in the background, with either Rend's own engine
//! (inside the app, counted by a budget tracker) or an external llama.cpp
//! executable (a separate process whose memory Rend measures through a
//! Windows Job Object, optionally with a hard limit).

use crate::format::bytes;
use crate::store::Role;
use crate::system;
use rend_core::budget::{BudgetTracker, MemoryPlane};
use rend_core::{gguf_bpe::GgufBpe, quant_window, qwen_window};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
#[cfg(windows)]
use std::sync::atomic::AtomicU64;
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
    pub started: Instant,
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
                Ok((tokens, weights)) => ChatEvent::Finished(format!(
                    "{tokens} tokens · {} · held at most {} · {weights}{}",
                    duration(started.elapsed()),
                    bytes(tracker.peak()),
                    // Hitting the cap means the reply was cut, not finished.
                    if tokens >= max_tokens {
                        " · cut off at the answer length"
                    } else {
                        ""
                    }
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

/// The last model used, kept open between answers. Reopening the file is
/// cheap, but closing it releases the weights from this process: the next
/// answer then faults all of them back in (~600k page faults for a 2.4 GB
/// model, seconds on a busy 8 GB PC, minutes of disk reads if Windows had
/// reused that RAM). Holding the mapping keeps the weights in RAM for as
/// long as the OS can spare it; the tokenizer (about a second to parse)
/// rides along. Keyed by path, size and modified time, so a replaced file
/// is reloaded.
struct Loaded {
    key: ModelKey,
    /// `None` while an answer is using it.
    model: Option<quant_window::WindowModel>,
    tokenizer: Arc<GgufBpe>,
}

type ModelKey = (PathBuf, u64, Option<std::time::SystemTime>);

static LOADED: Mutex<Option<Loaded>> = Mutex::new(None);

fn model_key(path: &Path) -> Result<ModelKey, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("Couldn't read the model file: {e}"))?;
    Ok((path.to_path_buf(), meta.len(), meta.modified().ok()))
}

/// Takes the kept model if it is this file, else opens it (which starts
/// reading it into RAM when it fits; see `WindowModel::open`).
fn checkout(path: &Path) -> Result<(quant_window::WindowModel, Arc<GgufBpe>), String> {
    let key = model_key(path)?;
    let mut loaded = LOADED.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(kept) = loaded.as_mut().filter(|l| l.key == key) {
        let tokenizer = kept.tokenizer.clone();
        let model = match kept.model.take() {
            Some(model) => model,
            None => quant_window::WindowModel::open(path)?,
        };
        return Ok((model, tokenizer));
    }
    // A different model: let the old one go before mapping the new one.
    *loaded = None;
    let model = quant_window::WindowModel::open(path)?;
    let tokenizer = Arc::new(GgufBpe::load(model.index(), path)?);
    *loaded = Some(Loaded {
        key,
        model: None,
        tokenizer: tokenizer.clone(),
    });
    Ok((model, tokenizer))
}

/// Returns a model after an answer so the next one starts warm.
fn checkin(path: &Path, model: quant_window::WindowModel) {
    let Ok(key) = model_key(path) else { return };
    let mut loaded = LOADED.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(kept) = loaded.as_mut().filter(|l| l.key == key) {
        kept.model.get_or_insert(model);
    }
}

/// Opens `path` in the background so its weights are already in RAM when
/// the first question arrives. Errors are left for the answer to report.
pub fn preload(path: &str) {
    if path.is_empty() {
        return;
    }
    let path = PathBuf::from(path);
    thread::spawn(move || {
        if let Ok((model, _)) = checkout(&path) {
            checkin(&path, model);
        }
    });
}

fn rend_decode(
    model_path: &Path,
    prompt: &str,
    max_tokens: usize,
    tracker: &BudgetTracker,
    cancel: &AtomicBool,
    tx: &Sender<ChatEvent>,
) -> Result<(usize, String), String> {
    let (mut model, tokenizer) = checkout(model_path)?;
    let architecture = model.index().architecture.clone();
    if architecture != "qwen2" && architecture != "qwen3" {
        return Err(format!(
            "it runs Qwen2/Qwen3 models only, and this model is {architecture}. Switch to the external engine for it"
        ));
    }
    model.set_reference_activation_rounding(true);
    let answer = answer_with(
        &mut model, &tokenizer, prompt, max_tokens, tracker, cancel, tx,
    );
    let weights = weights_note(model.ram_plan());
    checkin(model_path, model);
    answer.map(|tokens| (tokens, weights))
}

/// Where the weights came from, for the answer's footer: an answer that
/// streamed from disk is slower, and the user can do something about it.
fn weights_note(plan: &quant_window::RamPlan) -> String {
    if plan.resident() {
        "model in RAM".into()
    } else if plan.held_bytes > 0 {
        format!(
            "{} of the model held in RAM, the rest streamed",
            bytes(plan.held_bytes)
        )
    } else {
        "model streamed: too little free RAM to hold it".into()
    }
}

fn answer_with(
    model: &mut quant_window::WindowModel,
    tokenizer: &GgufBpe,
    prompt: &str,
    max_tokens: usize,
    tracker: &BudgetTracker,
    cancel: &AtomicBool,
    tx: &Sender<ChatEvent>,
) -> Result<usize, String> {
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
        model,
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
    /// llama.cpp memory cap in MiB. 0 — the default — only measures the
    /// engine's peak. Enforced by a Windows Job Object; unused elsewhere.
    pub engine_limit_mib: u32,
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
    // On Windows the engine runs inside a Job Object so the kernel records
    // its exact peak memory — and, when a limit is set, refuses it more. The
    // engine is spawned suspended, joins the job, then resumes. Any failure
    // just runs it plainly: the job is an enhancement, never a blocker.
    #[cfg(windows)]
    let mut job = crate::job::EngineJob::new(request.engine_limit_mib);
    #[cfg(windows)]
    if job.is_some() {
        crate::job::spawn_suspended(&mut command);
    }
    let spawned = command.spawn();
    #[cfg(windows)]
    let spawned = spawned.or_else(|first| {
        if job.is_some() {
            // A suspended spawn failing is no reason to fail the answer:
            // drop the job and try once more as a normal process.
            job = None;
            system::hide_console(&mut command);
            command.spawn()
        } else {
            Err(first)
        }
    });
    let mut child = spawned.map_err(|e| format!("The external engine couldn't start: {e}"))?;
    #[cfg(windows)]
    let job = match job {
        Some(job) => match job.attach(&mut child) {
            crate::job::Attach::Jobbed => Some(job),
            crate::job::Attach::Plain => None,
            crate::job::Attach::Dead => {
                // The suspended child could not even be resumed and was
                // killed; spawn a normal one rather than fail the answer.
                system::hide_console(&mut command);
                child = command
                    .spawn()
                    .map_err(|e| format!("The external engine couldn't start: {e}"))?;
                None
            }
        },
        None => None,
    };
    let mut output = child
        .stdout
        .take()
        .ok_or("The external engine produced no output stream.")?;
    let log = Arc::new(Mutex::new(String::new()));
    if let Some(mut errors) = child.stderr.take() {
        let log = log.clone();
        thread::spawn(move || {
            let mut chunk = [0_u8; 1024];
            let mut pending = Vec::new();
            while let Ok(n) = errors.read(&mut chunk) {
                if n == 0 {
                    break;
                }
                if let Ok(mut text) = log.lock() {
                    if let Some(decoded) = push_text(&mut pending, &chunk[..n]) {
                        text.push_str(&decoded);
                    }
                    if text.len() > 16 * 1024 {
                        let cut = text.len() - 8 * 1024;
                        let cut = (cut..text.len())
                            .find(|i| text.is_char_boundary(*i))
                            .unwrap_or(cut);
                        text.drain(..cut);
                    }
                }
            }
            if !pending.is_empty() {
                if let Ok(mut text) = log.lock() {
                    text.push_str(&String::from_utf8_lossy(&pending));
                }
            }
        });
    }
    // The cap the OS actually enforces — 0 unless a job attached with a
    // limit, so the meta line and the failure wording never claim a cap
    // that is not there (including on non-Windows, where jobs don't exist).
    #[cfg(windows)]
    let limit_mib = job.as_ref().map(|job| job.limit_mib()).unwrap_or(0);
    #[cfg(not(windows))]
    let limit_mib = 0_u32;
    // The user asked for a cap but no job attached: never imply their
    // limit held — say plainly that it was not applied.
    let limit_dropped = request.engine_limit_mib > 0 && limit_mib == 0;
    let child = Arc::new(Mutex::new(child));
    let stop = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel();
    // Windows keeps a running peak working set per process. A watch thread
    // samples it until the engine exits as the fallback for the Job Object's
    // own exact accounting — either way the reported memory is measured by
    // the OS, not estimated by Rend.
    #[cfg(windows)]
    let pid = child.lock().map(|engine| engine.id()).unwrap_or(0);
    #[cfg(windows)]
    let peak = {
        let peak = Arc::new(AtomicU64::new(0));
        let watching = peak.clone();
        thread::spawn(move || system::watch_peak_memory(pid, &watching));
        peak
    };
    {
        let child = child.clone();
        let stop = stop.clone();
        #[cfg(windows)]
        let peak = peak.clone();
        thread::spawn(move || {
            let started = Instant::now();
            let mut chunk = [0_u8; 256];
            // Pipes split anywhere — a multi-byte character can straddle two
            // reads, so keep a carry buffer and decode only complete text.
            let mut pending: Vec<u8> = Vec::new();
            loop {
                match output.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        let _ = tx.send(ChatEvent::Token);
                        if let Some(text) = push_text(&mut pending, &chunk[..n]) {
                            if tx.send(ChatEvent::Text(text)).is_err() {
                                break;
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
            if !pending.is_empty() {
                let _ = tx.send(ChatEvent::Text(
                    String::from_utf8_lossy(&pending).into_owned(),
                ));
            }
            // Poll the exit rather than holding the child lock across
            // `wait()`: `stop()` needs the same lock to reach `kill()`,
            // and blocking here froze the whole app for the engine's run.
            let status = loop {
                let polled = child
                    .lock()
                    .map_err(|e| e.to_string())
                    .and_then(|mut process| process.try_wait().map_err(|e| e.to_string()));
                match polled {
                    Ok(Some(status)) => break Ok(status),
                    Ok(None) => thread::sleep(Duration::from_millis(50)),
                    Err(error) => break Err(error),
                }
            };
            // Let the log reader and the memory watch finish before reporting.
            thread::sleep(Duration::from_millis(50));
            // The job's accounting outlives the process, so its exact peak is
            // readable now; it is preferred over the sampled working set.
            #[cfg(windows)]
            let job_peak = job.as_ref().and_then(|job| job.peak_memory());
            let log_text = log.lock().map(|t| t.clone()).unwrap_or_default();
            let event = if stop.load(Ordering::Relaxed) {
                ChatEvent::Failed("Answer stopped.".into())
            } else {
                match status {
                    Ok(status) if status.success() => {
                        // The watch holds a process handle, so the peak is
                        // still readable here — ask once more in case the
                        // last sample predates the exit.
                        #[cfg(windows)]
                        let peak = {
                            let sampled = peak.load(Ordering::Relaxed).max(
                                system::process_memory_snapshot(pid)
                                    .map(|(_, kernel_peak)| kernel_peak)
                                    .unwrap_or(0),
                            );
                            job_peak.or((sampled > 0).then_some(sampled))
                        };
                        #[cfg(not(windows))]
                        let peak: Option<u64> = None;
                        let stats = perf_stats(&log_text);
                        ChatEvent::Finished(external_meta(
                            &stats,
                            started.elapsed(),
                            peak,
                            limit_mib,
                            limit_dropped,
                        ))
                    }
                    Ok(status) => ChatEvent::Failed(external_stop_reason(
                        &status.to_string(),
                        &last_error_line(&log_text),
                        limit_mib,
                        limit_dropped,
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
        .map(|line| plain_log_line(line))
        .unwrap_or_else(|| "no details were printed".into())
}

/// Strips llama.cpp's log prefixes so a person reads the message, not the
/// machinery: `0.00.701.737 E llama_completion: error: unable to create
/// context` becomes `unable to create context`.
pub fn plain_log_line(line: &str) -> String {
    let mut rest = line.trim();
    // Timestamp ("0.00.701.737") followed by a one-letter level ("E").
    if let Some((stamp, after)) = rest.split_once(' ') {
        if !stamp.is_empty() && stamp.chars().all(|c| c.is_ascii_digit() || c == '.') {
            rest = after.trim_start();
            if let Some((level, after)) = rest.split_once(' ') {
                if level.len() == 1 && level.chars().all(|c| c.is_ascii_uppercase()) {
                    rest = after.trim_start();
                }
            }
        }
    }
    // The emitting function ("llama_completion:"), then "error:".
    if let Some((source, after)) = rest.split_once(": ") {
        if !source.is_empty()
            && source
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            rest = after;
        }
    }
    rest = rest.strip_prefix("error: ").unwrap_or(rest);
    rest.to_string()
}

/// Performance numbers llama.cpp prints to stderr as it exits, on its
/// `common_perf_print:` lines (older engines call them `llama_print_timings:`
/// or `llama_perf_*_print:`). Every field is optional: a run that fails or is
/// stopped early may print none of them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PerfStats {
    /// Tokens llama.cpp read in the prompt.
    pub prompt_tokens: Option<usize>,
    /// Tokens llama.cpp wrote (the "runs" of the eval line).
    pub eval_tokens: Option<usize>,
    /// Milliseconds per written token.
    pub eval_ms_per_tok: Option<f64>,
    /// Answer speed in tokens per second.
    pub eval_tps: Option<f64>,
    /// Prompt reading speed in tokens per second.
    pub prompt_tps: Option<f64>,
    /// Model load time in milliseconds.
    pub load_ms: Option<f64>,
    /// Whole run, load and prompt included, in milliseconds.
    pub total_ms: Option<f64>,
}

/// All the unsigned numbers in `text`, in order. The spacing inside a
/// timings line varies between engine builds; the order does not.
fn numbers(text: &str) -> Vec<f64> {
    text.split(|c: char| !(c.is_ascii_digit() || c == '.'))
        .filter_map(|part| part.parse::<f64>().ok())
        .collect()
}

/// Reads llama.cpp's own timings out of the captured stderr. Tolerant:
/// labels it doesn't know are skipped, and a line cut short simply leaves
/// the fields it would have set empty.
pub fn perf_stats(log: &str) -> PerfStats {
    let mut stats = PerfStats::default();
    for line in log.lines() {
        let rest = [
            "perf_print:",
            "print_timings:",
            "perf_context_print:",
            "perf_eval_print:",
            "perf_load_print:",
        ]
        .iter()
        .find_map(|needle| line.split(needle).nth(1));
        let Some((label, values)) = rest.and_then(|rest| rest.split_once('=')) else {
            continue;
        };
        let values = numbers(values);
        match label.trim() {
            "prompt eval time" => {
                stats.prompt_tokens = values.get(1).map(|v| *v as usize);
                stats.prompt_tps = values.get(3).copied();
            }
            "eval time" => {
                stats.eval_tokens = values.get(1).map(|v| *v as usize);
                stats.eval_ms_per_tok = values.get(2).copied();
                stats.eval_tps = values.get(3).copied();
            }
            "load time" => stats.load_ms = values.first().copied(),
            "total time" => stats.total_ms = values.first().copied(),
            _ => {}
        }
    }
    stats
}

/// The quiet line under a finished llama.cpp answer. Numbers come from the
/// engine's own perf lines and, on Windows, the Job Object's peak committed
/// memory for the whole process — measured by the kernel, and only called a
/// limit when a Job Object with a cap actually held the engine. Missing
/// pieces are left out rather than invented; "(llama.cpp)" keeps the
/// numbers attributed to the engine that produced them.
fn external_meta(
    stats: &PerfStats,
    elapsed: Duration,
    peak: Option<u64>,
    limit_mib: u32,
    limit_dropped: bool,
) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(tokens) = stats.eval_tokens {
        parts.push(format!("{tokens} tokens"));
    }
    parts.push(duration(elapsed));
    if let Some(tps) = stats.eval_tps {
        parts.push(format!("{tps:.1} tok/s"));
    }
    match (peak, limit_mib) {
        (Some(peak), 0) => parts.push(format!("peak {} (measured, not limited)", bytes(peak))),
        (Some(peak), limit) => parts.push(format!("peak {} of {limit} MiB limit", bytes(peak))),
        (None, 0) => {}
        // The peak never arrived but the cap was enforced: report the limit.
        (None, limit) => parts.push(format!("{limit} MiB limit")),
    }
    if limit_dropped {
        parts.push("requested memory limit not applied".into());
    }
    if parts.len() == 1 {
        // The engine printed no timings and no peak was readable: only
        // Rend's own wall clock is known.
        return format!("{} · measured by llama.cpp", parts[0]);
    }
    format!("{} (llama.cpp)", parts.join(" · "))
}

/// Lossy-decodes the longest complete UTF-8 prefix of `pending` after
/// appending `bytes`, keeping a split trailing sequence for the next
/// chunk. Pipe reads cut anywhere — including inside a multi-byte
/// character — and decoding each chunk alone would turn splits into "�".
fn push_text(pending: &mut Vec<u8>, bytes: &[u8]) -> Option<String> {
    pending.extend_from_slice(bytes);
    match std::str::from_utf8(pending) {
        Ok(text) => {
            let text = text.to_string();
            pending.clear();
            (!text.is_empty()).then_some(text)
        }
        Err(error) if error.error_len().is_some() => {
            // Genuinely invalid bytes: decode them lossily and move on
            // rather than carrying them forever.
            let text = String::from_utf8_lossy(pending).into_owned();
            pending.clear();
            Some(text)
        }
        Err(error) => {
            let valid = error.valid_up_to();
            if valid == 0 {
                return None;
            }
            let text = std::str::from_utf8(&pending[..valid]).ok()?.to_owned();
            pending.drain(..valid);
            Some(text)
        }
    }
}

/// The failure line when llama.cpp exits on its own. Under a Job Object
/// memory cap an allocation simply fails, and the engine's own last line
/// often will not say that was why — so the wording admits it may have been.
fn external_stop_reason(status: &str, detail: &str, limit_mib: u32, limit_dropped: bool) -> String {
    if limit_mib > 0 {
        format!("llama.cpp stopped (it may have hit the {limit_mib} MiB limit): {detail}")
    } else if limit_dropped {
        format!(
            "The external engine stopped with an error ({status}); the requested memory limit was not applied: {detail}"
        )
    } else {
        format!("The external engine stopped with an error ({status}): {detail}")
    }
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
        assert_eq!(
            plain_log_line("0.00.701.737 E llama_completion: error: unable to create context"),
            "unable to create context"
        );
        assert_eq!(plain_log_line("main: exiting"), "exiting");
        assert_eq!(
            plain_log_line("unable to load model"),
            "unable to load model"
        );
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
            engine_limit_mib: 0,
        })
        .err()
        .unwrap();
        assert!(error.contains("couldn't start"));
    }

    /// A real stderr capture from llama.cpp b11160 on Windows.
    const PERF_LOG: &str = "\
0.02.863.044 I common_perf_print: prompt eval time =     116.29 ms /     9 tokens (   12.92 ms per token,    77.39 tokens per second)
0.02.863.066 I common_perf_print:        eval time =     346.15 ms /     9 runs   (   38.46 ms per token,    26.00 tokens per second)
0.02.863.021 I common_perf_print:        load time =    1281.37 ms
0.02.863.088 I common_perf_print:       total time =     472.58 ms /    18 tokens
";

    #[test]
    fn perf_lines_become_numbers() {
        let stats = perf_stats(PERF_LOG);
        assert_eq!(stats.prompt_tokens, Some(9));
        assert_eq!(stats.eval_tokens, Some(9));
        assert_eq!(stats.eval_ms_per_tok, Some(38.46));
        assert_eq!(stats.eval_tps, Some(26.0));
        assert_eq!(stats.prompt_tps, Some(77.39));
        assert_eq!(stats.load_ms, Some(1281.37));
        assert_eq!(stats.total_ms, Some(472.58));
    }

    #[test]
    fn missing_perf_lines_leave_every_field_empty() {
        let stats = perf_stats("main: build a prompt\nllama_model_load: done\n");
        assert_eq!(stats, PerfStats::default());
        assert_eq!(perf_stats(""), PerfStats::default());
    }

    #[test]
    fn a_log_with_an_error_still_yields_what_is_present() {
        let log = "llama_model_load: error loading model: unknown architecture\n\
                   0.02.863.066 I common_perf_print:        eval time =     346.15 ms /     9 runs   (   38.46 ms per token,    26.00 tokens per second)\n";
        let stats = perf_stats(log);
        assert_eq!(stats.eval_tokens, Some(9));
        assert_eq!(stats.eval_tps, Some(26.0));
        assert_eq!(stats.prompt_tokens, None);
        assert_eq!(stats.load_ms, None);
    }

    #[test]
    fn older_timing_labels_parse_too() {
        let stats = perf_stats(
            "llama_print_timings:        eval time =     100.00 ms /     5 runs   (   20.00 ms per token,    50.00 tokens per second)\n",
        );
        assert_eq!(stats.eval_tokens, Some(5));
        assert_eq!(stats.eval_tps, Some(50.0));
    }

    #[test]
    fn the_finished_line_reports_measured_numbers() {
        // No limit: the peak is reported as measured, not limited.
        let stats = perf_stats(PERF_LOG);
        let meta = external_meta(
            &stats,
            Duration::from_millis(500),
            Some(432_041_824),
            0,
            false,
        );
        assert_eq!(
            meta,
            "9 tokens · 0.5 s · 26.0 tok/s · peak 412 MiB (measured, not limited) (llama.cpp)"
        );
        // A limit: the same peak is shown against the cap.
        let meta = external_meta(
            &stats,
            Duration::from_millis(500),
            Some(432_041_824),
            1024,
            false,
        );
        assert_eq!(
            meta,
            "9 tokens · 0.5 s · 26.0 tok/s · peak 412 MiB of 1024 MiB limit (llama.cpp)"
        );
    }

    #[test]
    fn the_finished_line_never_invents_numbers() {
        // No timings and no peak: only Rend's wall clock is reported.
        let meta = external_meta(
            &PerfStats::default(),
            Duration::from_millis(500),
            None,
            0,
            false,
        );
        assert_eq!(meta, "0.5 s · measured by llama.cpp");
        // A measured peak still shows when the engine printed no timings.
        let meta = external_meta(
            &PerfStats::default(),
            Duration::from_millis(500),
            Some(432_041_824),
            0,
            true,
        );
        assert_eq!(
            meta,
            "0.5 s · peak 412 MiB (measured, not limited) · requested memory limit not applied (llama.cpp)"
        );
        let meta = external_meta(
            &PerfStats::default(),
            Duration::from_millis(500),
            Some(432_041_824),
            0,
            false,
        );
        assert_eq!(
            meta,
            "0.5 s · peak 412 MiB (measured, not limited) (llama.cpp)"
        );
        // Off Windows there is no peak segment and no limit either.
        let stats = perf_stats(PERF_LOG);
        let meta = external_meta(&stats, Duration::from_millis(500), None, 0, false);
        assert_eq!(meta, "9 tokens · 0.5 s · 26.0 tok/s (llama.cpp)");
        // A limit was enforced but no peak arrived: the cap still reports.
        let stats = perf_stats(PERF_LOG);
        let meta = external_meta(&stats, Duration::from_millis(500), None, 1024, false);
        assert_eq!(
            meta,
            "9 tokens · 0.5 s · 26.0 tok/s · 1024 MiB limit (llama.cpp)"
        );
        let meta = external_meta(
            &PerfStats::default(),
            Duration::from_millis(500),
            None,
            512,
            false,
        );
        assert_eq!(meta, "0.5 s · 512 MiB limit (llama.cpp)");
    }

    /// End to end on Windows: a real process is spawned suspended, joined to
    /// the Job Object, resumed, and reported on. whoami.exe rejects the
    /// llama.cpp flags and exits nonzero, which also exercises the honest
    /// "may have hit the limit" wording while a cap is enforced.
    #[cfg(windows)]
    #[test]
    fn an_external_process_runs_under_the_job() {
        let run = start_external(ExternalRequest {
            engine: PathBuf::from(r"C:\Windows\System32\whoami.exe"),
            model: "m.gguf".into(),
            prompt: "hi".into(),
            max_tokens: 1,
            temperature: 0.0,
            context: 512,
            batch: 32,
            engine_limit_mib: 1024,
        })
        .unwrap();
        let terminal = run
            .rx
            .iter()
            .take(64)
            .find(|event| matches!(event, ChatEvent::Finished(_) | ChatEvent::Failed(_)));
        match terminal {
            Some(ChatEvent::Finished(meta)) | Some(ChatEvent::Failed(meta)) => {
                assert!(meta.contains("1024 MiB limit"), "{meta}")
            }
            _ => panic!("the engine run ended without a report"),
        }
    }

    #[test]
    fn a_stopped_engine_admits_the_limit() {
        // No limit: the same plain error line as always.
        let plain = external_stop_reason("exit code: 1", "out of memory", 0, false);
        assert_eq!(
            plain,
            "The external engine stopped with an error (exit code: 1): out of memory"
        );
        // With a cap the wording admits the limit may be why.
        let capped = external_stop_reason("exit code: 1", "failed to allocate", 768, false);
        assert_eq!(
            capped,
            "llama.cpp stopped (it may have hit the 768 MiB limit): failed to allocate"
        );
        // A requested limit that never attached is admitted, not implied.
        let dropped = external_stop_reason("exit code: 1", "out of memory", 0, true);
        assert!(dropped.contains("limit was not applied"), "{dropped}");
    }

    #[test]
    fn split_utf8_decodes_only_complete_text() {
        // "·" is two bytes; a pipe chunk that cuts between them must not
        // emit a replacement character or lose the character.
        let dot = "·".as_bytes();
        let mut pending = Vec::new();
        assert_eq!(push_text(&mut pending, &dot[..1]), None);
        assert_eq!(push_text(&mut pending, &dot[1..]), Some("·".to_string()));
        // Text around a split comes through in order and intact.
        let mut pending = Vec::new();
        assert_eq!(push_text(&mut pending, b"fine"), Some("fine".to_string()));
        assert_eq!(push_text(&mut pending, &dot[..1]), None);
        let text = push_text(&mut pending, &[dot[1], b'x']);
        assert_eq!(text, Some("·x".to_string()));
        // Genuinely invalid bytes are reported once, not carried forever.
        let mut pending = Vec::new();
        let bad = push_text(&mut pending, &[0xFF, b'y']);
        assert_eq!(bad, Some("�y".to_string()));
        assert!(pending.is_empty());
    }
}
