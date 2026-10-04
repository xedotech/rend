//! Live Proof: a short Rend-engine answer in a separate process, so the
//! operating system can enforce and measure the whole process's memory.
//! Windows applies a Job Object commit cap through `rend-cli perf-launch`;
//! elsewhere only Rend's own budget count is available, and the result says so.

use crate::store::{ExternalCapRun, Outcome, ProofRecord};
use crate::system;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

/// A raw prompt keeps the test near a minute on the scalar engine, and its
/// greedy answer matched the pinned llama.cpp engine in the repo's evidence.
pub const PROMPT: &str = "The capital of France is";
pub const TOKENS: u32 = 4;

pub enum ProofEvent {
    Stage(String),
    Done(Box<ProofRecord>),
}

pub struct ProofJob {
    pub rx: Receiver<ProofEvent>,
    pub cancel: Arc<AtomicBool>,
}

pub fn start(
    model: PathBuf,
    limit_mib: u32,
    machine: String,
    external_engine: Option<PathBuf>,
) -> ProofJob {
    let (tx, rx) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    {
        let cancel = cancel.clone();
        thread::spawn(move || {
            let record = run(&model, limit_mib, machine, external_engine, &tx, &cancel);
            let _ = tx.send(ProofEvent::Done(Box::new(record)));
        });
    }
    ProofJob { rx, cancel }
}

fn run(
    model: &Path,
    limit_mib: u32,
    machine: String,
    external_engine: Option<PathBuf>,
    tx: &Sender<ProofEvent>,
    cancel: &AtomicBool,
) -> ProofRecord {
    let mut record = ProofRecord {
        when: system::now(),
        limit_mib,
        outcome: Outcome::Failed,
        // Only claimed once the workload demonstrably ran inside the Job
        // Object — the kernel-peak line perf-launch prints after a real
        // capped run. Every early return stays false rather than letting
        // a failed or cancelled test claim enforcement.
        enforced: false,
        process_peak: None,
        owner_peak: None,
        weights: 0,
        kv: 0,
        activations: 0,
        tokens: 0,
        seconds: 0.0,
        answer: String::new(),
        model_name: model
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
        model_bytes: std::fs::metadata(model).map(|m| m.len()).unwrap_or(0),
        model_sha256: String::new(),
        machine,
        detail: String::new(),
        external: None,
    };
    let _ = tx.send(ProofEvent::Stage("Fingerprinting the model file…".into()));
    match sha256_file(model, cancel) {
        Ok(digest) => record.model_sha256 = digest,
        Err(error) => {
            record.detail = error;
            return record;
        }
    }
    let Some(cli) = system::cli_path() else {
        record.detail = "Rend's command-line tool isn't next to the app, so Proof can't start a separate test process. Reinstall Rend or build the whole workspace.".into();
        return record;
    };
    let limit = limit_mib.to_string();
    let model_arg = model.display().to_string();
    let tokens = TOKENS.to_string();
    let ai: Vec<&str> = vec![
        "ai",
        "--engine",
        "rend",
        "--raw",
        "--temp",
        "0",
        "--budget-mib",
        &limit,
        "--model",
        &model_arg,
        "--prompt",
        PROMPT,
        "--max-tokens",
        &tokens,
    ];
    let mut command = Command::new(&cli);
    if cfg!(windows) {
        let cli_arg = cli.display().to_string();
        command.args(["perf-launch", "--cap-mib", &limit, "--", &cli_arg]);
    }
    command
        .args(&ai)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    system::hide_console(&mut command);
    let _ = tx.send(ProofEvent::Stage(format!(
        "Answering a short prompt inside a {limit_mib} MiB limit…"
    )));
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            record.detail = format!("The test process couldn't start: {error}");
            return record;
        }
    };
    let stdout = child.stdout.take().map(reader);
    let stderr = child.stderr.take().map(reader);
    let status = loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            record.detail = "You stopped the test.".into();
            return record;
        }
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => thread::sleep(Duration::from_millis(100)),
            Err(error) => {
                record.detail = format!("Couldn't watch the test process: {error}");
                return record;
            }
        }
    };
    let out = stdout.and_then(|h| h.join().ok()).unwrap_or_default();
    let err = stderr.and_then(|h| h.join().ok()).unwrap_or_default();
    record.answer = out.trim().to_owned();
    let stats = parse_stats(&err);
    if let Some(stats) = &stats {
        record.tokens = stats.tokens;
        record.seconds = stats.seconds;
        record.owner_peak = Some(stats.owner_peak);
        record.weights = stats.weights;
        record.kv = stats.kv;
        record.activations = stats.activations;
    }
    record.process_peak = parse_kernel_peak(&err);
    // perf-launch prints the kernel peak only after the workload actually
    // ran inside the Job Object — so its presence is the enforcement proof,
    // not the platform the test happened to run on.
    record.enforced = record.process_peak.is_some();
    let (outcome, detail) = classify(status.success(), record.enforced, stats.is_some(), &err);
    record.outcome = outcome;
    record.detail = detail;
    // The honest comparison: the installed external engine attempts the same
    // prompt under the identical kernel cap. Whatever happens is recorded.
    #[cfg(windows)]
    if !cancel.load(Ordering::Relaxed) {
        if let Some(engine) = external_engine.as_ref().filter(|p| p.is_file()) {
            record.external = Some(external_capped_run(
                engine, &cli, model, limit_mib, tx, cancel,
            ));
        }
    }
    record
}

/// Runs the installed external engine under the same Job Object commit cap
/// and prompt, recording completion or the cap stopping it — both are data.
#[cfg(windows)]
fn external_capped_run(
    engine: &Path,
    cli: &Path,
    model: &Path,
    limit_mib: u32,
    tx: &Sender<ProofEvent>,
    cancel: &AtomicBool,
) -> ExternalCapRun {
    let limit = limit_mib.to_string();
    let model_arg = model.display().to_string();
    let engine_arg = engine.display().to_string();
    let tokens = TOKENS.to_string();
    let _ = tx.send(ProofEvent::Stage(format!(
        "Trying the same {limit_mib} MiB limit on the installed llama.cpp engine…"
    )));
    let mut command = Command::new(cli);
    command
        .args([
            "perf-launch",
            "--cap-mib",
            &limit,
            "--",
            &engine_arg,
            "-m",
            &model_arg,
            "-p",
            PROMPT,
            "-c",
            "512",
            "-b",
            "32",
            "-n",
            &tokens,
            "--temp",
            "0",
            "--single-turn",
            "--no-display-prompt",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    system::hide_console(&mut command);
    let mut result = ExternalCapRun {
        engine: "llama.cpp".into(),
        completed: false,
        process_peak: None,
        seconds: 0.0,
        detail: String::new(),
    };
    let started = std::time::Instant::now();
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            result.detail = format!("couldn't start: {error}");
            return result;
        }
    };
    // Both pipes are drained so a full buffer can't stall the child.
    let stderr = child.stderr.take().map(reader);
    let _stdout = child.stdout.take().map(reader);
    let status = loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            result.detail = "you stopped the test".into();
            return result;
        }
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => thread::sleep(Duration::from_millis(100)),
            Err(error) => {
                result.detail = format!("couldn't watch the process: {error}");
                return result;
            }
        }
    };
    let err = stderr.and_then(|h| h.join().ok()).unwrap_or_default();
    result.seconds = started.elapsed().as_secs_f64();
    result.process_peak = parse_kernel_peak(&err);
    result.completed = status.success();
    if !result.completed {
        // The engine's own error line is the honest detail; fall back to the
        // cap marker when it died without explaining itself.
        result.detail = err
            .lines()
            .map(str::trim)
            .rfind(|l| {
                !l.is_empty()
                    && !l.starts_with("rend")
                    && (l.to_lowercase().contains("error") || l.contains("unable to"))
            })
            .map(crate::chat_run::plain_log_line)
            .unwrap_or_else(|| "the memory limit stopped it".into());
    }
    result
}

fn reader<R: Read + Send + 'static>(mut source: R) -> thread::JoinHandle<String> {
    thread::spawn(move || {
        let mut bytes = Vec::new();
        let _ = source.read_to_end(&mut bytes);
        String::from_utf8_lossy(&bytes).into_owned()
    })
}

fn sha256_file(path: &Path, cancel: &AtomicBool) -> Result<String, String> {
    let mut file = File::open(path).map_err(|e| format!("Couldn't open the model file: {e}"))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0_u8; 1 << 20];
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err("You stopped the test.".into());
        }
        let n = file
            .read(&mut buffer)
            .map_err(|e| format!("Couldn't read the model file: {e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

#[derive(Debug, PartialEq)]
pub struct Stats {
    pub tokens: u32,
    pub seconds: f64,
    pub owner_peak: u64,
    pub weights: u64,
    pub kv: u64,
    pub activations: u64,
}

/// Reads the `rend-stats key=value …` line printed by `rend ai --engine rend`.
pub fn parse_stats(stderr: &str) -> Option<Stats> {
    let line = stderr
        .lines()
        .rev()
        .find_map(|line| line.trim().strip_prefix("rend-stats "))?;
    let value = |key: &str| {
        line.split_whitespace()
            .find_map(|pair| pair.strip_prefix(key)?.strip_prefix('='))
    };
    Some(Stats {
        tokens: value("tokens")?.parse().ok()?,
        seconds: value("seconds")?.parse().ok()?,
        owner_peak: value("owner_peak")?.parse().ok()?,
        weights: value("weights")?.parse().ok()?,
        kv: value("kv")?.parse().ok()?,
        activations: value("activations")?.parse().ok()?,
    })
}

/// Reads the Job Object peak printed by `rend-cli perf-launch` on Windows.
pub fn parse_kernel_peak(stderr: &str) -> Option<u64> {
    let rest = stderr.split("kernel peak committed ").nth(1)?;
    rest.split_whitespace().next()?.parse().ok()
}

pub fn classify(success: bool, enforced: bool, has_stats: bool, stderr: &str) -> (Outcome, String) {
    if success && has_stats {
        return (Outcome::Fit, String::new());
    }
    let lower = stderr.to_lowercase();
    let inner = stderr
        .lines()
        .rev()
        .map(str::trim)
        .find(|line| line.starts_with("rend: ") && !line.contains("under the memory cap"))
        .map(|line| line.trim_start_matches("rend: ").to_owned());
    let out_of_memory = lower.contains("exceeded")
        || lower.contains("memory allocation of")
        || lower.contains("out of memory");
    // "didn't fit" needs positive evidence the cap was the cause — the
    // workload-died-under-cap marker perf-launch prints — not just "ran on
    // Windows with no parseable error", which describes any silent crash.
    let capped_exit = lower.contains("under the memory cap");
    if out_of_memory || (enforced && capped_exit && inner.is_none()) {
        return (
            Outcome::DidNotFit,
            "The answer needed more memory than the limit allowed.".into(),
        );
    }
    let detail = inner
        .or_else(|| {
            stderr
                .lines()
                .map(str::trim)
                .rfind(|l| !l.is_empty())
                .map(str::to_owned)
        })
        .unwrap_or_else(|| "The test process ended without a result.".into());
    (Outcome::Failed, detail)
}

/// A short, shareable summary of one run.
pub fn summary(record: &ProofRecord) -> String {
    let limit = format!("{} MiB", record.limit_mib);
    let enforcement = if record.enforced {
        "enforced by a Windows Job Object"
    } else {
        "counted by Rend only; the operating system did not enforce it"
    };
    let verdict = match record.outcome {
        Outcome::Fit => format!("Fit inside a {limit} limit ({enforcement})."),
        Outcome::DidNotFit => format!("Did not fit inside a {limit} limit ({enforcement})."),
        Outcome::Failed => format!("The test failed: {}", record.detail),
    };
    let mut lines = vec![format!("Rend live Proof\n{verdict}")];
    if let Some(peak) = record.process_peak {
        lines.push(format!(
            "Committed peak (whole process; memory-mapped model file pages are not commit): {}",
            crate::format::bytes(peak)
        ));
    }
    if let Some(peak) = record.owner_peak {
        lines.push(format!("Rend's own count: {}", crate::format::bytes(peak)));
    }
    if record.outcome == Outcome::Fit {
        if let Some(peak) = record.peak().filter(|p| *p > 0) {
            lines.push(format!(
                "Capacity ratio: {:.0}× (model file ÷ peak). Not a speed-up and not extra RAM.",
                record.model_bytes as f64 / peak as f64
            ));
        }
    }
    lines.push(format!(
        "Model: {} ({}), sha256 {}",
        record.model_name,
        crate::format::bytes(record.model_bytes),
        record.model_sha256
    ));
    lines.push(format!(
        "Prompt: \"{PROMPT}\", {} tokens in {:.1} s",
        record.tokens, record.seconds
    ));
    if let Some(external) = &record.external {
        let line = if external.completed {
            match external.process_peak {
                Some(peak) => format!(
                    "{} under the same limit: finished, committed peak {}",
                    external.engine,
                    crate::format::bytes(peak)
                ),
                None => format!("{} under the same limit: finished", external.engine),
            }
        } else {
            match external.process_peak {
                Some(peak) => format!(
                    "{} under the same limit: stopped by it ({}) — peak {}",
                    external.engine,
                    external.detail,
                    crate::format::bytes(peak)
                ),
                None => format!(
                    "{} under the same limit: stopped by it ({})",
                    external.engine, external.detail
                ),
            }
        };
        lines.push(line);
    }
    lines.push(format!("Machine: {}", record.machine));
    lines.join("\n")
}

/// The machine-readable report saved by "Save report…".
pub fn report_json(record: &ProofRecord) -> String {
    let value = serde_json::json!({
        "rend_version": env!("CARGO_PKG_VERSION"),
        "method": "live",
        "plane": "dram",
        "prompt": PROMPT,
        "vram": "unsupported: no graphics memory backend",
        "record": record,
        "capacity_ratio": (record.outcome == Outcome::Fit)
            .then(|| record.peak())
            .flatten()
            .filter(|p| *p > 0)
            .map(|p| record.model_bytes as f64 / p as f64),
        "notes": "The capacity ratio is the model file size divided by the judged peak. It is not a speed-up or extra RAM.",
    });
    serde_json::to_string_pretty(&value).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    const WINDOWS_FIT: &str = "Rend engine (experimental): 4 tokens in 38.2s (0.10 tok/s), KV 98304 bytes, owner peak 7654321 bytes. Scalar row-window decode; enforcement composes via `perf-launch --cap-mib`.\nrend-stats tokens=4 seconds=38.200 owner_peak=7654321 limit=16777216 weights=4194304 kv=98304 activations=655360\nrend perf-launch: kernel peak committed 10276044 bytes under 16777216-byte Job Object commit cap; elapsed 41.020s\n";

    #[test]
    fn reads_engine_stats_and_kernel_peak() {
        let stats = parse_stats(WINDOWS_FIT).unwrap();
        assert_eq!(stats.tokens, 4);
        assert_eq!(stats.owner_peak, 7_654_321);
        assert_eq!(stats.weights, 4_194_304);
        assert_eq!(parse_kernel_peak(WINDOWS_FIT), Some(10_276_044));
        assert_eq!(classify(true, true, true, WINDOWS_FIT).0, Outcome::Fit);
    }

    #[test]
    fn a_capped_process_that_dies_did_not_fit() {
        let err = "rend perf-launch: kernel peak committed 8388608 bytes under 8388608-byte Job Object commit cap; elapsed 0.4s\nrend: workload exited 3221225477 under the memory cap\n";
        assert_eq!(classify(false, true, false, err).0, Outcome::DidNotFit);
        let tracked = "rend: Exceeded { requested: 2097152, available: 4096 }\n";
        assert_eq!(classify(false, false, false, tracked).0, Outcome::DidNotFit);
    }

    #[test]
    fn other_errors_are_reported_as_failures() {
        let err = "rend: GGUF open failed: The system cannot find the file specified.\nrend: workload exited 1 under the memory cap\n";
        let (outcome, detail) = classify(false, true, false, err);
        assert_eq!(outcome, Outcome::Failed);
        assert!(detail.starts_with("GGUF open failed"));
    }
}
