//! Runs Rend's decoder in a child process under a kernel memory ceiling
//! (via the bundled CLI's `perf-launch --cap-mib`) and streams its output.
//! This is what lets the desktop app show *enforced* Proof, not just
//! reservations inside its own process.

use serde_json::Value;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread;

pub enum Event {
    Text(String),
    Done(Outcome),
}

#[derive(Clone, Debug, Default)]
pub struct Outcome {
    /// `rend perf-launch --json` record, when a ceiling was applied.
    pub ceiling: Option<Value>,
    /// The decoder's own stats line.
    pub stats: Option<String>,
    pub error: Option<String>,
    pub success: bool,
}

impl Outcome {
    pub fn enforced(&self) -> bool {
        self.ceiling
            .as_ref()
            .and_then(|c| c["enforced"].as_bool())
            .unwrap_or(false)
    }
    pub fn peak_charged(&self) -> Option<u64> {
        self.ceiling.as_ref()?["peak_charged_bytes"].as_u64()
    }
    pub fn peak_rss(&self) -> Option<u64> {
        self.ceiling.as_ref()?["peak_rss_bytes"].as_u64()
    }
    pub fn limit_hit(&self) -> bool {
        self.ceiling
            .as_ref()
            .and_then(|c| c["limit_hit"].as_bool())
            .unwrap_or(false)
    }
}

pub struct Job {
    pub rx: Receiver<Event>,
    child: Arc<Mutex<Child>>,
}

impl Job {
    #[cfg(test)]
    pub fn for_test(rx: Receiver<Event>, child: Child) -> Self {
        Self {
            rx,
            child: Arc::new(Mutex::new(child)),
        }
    }

    pub fn stop(&self) {
        if let Ok(mut child) = self.child.lock() {
            let _ = child.kill();
        }
    }
}

/// The CLI shipped next to the desktop app, if present.
pub fn cli_path() -> Option<PathBuf> {
    let dir = std::env::current_exe().ok()?.parent()?.to_path_buf();
    let names: &[&str] = if cfg!(windows) {
        &["rend-cli.exe", "rend.exe"]
    } else {
        &["rend-cli", "rend"]
    };
    names.iter().map(|n| dir.join(n)).find(|p| p.is_file())
}

fn quiet(command: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let _ = command;
}

/// Decodes `raw_prompt` (already in the model's chat template) with the
/// Rend engine, under `cap_mib` when given.
pub fn spawn(
    cli: &Path,
    cap_mib: Option<u64>,
    model: &Path,
    raw_prompt: &str,
    max_tokens: u32,
) -> std::io::Result<Job> {
    let mut command = Command::new(cli);
    if let Some(cap) = cap_mib {
        command.args(["perf-launch", "--cap-mib", &cap.to_string(), "--json"]);
        if !rend_core::ceiling::available().enforced() {
            command.arg("--allow-unenforced");
        }
        command.arg("--").arg(cli);
    }
    command
        .args(["ai", "--engine", "rend", "--raw", "--temp", "0", "--model"])
        .arg(model)
        .args([
            "--max-tokens",
            &max_tokens.to_string(),
            "--prompt",
            raw_prompt,
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    quiet(&mut command);
    rend_core::ceiling::die_with_parent(&mut command);
    let mut child = command.spawn()?;
    let mut stdout = child.stdout.take().expect("piped stdout");
    let mut stderr = child.stderr.take().expect("piped stderr");
    let child = Arc::new(Mutex::new(child));
    let (tx, rx) = mpsc::channel();
    let waiter = Arc::clone(&child);
    thread::spawn(move || {
        let err_thread = thread::spawn(move || {
            let mut s = String::new();
            let _ = stderr.read_to_string(&mut s);
            s
        });
        let mut buf = [0u8; 512];
        let mut pending = Vec::new();
        loop {
            match stdout.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    pending.extend_from_slice(&buf[..n]);
                    // Emit only complete UTF-8; keep a partial tail.
                    let valid = match std::str::from_utf8(&pending) {
                        Ok(s) => s.len(),
                        Err(e) => e.valid_up_to(),
                    };
                    if valid > 0 {
                        let text = String::from_utf8_lossy(&pending[..valid]).into_owned();
                        pending.drain(..valid);
                        if tx.send(Event::Text(text)).is_err() {
                            break;
                        }
                    }
                }
            }
        }
        let status = loop {
            match waiter.lock() {
                Ok(mut c) => match c.try_wait() {
                    Ok(Some(status)) => break Some(status),
                    Ok(None) => {}
                    Err(_) => break None,
                },
                Err(_) => break None,
            }
            thread::sleep(std::time::Duration::from_millis(20));
        };
        let err = err_thread.join().unwrap_or_default();
        let _ = tx.send(Event::Done(parse(
            &err,
            status.is_some_and(|s| s.success()),
        )));
    });
    Ok(Job { rx, child })
}

pub fn parse(stderr: &str, success: bool) -> Outcome {
    let mut outcome = Outcome {
        success,
        ..Default::default()
    };
    for line in stderr.lines() {
        if line.starts_with("{\"mechanism\"") {
            outcome.ceiling = serde_json::from_str(line).ok();
        } else if let Some(stats) = line.strip_prefix("Rend engine (experimental): ") {
            outcome.stats = Some(stats.split(". Scalar").next().unwrap_or(stats).to_string());
        } else if let Some(err) = line.strip_prefix("rend: ") {
            outcome.error = Some(err.to_string());
        }
    }
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ceiling_record_stats_and_errors() {
        let err = "Rend engine (experimental): 9 tokens in 6.1s (1.47 tok/s), KV 1 bytes, owner peak 2 bytes. Scalar row-window decode\n{\"mechanism\":\"linux-cgroup-v1\",\"enforced\":true,\"limit_bytes\":67108864,\"exit_code\":0,\"peak_charged_bytes\":8302592,\"peak_rss_bytes\":10801152,\"limit_hit\":false}\n";
        let o = parse(err, true);
        assert!(o.enforced() && o.success && !o.limit_hit());
        assert_eq!(o.peak_charged(), Some(8_302_592));
        assert!(o.stats.unwrap().starts_with("9 tokens"));
        let o = parse("{\"mechanism\":\"linux-cgroup-v1\",\"enforced\":true,\"limit_hit\":true}\nrend: workload did not complete under the memory ceiling (signal 9)\n", false);
        assert!(o.limit_hit() && !o.success);
        assert!(o.error.unwrap().contains("signal 9"));
    }
}
