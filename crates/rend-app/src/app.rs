//! Shared app state: what is saved, what is running, and the snapshot the
//! interface renders from.

use crate::library::{self, ModelKind};
use crate::store::{EngineChoice, Saved};
use crate::system::Machine;
use rend_core::paths;
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::process::Child;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, MutexGuard};

/// Handles that let a command stop the answer a background thread owns.
pub struct ChatHandle {
    pub session_id: u64,
    pub stop: Arc<AtomicBool>,
    pub child: Option<Arc<Mutex<Child>>>,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Memory {
    pub now: u64,
    pub peak: u64,
    pub limit: u64,
    pub weights: u64,
    pub kv: u64,
    pub activations: u64,
    pub tokens: usize,
    pub seconds: f64,
    pub running: bool,
}

pub struct Inner {
    pub saved: Saved,
    pub machine: Machine,
    pub chat: Option<ChatHandle>,
    /// Memory held by the last or current Rend-engine answer.
    pub memory: Option<(u64, Memory)>,
    pub proof_cancel: Option<Arc<AtomicBool>>,
    pub download_cancel: Option<Arc<AtomicBool>>,
    pub engine_cancel: Option<Arc<AtomicBool>>,
    /// The last This PC scan, as (compact JSON, text) strings for saving.
    pub diagnosis: Option<(String, String)>,
    model_cache: Option<(String, u64, ModelKind)>,
}

pub struct AppState {
    inner: Mutex<Inner>,
    file: PathBuf,
}

impl AppState {
    pub fn load() -> Self {
        let file = Saved::file();
        let mut saved = Saved::load(&file);
        saved.repair();
        // One-time migration: the old default sent chat to Rend's slow
        // experimental engine even after llama.cpp was installed. Users who
        // never chose an engine get the fast one now; an explicit choice is
        // never touched.
        if saved.engine == EngineChoice::Rend
            && !saved.engine_user_set
            && crate::library::external_engine(&saved.external_engine).is_some()
        {
            saved.engine = EngineChoice::External;
        }
        Self::with(saved, file)
    }

    pub fn with(saved: Saved, file: PathBuf) -> Self {
        Self {
            inner: Mutex::new(Inner {
                saved,
                machine: Machine::detect(),
                chat: None,
                memory: None,
                proof_cancel: None,
                download_cancel: None,
                engine_cancel: None,
                diagnosis: None,
                model_cache: None,
            }),
            file,
        }
    }

    pub fn lock(&self) -> MutexGuard<'_, Inner> {
        // A panic in another thread must not lock the user out of the app.
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn persist(&self, inner: &Inner) {
        if let Err(error) = inner.saved.store(&self.file) {
            eprintln!("rend: could not save state: {error}");
        }
    }
}

#[derive(Serialize)]
pub struct MachineInfo {
    pub os: String,
    pub ram_bytes: Option<u64>,
    pub cores: usize,
    pub enforces_limits: bool,
}

#[derive(Serialize, Clone)]
pub struct ModelInfo {
    pub path: String,
    pub name: String,
    pub bytes: u64,
    pub describe: String,
    pub is_model: bool,
    pub runs_in_rend: bool,
}

#[derive(Serialize)]
pub struct EngineInfo {
    /// The external engine Chat would use, if any.
    pub external: Option<String>,
    /// Which source produced `external`: "chosen", "env", "bundled", "none".
    pub source: &'static str,
    /// `REND_LLAMA_CLI` when it names a file that isn't there: a stale
    /// variable Rend skips, worth surfacing instead of hiding.
    pub env_stale: Option<String>,
    /// Whether this build can download the pinned engine (Windows).
    pub can_install: bool,
}

#[derive(Serialize)]
pub struct Running {
    pub chat_session: Option<u64>,
    pub proof: bool,
    pub download: bool,
    pub engine_install: bool,
}

#[derive(Serialize)]
pub struct Snapshot {
    pub saved: Saved,
    pub machine: MachineInfo,
    pub model: Option<ModelInfo>,
    pub engine: EngineInfo,
    pub steps: [bool; 4],
    pub running: Running,
    pub memory: Option<Memory>,
    pub memory_session: Option<u64>,
    pub license: &'static str,
    pub platform: &'static str,
    pub version: &'static str,
    /// True while the Silent Boost daemon's pid file names a live process.
    pub boost_running: bool,
}

pub fn license_path() -> PathBuf {
    std::env::var_os("REND_LICENSE_FILE")
        .map(PathBuf::from)
        .unwrap_or_else(|| paths::config_dir().join("entitlement.license"))
}

impl Inner {
    /// The chosen model, inspected once per file change.
    pub fn model(&mut self) -> Option<ModelInfo> {
        let path = self.saved.model.clone();
        if path.is_empty() {
            return None;
        }
        let file = Path::new(&path);
        let bytes = std::fs::metadata(file).map(|m| m.len()).ok()?;
        let kind = match &self.model_cache {
            Some((cached, size, kind)) if *cached == path && *size == bytes => kind.clone(),
            _ => {
                let kind = library::inspect(file);
                self.model_cache = Some((path.clone(), bytes, kind.clone()));
                kind
            }
        };
        Some(ModelInfo {
            name: file
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
            path,
            bytes,
            describe: kind.describe(),
            is_model: kind.is_model(),
            runs_in_rend: kind.runs_in_rend(),
        })
    }

    pub fn snapshot(&mut self) -> Snapshot {
        let model = self.model();
        let (external, source) = library::external_engine_source(&self.saved.external_engine)
            .map(|(path, source)| (Some(path.display().to_string()), source))
            .unwrap_or((None, "none"));
        let model_ok = model.as_ref().is_some_and(|m| m.is_model);
        let engine_ok = match self.saved.engine {
            EngineChoice::Rend => model.as_ref().is_some_and(|m| m.runs_in_rend),
            EngineChoice::External => model_ok && external.is_some(),
        };
        Snapshot {
            steps: [
                model_ok,
                engine_ok,
                self.saved.first_answer_done,
                self.saved.proof_done,
            ],
            model,
            engine: EngineInfo {
                external,
                source,
                env_stale: std::env::var_os("REND_LLAMA_CLI")
                    .map(PathBuf::from)
                    .filter(|path| !path.is_file())
                    .map(|path| path.display().to_string()),
                can_install: cfg!(windows),
            },
            running: Running {
                chat_session: self.chat.as_ref().map(|c| c.session_id),
                proof: self.proof_cancel.is_some(),
                download: self.download_cancel.is_some(),
                engine_install: self.engine_cancel.is_some(),
            },
            memory: self.memory.map(|(_, m)| m),
            memory_session: self.memory.map(|(id, _)| id),
            machine: MachineInfo {
                os: self.machine.os.clone(),
                ram_bytes: self.machine.ram_bytes,
                cores: self.machine.cores,
                enforces_limits: self.machine.enforces_limits,
            },
            license: if license_path().exists() {
                "unverified"
            } else {
                "none"
            },
            platform: if cfg!(windows) {
                "windows"
            } else if cfg!(target_os = "macos") {
                "macos"
            } else {
                "linux"
            },
            version: env!("CARGO_PKG_VERSION"),
            saved: self.saved.clone(),
            boost_running: boost_running(),
        }
    }
}

/// The same check `rend silent-boost status` does: on Linux the daemon's
/// pid file names a live process; on Windows the power-plan assist leaves
/// a restore-point file while it holds the plan switched.
fn boost_running() -> bool {
    #[cfg(target_os = "linux")]
    {
        return std::fs::read_to_string(paths::state_dir().join("boost.pid"))
            .ok()
            .and_then(|text| text.trim().parse::<u32>().ok())
            .is_some_and(|pid| Path::new(&format!("/proc/{pid}")).exists());
    }
    #[cfg(windows)]
    {
        paths::state_dir().join("boost.winplan").is_file()
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_state(name: &str) -> (AppState, PathBuf) {
        let file =
            std::env::temp_dir().join(format!("rend-app-{name}-{}.json", std::process::id()));
        let saved = Saved {
            models_dir: std::env::temp_dir().display().to_string(),
            ..Saved::default()
        };
        (AppState::with(saved, file.clone()), file)
    }

    #[test]
    fn a_fresh_profile_has_nothing_done() {
        let (state, _) = temp_state("fresh");
        let snapshot = state.lock().snapshot();
        assert_eq!(snapshot.steps, [false; 4]);
        assert!(snapshot.model.is_none());
        assert!(snapshot.running.chat_session.is_none());
        assert!(!snapshot.running.proof);
    }

    #[test]
    fn a_non_model_file_is_described_and_not_ready() {
        let (state, file) = temp_state("bad");
        let model = std::env::temp_dir().join(format!("rend-bad-{}.gguf", std::process::id()));
        std::fs::write(&model, b"not a model").unwrap();
        let mut inner = state.lock();
        inner.saved.model = model.display().to_string();
        let snapshot = inner.snapshot();
        let info = snapshot.model.unwrap();
        assert!(!info.is_model);
        assert!(info.describe.starts_with("Not a model file"));
        assert!(!snapshot.steps[0]);
        state.persist(&inner);
        drop(inner);
        assert!(file.exists());
        std::fs::remove_file(model).unwrap();
        std::fs::remove_file(file).unwrap();
    }
}
